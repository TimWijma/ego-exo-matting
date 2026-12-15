"""Compose aligned MP4 panels directly from saved frames, without inference."""

from itertools import islice, repeat
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

import numpy as np
from PIL import Image

from .artifacts import load_saved_mask_frames, read_json, sha256, write_json
from .datasets.alpha import load_alpha
from .datasets.davis import DAVIS_VOID_LABEL
from .datasets.paired_tracks import view_path
from .evaluation import run_paths
from .matting.config import parse_config
from .matting.experiment import load_prepared
from .matting.outputs import check_arm, checked_job, load_prediction, prediction_root
from .runs import saved_config
from .video import VideoWriter, checkerboard, composite, overlay, titled_panels

SPARSE_MASKS = ("rgb", "mask", "overlay")
EGO_MATTES = (*SPARSE_MASKS, "alpha", "cutout")
MASKS = (*SPARSE_MASKS, "gt_mask", "gt_overlay")
MATTES = ("rgb", "gt_alpha", "dense_alpha", "alpha", "gt_cutout", "dense_cutout", "cutout")
TITLES = {
    "rgb": "Original RGB",
    "mask": "Mask",
    "overlay": "Overlay",
    "gt_mask": "Reference mask",
    "gt_overlay": "Reference overlay",
    "alpha": "Propagated-mask alpha",
    "dense_alpha": "Dense-mask alpha",
    "gt_alpha": "Reference alpha",
    "cutout": "Propagated-mask cutout",
    "dense_cutout": "Dense-mask cutout",
    "gt_cutout": "Reference cutout",
}


def _ego_views(root, sequence, object_id, camera):
    for item in read_json(root / "selection.json")["takes"]:
        for obj in item["objects"]:
            if object_id is not None and object_id != obj["object"]:
                continue
            for cam in obj["cameras"]:
                if camera is not None and camera != cam:
                    continue
                name = f"{item['take_name']}/{cam}"
                if sequence is None or sequence == name:
                    yield item, obj, cam, name


def render_choices(root, *, sequence=None, object_id=None, camera=None):
    """Read only saved metadata. A lookup never opens source frames or predictions."""
    spec = saved_config(root)
    kind = spec["type"]
    if kind == "matting":
        return {"panels": MATTES}
    if kind == "egoexo":
        views = list(_ego_views(root, sequence, object_id, camera))
        panels = EGO_MATTES if spec.get("settings", {}).get("models") else SPARSE_MASKS
        return {
            "object": sorted({obj["object"] for _, obj, _, _ in views}),
            "camera": sorted({cam for _, _, cam, _ in views}),
            "panels": panels if views else (),
        }

    objects = set()
    dense = True
    for directory, _ in run_paths(root / "predictions"):
        run = read_json(directory / "run.json")
        data = run["data"]
        if sequence is not None and sequence != data["sequence"]:
            continue
        if object_id is not None and str(data["object_id"]) != str(object_id):
            continue
        objects.add(data["object_id"])
        anchors = data["anchors"]
        covered = run["frame_manifest"][anchors[0] : anchors[-1] + 1]
        if not all(frame["annotation"] for frame in covered):
            dense = False
    panels = MASKS if dense else SPARSE_MASKS
    return {"object": sorted(objects), "panels": panels if objects else ()}


def _encode(output, panels, frames, images, *, fps, opacity, overwrite, preset):
    if not panels or len(set(panels)) != len(panels):
        raise ValueError("Choose distinct panels.")
    steps = np.diff([f["timestamp"] for f in frames])
    if (
        not len(steps)
        or not np.isfinite(steps).all()
        or steps[0] <= 0
        or not np.allclose(steps, steps[0])
    ):
        raise ValueError("Expected finite, uniform, increasing timestamps. No resampling.")
    rate = float(1 / steps[0]) if fps is None else fps
    if not np.isfinite(rate) or rate <= 0 or not 0 <= opacity <= 1:
        raise ValueError("FPS must be finite and positive and opacity in [0, 1].")
    output.mkdir(parents=True, exist_ok=True)
    path = output / ("-".join(panels) + ".mp4")
    metadata = path.with_suffix(".json")
    if not overwrite and (path.exists() or metadata.exists()):
        raise FileExistsError(f"Preview exists: {path}. Use --overwrite to replace it.")
    with TemporaryDirectory(dir=output, prefix=".render-") as tmp:
        staged = Path(tmp) / path.name
        first = next(images)
        with VideoWriter(staged, shape=first.shape[:2], fps=rate, preset=preset) as writer:
            writer.write(first)
            for _, image in zip(frames[1:], images, strict=True):
                writer.write(image)
        write_json(
            staged.with_suffix(".json"),
            {
                "panels": panels,
                "fps": rate,
                "opacity": opacity,
                "source_fps": float(1 / steps[0]),
                "frames": frames,
            },
        )
        if overwrite:
            staged.replace(path)
        else:
            path.hardlink_to(staged)
        staged.with_suffix(".json").replace(metadata)
    print(f"Wrote {path}")
    return path


def _compose(images, panels, frame):
    if len(panels) == 1:
        return images[0]
    label = f"Frame {frame['id']}"
    if frame["anchor"]:
        label += " | anchor"
    elif frame.get("accepted") is False:
        label += " | rejected candidate"
    return titled_panels(images, [TITLES[p] for p in panels], label)


def _rgb(path, digest=None):
    if digest and sha256(Path(path)) != digest:
        raise ValueError(f"Changed RGB frame: {path}")
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def _camera_frames(source, frames):
    import av

    if "video_sha256" in source and sha256(Path(source["video"])) != source["video_sha256"]:
        raise ValueError("Source video changed since propagation.")
    first = int(frames[0]["id"])
    with av.open(source["video"]) as container:
        rate = container.streams.video[0].average_rate
        steps = np.diff([f["timestamp"] for f in frames])
        if not rate or rate <= 0 or not np.allclose(steps, 1 / float(rate)):
            raise ValueError("Saved timestamps disagree with the source frame rate.")
        decoded = islice(container.decode(video=0), first, first + len(frames))
        for index, (saved, frame) in enumerate(zip(frames, decoded, strict=True), first):
            if frame.is_corrupt or int(saved["id"]) != index or frame.time != saved["timestamp"]:
                raise ValueError(f"Source frame or timestamp changed at {index}.")
            yield frame.to_ndarray(format="rgb24")


def _ego_mattes(output, model, key, run, frames):
    root, job, request = checked_job(output, model)
    arm = "sparse_propagated"
    directory = root / key / arm
    name = run["data"]["sequence"]
    (entry,) = [e for e in job["predictions"] if e["key"] == key]
    (item,) = [s for s in request["sequences"] if s["key"] == key]
    check_arm(directory, entry, name, key, arm, [f["index"] for f in frames])
    hashes = request["input_sha256"]
    for saved, rgb in zip(frames, item["frames"], strict=True):
        i = saved["index"]
        mask = item["masks"][arm][str(i)]
        if (
            (rgb["id"], rgb["timestamp"]) != (saved["id"], saved["timestamp"])
            or hashes[rgb["image"]] != run["frame_manifest"][i]["image_sha256"]
            or Path(mask).resolve() != saved["mask"].resolve()
            or hashes[mask] != sha256(saved["mask"])
        ):
            raise ValueError(f"Matting inputs differ from propagation at {name}/{saved['id']}")
    return directory


def _mask_images(run, frames, source, panels, opacity, mattes=None):
    need_rgb = any(p in panels for p in ("rgb", "overlay", "gt_overlay", "cutout"))
    rgb_frames = (
        _camera_frames(source, frames) if source and need_rgb else repeat(None, len(frames))
    )
    for saved, rgb in zip(frames, rgb_frames, strict=True):
        info = run["frame_manifest"][saved["index"]]
        with Image.open(saved["mask"]) as image:
            mask = np.asarray(image)
        if mask.ndim != 2 or mask.dtype != np.uint8 or not np.isin(mask, [0, 255]).all():
            raise ValueError(f"Invalid binary mask: {saved['mask']}")
        if need_rgb and rgb is None:
            rgb = _rgb(info["image_path"], info.get("image_sha256"))
        if need_rgb and rgb.shape[:2] != mask.shape:
            raise ValueError(f"RGB/mask dimensions differ at {saved['id']}")
        if mattes:
            alpha = load_prediction(mattes / f"{saved['index']:06d}.npz", mask.shape)
        if "gt_mask" in panels or "gt_overlay" in panels:
            if source or not info["annotation"]:
                raise ValueError("Dense reference panels require a reference at every frame.")
            annotation = Path(info["annotation"])
            if info.get("annotation_sha256") and sha256(annotation) != info["annotation_sha256"]:
                raise ValueError(f"Changed annotation: {annotation}")
            with Image.open(annotation) as image:
                labels = np.asarray(image)
            if labels.shape != mask.shape or not np.issubdtype(labels.dtype, np.integer):
                raise ValueError("Expected integer labels matching the mask dimensions.")
            truth = labels == run["data"]["object_id"]
            void = run.get("void_label")
            if run["config"]["dataset"]["type"] == "davis":
                void = DAVIS_VOID_LABEL
        images = []
        for panel in panels:
            if panel == "rgb":
                images.append(rgb)
                continue
            if panel in ("alpha", "cutout"):
                images.append(_alpha_panel(panel, alpha, rgb))
                continue
            reference = panel.startswith("gt_")
            binary = truth if reference else mask == 255
            if panel.endswith("overlay"):
                image = overlay(rgb, binary, opacity)
            else:
                image = np.repeat(binary[..., None], 3, axis=2).astype(np.uint8) * 255
            if reference and void is not None:
                image[labels == void] = 128
            images.append(image)
        yield _compose(images, panels, saved)


def _alpha_panel(panel, alpha, rgb):
    if panel.endswith("alpha"):
        return np.repeat(np.rint(alpha[..., None] * 255).astype(np.uint8), 3, axis=2)
    return composite(rgb, alpha, checkerboard(alpha.shape))


def _alpha_images(root, item, frames, panels):
    shape = tuple(item["shape"])
    for frame in frames:
        index = frame["index"]
        data = item["frames"][index]
        rgb = _rgb(data["image"])
        if rgb.shape[:2] != shape:
            raise ValueError(f"RGB shape changed at {frame['id']}")
        images = []
        for panel in panels:
            if panel == "rgb":
                images.append(rgb)
                continue
            if panel.startswith("gt_"):
                alpha = load_alpha(Path(data["alpha"]), shape)
            else:
                arm = "dense_gt" if panel.startswith("dense_") else "sparse_propagated"
                alpha = load_prediction(root / item["key"] / arm / f"{index:06d}.npz", shape)
            images.append(_alpha_panel(panel, alpha, rgb))
        yield _compose(images, panels, frame)


def render(
    root,
    *,
    panels=None,
    sequence=None,
    object_id=None,
    camera=None,
    model=None,
    fps=None,
    opacity=0.45,
    overwrite=False,
    output_dir=None,
):
    spec = saved_config(root)
    kind = spec["type"]
    output = output_dir or root / "visualizations"
    options = dict(fps=fps, opacity=opacity, overwrite=overwrite, preset="veryfast")
    models = spec["settings"].get("models", []) if kind == "egoexo" else []
    allowed = {
        "matting": MATTES,
        "egoexo": EGO_MATTES if models else SPARSE_MASKS,
        "propagation": MASKS,
    }[kind]
    if panels and set(panels) - set(allowed):
        raise ValueError(f"Available panels for {kind}: {', '.join(allowed)}")
    if (
        (kind != "matting" and not models and model is not None)
        or (kind != "egoexo" and camera is not None)
        or (kind == "matting" and object_id is not None)
    ):
        raise ValueError(f"Unsupported selector for {kind}.")
    paths = []
    if kind == "matting":
        config = parse_config(root / "config.json", spec["settings"])
        options["preset"] = config.video.encoder_preset
        manifest = load_prepared(config)
        panels = panels or ["rgb", "gt_alpha", "dense_alpha", "alpha"]
        for backend in config.models:
            if model is not None and model != backend["id"]:
                continue
            predictions = prediction_root(root, backend, manifest)
            for item in manifest["sequences"]:
                if sequence is not None and sequence != item["name"]:
                    continue
                frames = [
                    {
                        "id": item["frames"][i]["id"],
                        "index": i,
                        "timestamp": item["frames"][i]["timestamp"],
                        "anchor": i in item["anchors"],
                    }
                    for i in item["covered_indices"]
                ]
                images = _alpha_images(predictions, item, frames, panels)
                paths.append(
                    _encode(output / backend["id"] / item["key"], panels, frames, images, **options)
                )
    else:
        panels = panels or (["rgb", "mask", "alpha"] if models else ["overlay"])
        predictions = root / "predictions"
        if kind == "egoexo":
            runs = []
            for item, obj, cam, name in _ego_views(root, sequence, object_id, camera):
                directory = predictions / view_path(item, obj, cam)
                source = read_json(directory / "source.json")
                if (source["take_uid"], source["camera"], source["object"]) != (
                    item["take_uid"],
                    cam,
                    obj["object"],
                ):
                    raise ValueError(f"Mismatched Ego-Exo4D track: {directory}")
                runs.append((directory / "run", (name, 1), source))
        else:
            runs = [(directory, expected, None) for directory, expected in run_paths(predictions)]
        for directory, expected, source in runs:
            data = read_json(directory / "run.json")["data"]
            name, number = data["sequence"], data["object_id"]
            if expected and expected != (name, number):
                raise ValueError(f"Object identity differs from saved selection: {directory}")
            if (sequence is not None and sequence != name) or (
                not source and object_id is not None and int(object_id) != number
            ):
                continue
            run, frames = load_saved_mask_frames(directory)
            if source:
                relative = directory.parent.relative_to(predictions)
                target = output / relative
            else:
                target = output / quote(name, safe="").replace(".", "%2E") / f"object_{number}"
            if models and (model is not None or set(panels) & {"alpha", "cutout"}):
                for backend in models:
                    if model is not None and model != backend["id"]:
                        continue
                    mattes = _ego_mattes(
                        root / "matting" / relative.parent, backend, relative.name, run, frames
                    )
                    images = _mask_images(run, frames, source, panels, opacity, mattes)
                    paths.append(_encode(target / backend["id"], panels, frames, images, **options))
            else:
                images = _mask_images(run, frames, source, panels, opacity)
                paths.append(_encode(target, panels, frames, images, **options))
    if not paths:
        raise ValueError("No matching saved predictions for these selectors.")
    return paths
