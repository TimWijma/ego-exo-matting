"""Run the existing DAVIS propagation experiment on an Ego-Exo4D object track."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
from PIL import Image

from ego_exo_matting.artifacts import sha256, write_json
from ego_exo_matting.config import load_config
from ego_exo_matting.experiment import run_experiment

ROOT = Path(__file__).resolve().parents[1]


def load_tracks(takes_path: Path, annotations_path: Path, take_name: str) -> tuple[dict, dict]:
    import ijson

    with takes_path.open("rb") as stream:
        takes = ijson.items(stream, "item")
        take = next(
            (item for item in takes if take_name in (item["take_uid"], item["take_name"])), None
        )
    if take is None:
        raise ValueError(f"Take {take_name!r} is missing from {takes_path}.")
    with annotations_path.open("rb") as stream:
        tracks = next(ijson.items(stream, f"annotations.{take['take_uid']}.object_masks"), None)
    if not tracks:
        raise ValueError(f"Take {take['take_name']!r} has no object tracks in {annotations_path}.")
    return take, tracks


def camera_video(root: Path, take: dict, camera: str) -> Path:
    camera_id, _, stream_id = camera.partition("_")
    # The official Relations notebook maps the Aria 214-1 stream to the metadata's rgb key.
    stream_key = "rgb" if stream_id == "214-1" else stream_id or "0"
    try:
        video = take["frame_aligned_videos"][camera_id][stream_key]
    except KeyError as error:
        raise ValueError(f"No frame-aligned stream for annotation camera {camera!r}.") from error
    path = (root / take["root_dir"] / video["relative_path"]).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Frame-aligned video for {camera!r} is missing: {path}")
    return path


def extract_manifest(
    directory: Path, sequence: str, video: Path, anchors: list[int], visible_masks: dict
) -> Path:
    import av
    from ego4d.research.util.masks import decode_mask

    rgb_dir = directory / "rgb"
    masks_dir = directory / "anchors"
    rgb_dir.mkdir()
    masks_dir.mkdir()
    first, last = anchors[0], anchors[-1]
    anchor_set = set(anchors)
    frames = []
    # These PNGs are scratch files. Fast compression preserves the decoded pixel values.
    png_options = [
        cv2.IMWRITE_PNG_COMPRESSION,
        1,
        cv2.IMWRITE_PNG_STRATEGY,
        cv2.IMWRITE_PNG_STRATEGY_RLE,
    ]
    last_update = perf_counter()
    with av.open(str(video)) as container:
        for index, frame in enumerate(container.decode(video=0)):
            if frame.is_corrupt:
                raise ValueError(f"Corrupt video frame {index} in {video}.")
            if index < first:
                continue
            timestamp = frame.time
            if timestamp is None:
                raise ValueError(f"Missing presentation timestamp for frame {index} in {video}.")
            image_path = rgb_dir / f"{index:08d}.png"
            if not cv2.imwrite(str(image_path), frame.to_ndarray(format="bgr24"), png_options):
                raise OSError(f"Failed to write temporary frame {image_path}.")
            item = {"id": str(index), "image": str(image_path), "timestamp": timestamp}
            if index in anchor_set:
                size = (frame.width, frame.height)
                if index in visible_masks:
                    mask = Image.fromarray(decode_mask(visible_masks[index]))
                else:
                    mask = Image.new("L", size)
                if mask.size != size:
                    raise ValueError(
                        f"Frame {index} in {video} has size {size}, but its mask has size "
                        f"{mask.size}. Use the matching frame-aligned video."
                    )
                mask_path = masks_dir / image_path.name
                mask.save(mask_path)
                item["annotation"] = str(mask_path)
            frames.append(item)
            if index == last:
                break
            now = perf_counter()
            if now - last_update >= 10:
                print(f"  Prepared {len(frames)}/{last - first + 1} frames...", flush=True)
                last_update = now

    if len(frames) != last - first + 1:
        raise ValueError(f"Video {video} ended before the required source frame {last}.")
    manifest = directory / "manifest.json"
    write_json(manifest, {"sequences": {sequence: {"frames": frames}}})
    return manifest


# .venv/bin/python scripts/propagate_egoexo.py \
#   --take <name> --object <object> \
#   --camera <...cameras> --frames <start> <end> \
#   --output-dir outputs/egoexo_basketball


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "datasets/egoexo")
    parser.add_argument("--take", required=True, help="Take name or UID from takes.json.")
    parser.add_argument(
        "--annotations",
        type=Path,
        help="Relations JSON. Defaults to ROOT/annotations/relations_train.json.",
    )
    parser.add_argument(
        "--list-tracks", action="store_true", help="List available objects and cameras."
    )
    parser.add_argument("--object", dest="object_name", help="Object name from --list-tracks.")
    parser.add_argument("--camera", nargs="+", help="One or more annotation camera names.")
    parser.add_argument(
        "--frames",
        nargs=2,
        type=int,
        metavar=("FIRST", "LAST"),
        help="Inclusive range of original frame numbers, with both ends annotated in each camera. "
        "Defaults to each camera's annotated span.",
    )
    parser.add_argument("--config", type=Path, default=ROOT / "configs/davis_sam2.json")
    parser.add_argument("--output-dir", type=Path, help="Directory for propagation results.")
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace an existing output directory."
    )
    parser.add_argument(
        "--logit-storage",
        choices=("none", "compressed", "uncompressed"),
        default="none",
        help="Storage for directional and fused logits. Defaults to none to save disk space.",
    )
    args = parser.parse_args()
    if not args.list_tracks and not (args.object_name and args.camera and args.output_dir):
        parser.error("Set --object, --camera, and --output-dir for propagation.")

    root = args.root.resolve()
    takes_path = root / "takes.json"
    annotations_path = (args.annotations or root / "annotations/relations_train.json").resolve()
    take, tracks = load_tracks(takes_path, annotations_path, args.take)
    if args.list_tracks:
        for name, cameras in tracks.items():
            for camera, annotation in cameras.items():
                anchors = sorted(map(int, annotation["annotated_frames"]))
                print(
                    f"{name!r} on {camera}: {len(annotation['annotation'])}/{len(anchors)} visible"
                )
                print(f"  Annotated frames: {anchors}")
        return

    if args.object_name not in tracks:
        parser.error(f"Unknown object {args.object_name!r}. Available objects: {list(tracks)}")
    cameras = tracks[args.object_name]
    if len(args.camera) != len(set(args.camera)):
        parser.error("Specify each camera once.")
    views = []
    for camera in args.camera:
        if camera not in cameras:
            parser.error(
                f"No annotations for camera {camera!r}. Available cameras: {list(cameras)}"
            )
        track = cameras[camera]
        anchors = sorted(map(int, track["annotated_frames"]))
        visible_masks = {int(index): mask for index, mask in track["annotation"].items()}
        if visible_masks.keys() - set(anchors):
            raise ValueError(f"{camera!r} has visible masks outside annotated_frames.")
        if args.frames:
            first, last = args.frames
            if first not in anchors or last not in anchors:
                parser.error(f"Frames {first} and {last} must both be annotated for {camera!r}.")
            anchors = [index for index in anchors if first <= index <= last]
        if len(anchors) < 2 or any(right - left < 2 for left, right in zip(anchors, anchors[1:])):
            parser.error(f"{camera!r} needs two or more anchors with intermediate frames.")
        views.append((camera, camera_video(root, take, camera), anchors, visible_masks))

    template = args.config.resolve()
    base = json.loads(template.read_text())
    checkpoint = (template.parent / base["model"]["checkpoint"]).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    base["model"]["checkpoint"] = str(checkpoint)
    base.pop("anchor_stride", None)
    if args.overwrite and args.output_dir.is_symlink():
        parser.error("--overwrite requires a directory path that is not a symbolic link.")
    output = args.output_dir.resolve()
    if output.exists():
        if not output.is_dir():
            parser.error(f"Output path exists and is not a directory: {output}")
        if not args.overwrite:
            parser.error(f"Output exists: {output}. Pass --overwrite to replace it.")
        inputs = [ROOT, root, takes_path.resolve(), annotations_path, template, checkpoint]
        inputs.extend(video for _, video, _, _ in views)
        if any(path.is_relative_to(output) for path in inputs):
            parser.error(f"Output contains the repository or a propagation input: {output}")
        shutil.rmtree(output)
    output.mkdir(parents=True)
    for camera, video, anchors, visible_masks in views:
        view_dir = output / camera
        view_dir.mkdir()
        source = {
            "take_name": take["take_name"],
            "take_uid": take["take_uid"],
            "object": args.object_name,
            "camera": camera,
            "video": video,
            "takes_metadata": takes_path,
            "annotations": annotations_path,
            "template_config": template,
            "source_anchor_frames": anchors,
            "source_empty_anchor_frames": [
                index for index in anchors if index not in visible_masks
            ],
            "script_sha256": sha256(Path(__file__)),
        }
        write_json(view_dir / "source.json", source)
        print(
            f"{args.object_name!r} on {camera}, source frames {anchors[0]}..{anchors[-1]}",
            flush=True,
        )
        with TemporaryDirectory(prefix="inputs_", dir=view_dir) as temporary:
            scratch = Path(temporary)
            sequence = f"{take['take_name']}/{camera}"
            started = perf_counter()
            manifest = extract_manifest(scratch, sequence, video, anchors, visible_masks)
            frame_count = anchors[-1] - anchors[0] + 1
            elapsed = perf_counter() - started
            print(f"  Prepared {frame_count} frames in {elapsed:.2f}s.", flush=True)
            config_path = scratch / "experiment.json"
            write_json(
                config_path,
                {
                    **base,
                    "dataset": {"type": "manifest", "path": str(manifest)},
                    "sequence": sequence,
                    "object_id": 1,
                    # The runner takes positions within the extracted span, not source frame IDs.
                    "anchors": [index - anchors[0] for index in anchors],
                    "evaluate": False,
                    "artifacts": {"logit_storage": args.logit_storage},
                    "output_dir": str(view_dir / "run"),
                },
            )
            run_experiment(load_config(config_path))
    print(f"Results written to {output}")


if __name__ == "__main__":
    main()
