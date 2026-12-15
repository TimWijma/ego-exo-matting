"""Compare fusion methods for a saved DAVIS batch or a single propagation run.

DAVIS uses saved logits and dense labels. Ego-Exo4D compares endpoint reconstruction
and uses the recorded SAM 2 model for missing logits and changed midpoint prompts.

python scripts/davis_fusion.py outputs/davis_all_run_hiera_l --workers 4
python scripts/davis_fusion.py --run outputs/egoexo_basketball/cam04
"""

import argparse
import csv
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import cache
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.special import expit

from ego_exo_matting.artifacts import read_json, sha256, write_csv, write_json
from ego_exo_matting.datasets import DAVISDataset, ManifestDataset, ObjectMask
from ego_exo_matting.datasets.egoexo import extract_manifest
from ego_exo_matting.datasets.paired_tracks import _tracks
from ego_exo_matting.evaluation import run_paths
from ego_exo_matting.experiment import _seed_random_generators
from ego_exo_matting.metrics import mean_score, score_mask
from ego_exo_matting.models.factory import build_model
from ego_exo_matting.models.sam2 import SAM2Config

METHODS = ("logit", "probability", "visibility_logit", "visibility_probability")
SCORE_KEYS = [f"{method}_{metric}" for method in METHODS for metric in ("j", "f", "jf")]


def fuse(forward, backward, logit, weight, threshold, left, right):
    """Return masks on common support. Only endpoint visibility determines direction."""
    if not left and not right:
        return {}
    baseline = logit > threshold
    probability = (
        (1 - weight) * expit(forward.astype(np.float64))
        + weight * expit(backward.astype(np.float64))
    ) > expit(threshold)
    if left and right:
        visible_logit, visible_probability = baseline, probability
    else:
        visible_logit = visible_probability = (forward if left else backward) > threshold
    return dict(zip(METHODS, (baseline, probability, visible_logit, visible_probability)))


def baseline_interval(path):
    details = read_json(path / "interval.json")
    if details.get("strategy") in ("forward", "backward"):
        raise ValueError(
            f"Fusion comparison requires the original bidirectional run. "
            f"This interval used only {details['strategy']} propagation: {path}"
        )
    return details


def evaluate_object(job):
    directory, identity, dataset, config = job
    run = read_json(directory / "run.json")
    data = run["data"]
    name, obj = identity
    if (
        run["status"] != "completed"
        or run["config"] != config
        or (data["sequence"], data["object_id"]) != identity
    ):
        raise ValueError(f"Incomplete or inconsistent run: {directory}")
    sequence = dataset.load_sequence(name)
    settings = run["effective_settings"]["interpolation"]
    threshold = settings["logit_threshold"]
    with (directory / "frame_scores.csv").open(newline="") as stream:
        original = {
            int(r["frame_index"]): (r["frame_id"], float(r["j"]), float(r["f"]))
            for r in csv.DictReader(stream)
            if r["method"] == "fused"
        }
    if len(original) != data["intermediate_frames"]:
        raise ValueError(f"Incomplete baseline scores: {directory}")
    anchors = data["anchors"]
    visible = {i: bool(sequence.load_mask(i, obj).foreground.any()) for i in anchors}
    if [i for i in anchors if not visible[i]] != data["empty_anchor_indices"]:
        raise ValueError(f"Anchor visibility differs from the original run: {directory}")
    rows = []
    for start, end in zip(anchors, anchors[1:]):
        path = directory / f"interval_{start:06d}_{end:06d}"
        frames = baseline_interval(path)["frames"]
        clip = sequence.video.clip(start, end)
        if [f["id"] for f in frames] != [f.id for f in clip.frames]:
            raise ValueError(f"Frame IDs differ from DAVIS: {path}")
        times = np.array([f["timestamp"] for f in frames], dtype=np.float64)
        if not np.isfinite(times).all() or not (np.diff(times) > 0).all():
            raise ValueError(f"Invalid timestamps: {path}")
        weights = (times - times[0]) / (times[-1] - times[0])
        left, right = visible[start], visible[end]
        if left or right:
            with np.load(path / "logits.npz") as logits:
                forward, backward, fused = (logits[k] for k in ("forward", "backward", "fused"))
            for array in (forward, backward, fused):
                if array.shape != (len(frames), *clip.shape) or not np.isfinite(array).all():
                    raise ValueError(f"Invalid logits: {path}")
        for i in range(1, end - start):
            index = start + i
            row = dict(
                sequence=name,
                object_id=obj,
                start=start,
                end=end,
                frame_index=index,
                frame_id=frames[i]["id"],
                start_visible=left,
                end_visible=right,
            )
            if not left and not right:
                rows.append(
                    dict(row, skipped=True, target_visible=None, **dict.fromkeys(SCORE_KEYS))
                )
                continue
            # Match the runner's float32 weights exactly for the saved baseline.
            w = np.float32(weights[i])
            if not np.array_equal((np.float32(1) - w) * forward[i] + w * backward[i], fused[i]):
                raise ValueError(f"Saved fusion differs from timestamp weighting: {path}, {index}")
            masks = fuse(forward[i], backward[i], fused[i], weights[i], threshold, left, right)
            reference = sequence.load_mask(index, obj)
            row.update(skipped=False, target_visible=bool(reference.foreground.any()))
            scores = {}
            for method, mask in masks.items():
                # The two visibility variants reuse the same masks in single-direction cases.
                if id(mask) not in scores:
                    scores[id(mask)] = score_mask(
                        mask, reference, boundary_tolerance=settings["boundary_tolerance"]
                    ).to_dict()
                row.update({f"{method}_{k}": v for k, v in scores[id(mask)].items()})
            if (row["frame_id"], row["logit_j"], row["logit_f"]) != original[index]:
                raise ValueError(f"Recomputed baseline differs from saved scores: {path}, {index}")
            rows.append(row)
    if len(rows) != data["intermediate_frames"]:
        raise ValueError(f"Frame count mismatch: {directory}")
    return rows, run["checkpoint_sha256"]


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        name = r["sequence"]
        groups["overall", "all"].append(r)
        groups["video", name].append(r)
        if r["skipped"]:
            groups["anchors", "both_absent"].append(r)
        elif r["start_visible"] and r["end_visible"]:
            groups["anchors", "both_visible"].append(r)
        else:
            groups["anchors", "one_absent"].append(r)
            groups[
                "one_absent", "target_visible" if r["target_visible"] else "target_absent"
            ].append(r)
            groups["one_absent", "start_visible" if r["start_visible"] else "end_visible"].append(r)
            groups["interval", f"{name}/object_{r['object_id']}/{r['start']}-{r['end']}"].append(r)

    for (group, label), samples in groups.items():
        objects = defaultdict(list)
        for r in samples:
            if not r["skipped"]:
                objects[r["sequence"], r["object_id"]].append(r)
        frames = sum(map(len, objects.values()))
        for averaging in ("frame", "object"):
            result = dict(
                group=group,
                label=label,
                averaging=averaging,
                objects=len(objects),
                scored=frames,
                skipped=len(samples) - frames,
            )
            for key in SCORE_KEYS:
                if not frames:
                    result[key] = None
                elif averaging == "frame":
                    result[key] = mean(r[key] for obj in objects.values() for r in obj)
                else:
                    result[key] = mean(mean(r[key] for r in obj) for obj in objects.values())
            yield result


def single_run(path):
    """Resolve a single object and camera without picking a view implicitly."""
    root = path.resolve()
    if root.name == "run.json" and root.is_file():
        root = root.parent
    if (root / "run.json").is_file() and "effective_settings" in read_json(root / "run.json"):
        return root
    candidates = sorted(
        p.parent for p in root.rglob("run.json") if "effective_settings" in read_json(p)
    )
    if not candidates:
        raise ValueError(f"No propagation run.json found under {root}.")
    if len(candidates) != 1:
        raise ValueError(
            "Select one object and camera with --run from\n" + "\n".join(map(str, candidates))
        )
    return candidates[0]


def egoexo_inputs(run, source, scratch):
    """Recreate the temporary RGB sequence with the original extraction code."""
    settings = run["effective_settings"]
    print(
        f"Loading SAM 2 and extracting {settings['sequence']} from the original video.", flush=True
    )
    model = SAM2Config(**{**settings["model"], "checkpoint": Path(settings["model"]["checkpoint"])})
    video = Path(source["video"])
    if sha256(model.checkpoint) != run["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint changed: {model.checkpoint}")
    if "video_sha256" in source and sha256(video) != source["video_sha256"]:
        raise ValueError(f"Video changed: {video}")
    _seed_random_generators(settings["seed"])
    predictor = build_model(model)
    tracks = _tracks(Path(source["annotations"]), {source["take_uid"]})
    match = next(tracks, None)
    if match is None or match[1] != source["take_name"]:
        raise ValueError("Could not verify the original Relations take.")
    track = match[2][source["object"]][source["camera"]]
    anchors = source["source_anchor_frames"]
    visible = {int(i): mask for i, mask in track["annotation"].items()}
    if (
        not set(anchors) <= set(map(int, track["annotated_frames"]))
        or [i for i in anchors if i not in visible] != source["source_empty_anchor_frames"]
    ):
        raise ValueError("Relations anchor labels changed.")
    name = settings["sequence"]
    manifest = extract_manifest(scratch, name, video, anchors, visible)
    sequence = ManifestDataset(manifest).load_sequence(name)
    for frame, saved in zip(sequence.video.frames, run["frame_manifest"], strict=True):
        if (frame.id, frame.timestamp) != (saved["id"], saved["timestamp"]):
            raise ValueError(f"Source frame identity changed: {frame.id}")
        if "image_sha256" in saved and sha256(frame.image_path) != saved["image_sha256"]:
            raise ValueError(f"Source RGB changed: {frame.id}")
    return predictor, sequence


def read_mask(path):
    with Image.open(path) as image:
        return np.asarray(image) > 0


def propagate_to(session, start, end, seed):
    prediction = session.propagate(start=start, end=end, mask=seed.copy())[end]
    if prediction.shape != seed.shape or not np.isfinite(prediction).all():
        raise ValueError(f"Invalid propagation output at local frame {end}")
    return prediction


def reconstruction(session, middle, seed, last, endpoints, settings):
    """Use independent tracking passes from the same midpoint to both original anchors."""
    scores = []
    for index, mask in zip((0, last), endpoints):
        prediction = propagate_to(session, middle, index, seed) > settings["logit_threshold"]
        reference = ObjectMask(mask, np.zeros_like(mask))
        scores.append(
            score_mask(prediction, reference, boundary_tolerance=settings["boundary_tolerance"])
        )
    return dict(
        left=scores[0].to_dict(), right=scores[1].to_dict(), mean=mean_score(scores).to_dict()
    )


def egoexo_interval(path, run, start, end, inputs, stack):
    settings = run["effective_settings"]["interpolation"]
    threshold = settings["logit_threshold"]
    details = baseline_interval(path)
    frames = details["frames"]
    saved = run["frame_manifest"][start : end + 1]
    if [(f["id"], f["timestamp"]) for f in frames] != [(f["id"], f["timestamp"]) for f in saved]:
        raise ValueError(f"Interval differs from the original frame manifest: {path}")
    last = end - start
    mid = last // 2
    endpoints = [read_mask(path / "masks" / f"{i:06d}.png") for i in (0, last)]
    left, right = (bool(mask.any()) for mask in endpoints)
    if [left, right] != [i not in run["data"]["empty_anchor_indices"] for i in (start, end)]:
        raise ValueError(f"Saved anchor masks disagree with visibility metadata: {path}")
    original = read_mask(path / "masks" / f"{mid:06d}.png")
    baseline = details["reconstruction"]
    if baseline is not None and baseline["midpoint_local_index"] != mid:
        raise ValueError(f"Incorrect saved reconstruction midpoint: {path}")

    @cache
    def session():
        model, sequence = inputs()
        for i, mask in zip((start, end), endpoints):
            if not np.array_equal(sequence.load_mask(i, run["data"]["object_id"]).foreground, mask):
                raise ValueError(f"Original anchor mask differs from Relations: {path}, {i}")
        return stack.enter_context(model.open(sequence.video.clip(start, end)))

    row = dict(
        start=frames[0]["id"],
        end=frames[-1]["id"],
        midpoint=frames[mid]["id"],
        start_visible=left,
        end_visible=right,
        skipped=not (left or right),
        logits=details["logit_storage"],
        original_saved=baseline is not None,
    )
    scores = {"logit": baseline}
    if left or right:
        if details["logit_storage"] == "none":
            # Only the midpoint is needed as a reconstruction prompt.
            forward = propagate_to(session(), 0, mid, endpoints[0])
            backward = propagate_to(session(), last, mid, endpoints[1])
        else:
            with np.load(path / "logits.npz") as logits:
                forward, backward = (logits[k][mid].copy() for k in ("forward", "backward"))
            for array in (forward, backward):
                if array.shape != original.shape or not np.isfinite(array).all():
                    raise ValueError(f"Invalid midpoint logits: {path}")
        times = [f["timestamp"] for f in frames]
        weight = (times[mid] - times[0]) / (times[-1] - times[0])
        w = np.float32(weight)
        fused = (np.float32(1) - w) * forward + w * backward
        masks = fuse(forward, backward, fused, weight, threshold, left, right)
        if not np.array_equal(masks["logit"], original):
            raise ValueError(f"Replayed logits do not reproduce the original midpoint: {path}")
        previous = []
        for method, mask in masks.items():
            score = next((s for m, s in previous if np.array_equal(mask, m)), None)
            if score is None:
                score = baseline if method == "logit" else None
                if score is None:
                    score = reconstruction(session(), mid, mask, last, endpoints, settings)
                previous.append((mask, score))
            scores[method] = score
    for method in METHODS:
        score = scores.get(method)
        for k in ("j", "f", "jf"):
            row[f"{method}_{k}"] = score["mean"][k] if score else None
        for side in ("left", "right"):
            row[f"{method}_{side}_jf"] = score[side]["jf"] if score else None
    row["delta_jf"] = None if row["skipped"] else row["visibility_probability_jf"] - row["logit_jf"]
    return row


def evaluate_egoexo(root, run, output):
    source = read_json(root.parent / "source.json")
    data = run["data"]
    anchors = data["anchors"]
    frames = run["frame_manifest"]
    if (
        data["sequence"] != f"{source['take_name']}/{source['camera']}"
        or [int(frames[i]["id"]) for i in anchors] != source["source_anchor_frames"]
        or [int(frames[i]["id"]) for i in data["empty_anchor_indices"]]
        != source["source_empty_anchor_frames"]
    ):
        raise ValueError("Ego-Exo4D source identity or anchors differ from run.json.")
    rows = []
    print("Endpoint reconstruction J&F (0–1)   original -> visibility + probability", flush=True)
    with TemporaryDirectory(prefix="egoexo-fusion-") as tmp:

        @cache
        def inputs():
            return egoexo_inputs(run, source, Path(tmp))

        for start, end in zip(anchors, anchors[1:]):
            path = root / f"interval_{start:06d}_{end:06d}"
            with ExitStack() as stack:
                row = egoexo_interval(path, run, start, end, inputs, stack)
            rows.append(row)
            comparison = (
                "skipped (both anchors absent)"
                if row["skipped"]
                else f"{row['logit_jf']:.4f} -> {row['visibility_probability_jf']:.4f}"
            )
            print(f"{row['start']}–{row['end']}  {comparison}", flush=True)
    summary = []
    for name, group in (
        ("all", rows),
        ("one_absent", [r for r in rows if r["start_visible"] != r["end_visible"]]),
    ):
        scored = [r for r in group if not r["skipped"]]
        summary.append(
            dict(
                group=name,
                scored=len(scored),
                skipped=len(group) - len(scored),
                **{
                    k: mean(r[k] for r in scored) if scored else None
                    for k in [*SCORE_KEYS, "delta_jf"]
                },
            )
        )
        if scored:
            result = summary[-1]
            print(
                f"{name} ({len(scored)} intervals)  {result['logit_jf']:.4f} -> "
                f"{result['visibility_probability_jf']:.4f}  Δ {result['delta_jf']:+.4f}"
            )
    output.mkdir(parents=True)
    write_json(
        output / "source.json",
        dict(
            run=root,
            source=source,
            settings=run["effective_settings"],
            checkpoint_sha256=run["checkpoint_sha256"],
            metric="Mean endpoint reconstruction J&F per interval",
            original="logit",
            updated="visibility_probability",
        ),
    )
    write_csv(output / "interval_scores.csv", rows)
    write_csv(output / "summary.csv", summary)
    print(output)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("batch", type=Path, nargs="?", help="DAVIS batch directory")
    inputs.add_argument("--run", type=Path, help="Single object/camera directory or run.json")
    parser.add_argument("--davis", type=Path, default=Path("datasets/DAVIS"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.run:
        try:
            root = single_run(args.run)
        except ValueError as error:
            parser.error(str(error))
        run = read_json(root / "run.json")
        if run["status"] != "completed":
            parser.error(f"Propagation run is incomplete: {root}")
        config = run["config"]
        if config["dataset"]["type"] == "manifest" and (root.parent / "source.json").is_file():
            parent = next((p for p in root.parents if p.name == "outputs"), root.parent.parent)
            output = args.output or Path("outputs/egoexo_fusion") / root.parent.relative_to(parent)
            if output.exists():
                parser.error(f"{output} already exists. Choose a new --output directory.")
            evaluate_egoexo(root, run, output)
            return
        identity = (run["data"]["sequence"], run["data"]["object_id"])
        paths = [(root, identity)]
        label = f"{root.parent.name}_{root.name}"
    else:
        root = args.batch.resolve()
        config = read_json(root / "batch.json")["config"]
        paths = run_paths(root)
        label = root.name
    output = args.output or Path("outputs/davis_fusion") / label
    if output.exists():
        parser.error(f"{output} already exists. Choose a new --output directory.")
    source = config["dataset"]
    if source["type"] != "davis" or not config["evaluate"]:
        parser.error("Expected an evaluated DAVIS batch.")
    dataset = DAVISDataset(
        args.davis, split=source["split"], resolution=source["resolution"], fps=source["fps"]
    )
    if len(set(identity for _, identity in paths)) != len(paths):
        raise ValueError("Duplicate object in the batch.")
    if (
        args.batch
        and config["sequence"] == "all"
        and {identity[0] for _, identity in paths} != set(dataset.sequence_names)
    ):
        raise ValueError("Batch does not cover every video in its configured split.")
    jobs = [(path, identity, dataset, config) for path, identity in paths]
    rows = []
    hashes = set()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (result, checkpoint) in enumerate(pool.map(evaluate_object, jobs), 1):
            rows.extend(result)
            hashes.add(checkpoint)
            print(f"{i}/{len(paths)}  {paths[i - 1][1]}", flush=True)
    if len(hashes) != 1:
        raise ValueError("Inconsistent model checkpoints across objects.")
    summary = list(summarize(rows))
    output.mkdir(parents=True)
    write_json(
        output / "source.json",
        dict(
            **({"run": root} if args.run else {"batch": root}),
            davis=args.davis.resolve(),
            config=config,
            checkpoint_sha256=hashes.pop(),
            probability_threshold=expit(config["interpolation"]["logit_threshold"]),
        ),
    )
    write_csv(output / "summary.csv", summary)
    write_csv(output / "frame_scores.csv", rows)
    print(output)


if __name__ == "__main__":
    main()
