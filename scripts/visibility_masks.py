"""Make an eem-renderable Ego-Exo4D run from saved logits, without inference or scoring.

python scripts/visibility_masks.py --run outputs/egoexo_propagation/egoexo_fair_bike_02_11
eem render outputs/egoexo_propagation/egoexo_fair_bike_02_11_visibility --panels rgb overlay
"""

import argparse
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from ego_exo_matting.artifacts import (
    directory_hashes,
    load_saved_mask_frames,
    read_json,
    sha256,
    write_json,
)
from ego_exo_matting.datasets.paired_tracks import view_path
from ego_exo_matting.runs import saved_config
from ego_exo_matting.visualization import _ego_views

METHOD = "Visibility-aware replay of saved directional and timestamp-fused logits"


def generate_interval(source, target, run, start, end):
    name = f"interval_{start:06d}_{end:06d}"
    original = source / name
    directory = target / name
    masks = directory / "masks"
    masks.mkdir(parents=True)
    data = run["data"]
    frames = read_json(original / "interval.json")["frames"]
    visible = []
    shape = None
    for index in (start, end):
        filename = f"{index - start:06d}.png"
        anchor = original / "masks" / filename
        with Image.open(anchor) as image:
            mask = np.asarray(image)
        if mask.ndim != 2 or not np.isin(mask, [0, 255]).all():
            raise ValueError(f"Invalid binary anchor: {anchor}")
        if shape is not None and shape != mask.shape:
            raise ValueError(f"Anchor resolutions differ: {original}")
        shape = mask.shape
        visible.append(bool(mask.any()))
        copyfile(anchor, masks / filename)
    if visible != [i not in data["empty_anchor_indices"] for i in (start, end)]:
        raise ValueError(f"Anchor masks disagree with saved visibility: {original}")

    left, right = visible
    strategy = {
        (True, True): "fused",
        (True, False): "forward",
        (False, True): "backward",
        (False, False): "skipped",
    }[left, right]
    print(f"{data['sequence']} {frames[0]['id']}–{frames[-1]['id']}  {strategy}", flush=True)
    digest = None
    if left or right:
        path = original / "logits.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Replay requires saved logits: {path}")
        digest = sha256(path)
        if (original / "checkpoint.json").is_file():
            checkpoint = read_json(original / "checkpoint.json")
            if digest != checkpoint["files"].get("logits.npz"):
                raise ValueError(f"Changed saved logits: {path}")
        # Load just the selected direction or the original timestamp-weighted fusion.
        with np.load(path) as arrays:
            logits = arrays[strategy]
        if logits.shape != (len(frames), *shape) or not np.isfinite(logits).all():
            raise ValueError(f"Invalid {strategy} logits: {path}")
        threshold = run["effective_settings"]["interpolation"]["logit_threshold"]
        if not np.isfinite(threshold):
            raise ValueError(f"Invalid source logit threshold: {threshold}")
        for i in range(1, end - start):
            binary = (logits[i] > threshold).astype(np.uint8) * 255
            Image.fromarray(binary).save(masks / f"{i:06d}.png")
    else:
        # The renderer needs a PNG for every timestamp. Mark these as placeholders.
        for i in range(1, end - start):
            copyfile(masks / "000000.png", masks / f"{i:06d}.png")

    decision = dict(start=start, end=end, accepted=None, strategy=strategy)
    write_json(
        directory / "interval.json",
        dict(
            frames=frames,
            accepted=None,
            reconstruction=None,
            logit_storage="none",
            source_logits_sha256=digest,
            strategy=strategy,
            render_placeholders=strategy == "skipped",
        ),
    )
    write_json(
        directory / "checkpoint.json",
        dict(
            **decision,
            sequence=data["sequence"],
            object_id=data["object_id"],
            rows=[],
            files=directory_hashes(directory),
        ),
    )
    (directory / "checkpoint.sha256").write_text(sha256(directory / "checkpoint.json"))
    return decision


def mask_settings(settings, output):
    settings["output_dir"] = str(output)
    settings["interpolation"].update(reconstruct=False, acceptance_threshold=None)
    settings["artifacts"] = {"logit_storage": "none"}


def generate_view(source, target, output_root, relative, sequence):
    output = output_root / relative / "run"
    run, _ = load_saved_mask_frames(source)
    data = run["data"]
    if (data["sequence"], data["object_id"]) != (sequence, 1):
        raise ValueError(f"Source identity differs from selection: {source}")
    anchors = data["anchors"]
    intervals = list(zip(anchors, anchors[1:]))
    summary = read_json(source / "summary.json")
    if [(i["start"], i["end"]) for i in summary["intervals"]] != intervals:
        raise ValueError(f"Source intervals differ from anchors: {source}")
    target.mkdir(parents=True)
    decisions = [generate_interval(source, target, run, start, end) for start, end in intervals]
    write_json(target / "summary.json", dict(filtering_enabled=False, intervals=decisions))
    for settings in (run["config"], run["effective_settings"]):
        mask_settings(settings, output)
        settings["evaluate"] = False
    data["output_dir"] = str(output)
    run.update(
        method=METHOD,
        source_run=str(source),
        config_path=str(output_root / "config.json"),
        report_sha256={"summary.json": sha256(target / "summary.json")},
    )
    write_json(target / "run.json", run)


def generate(root, output):
    if output.exists() or output.is_relative_to(root):
        raise ValueError(f"Choose a new output directory outside the source run: {output}")
    config = saved_config(root)
    record = read_json(root / "run.json")
    if config["type"] != "egoexo" or record["status"] != "completed":
        raise ValueError(f"Expected a completed Ego-Exo4D run: {root}")
    views = list(_ego_views(root, None, None, None))
    if not views:
        raise ValueError(f"No selected views: {root}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".visibility-") as tmp:
        staged = Path(tmp) / "run"
        staged.mkdir()
        copyfile(root / "selection.json", staged / "selection.json")
        config["run_id"] = output.name
        config["settings"].pop("models", None)
        mask_settings(config["settings"], output / "predictions")
        write_json(staged / "config.json", config)
        for item, obj, camera, sequence in views:
            relative = Path("predictions") / view_path(item, obj, camera)
            source = root / relative
            metadata = read_json(source / "source.json")
            if (metadata["take_uid"], metadata["object"], metadata["camera"]) != (
                item["take_uid"],
                obj["object"],
                camera,
            ):
                raise ValueError(f"Source track differs from selection: {source}")
            generate_view(source / "run", staged / relative / "run", output, relative, sequence)
            copyfile(source / "source.json", staged / relative / "source.json")
        write_json(
            staged / "run.json",
            dict(
                name=config["name"],
                type=config["type"],
                run_id=output.name,
                status="completed",
                method=METHOD,
                source_run=str(root),
                source_config_sha256=record["config_sha256"],
                config_sha256=sha256(staged / "config.json"),
            ),
        )
        staged.rename(output)
    print(f"Wrote {output}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run", type=Path, required=True, help="Saved Ego-Exo4D eem run")
    parser.add_argument("--output", type=Path, help="New run directory (default: RUN_visibility)")
    args = parser.parse_args()
    root = args.run.resolve()
    output = args.output.resolve() if args.output else root.with_name(root.name + "_visibility")
    generate(root, output)


if __name__ == "__main__":
    main()
