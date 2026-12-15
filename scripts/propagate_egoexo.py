"""Run the existing DAVIS propagation experiment on an Ego-Exo4D object track."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from ego_exo_matting.artifacts import sha256, write_json
from ego_exo_matting.config import load_config
from ego_exo_matting.datasets.egoexo import extract_manifest, load_tracks, select_views
from ego_exo_matting.experiment import run_experiment

ROOT = Path(__file__).resolve().parents[1]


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

    views = select_views(root, take, tracks, args.object_name, args.camera, args.frames)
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
