"""Run each annotated view through the same interval runner as DAVIS."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from .artifacts import read_json, sha256, write_json
from .config import parse_config
from .datasets.egoexo import extract_manifest, select_views
from .datasets.paired_tracks import plan, selected_tracks, view_path
from .experiment import prepare, run_experiment


def selection_plan(settings):
    data = settings["dataset"]
    allowed = {
        "dataset",
        "selection",
        "frames",
        "model",
        "interpolation",
        "artifacts",
        "seed",
        "output_dir",
    }
    if (
        set(settings) - allowed
        or set(data) != {"type", "root", "annotations"}
        or data["type"] != "egoexo"
    ):
        raise ValueError("Unrecognized Ego-Exo4D settings.")
    if "selection" not in settings:
        raise ValueError("Provide selection with explicit, random or all strategy.")
    result = plan(settings)
    if result["missing_metadata"]:
        print(
            f"{len(result['missing_metadata'])} annotated takes missing from takes.json. "
            "Their camera roles could not be verified. See missing_metadata in the selection.",
            file=sys.stderr,
        )
    return result


def process(source: Path, settings: dict, *, validate: bool, resume: bool, scratch: Path):
    selected = selection_plan(settings)
    if not validate:
        snapshot = source.parent / "selection.json"
        if snapshot.exists():
            if read_json(snapshot) != selected:
                raise ValueError("Ego-Exo4D selection changed. Choose a new run ID.")
        else:
            write_json(snapshot, selected)
    for item in selected["takes"]:
        for video in item["videos"].values():
            if not Path(video).is_file():
                raise FileNotFoundError(f"Stage the selected video before running: {video}")
    plans = []
    for item, take, tracks in selected_tracks(settings, selected):
        for obj in item["objects"]:
            views = select_views(
                Path(settings["dataset"]["root"]),
                take,
                tracks,
                obj["object"],
                obj["cameras"],
                settings.get("frames"),
            )
            for view in views:
                directory = Path(settings["output_dir"]) / view_path(item, obj, view[0])
                info = _process_view(
                    source,
                    settings,
                    item,
                    obj,
                    view,
                    directory,
                    validate=validate,
                    resume=resume,
                    scratch=scratch,
                )
                if validate:
                    plans.append(info)
    return {"selection": selected, "views": plans}


def _process_view(source, settings, take, obj, view, directory, *, validate, resume, scratch):
    camera, video, anchors, visible = view
    root = Path(settings["dataset"]["root"])
    annotations = settings["dataset"]["annotations"]
    sequence = f"{take['take_name']}/{camera}"
    with TemporaryDirectory(dir=None if validate else scratch, prefix="egoexo-") as tmp:
        manifest = extract_manifest(Path(tmp), sequence, video, anchors, visible)
        config = parse_config(
            source,
            {
                **{k: settings[k] for k in ("model", "interpolation", "artifacts", "seed")},
                "dataset": {"type": "manifest", "path": str(manifest)},
                "sequence": sequence,
                "object_id": 1,
                "evaluate": False,
                "anchors": [i - anchors[0] for i in anchors],
                "output_dir": str(directory / "run"),
            },
        )
        if validate:
            return {**prepare(config)[2], "object": obj["object"], "camera": camera}
        directory.mkdir(parents=True, exist_ok=resume)
        metadata = {
            "take_name": take["take_name"],
            "take_uid": take["take_uid"],
            "camera": camera,
            "object": obj["object"],
            "pairs": [p for p in obj["pairs"] if camera in (p["ego"], p["exo"])],
            "video": str(video),
            "video_sha256": sha256(video),
            "takes_metadata": str(root / "takes.json"),
            "annotations": str(annotations),
            "source_anchor_frames": anchors,
            "source_empty_anchor_frames": [i for i in anchors if i not in visible],
        }
        path = directory / "source.json"
        if path.exists() and read_json(path) != metadata:
            raise ValueError(f"Changed Ego-Exo4D source: {directory}")
        write_json(path, metadata)
        run_experiment(config, resume=resume)
