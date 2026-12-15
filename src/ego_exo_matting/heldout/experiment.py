"""One model, independent sessions, atomic window results, no prediction images or logits."""

import csv
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from ..artifacts import (
    atomic_file,
    environment_info,
    read_json,
    sha256,
    write_csv,
    write_json,
)
from ..datasets.paired_tracks import selected_tracks
from ..experiment import _seed_random_generators
from ..interpolation import InterpolationConfig
from ..models.factory import build_model, parse_model
from .selection import plan, windows
from .statistics import describe, excluded_windows
from .video import clips


def check(settings):
    if set(settings) != {
        "dataset",
        "selection",
        "metadata_workers",
        "interpolation",
        "model",
        "seed",
        "output_dir",
        "artifacts",
    }:
        raise ValueError("Unexpected or missing held-out experiment settings.")
    if settings["artifacts"] != {"logit_storage": "none"}:
        raise ValueError("Held-out evaluation requires logit_storage: none.")
    data = settings["dataset"]
    if set(data) != {"type", "root", "annotations"} or data["type"] != "egoexo":
        raise ValueError("Expected Ego-Exo4D root and Relations annotations.")
    if type(settings["metadata_workers"]) is not int or settings["metadata_workers"] <= 0:
        raise ValueError("metadata_workers must be a positive integer.")
    if type(settings["seed"]) is not int or not 0 <= settings["seed"] < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32).")
    config = InterpolationConfig(**settings["interpolation"])
    if config.visibility_aware:
        raise ValueError("Held-out evaluation always compares both fusion strategies.")
    if config.acceptance_threshold is not None or not config.allow_empty_anchors:
        raise ValueError("Use acceptance_threshold: null and allow_empty_anchors: true.")
    model = parse_model({**settings["model"], "checkpoint": Path(settings["model"]["checkpoint"])})
    return config, model


def check_videos(settings, manifest):
    base = Path(settings["dataset"]["root"])
    for item in manifest["takes"]:
        for relative in item["videos"].values():
            path = base / relative
            if not path.is_file():
                raise FileNotFoundError(f"Stage the selected frame-aligned video: {path}")


def validate(settings, *, metadata_only):
    _, model = check(settings)
    manifest = plan(settings)
    if not metadata_only:
        check_videos(settings, manifest)
        if not model.checkpoint.is_file():
            raise FileNotFoundError(model.checkpoint)
    return describe(manifest)


def jobs_for(item, camera):
    jobs = []
    for obj in item["objects"]:
        if camera not in obj["cameras"]:
            continue
        track = obj["cameras"][camera]
        for w in windows(track):
            if w["exclusion"] is None:
                jobs.append(
                    dict(
                        take_uid=item["take_uid"],
                        take_name=item["take_name"],
                        scenario=item["scenario"],
                        parent_task=item["parent_task"],
                        object=obj["object"],
                        camera=camera,
                        role=track["role"],
                        annotation_fps=track["annotation_fps"],
                        **w,
                    )
                )
    return sorted(jobs, key=lambda j: (j["start"], j["end"], j["object"]))


def progress(root):
    path = root / "statistics.json"
    if not path.exists():
        return {}
    count = 0
    database = root / "windows.sqlite"
    if database.exists():
        with closing(sqlite3.connect(database)) as db:
            if db.execute("SELECT name FROM sqlite_master WHERE name='results'").fetchone():
                count = db.execute("SELECT count(*) FROM results").fetchone()[0]
    return {"eligible": read_json(path)["overall"]["eligible_intervals"], "committed": count}


def freeze(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Cannot resume with changed inputs: {path}")
    else:
        write_json(path, value)


def infer(root, settings, manifest, config, model_config):
    from .evaluation import evaluate_window

    check_videos(settings, manifest)
    _seed_random_generators(settings["seed"])
    environment = environment_info(adapter=getattr(model_config, "backend", None))
    print(f"CUDA devices: {environment.pop('cuda_devices')}", flush=True)
    freeze(root / "environment.json", environment)
    model = None
    with closing(sqlite3.connect(root / "windows.sqlite")) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS results(
            uid TEXT, camera TEXT, object TEXT, target INTEGER, rows TEXT,
            PRIMARY KEY(uid,camera,object,target))""")
        db.execute("""CREATE TABLE IF NOT EXISTS videos(
            uid TEXT, camera TEXT, digest TEXT, PRIMARY KEY(uid,camera))""")
        for item, _, tracks in selected_tracks(settings, manifest):
            uid = item["take_uid"]
            for camera, relative in item["videos"].items():
                video = Path(settings["dataset"]["root"]) / relative
                digest = sha256(video)
                with db:
                    db.execute("INSERT OR IGNORE INTO videos VALUES (?,?,?)", (uid, camera, digest))
                    previous = db.execute(
                        "SELECT digest FROM videos WHERE uid=? AND camera=?", (uid, camera)
                    ).fetchone()[0]
                    if previous != digest:
                        raise ValueError(f"Source video changed: {video}")
                done = set(
                    db.execute(
                        "SELECT object,target FROM results WHERE uid=? AND camera=?", (uid, camera)
                    )
                )
                planned = jobs_for(item, camera)
                if done - {(j["object"], j["target"]) for j in planned}:
                    raise ValueError(f"Unexpected saved targets for {video}")
                jobs = [j for j in planned if (j["object"], j["target"]) not in done]
                print(f"{item['take_name']} {camera}: {len(jobs)} remaining", flush=True)
                if jobs and model is None:
                    model = build_model(model_config)
                if not jobs:
                    continue
                for job, clip in clips(video, jobs):
                    obj = job["object"]
                    try:
                        rows = evaluate_window(job, clip, tracks[obj][camera], model, config)
                    except Exception as error:
                        raise RuntimeError(f"Failed held-out window {job}: {error}") from error
                    with db:
                        db.execute(
                            "INSERT INTO results VALUES (?,?,?,?,?)",
                            (uid, camera, obj, job["target"], json.dumps(rows, allow_nan=False)),
                        )


def run(root, settings, stage, *, statistics_only):
    config, model = check(settings)
    stage("select")
    snapshot = root / "selection.json"
    manifest = plan(settings, snapshot if snapshot.exists() else None)
    if not snapshot.exists():
        write_json(snapshot, manifest)
    freeze(root / "selection_sha256.json", {"selection": sha256(snapshot)})
    stats = describe(manifest)
    write_json(root / "statistics.json", stats)
    write_csv(
        root / "excluded.csv",
        excluded_windows(manifest),
        fieldnames=[
            "take_uid",
            "object",
            "camera",
            "role",
            "start",
            "target",
            "end",
            "configuration",
            "exclusion",
        ],
    )
    print(
        f"Eligible pool: {manifest['eligible_count']} takes, "
        f"{len(manifest['missing_metadata'])} missing take metadata.",
        flush=True,
    )
    print(json.dumps(stats["overall"], indent=2), flush=True)
    if statistics_only:
        return
    if not stats["overall"]["eligible_intervals"]:
        raise ValueError("No eligible held-out windows.")
    stage("propagate")
    infer(root, settings, manifest, config, model)
    stage("evaluate")
    report(root)


def report(root):
    from .evaluation import aggregate

    counts = progress(root)
    if not counts.get("committed") or counts["committed"] != counts["eligible"]:
        raise ValueError(f"Cannot summarize incomplete held-out results: {counts}")
    directory = root / "evaluation"
    with (
        closing(sqlite3.connect(root / "windows.sqlite")) as db,
        atomic_file(directory / "samples.csv") as path,
        path.open("w", newline="") as stream,
    ):

        def rows():
            writer = None
            for (record,) in db.execute(
                "SELECT rows FROM results ORDER BY uid,camera,object,target"
            ):
                for row in json.loads(record):
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    yield row

        summary = list(aggregate(rows()))
    write_csv(directory / "summary.csv", summary)
    write_json(directory / "summary.json", summary)
    print(f"Scored {counts['committed']} windows. Reports in {directory}.", flush=True)
