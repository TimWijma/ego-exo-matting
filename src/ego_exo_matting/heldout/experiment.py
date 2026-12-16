"""One model, independent sessions, atomic window results and optional mask inspection."""

import csv
import json
import random
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path

from ..artifacts import (
    atomic_file,
    directory_hashes,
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
from ..models.sam2 import SAM2Config
from .selection import CONFIGURATIONS, plan, windows
from .statistics import describe, excluded_windows
from .video import clips, rgb_clips


def check(settings):
    required = {
        "dataset",
        "selection",
        "metadata_workers",
        "interpolation",
        "model",
        "seed",
        "output_dir",
        "artifacts",
    }
    options = {"window_sampling", "fusion_confidence_only", "rgb_cache_frames", "inspect"}
    if not required <= settings.keys() or settings.keys() - required - options:
        raise ValueError("Unexpected or missing held-out experiment settings.")
    if settings["artifacts"] != {"logit_storage": "none"}:
        raise ValueError("Held-out evaluation requires logit_storage: none.")
    if "inspect" in settings:
        inspect = settings["inspect"]
        if (
            not isinstance(inspect, dict)
            or not {"camera", "object", "frames"} <= inspect.keys()
            or inspect.keys() - {"take", "camera", "object", "frames"}
            or any(not isinstance(v, str) or not v for k, v in inspect.items() if k != "frames")
        ):
            raise ValueError("Inspection requires camera, object and frames. Take is optional.")
        frames = inspect["frames"]
        if (
            not isinstance(frames, list)
            or len(frames) != 2
            or any(type(i) is not int for i in frames)
            or not 0 <= frames[0] < frames[1]
        ):
            raise ValueError("Inspection frames must be increasing original frame indices.")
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
    if type(settings.get("fusion_confidence_only", False)) is not bool:
        raise ValueError("fusion_confidence_only must be boolean.")
    sampling = settings.get("window_sampling")
    if "window_sampling" in settings and (
        not isinstance(sampling, dict)
        or sampling.keys() != {"per_configuration", "seed"}
        or type(sampling["per_configuration"]) is not int
        or sampling["per_configuration"] <= 0
        or type(sampling["seed"]) is not int
    ):
        raise ValueError("window_sampling needs a positive per_configuration and integer seed.")
    cache_frames = settings.get("rgb_cache_frames", 0)
    if type(cache_frames) is not int or cache_frames < 0:
        raise ValueError("rgb_cache_frames must be a nonnegative integer.")
    if cache_frames and (
        not isinstance(model, SAM2Config)
        or not model.offload_video_to_cpu
        or not model.cache_image_features
    ):
        raise ValueError("RGB caching requires SAM 2 with CPU video offload and feature caching.")
    return config, model


def check_videos(settings, manifest, selected=None):
    base = Path(settings["dataset"]["root"])
    for item in manifest["takes"]:
        for camera, relative in item["videos"].items():
            if selected is not None and (item["take_uid"], camera) not in selected:
                continue
            path = base / relative
            if not path.is_file():
                raise FileNotFoundError(f"Stage the selected frame-aligned video: {path}")


def validate(settings, *, metadata_only):
    _, model = check(settings)
    manifest = plan(settings)
    sample = (
        sample_windows(manifest, settings["window_sampling"])
        if "window_sampling" in settings
        else None
    )
    selected = select_windows(manifest, sample, settings.get("inspect"))
    if not metadata_only:
        check_videos(settings, manifest, selected)
        if not model.checkpoint.is_file():
            raise FileNotFoundError(model.checkpoint)
    return describe(manifest, selected)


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


def sample_windows(manifest, config):
    strata = {key: [] for key in CONFIGURATIONS if key not in {"AVA", "AAA"}}
    for item in manifest["takes"]:
        for camera in item["videos"]:
            for job in jobs_for(item, camera):
                strata[job["configuration"]].append(job)
    rng = random.Random(config["seed"])
    count = config["per_configuration"]
    sampled = []
    for key, jobs in strata.items():
        jobs.sort(key=lambda j: (j["take_uid"], j["camera"], j["object"], j["target"]))
        if len(jobs) < count:
            raise ValueError(
                f"{key} has {len(jobs)} eligible windows, fewer than the requested {count}."
            )
        sampled.extend(rng.sample(jobs, count))
    return dict(
        settings=config,
        population_counts={key: len(jobs) for key, jobs in strata.items()},
        windows=sampled,
    )


def index_sample(sample):
    if sample is None:
        return None
    selected = defaultdict(set)
    for job in sample["windows"]:
        selected[job["take_uid"], job["camera"]].add((job["object"], job["target"]))
    return selected


def select_windows(manifest, sample, inspect):
    if inspect is None:
        return index_sample(sample)
    # Match the original draw, never resample a smaller population for inspection.
    jobs = (
        sample["windows"]
        if sample is not None
        else (job for item in manifest["takes"] for job in jobs_for(item, inspect["camera"]))
    )
    matches = [
        job
        for job in jobs
        if job["camera"] == inspect["camera"]
        and job["object"] == inspect["object"]
        and [job["start"], job["end"]] == inspect["frames"]
        and ("take" not in inspect or inspect["take"] in (job["take_name"], job["take_uid"]))
    ]
    if not matches:
        raise ValueError(f"No matching window in the held-out selection: {inspect}")
    if len(matches) > 1:
        raise ValueError(f"Multiple matching windows. Specify --take: {inspect}")
    return index_sample({"windows": matches})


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


def infer(root, settings, manifest, config, model_config, selected=None):
    from .evaluation import evaluate_window

    check_videos(settings, manifest, selected)
    _seed_random_generators(settings["seed"])
    environment = environment_info(adapter=getattr(model_config, "backend", None))
    print(f"CUDA devices: {environment.pop('cuda_devices')}", flush=True)
    freeze(root / "environment.json", environment)
    mask_dir = root / "masks" if "inspect" in settings else None
    model = None
    with closing(sqlite3.connect(root / "windows.sqlite")) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS results(
            uid TEXT, camera TEXT, object TEXT, target INTEGER, rows TEXT,
            PRIMARY KEY(uid,camera,object,target))""")
        db.execute("""CREATE TABLE IF NOT EXISTS videos(
            uid TEXT, camera TEXT, digest TEXT, PRIMARY KEY(uid,camera))""")
        if mask_dir is not None:
            ((uid, _),) = selected
            manifest = {"takes": [t for t in manifest["takes"] if t["take_uid"] == uid]}
        for item, _, tracks in selected_tracks(settings, manifest):
            uid = item["take_uid"]
            for camera, relative in item["videos"].items():
                key = uid, camera
                if selected is not None and key not in selected:
                    continue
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
                if selected is not None:
                    planned = [j for j in planned if (j["object"], j["target"]) in selected[key]]
                if done - {(j["object"], j["target"]) for j in planned}:
                    raise ValueError(f"Unexpected saved targets for {video}")
                if done and mask_dir is not None:
                    if read_json(root / "mask_hashes.json") != directory_hashes(mask_dir):
                        raise ValueError("Saved inspection masks changed or are missing.")
                jobs = [j for j in planned if (j["object"], j["target"]) not in done]
                print(f"{item['take_name']} {camera}: {len(jobs)} remaining", flush=True)
                if jobs and model is None:
                    model = build_model(model_config)
                if not jobs:
                    continue
                cache_frames = settings.get("rgb_cache_frames", 0)
                decoded = (
                    rgb_clips(video, jobs, model.prepare_rgb, cache_frames)
                    if cache_frames
                    else clips(video, jobs)
                )
                for job, clip in decoded:
                    obj = job["object"]
                    try:
                        rows = evaluate_window(
                            job,
                            clip,
                            tracks[obj][camera],
                            model,
                            config,
                            fusion_confidence_only=settings.get("fusion_confidence_only", False),
                            mask_dir=mask_dir,
                        )
                    except Exception as error:
                        raise RuntimeError(f"Failed held-out window {job}: {error}") from error
                    if mask_dir is not None:
                        write_json(root / "mask_hashes.json", directory_hashes(mask_dir))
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
    sample = None
    if "window_sampling" in settings:
        sample = sample_windows(manifest, settings["window_sampling"])
        freeze(root / "window_sample.json", sample)
    selected = select_windows(manifest, sample, settings.get("inspect"))
    stats = describe(manifest, selected)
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
    infer(root, settings, manifest, config, model, selected)
    stage("evaluate")
    report(root)


def report(root, *, partial=False):
    from .evaluation import aggregate

    counts = progress(root)
    if not counts.get("committed") or (not partial and counts["committed"] != counts["eligible"]):
        raise ValueError(f"Cannot summarize incomplete held-out results: {counts}")
    directory = root / "evaluation"
    prefix = "partial_" if partial else ""
    query = "SELECT rows FROM results ORDER BY uid,camera,object,target"
    if partial:
        with closing(sqlite3.connect(root / "windows.sqlite")) as db:
            snapshot = db.execute(query).fetchall()
        counts["committed"] = len(snapshot)
    with (
        closing(sqlite3.connect(root / "windows.sqlite")) as db,
        atomic_file(directory / f"{prefix}samples.csv") as path,
        path.open("w", newline="") as stream,
    ):

        def rows():
            writer = None
            for (record,) in snapshot if partial else db.execute(query):
                for row in json.loads(record):
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    yield row

        summary = list(aggregate(rows()))
    write_csv(directory / f"{prefix}summary.csv", summary)
    write_json(
        directory / f"{prefix}summary.json", {**counts, "metrics": summary} if partial else summary
    )
    print(f"Scored {counts['committed']} windows. Reports in {directory}.", flush=True)
