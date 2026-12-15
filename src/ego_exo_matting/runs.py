"""Common run lifecycle. Only the experiment adapters know about data or model types."""

import fcntl
import json
import os
import sys
import tempfile
import traceback
from contextlib import contextmanager, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

from . import egoexo, experiment
from .artifacts import read_json, sha256, write_json
from .config import parse_config
from .evaluation import evaluate_scores
from .matting import experiment as paired
from .matting.config import parse_config as parse_matting
from .matting.evaluation import evaluate as score_mattes


class _Log:
    def __init__(self, stream, file):
        self.stream, self.file = stream, file

    def write(self, text):
        self.file.write(text)
        return self.stream.write(text)

    def flush(self):
        self.stream.flush()
        self.file.flush()


def now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def _scratch(path):
    old_dir = tempfile.tempdir
    old_env = os.environ.get("TMPDIR")
    try:
        # Applies both to model-local temporary directories and child interpreters.
        tempfile.tempdir = str(path)
        os.environ["TMPDIR"] = str(path)
        yield
    finally:
        tempfile.tempdir = old_dir
        if old_env is None:
            del os.environ["TMPDIR"]
        else:
            os.environ["TMPDIR"] = old_env


def _checkpoints(settings):
    propagation = settings.get("propagation_config", settings)
    paths = [propagation["model"]["checkpoint"]]
    paths.extend(
        model["options"]["checkpoint"]
        for model in settings.get("models", [])
        if "checkpoint" in model["options"]
    )
    for path in paths:
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    return paths


@contextmanager
def run_session(root, spec, scratch, resume):
    root.mkdir(exist_ok=resume, parents=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        snapshot = root / "config.json"
        if snapshot.exists():
            if read_json(snapshot) != spec:
                raise ValueError(f"Resolved configuration changed. Choose a new --run-id: {root}")
        elif any(p.name != ".lock" for p in root.iterdir()):
            raise ValueError(f"Refusing to reuse an unrelated directory: {root}")
        else:
            write_json(snapshot, spec)
        scratch.mkdir(exist_ok=True, parents=True)
        for directory in ("logs", "evaluation", "visualizations"):
            (root / directory).mkdir(exist_ok=True)
        state = root / "run.json"
        record = (
            read_json(state)
            if state.exists()
            else {
                "name": spec["name"],
                "type": spec["type"],
                "run_id": spec["run_id"],
                "config_sha256": sha256(snapshot),
                "attempts": [],
            }
        )
        if record["config_sha256"] != sha256(snapshot):
            raise ValueError(f"Changed run snapshot: {snapshot}")
        assets = {path: sha256(Path(path)) for path in _checkpoints(spec["settings"])}
        if record.setdefault("checkpoint_sha256", assets) != assets:
            raise ValueError(f"Model weights changed. Choose a new --run-id: {root}")
        if record["attempts"] and "finished" not in record["attempts"][-1]:
            record["attempts"][-1]["status"] = "interrupted"
        attempt = {
            "started": now(),
            "scratch": str(scratch),
            "resume": resume,
            "slurm_job_id": os.getenv("SLURM_JOB_ID"),
            "slurm_array_task_id": os.getenv("SLURM_ARRAY_TASK_ID"),
        }
        record["attempts"].append(attempt)
        record["status"] = "running"
        write_json(state, record)

        def stage(name):
            record["stage"] = name
            write_json(state, record)
            print(f"[{now()}] {name}", flush=True)

        with (
            _scratch(scratch),
            (root / "logs/run.log").open("a", buffering=1) as log,
            redirect_stdout(_Log(sys.stdout, log)),
        ):
            try:
                print(f"Run directory: {root}", flush=True)
                yield stage
                record["status"] = "completed"
            except BaseException as exc:
                record["status"] = "failed"
                attempt["error"] = f"{type(exc).__name__}: {exc}"
                traceback.print_exc(file=log)
                raise
            finally:
                attempt.update(finished=now(), status=record["status"])
                write_json(state, record)


def validate(path, spec, scratch):
    settings = spec["settings"]
    _checkpoints(settings)
    if spec["type"] == "egoexo":
        return egoexo.process(path, settings, validate=True, resume=False, scratch=scratch)
    if spec["type"] == "matting":
        return paired.preflight(parse_matting(path, settings))
    config = parse_config(path, settings)
    return experiment.prepare_batch(config) if config.is_batch else experiment.prepare(config)[2]


def execute(root, spec, scratch, resume):
    settings = spec["settings"]
    path = root / "config.json"
    kind = spec["type"]
    with run_session(root, spec, scratch, resume) as stage:
        if kind == "egoexo":
            stage("propagate")
            egoexo.process(path, settings, validate=False, resume=resume, scratch=scratch)
        elif kind == "propagation":
            stage("propagate")
            config = parse_config(path, settings)
            experiment.run_experiment(config, resume=resume)
            if config.evaluate:
                stage("evaluate")
                evaluate(root)
        elif kind == "matting":
            config = parse_matting(path, settings)
            stage("prepare")
            manifest = root / "experiment.json"
            if not manifest.exists() or read_json(manifest)["status"] != "prepared":
                paired.prepare(config, managed=True)
            stage("propagate")
            paired.propagate(config, resume=resume)
            stage("predict")
            paired.predict(config, resume=resume)
            stage("evaluate")
            evaluate(root)
            if config.video.enabled:
                from .visualization import render

                stage("render")
                render(root, overwrite=resume)


def saved_config(root: Path):
    path = root / "config.json"
    if read_json(root / "run.json")["config_sha256"] != sha256(path):
        raise ValueError(f"Changed run snapshot: {path}")
    return read_json(path)


def evaluate(root: Path, *, retained_only=False, acceptance_threshold=None):
    spec = saved_config(root)
    if spec["type"] == "matting":
        if retained_only or acceptance_threshold is not None:
            raise ValueError("The paired matting protocol does not filter predictions.")
        config = parse_matting(root / "config.json", spec["settings"])
        report = score_mattes(config, output=root / "evaluation")
        print(json.dumps(report["aggregates"], indent=2))
    elif spec["type"] == "propagation" and spec["settings"]["evaluate"]:
        report = evaluate_scores(
            root / "predictions",
            retained_only=retained_only,
            acceptance_threshold=acceptance_threshold,
        )
        name = "retained" if retained_only else "summary"
        if acceptance_threshold is not None:
            name = f"threshold_{acceptance_threshold}"
        write_json(root / "evaluation" / f"{name}.json", report)
        print(json.dumps(report["scores"], indent=2))
    else:
        raise ValueError("This run has no dense evaluation scores.")


def status(root: Path):
    record = read_json(root / "run.json")
    progress = []
    patterns = {
        "matting": ["sequences/*/propagation/run.json"],
        "egoexo": ["predictions/*/*/*/run/run.json"],
        "propagation": ["predictions/run.json", "predictions/*/object_*/run.json"],
    }
    for path in sorted(p for pat in patterns[record["type"]] for p in root.glob(pat)):
        run = read_json(path)
        data = run["data"]
        progress.append(
            {
                "sequence": data["sequence"],
                "object": read_json(path.parent.parent / "source.json")["object"]
                if record["type"] == "egoexo"
                else data["object_id"],
                "status": run["status"],
                "intervals": data["intervals"],
                "committed": sum(1 for _ in path.parent.glob("interval_*/checkpoint.json")),
            }
        )
    record["propagation"] = progress
    if record["type"] == "matting":
        record["matting"] = [
            {
                "model": p.parent.name,
                "status": job["status"],
                "completed_arms": len(job["predictions"]),
            }
            for p in sorted(root.glob("predictions/*/job.json"))
            for job in [read_json(p)]
        ]
    return record
