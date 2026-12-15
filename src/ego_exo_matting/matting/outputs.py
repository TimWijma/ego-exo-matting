"""One checked prediction index for evaluation, rendering and resume."""

from pathlib import Path

import numpy as np

from ..artifacts import read_json, sha256
from .base import validate_alpha

ARMS = ("dense_gt", "sparse_propagated")


def load_prediction(path, shape):
    with np.load(path, allow_pickle=False) as saved:
        if set(saved.files) != {"alpha"}:
            raise ValueError(f"Expected a single float alpha array: {path}")
        return validate_alpha(saved["alpha"], shape)


def check_arm(directory, entry, name, key, arm, indices):
    if (entry["sequence"], entry["key"], entry["arm"], entry["frame_indices"]) != (
        name,
        key,
        arm,
        indices,
    ):
        raise ValueError("Prediction frame identities do not match the requested frames.")
    expected = {f"{index:06d}.npz" for index in indices}
    if {p.name for p in directory.iterdir()} - {"checkpoint.json"} != expected:
        raise ValueError(f"Missing/unexpected predicted alpha files: {directory}")
    if "sha256" in entry and entry["sha256"] != {p: sha256(directory / p) for p in expected}:
        raise ValueError(f"Changed predicted alpha files: {directory}")


def checked_job(output: Path, model: dict):
    root = output / "predictions" / model["id"]
    job = read_json(root / "job.json")
    request_path = output / "requests" / f"{model['id']}.json"
    if (
        job["status"] != "completed"
        or job["model"] != model
        or job["request_sha256"] != sha256(request_path)
    ):
        raise ValueError(f"Incomplete/incompatible model output: {root}")
    return root, job, read_json(request_path)


def prediction_root(output: Path, model: dict, manifest: dict, *, arms=ARMS, image_root=Path()):
    root, job, request = checked_job(output, model)
    for path, digest in request["input_sha256"].items():
        if sha256(image_root / path) != digest:
            raise ValueError(f"Model input changed since prediction: {path}")
    entries = {(entry["sequence"], entry["arm"]): entry for entry in job["predictions"]}
    if len(entries) != len(job["predictions"]) or len(entries) != len(arms) * len(
        manifest["sequences"]
    ):
        raise ValueError("Missing/duplicate prediction index entries.")
    for sequence in manifest["sequences"]:
        for arm in arms:
            key, name = sequence["key"], sequence["name"]
            check_arm(
                root / key / arm, entries[name, arm], name, key, arm, sequence["covered_indices"]
            )
    return root
