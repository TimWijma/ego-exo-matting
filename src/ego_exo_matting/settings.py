"""Resolve experiment components and deployment paths without loading inference libraries."""

import os
import re
from pathlib import Path
from string import Template

import yaml


class _Loader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep)
        if len(result) != len(node.value):
            raise ValueError(f"Duplicate YAML key at {node.start_mark}")
        return result


def _load(path, parents=()):
    if path in parents:
        raise ValueError(f"Circular include: {path}")

    def expand(value):
        if isinstance(value, list):
            return [expand(v) for v in value]
        if isinstance(value, dict):
            base = {}
            if "include" in value:
                base = _load((path.parent / value["include"]).resolve(), (*parents, path))
            return {**base, **{k: expand(v) for k, v in value.items() if k != "include"}}
        return value

    raw = yaml.load(path.read_text(), Loader=_Loader)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected a YAML mapping: {path}")
    return expand(raw)


def resolve(path: Path, env: str, run_id: str | None = None):
    path = path.resolve()
    profile = Path(env)
    if not profile.suffix:
        profile = path.parent.parent / "environments" / f"{env}.yaml"
    profile = profile.resolve()
    paths = _load(profile)

    def location(name):
        if name not in paths:
            raise ValueError(f"Missing path {name!r} in {profile}")
        try:
            value = Template(paths[name]).substitute(os.environ)
        except KeyError as exc:
            raise ValueError(f"Unset environment variable {exc.args[0]} for {name}") from exc
        if not value.strip():
            raise ValueError(f"Empty path for {name}")
        # Keep interpreter symlinks so a venv remains active.
        return os.path.abspath(profile.parent / Path(value).expanduser())

    def substitute(value):
        if isinstance(value, list):
            return [substitute(v) for v in value]
        if isinstance(value, dict):
            return {k: substitute(v) for k, v in value.items()}
        if isinstance(value, str):
            return re.sub(r"\$\{(\w+)\}", lambda m: location(m[1]), value)
        return value

    spec = substitute(_load(path))
    if set(spec) != {"name", "type", "run_id", "settings"}:
        raise ValueError("An experiment requires name, type, run_id and settings.")
    if spec["type"] not in ("propagation", "egoexo", "matting", "egoexo_heldout"):
        raise ValueError(f"Unknown experiment type: {spec['type']}")
    if run_id is not None:
        spec["run_id"] = run_id
    for field in ("name", "run_id"):
        if not isinstance(spec[field], str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", spec[field]):
            raise ValueError(f"{field} must contain only letters, digits, underscores or hyphens.")
    root = Path(location("outputs")) / spec["name"] / spec["run_id"]
    settings = spec["settings"]
    if "output_dir" in settings:
        raise ValueError("Set outputs in the environment profile and choose a run_id.")
    settings["output_dir"] = str(root if spec["type"] == "matting" else root / "predictions")
    # All data paths in the snapshot must be readable from any working directory.
    for key in ("root", "path", "annotations"):
        if key in settings["dataset"]:
            settings["dataset"][key] = str((path.parent / settings["dataset"][key]).resolve())
    if spec["type"] == "egoexo_heldout" and "manifest" in settings["selection"]:
        selection = settings["selection"]
        selection["manifest"] = str((path.parent / selection["manifest"]).resolve())
    propagation = settings.get("propagation_config", settings)
    checkpoint = propagation["model"]["checkpoint"]
    propagation["model"]["checkpoint"] = str((path.parent / checkpoint).resolve())
    for model in settings.get("models", []):
        model["python"] = os.path.abspath(path.parent / model["python"])
        for key in ("checkpoint", "repository"):
            if key in model["options"]:
                model["options"][key] = str((path.parent / model["options"][key]).resolve())
    return root, spec, Path(location("scratch"))
