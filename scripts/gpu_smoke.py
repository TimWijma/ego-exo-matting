"""Check the cluster profile and run one SAM 2 tracking step without dataset inference."""

import os
import sys
from collections import defaultdict
from pathlib import Path
from string import Template
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
from PIL import Image

from ego_exo_matting.datasets import Frame, Video
from ego_exo_matting.models.factory import build_model, parse_model
from ego_exo_matting.settings import _load, resolve


def main(config):
    test = _load(config)
    profile = config.parent / test["environment"]
    failures = []
    variables = defaultdict(str, os.environ)
    for key, template in _load(profile).items():
        value = Template(template).substitute(variables)
        if not value and key in test["optional_paths"]:
            print(f"SKIP {template} (optional, unset)")
            continue
        path = profile.parent / Path(value).expanduser()
        try:
            if not value.strip():
                raise ValueError("unset")
            if key in ("scratch", "outputs"):
                path.mkdir(parents=True, exist_ok=True)
                with NamedTemporaryFile(dir=path) as probe:
                    probe.write(b"test")
            elif key == "python":
                if not path.is_file() or not os.access(path, os.X_OK):
                    raise ValueError("not executable")
            elif not path.is_dir() or not os.access(path, os.R_OK | os.X_OK):
                raise ValueError("missing or unreadable directory")
            print(f"OK   {template} = {path}")
        except (OSError, ValueError) as error:
            failures.append(f"{template} = {value!r} ({error})")
    if failures:
        raise SystemExit("FAIL " + "\nFAIL ".join(failures))

    _, spec, scratch = resolve(config.parent / test["experiment"], str(profile))
    settings = spec["settings"]
    data, model = settings["dataset"], settings["model"]
    for path in (
        Path(data["root"]) / "takes.json",
        Path(data["annotations"]),
        Path(model["checkpoint"]),
    ):
        with path.open("rb") as stream:
            if not stream.read(1):
                raise ValueError(f"Empty input: {path}")
        print(f"OK   {path}")

    import torch

    print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}")
    if not torch.cuda.is_available() or torch.device(model["device"]).type != "cuda":
        raise RuntimeError("CUDA unavailable or disabled")
    print(f"GPU  {torch.cuda.get_device_name()}")
    tracker = build_model(parse_model({**model, "checkpoint": Path(model["checkpoint"])}))
    with TemporaryDirectory(dir=scratch) as tmp:
        seed = np.zeros((128, 128), dtype=bool)
        seed[32:96, 32:96] = True
        frames = []
        for i in range(2):
            path = Path(tmp) / f"{i}.png"
            Image.fromarray(np.roll(seed, 4 * i, axis=1)).convert("RGB").save(path)
            frames.append(Frame(str(i), path, i / 30))
        with tracker.open(Video("smoke", tuple(frames))) as session:
            logits = session.propagate(start=0, end=1, mask=seed)[1]
        torch.cuda.synchronize()
        if logits.shape != seed.shape or not np.isfinite(logits).all():
            raise RuntimeError("Invalid SAM 2 output")
    print(f"PASS SAM 2 CUDA propagation, output shape {logits.shape}")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
