"""Fetch pinned upstream code and weights without replacing the existing SAM 2 installation."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from urllib.request import urlopen

CHECKPOINT_REVISION = "4315db9c60d27fde396b09765748a0ca6c97bed5"
CHECKPOINT_SHA256 = "5b9321e3b51bc20f5b84c208746cc083dd3053dd701590f2e88dc8640afcc39d"
ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/videomatte_matting.json")
    config = parser.parse_args().config.resolve()
    models = json.loads(config.read_text())["models"]
    for model in models:
        if model["backend"] != "sam2matting":
            continue
        options = model["options"]
        # This helper fetches the tested Tiny checkpoint only. Other variants
        # supply their own audited checkpoint path and source checkout.
        checkpoint = (config.parent / options["checkpoint"]).resolve()
        if checkpoint.name != "SAM2Matting-SAM2.1Tiny.pt":
            raise ValueError("Setup helper supports the Tiny checkpoint only.")
        repository = (config.parent / options["repository"]).resolve()
        if not repository.exists():
            repository.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["git", "clone", "https://github.com/FudanCVL/SAM2Matting.git", str(repository)],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(repository), "checkout", "--detach", options["revision"]],
                check=True,
            )
        revision = subprocess.check_output(
            ["git", "-C", str(repository), "rev-parse", "HEAD"], text=True
        ).strip()
        if revision != options["revision"]:
            raise ValueError(f"Existing checkout differs from configured revision: {repository}")
        if not checkpoint.exists():
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            partial = checkpoint.with_suffix(".download")
            url = (
                f"https://huggingface.co/FudanCVL/SAM2Matting/resolve/{CHECKPOINT_REVISION}"
                "/checkpoints/SAM2Matting-SAM2.1Tiny.pt"
            )
            print(f"Downloading {checkpoint.name}...", flush=True)
            with urlopen(url) as response, partial.open("wb") as stream:
                while chunk := response.read(1024 * 1024):
                    stream.write(chunk)
            if sha256(partial) != CHECKPOINT_SHA256:
                raise ValueError(f"Checkpoint checksum mismatch: {partial}")
            partial.rename(checkpoint)
        if sha256(checkpoint) != CHECKPOINT_SHA256:
            raise ValueError(f"Existing checkpoint checksum mismatch: {checkpoint}")
        print(f"Ready: {model['id']} (source {revision})")


if __name__ == "__main__":
    main()
