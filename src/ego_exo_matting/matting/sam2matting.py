"""Official SAM2Matting image inference, isolated from the propagation SAM 2 fork."""

import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from PIL import Image

from .base import MattePrediction, load_binary


class SAM2MattingModel:
    def __init__(self, options: dict):
        required = {"repository", "revision", "checkpoint", "config", "device", "precision"}
        if set(options) != required:
            raise ValueError(f"SAM2Matting options must be {sorted(required)}.")
        repository = Path(options["repository"]).resolve()
        revision = subprocess.check_output(
            ["git", "-C", str(repository), "rev-parse", "HEAD"], text=True
        ).strip()
        if revision != options["revision"]:
            raise ValueError(f"SAM2Matting revision mismatch: {revision}")
        changes = subprocess.check_output(
            ["git", "-C", str(repository), "status", "--porcelain", "--untracked-files=all"],
            text=True,
        ).splitlines()
        source_changes = [
            line
            for line in changes
            if not ("__pycache__/" in line and line.endswith((".pyc", ".pyo")))
        ]
        if source_changes:
            raise ValueError("SAM2Matting checkout has modifications; use the pinned clean source.")
        if "sam2" in sys.modules:
            raise RuntimeError("SAM2Matting must run in a fresh worker, before importing sam2.")
        sys.path.insert(0, str(repository))
        import torch
        from sam2.build_sam import build_sam2matting
        from sam2.sam2matting_image_predictor import SAM2MattingImagePredictor

        self.options = options
        device = torch.device(options["device"])
        if device.type not in {"cpu", "cuda"}:
            raise ValueError("SAM2Matting supports cpu or cuda[:index].")
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA unavailable; no fallback.")
        if options["precision"] not in {"float32", "bfloat16"}:
            raise ValueError("precision must be float32 or bfloat16.")
        if options["precision"] == "bfloat16" and (
            device.type != "cuda" or not torch.cuda.is_bf16_supported()
        ):
            raise ValueError("bfloat16 requires a supporting CUDA device.")
        # Upstream's loader accepts missing/unexpected keys. Require a full match
        # here so an incompatible checkpoint cannot silently affect the experiment.
        model = build_sam2matting(options["config"], device=str(device))
        state = torch.load(options["checkpoint"], map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"], strict=True)
        self.predictor = SAM2MattingImagePredictor(model)

    def predict(self, video, masks):
        for _, prediction in self.predict_guidance(video, {"single": masks}):
            yield prediction

    def predict_guidance(self, video, guidance):
        """Encode each RGB once, then call the official image head per independent mask."""
        import torch
        import torch.nn.functional as functional

        precision_context = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if self.options["precision"] == "bfloat16"
            else nullcontext()
        )
        with torch.inference_mode(), precision_context:
            shape = video.shape
            for index in sorted(next(iter(guidance.values()))):
                with Image.open(video.frames[index].image_path) as source:
                    rgb = source.convert("RGB")
                    if (rgb.height, rgb.width) != shape:
                        raise ValueError("RGB resolution changed within the video.")
                    image_tensor = self.predictor.set_image(rgb)
                for arm, masks in guidance.items():
                    raw_mask = torch.from_numpy(load_binary(masks[index], shape))
                    # Match inference_image_sam2.py exactly: +/-10 logits, bilinear
                    # 256x256 prompt, and the original-resolution raw binary mask.
                    prompt = functional.interpolate(
                        (raw_mask.float() * 20 - 10)[None, None],
                        size=(256, 256),
                        mode="bilinear",
                        align_corners=False,
                    )
                    _, alpha, _ = self.predictor.predict(
                        img=image_tensor,
                        raw_mask=raw_mask,
                        mask_input=prompt,
                        multimask_output=False,
                    )
                    yield arm, MattePrediction(index, np.asarray(alpha).reshape(shape))


def create_model(options: dict) -> SAM2MattingModel:
    return SAM2MattingModel(options)
