"""Render MP4 previews of masks saved by python -m ego_exo_matting."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

from ego_exo_matting.datasets.davis import DAVIS_VOID_LABEL
from ego_exo_matting.video import _overlay, _VideoWriter, load_saved_mask_frames

COMPARISON_HEADER = 32


def _mask_panel(mask: np.ndarray, rgb: np.ndarray | None) -> np.ndarray:
    if rgb is None:
        return np.repeat(mask[..., None], 3, axis=2)
    return _overlay(rgb, mask == 255, 0.45)


def _comparison(ground_truth: np.ndarray, generated: np.ndarray, frame: dict) -> np.ndarray:
    height, width = generated.shape[:2]
    panel = np.zeros((height + COMPARISON_HEADER, 2 * width, 3), np.uint8)
    panel[COMPARISON_HEADER:] = np.concatenate((ground_truth, generated), axis=1)
    caption = "Generated"
    if frame["anchor"]:
        caption = "Manual anchor"
    elif frame["accepted"] is False:
        caption += " (rejected candidate)"
    for column, title in enumerate(("Ground truth (void = gray)", caption)):
        cv2.putText(
            panel,
            title,
            (column * width + 8, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return panel


def render(
    run_dir: Path, *, masks_only: bool, overwrite: bool = False, compare: bool = False
) -> Path:
    if compare:
        output = run_dir / ("masks_comparison.mp4" if masks_only else "comparison.mp4")
    else:
        output = run_dir / ("masks.mp4" if masks_only else "mask_overlay.mp4")
    if output.exists() and not overwrite:
        raise FileExistsError(f"Preview already exists: {output}. Use --overwrite to replace it.")
    run, frames = load_saved_mask_frames(run_dir)
    steps = np.diff([frame["timestamp"] for frame in frames])
    if not np.isfinite(steps).all() or np.any(steps <= 0):
        raise ValueError("Video export requires finite, increasing saved timestamps.")
    dataset = run["config"]["dataset"]
    if compare and dataset["type"] != "davis":
        raise ValueError("--compare requires a saved DAVIS run.")
    fps = float(dataset["fps"]) if dataset["type"] == "davis" else 1.0 / float(steps[0])
    if not np.isfinite(fps) or fps <= 0 or not np.allclose(steps, 1 / fps):
        raise ValueError("Video export requires uniform saved timestamps at the playback FPS.")

    with Image.open(frames[0]["mask"]) as image:
        shape = (image.height, image.width)
    video_shape = (shape[0] + COMPARISON_HEADER, shape[1] * 2) if compare else shape
    with TemporaryDirectory(prefix="render_", dir=run_dir) as temporary:
        staged = Path(temporary) / output.name
        with _VideoWriter(staged, shape=video_shape, fps=fps, preset="veryfast") as writer:
            for frame in frames:
                with Image.open(frame["mask"]) as image:
                    mask = np.asarray(image)
                if (
                    mask.shape != shape
                    or mask.dtype != np.uint8
                    or not np.isin(mask, [0, 255]).all()
                ):
                    raise ValueError(
                        f"Expected a binary 0/255 mask of shape {shape}: {frame['mask']}"
                    )
                source = run["frame_manifest"][frame["index"]]
                rgb = None
                if not masks_only:
                    image_path = source["image_path"]
                    with Image.open(image_path) as image:
                        rgb = np.asarray(image.convert("RGB"))
                    if rgb.shape[:2] != shape:
                        raise ValueError(
                            f"RGB and mask dimensions differ at frame {frame['id']}: {image_path}"
                        )
                generated = _mask_panel(mask, rgb)
                if compare:
                    annotation = source["annotation"]
                    if annotation is None:
                        raise ValueError(f"Missing DAVIS annotation for frame {frame['id']}.")
                    with Image.open(annotation) as image:
                        labels = np.asarray(image)
                    if labels.shape != shape or not np.issubdtype(labels.dtype, np.integer):
                        raise ValueError(
                            f"Expected a DAVIS label image of shape {shape}: {annotation}"
                        )
                    foreground = labels == run["data"]["object_id"]
                    truth = _mask_panel(foreground.astype(np.uint8) * 255, rgb)
                    truth[labels == DAVIS_VOID_LABEL] = 128
                    generated = _comparison(truth, generated, frame)
                writer.write(generated)
        if overwrite:
            staged.replace(output)
        else:
            output.hardlink_to(staged)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run_dirs",
        nargs="+",
        type=Path,
        help="Completed per-object output folders containing run.json and summary.json.",
    )
    parser.add_argument(
        "--masks-only",
        "--only-masks",
        action="store_true",
        help="Render white masks on black.",
    )
    parser.add_argument("--compare", action="store_true", help="Compare with DAVIS ground truth.")
    parser.add_argument("--overwrite", action="store_true", help="Replace the selected preview.")
    args = parser.parse_args()
    for run_dir in args.run_dirs:
        output = render(
            run_dir.resolve(),
            masks_only=args.masks_only,
            overwrite=args.overwrite,
            compare=args.compare,
        )
        print(f"Wrote {output}", flush=True)


if __name__ == "__main__":
    main()
