"""Render MP4 previews of masks saved by python -m ego_exo_matting."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from ego_exo_matting.video import _overlay, _VideoWriter, load_saved_mask_frames


def render(run_dir: Path, *, masks_only: bool, overwrite: bool = False) -> Path:
    output = run_dir / ("masks.mp4" if masks_only else "mask_overlay.mp4")
    if output.exists() and not overwrite:
        raise FileExistsError(f"Preview already exists: {output}. Use --overwrite to replace it.")
    run, frames = load_saved_mask_frames(run_dir)
    steps = np.diff([frame["timestamp"] for frame in frames])
    if not np.isfinite(steps).all() or np.any(steps <= 0):
        raise ValueError("Video export requires finite, increasing saved timestamps.")
    dataset = run["config"]["dataset"]
    fps = float(dataset["fps"]) if dataset["type"] == "davis" else 1.0 / float(steps[0])
    if not np.isfinite(fps) or fps <= 0 or not np.allclose(steps, 1 / fps):
        raise ValueError("Video export requires uniform saved timestamps at the playback FPS.")

    with Image.open(frames[0]["mask"]) as image:
        shape = (image.height, image.width)
    with TemporaryDirectory(prefix="render_", dir=run_dir) as temporary:
        staged = Path(temporary) / output.name
        with _VideoWriter(staged, shape=shape, fps=fps, preset="veryfast") as writer:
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
                if masks_only:
                    rgb = np.repeat(mask[..., None], 3, axis=2)
                else:
                    image_path = run["frame_manifest"][frame["index"]]["image_path"]
                    with Image.open(image_path) as image:
                        rgb = np.asarray(image.convert("RGB"))
                    if rgb.shape[:2] != shape:
                        raise ValueError(
                            f"RGB and mask dimensions differ at frame {frame['id']}: {image_path}"
                        )
                    rgb = _overlay(rgb, mask == 255, 0.45)
                writer.write(rgb)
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
        action="store_true",
        help="Render white masks on black.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace the selected preview.")
    args = parser.parse_args()
    for run_dir in args.run_dirs:
        output = render(run_dir.resolve(), masks_only=args.masks_only, overwrite=args.overwrite)
        print(f"Wrote {output}", flush=True)


if __name__ == "__main__":
    main()
