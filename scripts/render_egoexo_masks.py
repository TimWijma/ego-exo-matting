"""Render MP4 previews of saved Ego-Exo4D propagation masks."""

import argparse
import json
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from ego_exo_matting.video import _overlay, _VideoWriter, load_saved_mask_frames


def render(camera_dir: Path, *, masks_only: bool) -> Path:
    import av

    output = camera_dir / ("masks.mp4" if masks_only else "mask_overlay.mp4")
    if output.exists():
        raise FileExistsError(output)
    source = json.loads((camera_dir / "source.json").read_text())
    run, frames = load_saved_mask_frames(camera_dir / "run")
    if run["data"]["sequence"] != f"{source['take_name']}/{source['camera']}":
        raise ValueError(
            f"Source metadata and saved run identify different videos in {camera_dir}."
        )

    first = int(frames[0]["id"])
    if first < 0 or any(int(frame["id"]) != first + index for index, frame in enumerate(frames)):
        raise ValueError("Expected consecutive original frame numbers in the saved run.")
    steps = np.diff([frame["timestamp"] for frame in frames])

    with TemporaryDirectory(prefix="render_", dir=camera_dir) as temporary:
        staged = Path(temporary) / output.name
        with av.open(source["video"]) as container:
            stream = container.streams.video[0]
            rate = stream.average_rate
            if not rate or rate <= 0 or not np.allclose(steps, 1 / float(rate)):
                raise ValueError(
                    "Video export requires uniform source timestamps at the source FPS."
                )
            shape = (stream.height, stream.width)
            decoded_frames = islice(container.decode(stream), first, first + len(frames))
            with _VideoWriter(staged, shape=shape, fps=float(rate), preset="veryfast") as writer:
                for saved, decoded in zip(frames, decoded_frames, strict=True):
                    if decoded.is_corrupt or decoded.time != saved["timestamp"]:
                        raise ValueError(
                            f"Source frame {saved['id']} is corrupt or has changed timing."
                        )
                    with Image.open(saved["mask"]) as image:
                        mask = np.asarray(image)
                    if mask.shape != shape or not np.isin(mask, [0, 255]).all():
                        raise ValueError(
                            f"Expected a binary 0/255 mask at source frame {saved['id']}."
                        )
                    if masks_only:
                        rgb = np.repeat(mask[..., None], 3, axis=2)
                    else:
                        rgb = _overlay(decoded.to_ndarray(format="rgb24"), mask == 255, 0.45)
                    writer.write(rgb)
        output.hardlink_to(staged)
    return output


# .venv/bin/python scripts/render_egoexo_masks.py \
#   ...outputs/egoexo_basketball/<cam>

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "camera_dirs",
        nargs="+",
        type=Path,
        help="Camera output folders containing source.json and run/.",
    )
    parser.add_argument(
        "--masks-only",
        action="store_true",
        help="Render white masks on black instead of an RGB overlay.",
    )
    args = parser.parse_args()
    for camera_dir in args.camera_dirs:
        output = render(camera_dir.resolve(), masks_only=args.masks_only)
        print(f"Wrote {output}", flush=True)


if __name__ == "__main__":
    main()
