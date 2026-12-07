"""Edit the settings below, then run: .venv/bin/python demo_video.py"""

from dataclasses import replace
from pathlib import Path
from tempfile import mkdtemp

from ego_exo_matting.config import load_config
from ego_exo_matting.experiment import prepare, run_experiment
from ego_exo_matting.video import check_ffmpeg, export_comparison_videos

ROOT = Path(__file__).resolve().parent

# Choose one sequence/object. Its split and SAM 2 settings come from CONFIG.
CONFIG = ROOT / "configs/davis_sam2.json"
SEQUENCE = "india"
OBJECT_ID = 3

# Use one annotated mask per second at DAVIS's 24 fps.
ANCHOR_STRIDE = 24
ANCHORS = None  # Or an explicit list, e.g. [0, 24] for a quick one-second test.

# Visualization settings only; these do not change predictions or evaluation.
PLAYBACK_FPS = 24.0
OVERLAY_OPACITY = 0.45
ENCODER_PRESET = "veryfast"  # Faster video encoding; affects MP4 size, not mask results.


def main() -> None:
    check_ffmpeg()
    base = load_config(CONFIG)
    config = replace(
        base,
        sequence=SEQUENCE,
        object_id=OBJECT_ID,
        anchors=tuple(ANCHORS) if ANCHORS is not None else None,
        anchor_stride=ANCHOR_STRIDE if ANCHORS is None else None,
    )
    sequence, anchors, info = prepare(config)
    print(f"Video: {SEQUENCE}; object: {OBJECT_ID}; anchors: {list(anchors)}", flush=True)
    print(
        f"Rendering frames {anchors[0]}..{anchors[-1]} at {PLAYBACK_FPS:g} fps. "
        f"Uncovered source frames: {info['uncovered_frame_indices']}",
        flush=True,
    )

    # A fresh folder lets you rerun the script without overwriting previous experiments.
    output_root = ROOT / "outputs"
    output_root.mkdir(exist_ok=True)
    output = Path(mkdtemp(prefix="demo_", dir=output_root))
    config = replace(config, output_dir=output / "run")
    run_experiment(config)
    print("Exporting the three comparison videos...", flush=True)
    paths = export_comparison_videos(
        sequence,
        run_dir=config.output_dir,
        output_dir=output / "videos",
        fps=PLAYBACK_FPS,
        overlay_opacity=OVERLAY_OPACITY,
        encoder_preset=ENCODER_PRESET,
    )
    print("\nOpen these videos in your video player:")
    for kind, path in paths.items():
        print(f"  {kind}: {path}")


if __name__ == "__main__":
    main()
