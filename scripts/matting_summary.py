"""Print the saved matting scores as a console table without recomputing metrics."""

import argparse
import json
from decimal import Decimal
from pathlib import Path

BASELINES = {
    "dense_gt": "A  Dense GT + matte",
    "sparse_propagated": "B  Propagated + matte",
    "propagated_binary": "C  Propagated binary",
}


def label(arm):
    if arm in BASELINES:
        return BASELINES[arm]
    kind, _, level = arm.partition("_")
    if kind == "cutout":
        return f"Cutout {(Decimal(level) * 100).normalize():f}%"
    if kind in ("dilation", "erosion"):
        return f"{kind.title()} IoU {level.ljust(4, '0')}"
    return arm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Matting run directory or evaluation/summary.json")
    parser.add_argument("--average", choices=("video", "frame"), default="video")
    args = parser.parse_args()
    path = args.run / "evaluation/summary.json" if args.run.is_dir() else args.run
    if not path.is_file():
        parser.error(f"No saved evaluation found at {path}")
    report = json.loads(path.read_text())
    if report.get("status") != "completed" or "paired_frames_per_model" not in report:
        parser.error(f"Expected a completed matting summary at {path}")

    weighting = "sequence_mean" if args.average == "video" else "frame_mean"
    columns = [
        ("sad", "SAD ↓", 4),
        ("mse", "MSE ↓", 6),
        ("grad", "Grad ↓", 4),
        ("conn", "Conn ↓", 4),
    ]
    if "mask_metrics" in report:
        columns += [("mask_iou", "IoU ↑", 4), ("boundary_f", "Bound F ↑", 4)]
    for model, averages in report["aggregates"].items():
        scores = averages[weighting]
        arms = [name for name in BASELINES if name in scores]
        arms.extend(
            name for name in scores if name not in BASELINES and name != "sparse_minus_dense"
        )
        rows = [["Condition", *(title for _, title, _ in columns)]]
        for arm in arms:
            rows.append(
                [label(arm), *(f"{scores[arm][key]:.{digits}f}" for key, _, digits in columns)]
            )
        widths = [max(map(len, column)) for column in zip(*rows)]
        print(
            f"{model}  |  Videos {report['sequence_count']}  |  Paired frames "
            f"{report['paired_frames_per_model']:,}  |  Equal {args.average} weights"
        )
        for i, row in enumerate(rows):
            if i == 1:
                print("  ".join("-" * width for width in widths))
            print(
                "  ".join(
                    [row[0].ljust(widths[0]), *(s.rjust(w) for s, w in zip(row[1:], widths[1:]))]
                )
            )
        print()


if __name__ == "__main__":
    main()
