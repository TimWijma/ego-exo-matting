"""Summarize a completed run: .venv/bin/python evaluate_scores.py outputs/davis_all_run"""

import argparse
import csv
import json
from pathlib import Path

from ego_exo_matting.evaluation import METHODS, evaluate_scores

ROOT = Path(__file__).resolve().parent


def print_scores(scores: dict, label: str) -> None:
    print(f"\n{label} (%)\n{'Averaging':<16} {'Method':<10} {'J':>8} {'F':>8} {'J&F':>8}")
    for averaging, methods in scores.items():
        for method, score in methods.items():
            values = (
                "      N/A      N/A      N/A"
                if score is None
                else " ".join(f"{score[key] * 100:8.2f}" for key in ("j", "f", "jf"))
            )
            print(f"{averaging:<16} {method:<10} {values}")


def print_filtered_objects(objects: list[dict]) -> None:
    groups = (
        ("Fully rejected objects", [item for item in objects if item["retained_frames"] == 0]),
        (
            "Objects with some intervals rejected",
            [item for item in objects if 0 < item["retained_frames"] < item["all_frames"]],
        ),
    )
    for label, selected in groups:
        print(f"\n{label} ({len(selected)}):")
        if not selected:
            print("  None")
        for item in sorted(selected, key=lambda item: (item["sequence"], item["object_id"])):
            print(
                f"  {item['sequence']} / object_{item['object_id']}: "
                f"{item['retained_frames']}/{item['all_frames']} intermediate masks retained"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize saved interpolation J/F scores.")
    parser.add_argument("run_dir", nargs="?", type=Path, default=ROOT / "outputs/davis_all_run")
    parser.add_argument(
        "--retained-only", action="store_true", help="Score accepted/unfiltered intervals only."
    )
    parser.add_argument(
        "--acceptance-threshold",
        type=float,
        help="Reapply reconstruction J&F > this cutoff from saved stats; implies --retained-only.",
    )
    parser.add_argument("--output-dir", type=Path, help="Default: <run_dir>/score_report.")
    args = parser.parse_args()
    report = evaluate_scores(
        args.run_dir,
        retained_only=args.retained_only,
        acceptance_threshold=args.acceptance_threshold,
    )
    output = args.output_dir or args.run_dir / "score_report"
    output.mkdir(parents=True, exist_ok=True)
    suffix = "_retained" if args.retained_only else ""
    if args.acceptance_threshold is not None:
        suffix = f"_threshold_{str(args.acceptance_threshold).replace('.', 'p')}"
    json_path = output / f"score_summary{suffix}.json"
    csv_path = output / f"object_scores{suffix}.csv"
    json_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    fields = [
        "sequence",
        "object_id",
        "method",
        "j",
        "f",
        "jf",
        "all_frames",
        "retained_frames",
        "scored_frames",
        "coverage",
        "run_dir",
    ]
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for item in report["objects"]:
            for method in METHODS:
                score = item["metrics"][method] or {"j": None, "f": None, "jf": None}
                writer.writerow(
                    {**{key: item[key] for key in fields if key in item}, "method": method, **score}
                )
    if args.acceptance_threshold is not None:
        decisions_path = output / f"interval_decisions{suffix}.csv"
        decisions = [interval for item in report["objects"] for interval in item["intervals"]]
        with decisions_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(decisions[0]))
            writer.writeheader()
            writer.writerows(decisions)
    print(f"Source: {report['source']}")
    print(f"Videos: {report['video_count']}; objects: {report['object_count']}")
    print(
        f"Scored object-frames: {report['scored_object_frames']}; "
        f"objects with scores: {report['objects_with_scores']}/{report['object_count']}"
    )
    print(f"Frames: {report['frame_selection']} intermediate predictions; anchors/tails excluded.")
    print(
        f"Retained coverage: {report['coverage']:.2%} "
        f"({report['retained_object_frames']}/{report['all_object_frames']} object-frames)"
    )
    if args.acceptance_threshold is not None:
        print(
            f"Filter: mean endpoint reconstruction J&F > {args.acceptance_threshold:g}; "
            "saved decisions overridden for this report."
        )
        print(
            f"Retained intervals: {report['retained_interval_count']}/{report['interval_count']} "
            f"({report['interval_coverage']:.2%})"
        )
        print_scores(report["unfiltered_scores"], "Unfiltered scores")
    print_scores(
        report["scores"], "Filtered scores" if args.acceptance_threshold is not None else "Scores"
    )
    if report["frame_selection"] == "retained":
        print_filtered_objects(report["objects"])
    print(f"\nSaved {json_path}\nSaved {csv_path}")
    if args.acceptance_threshold is not None:
        print(f"Saved {decisions_path}")


if __name__ == "__main__":
    main()
