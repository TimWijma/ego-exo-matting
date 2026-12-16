"""Print a held-out evaluation summary from an exported summary JSON file."""

import argparse
import json
from pathlib import Path

METHODS = {
    "forward": "Forward",
    "backward": "Backward",
    "original": "Original fusion",
    "visibility_aware": "Visibility-aware fusion",
}


def table(headers, rows):
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        print("| " + " | ".join(map(str, row)) + " |")
    print()


def percent(value):
    return "—" if value is None else f"{100 * value:.1f}%"


def score(value):
    return "—" if value is None else f"{100 * value:.1f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path, help="partial_summary.json or summary.json")
    parser.add_argument("--role", choices=("overall", "ego", "exo"), default="overall")
    parser.add_argument("--average", choices=("frame", "object"), default="frame")
    args = parser.parse_args()
    report = json.loads(args.summary.read_text())
    rows = report["metrics"] if isinstance(report, dict) else report
    if isinstance(report, dict):
        print(f"Committed windows {report['committed']:,} / {report['eligible']:,}")
    print(f"View {args.role} | Averaging {args.average}\n")

    selected = {
        (row["method"], row["configuration"]): row
        for row in rows
        if row["role"] == args.role and row["average"] == args.average
    }
    if not selected:
        raise SystemExit(f"No {args.role} results in this snapshot.")

    overall = []
    for method, name in METHODS.items():
        row = selected[method, "all"]
        overall.append(
            (
                name,
                f"{row['available']:,}/{row['samples']:,}",
                row["visible"],
                row["absent"],
                score(row["jf"]),
                percent(row["visibility_recall"]),
                percent(row["false_positive_rate"]),
            )
        )
    table(
        (
            "Method",
            "Available",
            "Visible GT",
            "Absent GT",
            "J&F / 100",
            "Visibility recall",
            "FP rate",
        ),
        overall,
    )

    configurations = sorted(
        config for method, config in selected if method == "original" and config != "all"
    )
    comparisons = []
    for config in configurations:
        original = selected["original", config]
        aware = selected["visibility_aware", config]
        metric = "jf" if config[1] == "V" else "false_positive_rate"
        fmt = score if metric == "jf" else percent
        a, b = original[metric], aware[metric]
        comparisons.append(
            (
                "-".join(config),
                original["samples"],
                "J&F / 100" if metric == "jf" else "FP rate",
                fmt(a),
                fmt(b),
                "—" if a is None or b is None else f"{100 * (b - a):+.1f}",
            )
        )
    table(
        ("Configuration", "Windows", "Metric", "Original", "Visibility-aware", "Change (points)"),
        comparisons,
    )


if __name__ == "__main__":
    main()
