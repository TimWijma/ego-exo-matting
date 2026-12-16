"""Print held-out scores from a summary JSON and its companion samples CSV."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

METHODS = {
    "forward": "Forward",
    "backward": "Backward",
    "original": "Original fusion",
    "visibility_aware": "Visibility-aware fusion",
}


def table(headers, rows, *, text_columns):
    widths = [
        max(len(str(value)) for value in column) for column in zip(headers, *rows, strict=True)
    ]

    def format_row(row):
        cells = [
            str(value).ljust(width) if i in text_columns else str(value).rjust(width)
            for i, (value, width) in enumerate(zip(row, widths))
        ]
        return "| " + " | ".join(cells) + " |"

    print(format_row(headers))
    print(format_row("-" * width for width in widths))
    for row in rows:
        print(format_row(row))
    print()


def percent(value):
    return "—" if value is None else f"{100 * value:.1f}%"


def score(value):
    return "—" if value is None else f"{100 * value:.1f}"


def confidence_table(path, selected, configurations, role, average):
    if not path.is_file():
        print(f"Reconstruction confidence unavailable. Missing {path}")
        return

    groups = defaultdict(list)
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if "confidence_jf" not in (reader.fieldnames or []):
            print(f"Reconstruction confidence unavailable. No confidence_jf column in {path}")
            return
        for sample in reader:
            if role != "overall" and sample["role"] != role:
                continue
            groups[sample["method"], sample["configuration"]].append(sample)

    expected = {key: row["samples"] for key, row in selected.items() if key[1] != "all"}
    if {key: len(samples) for key, samples in groups.items()} != expected:
        raise SystemExit(f"Sample counts in {path} do not match the summary.")

    rows = []
    for config in configurations:
        for method, name in METHODS.items():
            samples = groups[method, config]
            values = [s for s in samples if s["confidence_jf"] != ""]
            if average == "object":
                objects = defaultdict(list)
                for sample in values:
                    objects[sample["take_uid"], sample["object"]].append(
                        float(sample["confidence_jf"])
                    )
                scores = [fmean(group) for group in objects.values()]
            else:
                scores = [float(s["confidence_jf"]) for s in values]
            row = selected[method, config]
            rows.append(
                (
                    "-".join(config),
                    name,
                    score(row["jf"]),
                    score(fmean(scores) if scores else None),
                    f"{len(values):,}/{row['available']:,}",
                )
            )
    print("Target J&F uses visible targets. Reconstruction confidence includes absent targets.")
    table(
        ("Configuration", "Method", "Target J&F / 100", "Confidence J&F / 100", "Scored/available"),
        rows,
        text_columns={0, 1},
    )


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
        text_columns={0},
    )

    order = ("VVV", "VVA", "AVV", "VAA", "AAV", "VAV")
    available = {config for method, config in selected if method == "original" and config != "all"}
    configurations = [config for config in order if config in available]
    configurations.extend(sorted(available.difference(order)))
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
        text_columns={0, 2},
    )
    prefix = "partial_" if isinstance(report, dict) else ""
    samples = args.summary.with_name(f"{prefix}samples.csv")
    confidence_table(samples, selected, configurations, args.role, args.average)


if __name__ == "__main__":
    main()
