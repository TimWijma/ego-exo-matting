"""Public command line for all experiments."""

import argparse
import json
import shlex
from pathlib import Path

from . import runs
from .matting.config import parse_config as parse_matting
from .settings import resolve


def main(argv=None):
    parser = argparse.ArgumentParser(prog="eem", description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("validate", "run"):
        cmd = commands.add_parser(
            name, help="Check inputs" if name == "validate" else "Run inference"
        )
        cmd.add_argument("config", type=Path)
        cmd.add_argument("--env", default="local", help="Profile name or environment YAML path")
        cmd.add_argument("--run-id", help="Choose a distinct output directory")
        cmd.add_argument(
            "--limit-videos",
            type=int,
            metavar="N",
            help="Test matting on the first N configured videos. Defaults to a separate run ID.",
        )
        cmd.add_argument(
            "--camera",
            nargs="?",
            const="",
            help="Process one Ego-Exo4D camera. Omit or leave empty for all qualifying cameras.",
        )
        cmd.add_argument(
            "--object",
            nargs="?",
            const="",
            help="Process one exact Ego-Exo4D Relations object name. Leave empty for all objects.",
        )
        cmd.add_argument("--take", help="Held-out inspection take name or UID.")
        cmd.add_argument(
            "--frames",
            type=int,
            nargs=2,
            metavar=("START", "END"),
            help="Save held-out masks for these endpoints with --camera and --object.",
        )
        if name == "validate":
            cmd.add_argument(
                "--metadata-only",
                action="store_true",
                help="List paired Ego-Exo4D tracks before staging videos",
            )
        if name == "run":
            mode = cmd.add_mutually_exclusive_group()
            mode.add_argument(
                "--resume", action="store_true", help="Verify and reuse completed work"
            )
            mode.add_argument(
                "--overwrite",
                action="store_true",
                help="Delete the selected run's contents and start from scratch",
            )
            cmd.add_argument(
                "--dry-run",
                action="store_true",
                help="Save held-out statistics or validate other experiments",
            )
    commands.add_parser("status", help="Show run progress").add_argument("run", type=Path)
    cmd = commands.add_parser("evaluate", help="Score saved predictions")
    cmd.add_argument("run", type=Path)
    cmd.add_argument("--retained-only", action="store_true")
    cmd.add_argument("--partial", action="store_true", help="Export committed held-out windows")
    cmd.add_argument("--acceptance-threshold", type=float)
    cmd = commands.add_parser("render", help="Render saved predictions without inference")
    cmd.add_argument("run", type=Path)
    cmd.add_argument("--sequence", help="Exact sequence name, including partition or take")
    cmd.add_argument(
        "--object",
        dest="object_id",
        nargs="?",
        const="",
        metavar="OBJECT",
        help="Instance ID or Relations name. Leave empty to list matching objects.",
    )
    cmd.add_argument(
        "--camera",
        nargs="?",
        const="",
        help="Ego-Exo4D camera. Leave empty to list matching cameras.",
    )
    cmd.add_argument("--model")
    cmd.add_argument(
        "--fusion",
        choices=("original", "visibility_aware"),
        help="Held-out target mask to display (default: original).",
    )
    cmd.add_argument(
        "--panels",
        nargs="*",
        metavar="PANEL",
        help="Panels in display order. Leave empty to list the panels available for this run.",
    )
    cmd.add_argument("--opacity", type=float, default=0.45)
    cmd.add_argument("--fps", type=float, help="Playback only, no frame resampling")
    cmd.add_argument("--output-dir", type=Path)
    cmd.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.action in ("validate", "run"):
        root, spec, scratch = resolve(args.config, args.env, args.run_id)
        if args.limit_videos is not None:
            if spec["type"] != "matting":
                parser.error("--limit-videos requires a matting configuration.")
            settings = spec["settings"]
            names = parse_matting(args.config.resolve(), settings).sequences
            if not 1 <= args.limit_videos <= len(names):
                parser.error(f"--limit-videos must be between 1 and {len(names)}.")
            # Freeze the exact sample identities in the normal run snapshot.
            settings["sequence"] = list(names[: args.limit_videos])
            if args.run_id is None:
                spec["run_id"] += f"_first_{args.limit_videos}"
                root = root.with_name(spec["run_id"])
                settings["output_dir"] = str(root)
        if spec["type"] == "egoexo_heldout":
            settings = spec["settings"]
            for key in ("camera", "object", "take", "frames"):
                value = getattr(args, key)
                if value is not None:
                    settings.setdefault("inspect", {})[key] = value
            if "inspect" in settings and args.run_id is None:
                spec["run_id"] += "_inspect"
                root = root.with_name(spec["run_id"])
                settings["output_dir"] = str(root / "predictions")
        else:
            if args.take is not None or args.frames is not None:
                parser.error("--take and --frames require a held-out Ego-Exo4D configuration.")
            for key in ("camera", "object"):
                value = getattr(args, key)
                if value is None:
                    continue
                if spec["type"] != "egoexo":
                    parser.error(f"--{key} requires an Ego-Exo4D configuration.")
                if value:
                    spec["settings"][key] = value
                else:
                    spec["settings"].pop(key, None)
        if spec["type"] == "egoexo_heldout" and args.action == "run" and args.dry_run:
            if args.overwrite:
                parser.error("Use a new --run-id or --resume for held-out statistics.")
            runs.execute(root, spec, scratch, args.resume, statistics_only=True)
        elif args.action == "validate" or args.dry_run:
            if spec["type"] == "egoexo_heldout":
                from .heldout.experiment import validate

                plans = validate(spec["settings"], metadata_only=args.metadata_only)
            elif args.action == "validate" and args.metadata_only:
                if spec["type"] != "egoexo":
                    parser.error("--metadata-only requires an Ego-Exo4D configuration.")
                plans = runs.egoexo.selection_plan(spec["settings"])
            else:
                plans = runs.validate(args.config.resolve(), spec, scratch)
            print(json.dumps({"directory": str(root), "plan": plans}, indent=2))
        else:
            if args.overwrite:
                for path in (args.config, Path(args.env)):
                    if path.is_file() and path.resolve().is_relative_to(root.resolve()):
                        parser.error(f"Cannot overwrite a run containing its configuration: {path}")
            runs.execute(root, spec, scratch, args.resume, overwrite=args.overwrite)
    elif args.action == "status":
        print(json.dumps(runs.status(args.run.resolve()), indent=2))
    elif args.action == "evaluate":
        runs.evaluate(
            args.run.resolve(),
            retained_only=args.retained_only,
            partial=args.partial,
            acceptance_threshold=args.acceptance_threshold,
        )
    elif args.action == "render":
        from .visualization import TITLES, render, render_choices

        requested = {
            "object": args.object_id == "",
            "camera": args.camera == "",
            "panels": args.panels == [] or args.panels == [""],
        }
        if any(requested.values()):
            choices = render_choices(
                args.run.resolve(),
                sequence=args.sequence,
                object_id=args.object_id or None,
                camera=args.camera or None,
            )
            for flag, show in requested.items():
                if not show:
                    continue
                if flag not in choices:
                    print(f"--{flag} is unavailable for this run type.")
                elif not choices[flag]:
                    print(f"No matching values for --{flag}.")
                else:
                    print(f"Available values for --{flag}")
                    for value in choices[flag]:
                        label = f"  {TITLES[value]}" if flag == "panels" else ""
                        print(f"  {shlex.quote(str(value))}{label}")
            return

        options = {k: v for k, v in vars(args).items() if k not in ("action", "run")}
        render(args.run.resolve(), **options)
