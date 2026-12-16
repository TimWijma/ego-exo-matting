"""Counts by source identity, independent of method availability."""

from collections import Counter, defaultdict

from .selection import CONFIGURATIONS, windows


def describe(plan, selected=None):
    return {role: _describe(plan["takes"], role, selected) for role in ("overall", "ego", "exo")}


def _describe(takes, role, selected):
    videos, objects, contributing, frames, tracks = set(), set(), set(), set(), set()
    annotations, configurations, exclusions, rates = Counter(), Counter(), Counter(), Counter()
    scenarios = defaultdict(Counter)
    tasks = defaultdict(Counter)
    evaluation_configurations = Counter()
    pairs = 0
    unsampled = 0
    for take in takes:
        uid = take["take_uid"]
        scenario = scenarios[take["scenario"]]
        task = tasks[take["parent_task"]]
        task["sampled_takes"] += 1
        scenario["sampled_takes"] += 1
        for obj in take["objects"]:
            eligible = {}
            for camera, track in obj["cameras"].items():
                if role != "overall" and track["role"] != role:
                    continue
                identity = (uid, obj["object"])
                annotations.update(track["states"])
                targets = set()
                for w in windows(track):
                    key = w["configuration"]
                    if "U" not in key:
                        configurations[key] += 1
                    if w["exclusion"]:
                        exclusions[w["exclusion"]] += 1
                        continue
                    if selected is not None and (obj["object"], w["target"]) not in selected.get(
                        (uid, camera), ()
                    ):
                        unsampled += 1
                        continue
                    evaluation_configurations[key] += 1
                    targets.add(w["target"])
                    frames.add((uid, camera, w["target"]))
                    rates[str(track["annotation_fps"])] += 1
                eligible[camera] = targets
                if targets:
                    contributing.add(uid)
                    objects.add(identity)
                    tracks.add((*identity, camera))
                    videos.add((uid, camera))
                    scenario["samples"] += len(targets)
                    task["samples"] += len(targets)
            if role == "overall":
                for p in obj["pairs"]:
                    pairs += len(eligible[p["ego"]] & eligible[p["exo"]])
        task["contributing_takes"] += int(uid in contributing)
        scenario["contributing_takes"] += int(uid in contributing)
    known = sum(configurations.values())
    samples = sum(rates.values())
    eligible = {k: evaluation_configurations[k] for k in CONFIGURATIONS if k not in ("AAA", "AVA")}
    return {
        "sampled_takes": len(takes),
        "contributing_takes": len(contributing),
        "videos": len(videos),
        "object_instances": len(objects),
        "object_camera_tracks": len(tracks),
        "scheduled_anchors": sum(annotations.values()),
        "annotations": {k: annotations[k] for k in "VAU"},
        "candidate_intervals": samples + unsampled + sum(exclusions.values()),
        **(
            {"eligible_unsampled": unsampled, "evaluation_configurations": eligible}
            if selected is not None
            else {}
        ),
        "eligible_intervals": samples,
        "withheld_object_frames": samples,
        "withheld_visible": sum(n for k, n in eligible.items() if k[1] == "V"),
        "withheld_absent": sum(n for k, n in eligible.items() if k[1] == "A"),
        "available_predictions": {
            "forward": sum(n for k, n in eligible.items() if k[0] == "V"),
            "backward": sum(n for k, n in eligible.items() if k[2] == "V"),
            "original": samples,
            "visibility_aware": samples,
        },
        "unique_video_frames": len(frames),
        **({"synchronized_object_frame_pairs": pairs} if role == "overall" else {}),
        "samples_by_annotation_fps": dict(rates),
        "parent_tasks": {k: {**v, "samples": v["samples"]} for k, v in sorted(tasks.items())},
        "scenarios": {k: {**v, "samples": v["samples"]} for k, v in sorted(scenarios.items())},
        "known_windows": known,
        "configurations": {
            k: dict(
                count=configurations[k], percent=100 * configurations[k] / known if known else None
            )
            for k in CONFIGURATIONS
        },
        "excluded_intervals": sum(exclusions.values()),
        "exclusions": {k: exclusions[k] for k in ("unknown", "AVA", "AAA")},
    }


def excluded_windows(plan):
    for take in plan["takes"]:
        for obj in take["objects"]:
            for camera, track in obj["cameras"].items():
                for w in windows(track):
                    if w["exclusion"]:
                        yield dict(
                            take_uid=take["take_uid"],
                            object=obj["object"],
                            camera=camera,
                            role=track["role"],
                            **w,
                        )
