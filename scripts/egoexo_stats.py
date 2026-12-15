"""Summarize Ego-Exo4D Relations masks without opening video files."""

import argparse
from pathlib import Path
from statistics import mean, median

import ijson

from ego_exo_matting.datasets.paired_tracks import _pairs, _tracks


def summarize(takes_path, annotations):
    with takes_path.open("rb") as stream:
        takes = {t["take_uid"]: t for t in ijson.items(stream, "item")}

    total = masked = videos = objects = masks = 0
    missing = missing_objects = empty_objects = 0
    both_takes = both_videos = both_objects = 0
    paired_takes = paired_videos = unique_pairs = 0
    per_object = []
    for uid, name, tracks in _tracks(annotations, requested=None):
        total += 1
        # A labeled absence in annotated_frames has no mask in annotation.
        visible = {
            obj: {cam for cam, track in cameras.items() if track["annotation"]}
            for obj, cameras in tracks.items()
        }
        empty_objects += sum(not cams for cams in visible.values())
        visible = {obj: cams for obj, cams in visible.items() if cams}
        if not visible:
            continue
        masked += 1
        videos += len(set().union(*visible.values()))
        objects += len(visible)
        masks += sum(len(t["annotation"]) for cams in tracks.values() for t in cams.values())
        if uid not in takes:
            missing += 1
            missing_objects += len(visible)
            continue
        take = takes[uid]
        if take["take_name"] != name:
            raise ValueError(f"Take name mismatch for {uid}: {name!r}")

        # Reuse the experiment runner's exact object, camera and source-frame matching.
        paired = list(_pairs(take, tracks, frames=None, camera_filter=None))
        roles = {cam["cam_id"]: cam["is_ego"] for cam in take["capture"]["cameras"]}
        both = [
            cams
            for cams in visible.values()
            if len({roles[cam.partition("_")[0]] for cam in cams}) == 2
        ]
        both_takes += bool(both)
        both_videos += len(set().union(*both))
        both_objects += len(both)
        paired_takes += bool(paired)
        pairs = [p for obj in paired for p in obj["pairs"]]
        paired_videos += len({p[role] for p in pairs for role in ("ego", "exo")})
        unique_pairs += len({(p["ego"], p["exo"], f) for p in pairs for f in p["shared_frames"]})
        per_object.extend(sum(len(p["shared_frames"]) for p in obj["pairs"]) for obj in paired)

    if not total:
        raise ValueError(f"No Relations annotations found in {annotations}")
    print(f"Relations file  {annotations}")
    print(f"Take metadata   {takes_path}")
    print(f"\nAll {total:,} Relations takes")
    print(f"  Takes with masks                         {masked:,}")
    print(f"  Camera videos with masks                 {videos:,}")
    print(f"  Object tracks with masks (take + key)    {objects:,}")
    print(f"  Object tracks without masks              {empty_objects:,}")
    print(f"  Individual mask entries                  {masks:,}")
    print(f"  Masked takes missing from takes.json     {missing:,} ({missing_objects:,} objects)")
    print(f"\n{masked - missing:,} masked takes with camera metadata")
    print(f"  {'Same object in ego and exo':30} {'Takes':>8} {'Videos':>9} {'Objects':>9}")
    print(f"  {'At any time':30} {both_takes:8,} {both_videos:9,} {both_objects:9,}")
    print(f"  {'At the same frame':30} {paired_takes:8,} {paired_videos:9,} {len(per_object):9,}")
    print(f"\n  Frame pairs counted once per object      {sum(per_object):,}")
    print(f"  Distinct frame pairs across objects      {unique_pairs:,}")
    print("\nPairs per object (each ego/exo camera combination counts separately)")
    unpaired = objects - missing_objects - len(per_object)
    for label, counts in (
        ("Paired objects only", per_object),
        ("Including objects with zero pairs", per_object + [0] * unpaired),
    ):
        stats = f"mean {mean(counts):,.2f}, median {median(counts):,}" if counts else "n/a"
        print(f"  {label} (n={len(counts):,})  {stats}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("datasets/egoexo"))
    parser.add_argument(
        "--annotations", type=Path, help="Defaults to ROOT/annotations/relations_train.json"
    )
    args = parser.parse_args()
    summarize(
        args.root / "takes.json", args.annotations or args.root / "annotations/relations_train.json"
    )
