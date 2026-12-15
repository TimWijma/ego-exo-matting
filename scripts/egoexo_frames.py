"""List annotated Ego-Exo4D Relations frames by object and camera."""

import argparse
from pathlib import Path

import ijson
from ego4d.research.util.masks import decode_mask

from ego_exo_matting.datasets.paired_tracks import _tracks


def report(uid: str, takes_path: Path, annotations: Path) -> None:
    match = next(_tracks(annotations, {uid}), None)
    if match is None:
        raise ValueError(f"No Relations entry for take UID {uid} in {annotations}")
    _, name, objects = match
    print(f"{name} ({uid})")
    if not objects:
        print("No object mask tracks.")
        return

    with takes_path.open("rb") as stream:
        take = next((t for t in ijson.items(stream, "item") if t["take_uid"] == uid), None)
    if take is None:
        raise ValueError(
            f"Camera roles are unavailable because take UID {uid} is missing from {takes_path}"
        )
    if take["take_name"] != name:
        raise ValueError(f"Take name mismatch for {uid}: {name!r} vs {take['take_name']!r}")
    roles = {cam["cam_id"]: cam["is_ego"] for cam in take["capture"]["cameras"]}

    for obj, cameras in sorted(objects.items()):
        print(f"\nObject {obj}")
        for camera, track in sorted(cameras.items()):
            is_ego = roles.get(camera.partition("_")[0])
            if type(is_ego) is not bool:
                raise ValueError(f"Unknown camera role for {name}/{camera}")
            role = "ego" if is_ego else "exo"
            frames = set(map(int, track["annotated_frames"]))
            masks = {int(frame): mask for frame, mask in track["annotation"].items()}
            if extra := masks.keys() - frames:
                raise ValueError(
                    f"{obj!r} on {camera} has masks outside annotated_frames: {sorted(extra)}"
                )

            by_status = {"Non-empty mask": [], "Empty mask": [], "No mask entry": []}
            for frame in sorted(frames):
                if frame not in masks:
                    status = "No mask entry"
                elif decode_mask(masks[frame]).any():
                    status = "Non-empty mask"
                else:
                    status = "Empty mask"
                by_status[status].append(frame)

            print(f"  {camera} ({role})  {len(frames)} annotated frames")
            for status, indices in by_status.items():
                frame_list = ", ".join(map(str, indices)) or "none"
                print(f"    {status} ({len(indices)})  {frame_list}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("uid", help="Ego-Exo4D take UID")
    parser.add_argument("--root", type=Path, default=Path("datasets/egoexo"))
    parser.add_argument(
        "--annotations", type=Path, help="Defaults to ROOT/annotations/relations_train.json"
    )
    args = parser.parse_args()
    try:
        report(
            args.uid,
            args.root / "takes.json",
            args.annotations or args.root / "annotations/relations_train.json",
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
