"""Plan Ego-Exo4D work from sparse Relations masks before touching any videos."""

import random
from pathlib import Path
from urllib.parse import quote

from .egoexo import camera_video


def _relations(path, requested):
    import ijson

    with path.open("rb") as stream:
        for uid, item in ijson.kvitems(stream, "annotations"):
            if requested is None or uid in requested:
                yield uid, item


def _tracks(path, requested):
    for uid, item in _relations(path, requested):
        yield uid, item["take_name"], item.get("object_masks") or {}


def _pairs(take, tracks, frames, camera_filter):
    roles = {cam["cam_id"]: cam["is_ego"] for cam in take["capture"]["cameras"]}
    for name, cameras in sorted(tracks.items()):
        by_role = {True: {}, False: {}}
        for camera, track in cameras.items():
            role = roles.get(camera.partition("_")[0])
            if type(role) is not bool:
                raise ValueError(f"Unknown camera role: {take['take_name']}/{camera}")
            visible = set(map(int, track["annotation"]))
            if visible - set(map(int, track["annotated_frames"])):
                raise ValueError(f"{name!r} on {camera} has masks outside annotated_frames.")
            if frames is not None:
                visible = {i for i in visible if frames[0] <= i <= frames[1]}
            by_role[role][camera] = visible
        pairs = []
        for ego, left in sorted(by_role[True].items()):
            for exo, right in sorted(by_role[False].items()):
                # The other camera still establishes eligibility, even for one-view inference.
                if camera_filter and camera_filter not in (ego, exo):
                    continue
                shared = sorted(left & right)
                if shared:
                    pairs.append({"ego": ego, "exo": exo, "shared_frames": shared})
        if pairs:
            yield {"object": name, "pairs": pairs}


def _selection(selection, takes):
    strategy = selection.get("strategy")
    if strategy == "all" and set(selection) == {"strategy"}:
        return None
    if strategy == "random" and set(selection) == {"strategy", "count", "seed"}:
        if type(selection["count"]) is not int or selection["count"] < 1:
            raise ValueError("Random selection requires a positive integer count.")
        if type(selection["seed"]) is not int:
            raise ValueError("Random selection requires an explicit integer seed.")
        return None
    if strategy != "explicit" or set(selection) != {"strategy", "takes"}:
        raise ValueError("Use explicit + takes, random + count + seed, or all.")
    names = selection["takes"]
    if not isinstance(names, list) or not names:
        raise ValueError("Provide a nonempty list of take names or UIDs.")
    requested = set()
    for name in names:
        matches = [uid for uid, take in takes.items() if name in (uid, take["take_name"])]
        if len(matches) != 1 or matches[0] in requested:
            raise ValueError(f"Unknown, ambiguous or duplicate take: {name!r}")
        requested.add(matches[0])
    return requested


def plan(settings):
    import ijson

    data = settings["dataset"]
    selection = settings["selection"]
    camera = settings.get("camera")
    if camera is not None and not isinstance(camera, str):
        raise ValueError("Specify a single Ego-Exo4D camera name.")
    object_name = settings.get("object")
    if object_name is not None and not isinstance(object_name, str):
        raise ValueError("Specify a single Ego-Exo4D object name.")
    frames = settings.get("frames")
    if frames is not None and (
        not isinstance(frames, list)
        or len(frames) != 2
        or any(type(i) is not int for i in frames)
        or not 0 <= frames[0] < frames[1]
    ):
        raise ValueError("frames must be an increasing pair of original frame numbers.")
    root = Path(data["root"])
    with (root / "takes.json").open("rb") as stream:
        takes = {take["take_uid"]: take for take in ijson.items(stream, "item")}
    requested = _selection(selection, takes)
    eligible = {}
    missing = []
    for uid, name, tracks in _tracks(Path(data["annotations"]), requested):
        if not tracks:
            continue
        if uid not in takes:
            missing.append({"take_uid": uid, "take_name": name})
            continue
        take = takes[uid]
        if take["take_name"] != name:
            raise ValueError(f"Take name mismatch for {uid}: {name!r}")
        if object_name:
            if object_name not in tracks:
                continue
            tracks = {object_name: tracks[object_name]}
        objects = list(_pairs(take, tracks, frames, camera))
        if objects:
            eligible[uid] = {"take_uid": uid, "take_name": name, "objects": objects}
        if requested and eligible.keys() == requested:
            break
    context = f" for camera {camera!r}" if camera else ""
    if object_name:
        context += f" matching object {object_name!r}"
    if requested and requested - eligible.keys():
        failed = sorted(takes[uid]["take_name"] for uid in requested - eligible.keys())
        raise ValueError(
            f"No object with a synchronized ego/exo mask{context} in the selected span: {failed}"
        )
    if not eligible:
        raise ValueError(f"No matching takes with synchronized ego/exo object masks{context}.")
    chosen = sorted(eligible)
    if selection["strategy"] == "random":
        if selection["count"] > len(chosen):
            raise ValueError(f"Only {len(chosen)} eligible takes for the requested sample.")
        chosen = sorted(random.Random(selection["seed"]).sample(chosen, selection["count"]))
    selected = [eligible[uid] for uid in chosen]
    for item in selected:
        take = takes[item["take_uid"]]
        for obj in item["objects"]:
            obj["cameras"] = (
                [camera]
                if camera
                else sorted({p[role] for p in obj["pairs"] for role in ("ego", "exo")})
            )
        item["videos"] = {
            c: str(camera_video(root, take, c, require_file=False))
            for c in sorted({c for obj in item["objects"] for c in obj["cameras"]})
        }
    return {
        "selection": selection,
        **({"camera": camera} if camera else {}),
        **({"object": object_name} if object_name else {}),
        "frames": frames,
        "eligible_count": len(eligible),
        "missing_metadata": missing,
        "takes": selected,
    }


def view_path(item, obj, camera):
    # Object names can contain spaces and path separators. Keep the original in source.json.
    def key(value):
        if not value:
            raise ValueError("Empty track identity.")
        return quote(value, safe="").replace(".", "%2E")

    return Path(key(item["take_uid"])) / key(obj["object"]) / key(camera)


def selected_tracks(settings, manifest):
    import ijson

    root = Path(settings["dataset"]["root"])
    pending = {t["take_uid"]: t for t in manifest["takes"]}
    with (root / "takes.json").open("rb") as stream:
        takes = {t["take_uid"]: t for t in ijson.items(stream, "item") if t["take_uid"] in pending}
    for uid, name, tracks in _tracks(Path(settings["dataset"]["annotations"]), pending):
        item = pending.pop(uid)
        if name != item["take_name"]:
            raise ValueError(f"Take identity changed during selection: {uid}")
        yield item, takes[uid], tracks
        if not pending:
            return
    raise ValueError(f"Selected tracks disappeared: {sorted(pending)}")
