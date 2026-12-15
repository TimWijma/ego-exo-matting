"""Plan windows without opening videos or initializing SAM 2."""

from itertools import product
from pathlib import Path

CONFIGURATIONS = tuple(map("".join, product("VA", repeat=3)))


def mask_issue(mask):
    """Check the compressed COCO runs before passing data to the native decoder.

    Validate total coverage and foreground without allocating a dense 4K bitmap.
    COCO encodes signed 5-bit groups and deltas from the run two places back.
    """
    from ego4d.research.util.lzstring import decompress_from_encoded_uri

    if not isinstance(mask, dict) or not isinstance(mask.get("encodedMask"), str):
        return "missing_mask_data"
    if any(type(mask.get(k)) is not int or mask[k] <= 0 for k in ("height", "width")):
        return "invalid_dimensions"
    try:
        counts = decompress_from_encoded_uri(mask["encodedMask"])
    except (IndexError, KeyError, ValueError, TypeError):
        return "invalid_compression"
    if not counts:
        return "invalid_compression"
    runs = []
    value = shift = 0
    for char in counts:
        code = ord(char) - 48
        if not 0 <= code <= 63:
            return "invalid_rle"
        value |= (code & 31) << shift
        shift += 5
        if code & 32:
            continue
        if code & 16:
            value -= 1 << shift
        if len(runs) > 2:
            value += runs[-2]
        if value < 0:
            return "invalid_rle"
        runs.append(value)
        value = shift = 0
    if shift or sum(runs) != mask["height"] * mask["width"]:
        return "invalid_rle"
    return None if any(runs[1::2]) else "empty_mask_entry"


def schedule(track):
    frames = track.get("annotated_frames")
    if frames is None:
        return []
    if not isinstance(frames, list) or any(type(i) is not int or i < 0 for i in frames):
        raise ValueError("Invalid annotation schedule. Cannot determine window ordering.")
    if len(set(frames)) != len(frames):
        raise ValueError("Duplicate scheduled annotation.")
    return sorted(frames)


def timeline(track):
    frames = schedule(track)
    masks = track.get("annotation")
    # A malformed key cannot safely be interpreted as a missing foreground mask.
    if isinstance(masks, dict) and any(
        not key.isdecimal() or str(int(key)) != key for key in masks
    ):
        raise ValueError("Invalid Relations mask frame key.")
    issues = {}
    states = []
    for frame in frames:
        key = str(frame)
        if not isinstance(masks, dict):
            issue = "missing_annotation_map"
        elif key not in masks:
            states.append("A")
            continue
        else:
            issue = mask_issue(masks[key])
        if issue:
            issues[key] = issue
        states.append("U" if issue else "V")
    fps = track.get("annotation_fps")
    outside = sorted(set(masks) - set(map(str, frames))) if isinstance(masks, dict) else []
    return dict(
        frames=frames,
        states="".join(states),
        issues=issues,
        unscheduled_entries=outside,
        annotation_fps=None if fps is None else float(fps),
    )


def windows(track):
    frames, states = track["frames"], track["states"]
    for i, (start, target, end) in enumerate(zip(frames, frames[1:], frames[2:])):
        config = states[i : i + 3]
        reason = None
        if "U" in config:
            reason = "unknown"
        elif config in ("AVA", "AAA"):
            reason = config
        yield dict(start=start, target=target, end=end, configuration=config, exclusion=reason)


def candidate_pairs(take, tracks):
    """Use the existing exact camera/instance matching on scheduled entries only."""
    from ..datasets.paired_tracks import _pairs

    annotations = {}
    for name, cameras in tracks.items():
        annotations[name] = {}
        for camera, track in cameras.items():
            frames = schedule(track)
            masks = track.get("annotation")
            annotations[name][camera] = {
                "annotated_frames": frames,
                "annotation": [i for i in frames if isinstance(masks, dict) and str(i) in masks],
            }
    return _pairs(take, annotations, None, None)


def synchronized(take, tracks):
    for obj in candidate_pairs(take, tracks):
        cameras = tracks[obj["object"]]
        for pair in obj["pairs"]:
            for index in pair["shared_frames"]:
                if all(
                    mask_issue(cameras[pair[role]]["annotation"][str(index)]) is None
                    for role in ("ego", "exo")
                ):
                    return True
    return False


def population(data):
    import ijson

    from ..datasets.paired_tracks import _relations

    with (Path(data["root"]) / "takes.json").open("rb") as stream:
        takes = {t["take_uid"]: t for t in ijson.items(stream, "item")}
    eligible = {}
    missing = []
    for uid, record in _relations(Path(data["annotations"]), requested=None):
        tracks = record.get("object_masks")
        if not tracks:
            continue
        name = record["take_name"]
        if uid not in takes:
            missing.append({"take_uid": uid, "take_name": name})
            continue
        take = takes[uid]
        if take["take_name"] != name:
            raise ValueError(f"Take name mismatch for {uid}: {name!r}")
        if synchronized(take, tracks):
            eligible[uid] = dict(
                take_uid=uid,
                take_name=name,
                scenario=record["scenario"],
                parent_task=take["parent_task_name"],
                parent_task_id=take["parent_task_id"],
            )
    return eligible, missing


def selected_object(obj, cameras):
    names = sorted({pair[r] for pair in obj["pairs"] for r in ("ego", "exo")})
    tracks = {name: timeline(cameras[name]) for name in names}
    visible = {
        name: {f for f, state in zip(track["frames"], track["states"]) if state == "V"}
        for name, track in tracks.items()
    }
    pairs = []
    for pair in obj["pairs"]:
        ego, exo = pair["ego"], pair["exo"]
        shared = sorted(visible[ego] & visible[exo])
        if shared:
            pairs.append(dict(ego=ego, exo=exo, shared_frames=shared))
    roles = {p[r]: r for p in pairs for r in ("ego", "exo")}
    tracks = {c: dict(role=roles[c], **tracks[c]) for c in sorted(roles)}
    return dict(
        object=obj["object"],
        pairs=pairs,
        cameras=tracks,
        contributes=any(w["exclusion"] is None for t in tracks.values() for w in windows(t)),
    )


def prepare_take(item, take, tracks):
    from ..datasets.egoexo import relative_video

    objects = []
    invalid = []
    for candidate in candidate_pairs(take, tracks):
        obj = selected_object(candidate, tracks[candidate["object"]])
        if obj["pairs"]:
            objects.append(obj)
        else:
            invalid.append(obj["object"])
    if not objects:
        raise ValueError(f"No valid shared annotation for {item['take_name']}.")
    videos = {
        c: str(relative_video(take, c))
        for c in sorted(
            {
                c
                for o in objects
                for c, t in o["cameras"].items()
                if any(w["exclusion"] is None for w in windows(t))
            }
        )
    }
    return dict(**item, objects=objects, invalid_pairs=invalid, videos=videos)


def plan(settings, saved=None):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    from ..artifacts import read_json, sha256
    from ..datasets.paired_tracks import selected_tracks

    data = settings["dataset"]
    selection = settings["selection"]
    sources = {
        "annotations": sha256(Path(data["annotations"])),
        "takes": sha256(Path(data["root"]) / "takes.json"),
    }
    if selection.get("strategy") == "manifest" and set(selection) != {"strategy", "manifest"}:
        raise ValueError("Manifest selection requires only strategy and manifest.")
    if saved is not None or selection.get("strategy") == "manifest":
        result = read_json(saved if saved is not None else Path(selection["manifest"]))
        if result["sources"] != sources:
            raise ValueError("Held-out dataset metadata changed.")
        return result

    eligible, missing = population(data)
    chosen = sample(eligible, selection)
    manifest = dict(
        sources=sources,
        selection=selection,
        eligible_count=len(eligible),
        missing_metadata=missing,
        takes=[eligible[uid] for uid in chosen],
    )
    with ProcessPoolExecutor(
        max_workers=settings["metadata_workers"], mp_context=get_context("spawn")
    ) as pool:
        futures = {
            item["take_uid"]: pool.submit(prepare_take, item, take, tracks)
            for item, take, tracks in selected_tracks(settings, manifest)
        }
        manifest["takes"] = [futures[uid].result() for uid in chosen]
    return manifest


def sample(eligible, selection):
    """Allocate seats by parent task, breaking ties reproducibly. Draw without replacement."""
    import random
    from collections import defaultdict

    if selection.get("strategy") == "explicit":
        from ..datasets.paired_tracks import _selection

        return sorted(_selection(selection, eligible))
    if set(selection) != {"strategy", "count", "seed"} or selection["strategy"] != "stratified":
        raise ValueError("Expected stratified selection with count and seed.")
    count = selection["count"]
    if type(count) is not int or count < 1 or count > len(eligible):
        raise ValueError(f"Choose between 1 and {len(eligible)} eligible takes.")
    if type(selection["seed"]) is not int:
        raise ValueError("Selection seed must be an integer.")
    rng = random.Random(selection["seed"])
    strata = defaultdict(list)
    for uid in sorted(eligible):
        strata[eligible[uid]["parent_task"]].append(uid)
    order = sorted(strata)
    rng.shuffle(order)
    seats = {name: int(count >= len(order)) for name in order}
    for _ in range(count - sum(seats.values())):
        # Assign to the largest deficit relative to its proportional quota.
        available = (k for k in order if seats[k] < len(strata[k]))
        winner = max(available, key=lambda k: count * len(strata[k]) - seats[k] * len(eligible))
        seats[winner] += 1
    return sorted(uid for k in order for uid in rng.sample(strata[k], seats[k]))
