"""Ego-Exo4D Relations tracks and temporary frame extraction."""

import sys
from pathlib import Path
from time import perf_counter

import cv2
from PIL import Image

from ..artifacts import write_json


def load_tracks(takes_path: Path, annotations_path: Path, take_name: str) -> tuple[dict, dict]:
    import ijson

    with takes_path.open("rb") as stream:
        takes = ijson.items(stream, "item")
        take = next(
            (item for item in takes if take_name in (item["take_uid"], item["take_name"])), None
        )
    if take is None:
        raise ValueError(f"Take {take_name!r} is missing from {takes_path}.")
    with annotations_path.open("rb") as stream:
        tracks = next(ijson.items(stream, f"annotations.{take['take_uid']}.object_masks"), None)
    if not tracks:
        raise ValueError(f"Take {take['take_name']!r} has no object tracks in {annotations_path}.")
    return take, tracks


def camera_video(root: Path, take: dict, camera: str, *, require_file=True) -> Path:
    camera_id, _, stream_id = camera.partition("_")
    # The official Relations notebook maps the Aria 214-1 stream to the metadata's rgb key.
    stream_key = "rgb" if stream_id == "214-1" else stream_id or "0"
    try:
        video = take["frame_aligned_videos"][camera_id][stream_key]
    except KeyError as error:
        raise ValueError(f"No frame-aligned stream for annotation camera {camera!r}.") from error
    path = (root / take["root_dir"] / video["relative_path"]).resolve()
    if require_file and not path.is_file():
        raise FileNotFoundError(f"Frame-aligned video for {camera!r} is missing: {path}")
    return path


def extract_manifest(
    directory: Path, sequence: str, video: Path, anchors: list[int], visible_masks: dict
) -> Path:
    import av
    from ego4d.research.util.masks import decode_mask

    rgb_dir = directory / "rgb"
    masks_dir = directory / "anchors"
    rgb_dir.mkdir()
    masks_dir.mkdir()
    first, last = anchors[0], anchors[-1]
    anchor_set = set(anchors)
    frames = []
    # These PNGs are scratch files. Fast compression preserves the decoded pixel values.
    png_options = [
        cv2.IMWRITE_PNG_COMPRESSION,
        1,
        cv2.IMWRITE_PNG_STRATEGY,
        cv2.IMWRITE_PNG_STRATEGY_RLE,
    ]
    last_update = perf_counter()
    with av.open(str(video)) as container:
        for index, frame in enumerate(container.decode(video=0)):
            if frame.is_corrupt:
                raise ValueError(f"Corrupt video frame {index} in {video}.")
            if index < first:
                continue
            timestamp = frame.time
            if timestamp is None:
                raise ValueError(f"Missing presentation timestamp for frame {index} in {video}.")
            image_path = rgb_dir / f"{index:08d}.png"
            if not cv2.imwrite(str(image_path), frame.to_ndarray(format="bgr24"), png_options):
                raise OSError(f"Failed to write temporary frame {image_path}.")
            item = {"id": str(index), "image": str(image_path), "timestamp": timestamp}
            if index in anchor_set:
                size = (frame.width, frame.height)
                if index in visible_masks:
                    mask = Image.fromarray(decode_mask(visible_masks[index]))
                else:
                    mask = Image.new("L", size)
                if mask.size != size:
                    raise ValueError(
                        f"Frame {index} in {video} has size {size}, but its mask has size "
                        f"{mask.size}. Use the matching frame-aligned video."
                    )
                mask_path = masks_dir / image_path.name
                mask.save(mask_path)
                item["annotation"] = str(mask_path)
            frames.append(item)
            if index == last:
                break
            now = perf_counter()
            if now - last_update >= 10:
                print(
                    f"  Prepared {len(frames)}/{last - first + 1} frames...",
                    file=sys.stderr,
                    flush=True,
                )
                last_update = now

    if len(frames) != last - first + 1:
        raise ValueError(f"Video {video} ended before the required source frame {last}.")
    manifest = directory / "manifest.json"
    write_json(manifest, {"sequences": {sequence: {"frames": frames}}})
    return manifest


def select_views(root, take, tracks, object_name, camera_names, frames):
    if not isinstance(camera_names, list) or not camera_names:
        raise ValueError("Select a nonempty camera list.")
    if frames is not None and (
        not isinstance(frames, list) or len(frames) != 2 or any(type(i) is not int for i in frames)
    ):
        raise ValueError("frames must contain the first and last annotated frame.")
    if object_name not in tracks:
        raise ValueError(f"Unknown object {object_name!r}. Available objects: {list(tracks)}")
    cameras = tracks[object_name]
    if len(camera_names) != len(set(camera_names)):
        raise ValueError("Specify each camera once.")
    views = []
    for camera in camera_names:
        if not camera or Path(camera).name != camera or camera in (".", ".."):
            raise ValueError(f"Invalid camera name: {camera}")
        if camera not in cameras:
            raise ValueError(
                f"No annotations for camera {camera!r}. Available cameras: {list(cameras)}"
            )
        track = cameras[camera]
        anchors = sorted(map(int, track["annotated_frames"]))
        visible_masks = {int(index): mask for index, mask in track["annotation"].items()}
        if visible_masks.keys() - set(anchors):
            raise ValueError(f"{camera!r} has visible masks outside annotated_frames.")
        if frames:
            first, last = frames
            if first not in anchors or last not in anchors:
                raise ValueError(
                    f"Frames {first} and {last} must both be annotated for {camera!r}."
                )
            anchors = [index for index in anchors if first <= index <= last]
        if len(anchors) < 2 or any(right - left < 2 for left, right in zip(anchors, anchors[1:])):
            raise ValueError(f"{camera!r} needs two or more anchors with intermediate frames.")
        views.append((camera, camera_video(root, take, camera), anchors, visible_masks))

    return views
