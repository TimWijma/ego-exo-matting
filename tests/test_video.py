import json
import shutil
import subprocess

import numpy as np
import pytest
from PIL import Image

from ego_exo_matting.artifacts import sha256, write_json
from ego_exo_matting.visualization import render


@pytest.fixture
def saved_video(tmp_path):
    frames = []
    mask = np.zeros((24, 32), np.uint8)
    mask[6:18, 8:24] = 255
    for index in range(5):
        image_path = tmp_path / f"image_{index}.png"
        Image.new("RGB", (32, 24), (20 * index, 40, 100)).save(image_path)
        annotation = tmp_path / f"label_{index}.png"
        Image.fromarray((mask > 0).astype(np.uint8)).save(annotation)
        frames.append(
            dict(
                id=str(index),
                image_path=str(image_path),
                annotation=str(annotation),
                timestamp=index / 4,
            )
        )
    write_json(tmp_path / "config.json", {"type": "propagation", "settings": {}})
    write_json(tmp_path / "run.json", {"config_sha256": sha256(tmp_path / "config.json")})
    run_dir = tmp_path / "predictions"
    run_dir.mkdir()
    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "config": {"dataset": {"type": "manifest"}},
                "frame_manifest": frames,
                "data": {"sequence": "example", "object_id": 1, "anchors": [0, 2, 4]},
            }
        )
    )
    (run_dir / "summary.json").write_text(
        json.dumps(
            {
                "intervals": [
                    {"start": 0, "end": 2, "accepted": None},
                    {"start": 2, "end": 4, "accepted": None},
                ]
            }
        )
    )
    for start, end in ((0, 2), (2, 4)):
        directory = run_dir / f"interval_{start:06d}_{end:06d}"
        (directory / "masks").mkdir(parents=True)
        (directory / "interval.json").write_text(
            json.dumps(
                {
                    "frames": [
                        {"id": str(index), "timestamp": index / 4}
                        for index in range(start, end + 1)
                    ]
                }
            )
        )
        for offset in range(3):
            Image.fromarray(mask).save(directory / "masks" / f"{offset:06d}.png")
    return tmp_path


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="Video integration check requires ffmpeg and ffprobe.",
)
def test_exported_videos_have_aligned_frames_and_shared_anchor_once(saved_video, tmp_path):
    output = tmp_path / "videos"
    for panels in (["rgb"], ["overlay"], ["rgb", "gt_overlay", "overlay"]):
        (path,) = render(saved_video, output_dir=output, panels=panels)
        stream = json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=codec_name,nb_frames,width,height,r_frame_rate",
                    "-of",
                    "json",
                    str(path),
                ]
            )
        )["streams"][0]
        assert stream["codec_name"] == "h264"
        assert int(stream["nb_frames"]) == 5
        assert stream["r_frame_rate"] == "4/1"
        assert stream["width"] == 32 * len(panels)
        assert stream["height"] == (76 if len(panels) > 1 else 24)
    manifest = json.loads(path.with_suffix(".json").read_text())
    assert [frame["index"] for frame in manifest["frames"]] == [0, 1, 2, 3, 4]
    assert [frame["index"] for frame in manifest["frames"] if frame["anchor"]] == [0, 2, 4]
    with pytest.raises(FileExistsError):
        render(saved_video, output_dir=output, panels=panels)


def test_video_export_rejects_timing_changes(saved_video, tmp_path):
    run_dir = saved_video / "predictions"
    path = run_dir / "run.json"
    run = json.loads(path.read_text())
    run["frame_manifest"][1]["timestamp"] = 0.3
    write_json(path, run)
    path = run_dir / "interval_000000_000002/interval.json"
    interval = json.loads(path.read_text())
    interval["frames"][1]["timestamp"] = 0.3
    write_json(path, interval)
    with pytest.raises(ValueError, match="No resampling"):
        render(saved_video, output_dir=tmp_path / "wrong")
    assert not (tmp_path / "wrong").exists()


def test_video_export_rejects_wrong_frame_identity(saved_video, tmp_path):
    run_dir = saved_video / "predictions"
    path = run_dir / "interval_000000_000002/interval.json"
    details = json.loads(path.read_text())
    details["frames"][1]["id"] = "wrong-frame"
    path.write_text(json.dumps(details))
    with pytest.raises(ValueError, match="identity/time"):
        render(saved_video, output_dir=tmp_path / "wrong")


def test_video_export_rejects_disagreeing_shared_anchors(saved_video, tmp_path):
    run_dir = saved_video / "predictions"
    path = run_dir / "interval_000002_000004/masks/000000.png"
    Image.fromarray(np.zeros((24, 32), np.uint8)).save(path)
    with pytest.raises(ValueError, match="inconsistent"):
        render(saved_video, output_dir=tmp_path / "wrong")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="Video export requires ffmpeg.")
def test_heldout_inspection_render(tmp_path):
    import sqlite3
    from contextlib import closing

    from ego_exo_matting.artifacts import directory_hashes, read_json
    from ego_exo_matting.commands import main
    from ego_exo_matting.visualization import render_choices

    av = pytest.importorskip("av")
    root = tmp_path
    settings = {"dataset": {"root": str(root)}}
    spec = {"type": "egoexo_heldout", "settings": settings}
    write_json(root / "config.json", spec)
    write_json(root / "run.json", {"config_sha256": sha256(root / "config.json")})
    with pytest.raises(ValueError, match="inspection mode"):
        render(root)
    settings["inspect"] = dict(camera="cam01", object="crate", frames=[2, 6])
    write_json(root / "config.json", spec)
    write_json(root / "run.json", {"config_sha256": sha256(root / "config.json")})
    take = dict(take_uid="uid", take_name="kitchen", videos={"cam01": "cam.mkv"})
    write_json(root / "selection.json", {"takes": [take]})
    write_json(root / "selection_sha256.json", {"selection": sha256(root / "selection.json")})
    video = root / "cam.mkv"
    with av.open(str(video), mode="w") as out:
        stream = out.add_stream("ffv1", rate=10)
        stream.width, stream.height = 32, 24
        for i in range(7):
            frame = av.VideoFrame.from_ndarray(np.full((24, 32, 3), 20 * i, np.uint8), "rgb24")
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    job = dict(
        take_uid="uid",
        take_name="kitchen",
        camera="cam01",
        object="crate",
        start=2,
        target=3,
        end=6,
        start_seconds=0.2,
        target_seconds=0.3,
        end_seconds=0.6,
    )
    with closing(sqlite3.connect(root / "windows.sqlite")) as db, db:
        db.execute("CREATE TABLE results(uid, camera, rows)")
        db.execute("CREATE TABLE videos(uid, camera, digest)")
        db.execute("INSERT INTO results VALUES ('uid','cam01',?)", (json.dumps([job]),))
        db.execute("INSERT INTO videos VALUES ('uid','cam01',?)", (sha256(video),))
    masks = root / "masks"
    for path in (
        "forward/2",
        "3_original",
        "3_visibility_aware",
        "backward/4",
        "backward/5",
        "backward/6",
    ):
        file = masks / f"{path}.png"
        file.parent.mkdir(parents=True, exist_ok=True)
        Image.new("L", (32, 24), 255 if path == "3_visibility_aware" else 0).save(file)
    write_json(root / "mask_hashes.json", directory_hashes(masks))
    assert render_choices(root, sequence="kitchen/cam01") == {
        "camera": ["cam01"],
        "object": ["crate"],
        "panels": ("rgb", "mask", "overlay"),
    }
    assert not render_choices(root, camera="cam02")["panels"]
    with pytest.raises(ValueError, match="No matching"):
        render(root, object_id="wrong")
    main(["render", str(root), "--panels", "rgb", "overlay", "mask"])
    path = root / "visualizations/original/rgb-overlay-mask.json"
    frames = read_json(path)["frames"]
    assert [f["id"] for f in frames] == ["2", "3", "4", "5", "6"]
    assert [f["method"] for f in frames] == ["forward", "original", *["backward"] * 3]
    assert [f["id"] for f in frames if f["held_out"]] == ["3"]
    assert [f["timestamp"] for f in frames] == [0.2, 0.3, 0.4, 0.5, 0.6]
    video.unlink()
    (path,) = render(root, panels=["mask"], fusion="visibility_aware")
    with av.open(str(path)) as clip:
        assert [f.to_ndarray(format="gray").mean() > 128 for f in clip.decode(video=0)] == [
            False,
            True,
            False,
            False,
            False,
        ]
    (masks / "forward/2.png").unlink()
    with pytest.raises(ValueError, match="masks changed"):
        render(root)
