import json

import numpy as np
import pytest
from PIL import Image

from ego_exo_matting.datasets import DAVISDataset, ManifestDataset


def make_davis(root):
    (root / "ImageSets/2017").mkdir(parents=True)
    (root / "ImageSets/2017/train.txt").write_text("example\n")
    (root / "ImageSets/2017/val.txt").write_text("different-sequence\n")
    for kind in ("JPEGImages", "Annotations"):
        (root / kind / "480p/example").mkdir(parents=True)
    for index in range(3):
        Image.new("RGB", (8, 6)).save(root / f"JPEGImages/480p/example/{index:05d}.jpg")
        labels = np.zeros((6, 8), np.uint8)
        labels[1:3, 1:3] = 2
        labels[4, 5] = 255
        # A palette image must be read as IDs, without converting to RGB/grayscale.
        image = Image.fromarray(labels).convert("P")
        image.save(root / f"Annotations/480p/example/{index:05d}.png")


def test_davis_preserves_ids_void_timebase_and_split(tmp_path):
    make_davis(tmp_path)
    dataset = DAVISDataset(tmp_path, split="train", resolution="480p", fps=24)
    sequence = dataset.load_sequence("example")
    mask = sequence.load_mask(1, object_id=2)
    assert mask.foreground.sum() == 4
    assert mask.void.sum() == 1
    assert sequence.video.frames[2].timestamp == 2 / 24
    assert sequence.video.frames[2].id == "00002"
    with pytest.raises(ValueError, match="not in"):
        DAVISDataset(tmp_path, split="val", resolution="480p", fps=24).load_sequence("example")
    with pytest.raises(ValueError, match="void label"):
        sequence.load_mask(0, 255)


def test_davis_does_not_skip_missing_labels(tmp_path):
    make_davis(tmp_path)
    (tmp_path / "Annotations/480p/example/00001.png").unlink()
    with pytest.raises(FileNotFoundError):
        DAVISDataset(tmp_path, split="train", resolution="480p", fps=24).load_sequence("example")


def test_object_enumeration_includes_later_instances_and_excludes_background_and_void(tmp_path):
    make_davis(tmp_path)
    labels = np.zeros((6, 8), np.uint8)
    labels[2:4, 2:4] = 7
    labels[4, 5] = 255
    Image.fromarray(labels).convert("P").save(tmp_path / "Annotations/480p/example/00002.png")
    sequence = DAVISDataset(tmp_path, split="train", resolution="480p", fps=24).load_sequence(
        "example"
    )
    assert sequence.object_ids() == (2, 7)


def test_davis_all_allows_sequences_from_both_official_splits(tmp_path):
    make_davis(tmp_path)
    for kind in ("JPEGImages", "Annotations"):
        source = tmp_path / kind / "480p/example"
        destination = tmp_path / kind / "480p/different-sequence"
        destination.mkdir()
        for path in source.iterdir():
            (destination / path.name).write_bytes(path.read_bytes())
    dataset = DAVISDataset(tmp_path, split="all", resolution="480p", fps=24)
    assert dataset.sequence_names == ("example", "different-sequence")
    for name in dataset.sequence_names:
        assert dataset.load_sequence(name).load_mask(0, 2).foreground.sum() == 4
    with pytest.raises(ValueError, match="not in"):
        dataset.load_sequence("unknown-sequence")


def test_davis_all_rejects_duplicate_sequences_across_splits(tmp_path):
    make_davis(tmp_path)
    (tmp_path / "ImageSets/2017/val.txt").write_text("example\n")
    with pytest.raises(ValueError, match="across the requested"):
        DAVISDataset(tmp_path, split="all", resolution="480p", fps=24)


def test_manifest_distinguishes_unknown_from_annotated_absence(tmp_path):
    frames = []
    for index in range(3):
        Image.new("RGB", (8, 6)).save(tmp_path / f"image_{index}.png")
        frames.append(
            {"id": f"camera-A/{index}", "image": f"image_{index}.png", "timestamp": index}
        )
    Image.fromarray(np.zeros((6, 8), np.uint8)).save(tmp_path / "empty.png")
    frames[0]["annotation"] = "empty.png"
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"sequences": {"take-camera": {"frames": frames}}}))
    dataset = ManifestDataset(path)
    sequence = dataset.load_sequence("take-camera")
    assert not sequence.load_mask(0, 1).foreground.any()
    with pytest.raises(ValueError, match="absence is unknown"):
        sequence.load_mask(1, 1)
    assert sequence.video.clip(0, 2).frames[2].id == "camera-A/2"


def test_manifest_rejects_nonmonotonic_timestamps(tmp_path):
    image = tmp_path / "image.jpg"
    Image.new("RGB", (8, 6)).save(image)
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps(
            {
                "sequences": {
                    "bad": {
                        "frames": [
                            {"id": "a", "image": "image.jpg", "timestamp": 0},
                            {"id": "b", "image": "image.jpg", "timestamp": 0},
                        ]
                    }
                }
            }
        )
    )
    with pytest.raises(ValueError, match="strictly increasing"):
        ManifestDataset(path).load_sequence("bad")
