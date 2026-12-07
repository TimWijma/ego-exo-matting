import json

import numpy as np
import pytest
from PIL import Image

from ego_exo_matting.artifacts import ArtifactConfig, save_interval
from ego_exo_matting.interpolation import InterpolationResult


@pytest.mark.parametrize("storage", ["uncompressed", "compressed", "none"])
def test_logit_storage_preserves_masks_and_float32_values(video, tmp_path, storage):
    logits = np.random.default_rng(42).normal(size=(5, *video.shape)).astype(np.float32)
    result = InterpolationResult(logits, -logits, logits / 2, logits > 0, None, None)
    output = tmp_path / "interval"
    save_interval(output, video, result, ArtifactConfig(logit_storage=storage))
    for index in range(5):
        with Image.open(output / "masks" / f"{index:06d}.png") as image:
            np.testing.assert_array_equal(np.asarray(image) > 0, result.masks[index])
    assert json.loads((output / "interval.json").read_text())["logit_storage"] == storage
    if storage == "none":
        assert not (output / "logits.npz").exists()
    else:
        with np.load(output / "logits.npz") as saved:
            for name in ("forward", "backward", "fused"):
                np.testing.assert_array_equal(saved[name], getattr(result, f"{name}_logits"))
                assert saved[name].dtype == np.float32
