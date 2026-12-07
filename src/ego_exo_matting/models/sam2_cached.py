"""SAM 2 RGB feature cache, scoped to one clip and independent of tracking state.

This adapter targets the pinned upstream predictor's one-frame cache contract.
Only image-encoder outputs persist between passes; prompts, mask memory, and
tracking outputs are still cleared by the upstream reset_state implementation.
"""

from sam2.sam2_video_predictor import SAM2VideoPredictor


class FeatureCachedSAM2VideoPredictor(SAM2VideoPredictor):
    def _get_image_feature(self, inference_state, frame_idx, batch_size):
        cache = inference_state["cached_features"]
        # Upstream reuses a cache hit, but replaces the dictionary on a miss.
        # Retain earlier RGB features when it installs that new single-frame cache.
        features = super()._get_image_feature(inference_state, frame_idx, batch_size)
        if inference_state["cached_features"] is not cache:
            cache.update(inference_state["cached_features"])
            inference_state["cached_features"] = cache
        return features
