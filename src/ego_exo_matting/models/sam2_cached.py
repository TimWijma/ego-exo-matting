"""SAM 2 RGB feature cache, scoped to one clip and independent of tracking state.

This adapter targets the pinned upstream predictor's one-frame cache contract.
Only image-encoder outputs persist between passes; prompts, mask memory, and
tracking outputs are still cleared by the upstream reset_state implementation.
"""

from collections import OrderedDict

import torch
from sam2.sam2_video_predictor import SAM2VideoPredictor


class FeatureCachedSAM2VideoPredictor(SAM2VideoPredictor):
    def init_rgb_state(self, clip, offload_state_to_cpu, rgb_features):
        # Same tracking state as pinned SAM 2 init_state, with preprocessed CPU images.
        height, width = clip.shape
        state = {
            "images": tuple(frame.image for frame in clip.frames),
            "num_frames": len(clip.frames),
            "offload_video_to_cpu": True,
            "offload_state_to_cpu": offload_state_to_cpu,
            "video_height": height,
            "video_width": width,
            "device": self.device,
            "storage_device": torch.device("cpu") if offload_state_to_cpu else self.device,
            "point_inputs_per_obj": {},
            "mask_inputs_per_obj": {},
            "cached_features": {},
            "constants": {},
            "obj_id_to_idx": OrderedDict(),
            "obj_idx_to_id": OrderedDict(),
            "obj_ids": [],
            "output_dict_per_obj": {},
            "temp_output_dict_per_obj": {},
            "frames_tracked_per_obj": {},
            "rgb_cache": rgb_features,
            "rgb_frame_ids": tuple(frame.id for frame in clip.frames),
            "rgb_cache_limit": clip.cache_frames,
        }
        self._get_image_feature(state, frame_idx=0, batch_size=1)
        return state

    def _get_image_feature(self, inference_state, frame_idx, batch_size):
        if "rgb_cache" in inference_state:
            shared = inference_state["rgb_cache"]
            key = inference_state["rgb_frame_ids"][frame_idx]
            inference_state["cached_features"] = {frame_idx: shared[key]} if key in shared else {}
            features = super()._get_image_feature(inference_state, frame_idx, batch_size)
            shared[key] = inference_state["cached_features"][frame_idx]
            shared.move_to_end(key)
            if len(shared) > inference_state["rgb_cache_limit"]:
                shared.popitem(last=False)
            return features

        cache = inference_state["cached_features"]
        # Upstream reuses a cache hit, but replaces the dictionary on a miss.
        # Retain earlier RGB features when it installs that new single-frame cache.
        features = super()._get_image_feature(inference_state, frame_idx, batch_size)
        if inference_state["cached_features"] is not cache:
            cache.update(inference_state["cached_features"])
            inference_state["cached_features"] = cache
        return features
