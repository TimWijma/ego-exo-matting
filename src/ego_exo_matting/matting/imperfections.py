"""Controlled changes to one original binary guidance mask, at source resolution."""

import hashlib
import json
from fractions import Fraction

import cv2
import numpy as np

from .config import MaskStudy


def _morphology(mask, kind, targets, radii):
    if not targets:
        return
    area = int(mask.sum())
    if not area:
        for target in targets:
            yield f"{kind}_{target}", mask.copy(), {"target_iou": target, "radius_px": 0.0}
        return

    # A pixel changes at its distance to the nearest opposite label. Pad erosion
    # with exterior background. Dilation is clipped to the original canvas.
    dilate = kind == "dilation"
    source = ~mask if dilate else np.pad(mask, 1)
    distances = cv2.distanceTransform(source.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    if not dilate:
        distances = distances[1:-1, 1:-1]
    # Squared pixel distances are integers. Recover the exact shells before
    # comparing candidates or reporting the radius from OpenCV's float32 map.
    distances = np.sqrt(np.rint(np.square(distances, dtype=np.float64)))
    if radii == "integer":
        distances = np.ceil(distances)
    # One histogram gives all distinct disks, including the unchanged mask.
    radius, counts = np.unique(distances[distances > 0], return_counts=True)
    radius = np.r_[0.0, radius]
    changed = np.r_[0, counts.cumsum()]
    ious = area / (area + changed) if dilate else (area - changed) / area
    for target in targets:
        # IoU decreases monotonically. Compare the bracketing candidates as
        # exact fractions so equidistant decimal targets choose the smaller disk.
        right = int(np.searchsorted(-ious, -target))
        desired = Fraction(str(target))

        def error(i):
            n = int(changed[i])
            achieved = Fraction(area, area + n) if dilate else Fraction(area - n, area)
            return abs(achieved - desired)

        best = min(range(max(0, right - 1), min(right + 1, len(radius))), key=error)
        r = float(radius[best])
        result = distances <= r if dilate else distances > r
        yield f"{kind}_{target}", result, {"target_iou": target, "radius_px": r}


def _growth(mask, labels, sizes, count, identity):
    # Stable across processes, sequence selection, scheduling and retries.
    digest = hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode()).digest()
    rng = np.random.Generator(np.random.PCG64(int.from_bytes(digest, "big")))
    candidates = np.flatnonzero(mask & (sizes[labels] >= count))
    if not len(candidates):
        raise ValueError(f"No foreground component can supply {count} connected pixels.")
    y, x = divmod(int(rng.choice(candidates)), mask.shape[1])
    # Mark pixels on enqueue. Every prefix is connected, even within a BFS layer.
    remaining = np.pad(mask, 1)
    stride = remaining.shape[1]
    remaining = remaining.ravel()
    start = (y + 1) * stride + x + 1
    remaining[start] = False
    queue = [start]
    for pixel in queue:
        if len(queue) >= count:
            break
        for offset in (-stride, -1, 1, stride):
            neighbor = pixel + offset
            if remaining[neighbor]:
                remaining[neighbor] = False
                queue.append(neighbor)
    ys, xs = np.divmod(queue[:count], stride)
    return ys - 1, xs - 1, {"seed_sha256": digest.hex(), "start_y": y, "start_x": x}


def variants(mask, study: MaskStudy, seed: int, sequence: str, frame_id: str):
    """Yield named masks and the realized transformation parameters."""
    if mask.ndim != 2 or mask.dtype != np.bool_:
        raise ValueError("Expected a 2D boolean mask.")
    yield from _morphology(mask, "dilation", study.dilation_iou, study.radii)
    yield from _morphology(mask, "erosion", study.erosion_iou, study.radii)
    if not study.cutout_fraction:
        return
    area = int(mask.sum())
    counts = {f: int(Fraction(str(f)) * area + Fraction(1, 2)) for f in study.cutout_fraction}
    if min(counts.values()) == 0:
        raise ValueError("Requested cutout rounds to zero foreground pixels.")
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    sizes = stats[:, cv2.CC_STAT_AREA]
    identity = [seed, sequence, frame_id, "cutout"]
    if study.cutout_sampling == "nested":
        growth = _growth(mask, labels, sizes, max(counts.values()), identity)
    for fraction, count in counts.items():
        if study.cutout_sampling == "independent":
            growth = _growth(mask, labels, sizes, count, [*identity, fraction])
        ys, xs, info = growth
        result = mask.copy()
        result[ys[:count], xs[:count]] = False
        yield (
            f"cutout_{fraction}",
            result,
            {
                **info,
                "target_fraction": fraction,
                "removed_pixels": count,
                "removed_fraction": count / area,
            },
        )
