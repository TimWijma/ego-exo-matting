"""Score only the withheld frame. All model calls precede target decoding."""

from collections import defaultdict
from statistics import fmean

import numpy as np
from PIL import Image

from ..artifacts import atomic_file
from ..interpolation import fuse_logits, reconstruct_endpoints, selected_logits
from ..metrics import score_mask
from .video import load_label


def _save_mask(path, mask):
    with atomic_file(path) as staged:
        Image.fromarray(mask.astype(np.uint8) * 255).save(staged)


def predictions(
    video, left, right, target, model, config, *, fusion_confidence_only=False, mask_dir=None
):
    """No Relations track, target state, GT or other window's session is accessible here."""
    last = len(video.frames) - 1
    indices = [target]
    a, b = left.foreground, right.foreground
    if not 0 < target < last:
        raise ValueError("Held-out frame must be strictly inside the RGB clip.")
    if not (a.any() or b.any()):
        raise ValueError("Both endpoints are absent.")

    def propagate(session, start, seed, direction):
        if mask_dir is None:
            return selected_logits(session, start, target, seed, indices)
        directory = mask_dir / direction
        directory.mkdir(parents=True, exist_ok=True)

        def save(index, logits):
            if logits.shape != seed.shape or not np.isfinite(logits).all():
                raise ValueError(f"Invalid {direction} logits at frame {video.frames[index].id}")
            _save_mask(
                directory / f"{int(video.frames[index].id)}.png", logits > config.logit_threshold
            )

        return selected_logits(session, start, target, seed, indices, on_intermediate=save)

    with model.open(video) as session:
        forward = propagate(session, 0, a, "forward")
        backward = propagate(session, last, b, "backward")
        original = fuse_logits(video, forward, backward, indices)
        visible_forward = forward if a.any() else None
        visible_backward = backward if b.any() else None
        aware = (
            original
            if a.any() and b.any()
            else fuse_logits(video, visible_forward, visible_backward, indices)
        )
        methods = dict(
            forward=visible_forward,
            backward=visible_backward,
            original=original,
            visibility_aware=aware,
        )
        prompts = []
        outputs = {}
        for name, logits in methods.items():
            prediction = confidence = None
            if logits is not None:
                prediction = logits[0] > config.logit_threshold
                if config.reconstruct and (
                    not fusion_confidence_only or name in ("original", "visibility_aware")
                ):
                    prompt = prediction
                    for previous, score in prompts:
                        if np.array_equal(previous, prompt):
                            confidence = score
                            break
                    else:
                        reconstruction = reconstruct_endpoints(
                            session, len(video.frames), target, prompt, left, right, config
                        )
                        confidence = reconstruction.score.jf
                        prompts.append((prompt, confidence))
            outputs[name] = (prediction, confidence)
    return outputs


def evaluate_window(
    job, video, track, model, config, *, fusion_confidence_only=False, mask_dir=None
):
    states = job["configuration"]
    offset = job["target"] - job["start"]
    if len(video.frames) != job["end"] - job["start"] + 1 or any(
        int(frame.id) != job["start"] + i for i, frame in enumerate(video.frames)
    ):
        raise ValueError("Source frame indices do not match the held-out window.")
    left = load_label(track, job["start"], states[0], video.shape)
    right = load_label(track, job["end"], states[2], video.shape)
    outputs = predictions(
        video,
        left,
        right,
        offset,
        model,
        config,
        fusion_confidence_only=fusion_confidence_only,
        mask_dir=mask_dir,
    )
    reference = load_label(track, job["target"], states[1], video.shape)
    if mask_dir is not None:
        masks = {name: mask for name, (mask, _) in outputs.items() if mask is not None}
        masks["ground_truth"] = reference.foreground
        for name, mask in masks.items():
            _save_mask(mask_dir / f"{job['target']}_{name}.png", mask)
    rows = []
    scores = []
    for name, (mask, confidence) in outputs.items():
        area = None if mask is None else int(mask.sum())
        metrics = dict(j=None, f=None, jf=None)
        if mask is not None and states[1] == "V":
            for previous, score in scores:
                if np.array_equal(previous, mask):
                    metrics = score
                    break
            else:
                metrics = score_mask(
                    mask, reference, boundary_tolerance=config.boundary_tolerance
                ).to_dict()
                scores.append((mask, metrics))
        absent = mask is not None and states[1] == "A"
        rows.append(
            dict(
                **job,
                method=name,
                available=mask is not None,
                forward_available=outputs["forward"][0] is not None,
                backward_available=outputs["backward"][0] is not None,
                start_seconds=video.frames[0].timestamp,
                target_seconds=video.frames[offset].timestamp,
                end_seconds=video.frames[-1].timestamp,
                target_visible=states[1] == "V",
                predicted_visible=None if area is None else area > 0,
                predicted_pixels=area,
                image_pixels=reference.foreground.size,
                false_positive_pixels=area if absent else None,
                false_positive_fraction=area / mask.size if absent else None,
                confidence_jf=confidence,
                **metrics,
            )
        )
    return rows


class Totals:
    """Streaming sufficient statistics for one group, including unavailable rows."""

    def __init__(self):
        self.samples = self.tp = self.fp = self.tn = self.fn = 0
        self.j = self.f = self.pixels = self.fraction = 0.0
        self.hits = [0, 0, 0]

    def add(self, row):
        self.samples += 1
        if not row["available"]:
            return
        positive = row["predicted_pixels"] > 0
        if row["configuration"][1] == "V":
            self.tp += positive
            self.fn += not positive
            self.j += row["j"]
            self.f += row["f"]
            for i, cutoff in enumerate((0.5, 0.75, 0.9)):
                self.hits[i] += row["j"] >= cutoff
        else:
            self.fp += positive
            self.tn += not positive
            self.pixels += row["false_positive_pixels"]
            self.fraction += row["false_positive_fraction"]

    def counts(self):
        visible = self.tp + self.fn
        absent = self.fp + self.tn
        return dict(
            samples=self.samples,
            available=visible + absent,
            unavailable=self.samples - visible - absent,
            visible=visible,
            absent=absent,
            tp=self.tp,
            fp=self.fp,
            tn=self.tn,
            fn=self.fn,
        )

    def metrics(self):
        v, a, p = self.tp + self.fn, self.fp + self.tn, self.tp + self.fp
        return dict(
            j=self.j / v if v else None,
            f=self.f / v if v else None,
            jf=(self.j + self.f) / (2 * v) if v else None,
            **{
                f"iou_ge_{cut}_pct": 100 * n / v if v else None
                for cut, n in zip((50, 75, 90), self.hits)
            },
            false_positive_rate=self.fp / a if a else None,
            false_positive_pixels=self.pixels / a if a else None,
            false_positive_fraction=self.fraction / a if a else None,
            visibility_precision=self.tp / p if p else None,
            visibility_recall=self.tp / v if v else None,
            balanced_accuracy=(self.tp / v + self.tn / a) / 2 if v and a else None,
        )


def aggregate(rows):
    totals = defaultdict(Totals)
    objects = defaultdict(lambda: defaultdict(Totals))
    for row in rows:
        identity = row["take_uid"], row["object"]
        for role in ("overall", row["role"]):
            for configuration in ("all", row["configuration"]):
                key = row["method"], role, configuration
                totals[key].add(row)
                objects[key][identity].add(row)
    for key, group in sorted(totals.items()):
        method, role, configuration = key
        per_object = [o.metrics() for o in objects[key].values()]
        macro = {}
        support = {}
        for metric in group.metrics():
            values = [o[metric] for o in per_object if o[metric] is not None]
            macro[metric] = fmean(values) if values else None
            support[metric + "_objects"] = len(values)
        base = dict(
            method=method, role=role, configuration=configuration, **group.counts(), **support
        )
        yield dict(**base, average="frame", **group.metrics())
        yield dict(**base, average="object", **macro)
