# Mask propagation and evaluation

The implementation adapts the dense annotation procedure in
[EPIC-KITCHENS VISOR, §3.4 and Appendix G](https://arxiv.org/html/2209.13064)
to [SAM 2](https://github.com/facebookresearch/sam2). It runs two independent
directional passes between annotated anchors, fuses logits, and optionally
reconstructs both endpoints from the predicted midpoint mask.

## DAVIS examples

```bash
eem validate configs/experiments/davis.yaml
eem run configs/experiments/davis.yaml --resume
eem run configs/experiments/davis_all.yaml --resume
```

The example selects object 1 in the DAVIS sequence `bmx-trees`, with masks
at frame indices 0 and 72. Frames 1–71 are withheld from inference and used only
for evaluation afterward. `dataset.split` is set to `"all"`, allowing sequences
from both the official train and validation lists for propagation evaluation.
You can still select `"train"` or `"val"` to restrict the available sequences.
This pipeline performs inference and evaluation without training the model.
The single-clip example uses SAM 2.1 Tiny. The batch example runs
SAM 2.1 Large on the validation split with an anchor stride of 24 frames.

## Multiple videos and objects

Both selectors accept a single item, an array, or the string `"all"`.

| Setting | Single item | Explicit selection | All |
| --- | --- | --- | --- |
| `sequence` | `"bear"` | `["bear", "bike-packing"]` | `"all"` videos in the configured dataset/split |
| `object_id` | `1` | `[1, 2, 3]` | `"all"` annotated objects in each selected video |

For a smaller batch, set these fields under `settings` in a copy of
`davis_all.yaml` and choose a new `run_id`.

```yaml
sequence: [bear, bike-packing]
object_id: all
anchor_stride: 24
```

`object_id: all` is resolved separately for each video. It enumerates the
union of positive instance IDs in that video's available annotations, excluding
background and the adapter's void label. This includes objects absent from the
first frame and supports nonconsecutive IDs. Enumeration reads annotations to
identify evaluation targets. SAM 2 receives only anchor masks as prompts. For sparse datasets, only IDs present in the available labels
can be enumerated. Explicit object lists request those same IDs in every selected
video. IDs missing from all of a video's annotations are configuration errors.

The runner validates every selected pair before inference and records
`empty_anchor_indices` and `void_anchors` for each object.

SAM 2 is loaded once for the whole batch. Every object is propagated independently,
with the same fresh tracking state used by single-object runs. Explicit lists
retain their supplied order. `"all"` uses the adapter's sequence order and sorted
object IDs. Any inference failure stops the batch, preserves completed results,
and records the failure in `batch.json`.

An array of any length or `"all"` selects the batch layout shown below.

```text
outputs/davis_propagation/val_large/predictions/
  batch.json                     selected pairs, per-pair status/output paths, batch timings
  bear/
    object_1/
      summary.json               this object's J, F, J&F, and coverage
      frame_scores.csv
      ...
  bike-packing/
    object_1/...
    object_2/...
```

Special characters in sequence directory names are percent-encoded.
A single sequence name and integer object ID store the results directly
under `predictions/`.

## Experimental settings

See `configs/experiments/davis.yaml`, `configs/models/` and
`configs/methods/bidirectional.yaml` for the example values.

| Setting | Meaning |
| --- | --- |
| `dataset` | Dataset adapter, split, resolution and timebase. DAVIS uses 24 FPS. |
| `anchors` | Zero-based frame positions. Alternatively use `anchor_stride`. The last anchor is never added implicitly. The runner reports uncovered frames and does not extrapolate. |
| `model` | SAM 2 config, checkpoint, device, arithmetic precision, postprocessing and offloading. No automatic CPU or precision fallback. |
| `model.cache_image_features` | Reuse RGB encoder outputs across the four passes of a clip. This increases GPU memory usage. Prompt, mask-memory and tracking state reset on every pass. |
| `interpolation.logit_threshold` | Apply a strict foreground cutoff after logit fusion. The example uses logits greater than zero. |
| `interpolation.allow_empty_anchors` | When true, use all-zero masks as prompts for labeled absence. When false, reject empty anchors. |
| `interpolation.visibility_aware` | Defaults to false for original timestamp-weighted logit fusion. Enable to omit directions with empty seeds and skip intervals with two absent anchors. |
| `interpolation.anchor_void_policy` | `background` treats void pixels as background in the prompt. Scoring still excludes void. `error` rejects anchors containing void pixels. |
| `interpolation.reconstruct` | Enable midpoint-to-endpoint reconstruction passes. |
| `interpolation.acceptance_threshold` | `null` disables filtering. A cutoff in [0, 1] retains an interval when its reconstruction J&F strictly exceeds the cutoff. |
| `interpolation.boundary_tolerance` | The example passes 0.008 of the image diagonal to the official DAVIS boundary F-measure. |
| `evaluate` | Dense evaluation requires a reference mask at every intermediate frame. Use `false` for sparse generation. |
| `artifacts.logit_storage` | `uncompressed` and `compressed` retain lossless float32 arrays. `none` omits the archive while keeping masks and scores. |
| `seed` | Seeds Python, NumPy and PyTorch. Results can still vary across hardware. |

## Fusion and reconstruction

For timestamps `t_a <= t <= t_b`, the runner uses a weighted average of
the two directional logits.

```text
z(t) = (t_b - t)/(t_b - t_a) * z_forward(t)
     + (t - t_a)/(t_b - t_a) * z_backward(t)
```

The midpoint index is `(frame_count - 1) // 2`.
For frames 0–24 it is frame 12. Both reconstruction passes use only this
predicted binary mask as their seed, with fresh tracking state. Their endpoint
J and F scores are averaged equally. Known foreground at the original anchors is
preserved in the exported masks, with void pixels zeroed under the background
prompting policy. The optional logit archive preserves model outputs at those frames.

Empty anchors are permitted only when `allow_empty_anchors` is explicitly enabled.
Anchors containing void pixels use the explicit `anchor_void_policy`. An empty
*predicted midpoint* is always reconstructed and scored.

This is a **VISOR-inspired adaptation** with SAM 2 replacing
STM and its memory policy. Timestamp weighting supports nonuniform frame spacing
and coincides with index weighting on uniformly sampled video. The implementation
currently processes one object at a time and leaves overlapping masks separate. Its reconstruction passes use normal SAM 2 propagation,
whereas VISOR reports using one STM memory frame for endpoint reconstruction.
The configured anchors determine interval lengths. The runner omits the
VISOR five-second gap cap.

## Runtime and profiling

Each interval reports propagation, reconstruction, artifact saving and
evaluation time. `timings.json` also records model loading and total run time.

With reconstruction enabled, a 25-frame interval emits 25 + 25 + 13 + 13 masks
across four passes. Its cost is roughly three forward passes, plus I/O and scoring.
The propagation examples use float32. CUDA bfloat16 changes arithmetic and
can change the resulting masks and scores.

An earlier local profile on an RTX 3090 used `bike-packing`, object 1,
anchors 0/24/48, SAM 2.1 Tiny and float32. The recorded time fell from
52.5 to 22.4 seconds after enabling RGB feature caching, uncompressed
logit storage and faster preview encoding. Artifact saving fell from
23.1 to 0.9 seconds. Both runs produced identical logits, masks,
reconstruction scores and per-frame J/F scores. These historical timings
included three previews and describe only that demo.

## Shared dataset interface

The interpolation code consumes a `Video` containing only RGB frame paths and
timestamps, plus the two binary anchor masks. The model never receives annotation
paths or withheld labels.

```text
datasets/             model-independent inputs
  base.py             Video, Frame, ObjectMask, AnnotatedSequence, VideoDataset
  davis.py            original DAVIS 2017 indexed PNG annotations
  egoexo.py           frame-aligned RGB and Relations mask extraction
  paired_tracks.py    shared object and camera selection
  manifest.py         arbitrary image layouts with sparse/dense indexed masks
models/
  base.py             propagation model/session protocols
  sam2.py             official SAM 2 API adapter with per-pass state resets
  sam2_cached.py      optional clip-scoped cache of RGB encoder outputs
interpolation.py      bidirectional fusion and reconstruction
metrics.py            validated wrappers around official DAVIS metrics
experiment.py         config-driven orchestration and withheld-frame evaluation
artifacts.py          masks, logits, scores, provenance, and previews
```

A generic manifest is useful when a dataset has already been decoded to indexed
mask images. List **every RGB frame** in temporal order.

```json
{
  "sequences": {
    "take_001_ego": {
      "void_label": 255,
      "frames": [
        {"id": "00000", "image": "rgb/00000.jpg", "timestamp": 0.0,
         "annotation": "labels/00000.png"},
        {"id": "00001", "image": "rgb/00001.jpg", "timestamp": 0.0416666667},
        {"id": "00002", "image": "rgb/00002.jpg", "timestamp": 0.0833333333,
         "annotation": "labels/00002.png"}
      ]
    }
  }
}
```

Paths in a manifest are relative to that manifest. Missing `annotation` means
**unknown**. An existing all-zero annotation means **annotated absence**. Mask
images contain integer instance IDs, zero for background, and an optional void
label. Palette PNGs are read as IDs, never converted to RGB or grayscale.
The adapter also accepts PNG RGB inputs. SAM 2 reads temporary numeric symlinks
through Pillow without recompressing the originals.

For a manifest dataset, configure `settings.dataset` in YAML.

```yaml
dataset: {type: manifest, path: ../my_data/manifest.json}
```

Set `sequence`, `object_id`, and `anchors` for that dataset, and `evaluate: false`
when intermediate ground truth is unavailable. For a dataset with a different
annotation format, add an adapter returning the shared representation.

## Saved results

Each object and sequence has the following files under its prediction directory.

```text
run.json                         config, frame identities, checkpoint hash, run status
environment.json                 package versions, SAM 2 revision, code hashes, backend settings
timings.json                     per-interval and overall execution timings
frame_scores.csv                 per-frame forward/backward/fused J, F, J&F (if evaluate=true)
summary.json                     frame means, interval decisions, and coverage
interval_000000_000024/
  checkpoint.json                committed artifact hashes and interval scores
  interval.json                  source-frame mapping, reconstruction scores, acceptance flag
  logits.npz                     optional float32 forward/backward/fused arrays of shape [T, H, W]
  masks/000000.png               binary masks, 0 background / 255 foreground, local indices
  ...
  reconstructed_left.png
  reconstructed_right.png
  preview.jpg                    original and mask-overlay views at first/middle/last frames
```

Only intermediate frames contribute to evaluation. Scores use [0, 1], and the
summary reports the **frame mean for the selected single object and sequence**. Ground-truth void pixels are excluded by the official
metric functions. Coverage counts intermediate frames retained by interval decisions.

Rejected candidates are marked `accepted: false` for auditing. Downstream
dataset construction must honor that flag. They are never replaced with
background masks. With filtering disabled, `accepted` is `null` and coverage is 1.

The copied DAVIS metric source is pinned and its BSD license is preserved under
`src/ego_exo_matting/vendor/`. A dry run and core dataset/interpolation tests do not
require SAM 2 or model weights. Tests that exercise the torch adapter/runner require
PyTorch and are skipped if it is unavailable.

## Score reports

```bash
run=outputs/davis_propagation/val_large
eem evaluate "$run"
eem evaluate "$run" --retained-only
eem evaluate "$run" --acceptance-threshold 0.85
```

The last command illustrates a user-supplied cutoff. The example configs
leave filtering disabled. The evaluator reads saved scores without loading
the dataset or models. Each report includes J, F and J&F for forward,
backward and fused predictions.

- `object_mean` gives each video/object pair’s frame mean equal weight.
- `frame_mean` gives each scored object/frame observation equal weight.
  Objects evaluated on more frames have greater weight.

The default includes all evaluated intermediate predictions. Manual anchors and
uncovered tails remain excluded. This protocol measures interpolation accuracy. Coverage reports how many object/frame observations
were retained by the configured reconstruction filtering.

The default reports are `evaluation/summary.json` and
`evaluation/object_scores.csv`. Each CSV row covers one video, object
and method. `--retained-only` creates `retained.json` and
`object_scores_retained.csv`. Objects with no retained frames have
empty CSV scores and null JSON scores.

The threshold example reads each interval's cached endpoint reconstruction
scores and accepts its intermediate masks when the **mean endpoint
reconstruction J&F is strictly greater than 0.85**. It then recomputes performance
on the retained subset using the saved
`frame_scores.csv` values. The intermediate DAVIS accuracy scores are used only
for evaluation. Reconstruction scores determine which intervals pass. All three
prediction methods are evaluated on the same retained intervals.

`--acceptance-threshold` implies retained-only evaluation and replaces the saved
acceptance decisions for this report, so previously rejected candidates can be
reconsidered. `--retained-only` alone continues to use the original decisions.
The JSON report includes unfiltered and filtered aggregates, mask coverage, interval
coverage, and how many objects retain scored frames. Averages over retained
objects exclude objects with zero retained frames, while those objects remain
listed explicitly with null scores. Mask coverage and interval coverage can
differ when interval lengths vary.

The cutoff above writes separate `threshold_0.85.json`,
`object_scores_threshold_0.85.csv`, and `interval_decisions_threshold_0.85.csv`
files under `evaluation/`. The interval CSV records each object's interval,
reconstruction score, cutoff, and new acceptance decision. Existing predictions,
source statistics, saved acceptance flags, and unfiltered reports are unchanged.
Missing reconstruction scores or incomplete per-frame statistics cause an error.
