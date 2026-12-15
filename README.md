# ego-exo-matting

Sparse-to-dense object mask propagation and mask-guided alpha matting experiments
for ego-exo matting research. The propagation stage generates segmentation
pseudo-labels; the matting stage predicts and evaluates soft alpha mattes.

## Common experiment commands

Use [the experiment guide](docs/experiments.md) for new runs, cluster paths,
SLURM submission, resuming, evaluation and rendering. The editable install below
provides `eem`. The same commands work with `python -m ego_exo_matting`.

```bash
source .venv/bin/activate
eem validate configs/experiments/davis.yaml
eem run configs/experiments/davis.yaml --resume
run=outputs/davis_propagation/bmx-trees
eem status "$run"
eem evaluate "$run"
eem render "$run" --panels rgb gt_overlay overlay
```

The example requires DAVIS and the SAM 2.1 Large checkpoint. The other YAML
experiments cover DAVIS validation, Ego-Exo4D and paired VideoMatte matting.
For [Ego-Exo4D subsets](docs/experiments.md#select-ego-exo4d-takes), preview matching object tracks with
`eem validate configs/experiments/egoexo.yaml --metadata-only`.
See [the matting guide](docs/matting.md) for the paired protocol and metric definitions.
The JSON commands below describe the older individual runners and their output layouts.

The implementation adapts the dense annotation procedure in
[EPIC-KITCHENS VISOR, §3.4 and Appendix G](https://arxiv.org/html/2209.13064)
to [SAM 2](https://github.com/facebookresearch/sam2). It runs two independent
directional passes between annotated anchors, fuses logits, and optionally
reconstructs both endpoints from the predicted midpoint mask.

## Install

Python 3.10+ is supported; the local integration check used Python 3.12,
PyTorch 2.5.1, torchvision 0.20.1, CUDA, and an RTX 3090.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e '.[dev]' torch==2.5.1 torchvision==0.20.1
SAM2_BUILD_CUDA=0 uv pip install --no-build-isolation -e '.[sam2]'
```

The SAM 2 optional dependency pins the upstream Git revision. `SAM2_BUILD_CUDA=0`
omits the optional hole-filling extension and is compatible with the example's
explicit `postprocessing: false` setting. To experiment with official SAM 2
postprocessing, install its CUDA extension using the
[upstream installation instructions](https://github.com/facebookresearch/sam2/blob/main/INSTALL.md)
and set `postprocessing: true`. The wrapper fails if required postprocessing
cannot be provided, rather than silently accepting a missing extension.

`requirements-lock.txt` records the installed Linux/CUDA integration environment.
It excludes this editable project; install the project with `uv pip install --no-deps -e .`
after installing that lock file. Other platforms may need different PyTorch wheels.

The DAVIS and Ego-Exo4D YAML examples expect `checkpoints/sam2.1_hiera_large.pt`.
For VideoMatte propagation, download SAM 2.1 Tiny.

```bash
mkdir -p checkpoints
curl --fail --location \
  --output checkpoints/sam2.1_hiera_tiny.pt \
  https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt
```

The tiny checkpoint is an example for checking the implementation, not a selected
thesis baseline. The config accepts other matching SAM 2 checkpoint/config pairs.

## First DAVIS run

The dataset is expected at `datasets/DAVIS`, with the original `JPEGImages`,
`Annotations`, and `ImageSets` directories. Source annotations are never changed.
Dataset download: [DAVIS 2017 train/val 480p](https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip).

Validate the data and requested anchors without loading SAM 2:

```bash
python -m ego_exo_matting --config configs/davis_sam2.json --dry-run
```

Run the experiment:

```bash
python -m ego_exo_matting --config configs/davis_sam2.json
```

The example selects object 1 in the DAVIS sequence `bmx-trees`, with masks
at frame indices 0 and 72. Frames 1–71 are withheld from inference and used only
for evaluation afterward. `dataset.split` is set to `"all"`, allowing sequences
from both the official train and validation lists for propagation evaluation.
You can still select `"train"` or `"val"` to restrict the available sequences.
This pipeline performs inference and evaluation without training the model.
Paths in experiment configs are relative to the config
file, so the command can also be run from another working directory.

Use a fresh `output_dir` for each run, or pass `--overwrite` to replace the entire
configured output directory, including old results and previews. This also applies
to batch output directories. `--dry-run` only validates the run.

## Multiple videos and objects

Both selectors accept a single item, an array, or the string `"all"`:

| Setting | Single item | Explicit selection | All |
| --- | --- | --- | --- |
| `sequence` | `"bear"` | `["bear", "bike-packing"]` | `"all"` videos in the configured dataset/split |
| `object_id` | `1` | `[1, 2, 3]` | `"all"` annotated objects in each selected video |

For example, replace `anchors` with `anchor_stride` and set:

```json
"sequence": ["bear", "bike-packing"],
"object_id": "all",
"anchor_stride": 24
```

The batch example, `configs/davis_sam2_all.json`, selects all videos in its
configured DAVIS split and all annotated objects, with regular 24-frame anchors.
Use `dataset.split: "val"` for validation or `"all"` for the train/val union:

```bash
.venv/bin/python -m ego_exo_matting --config configs/davis_sam2_all.json --dry-run
.venv/bin/python -m ego_exo_matting --config configs/davis_sam2_all.json
```

`"object_id": "all"` is resolved separately for each video. It enumerates the
union of positive instance IDs in that video's available annotations, excluding
background and the adapter's void label. This includes objects absent from the
first frame and supports nonconsecutive IDs. Enumeration reads annotations to
identify evaluation targets; withheld intermediate masks are never passed to
SAM 2 as prompts. For sparse datasets, only IDs present in the available labels
can be enumerated. Explicit object lists request those same IDs in every selected
video; IDs missing from all of a video's annotations are configuration errors.

Every selected video/object pair is validated before inference. Both example
configs explicitly set `interpolation.allow_empty_anchors: true`: an absent
object's all-zero anchor mask is passed to SAM 2 normally, and the interval is
included in evaluation, even when both endpoint masks are empty. The normal
forward/backward passes determine predictions during appearance or reappearance.
`empty_anchor_indices` in each run's metadata records annotated absence. Setting
the flag to `false` restores the previous error on empty anchors; older configs
omitting it keep that behavior. Both examples also set
`interpolation.anchor_void_policy: "background"`: void pixels are zero in the
binary anchor prompt and remain excluded from intermediate and reconstruction
evaluation. `void_anchors` records the affected frame indices and pixel counts.
`"error"` is the default when this policy is omitted. No samples are silently skipped.

SAM 2 is loaded once for the whole batch. Every object is propagated independently,
with the same fresh tracking state used by single-object runs. Explicit lists
retain their supplied order; `"all"` uses the adapter's sequence order and sorted
object IDs. Any inference failure stops the batch, preserves completed results,
and records the failure in `batch.json`.

Using either an array (even one item) or `"all"` creates this layout:

```text
outputs/davis_all_run/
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

Special characters in sequence directory names are percent-encoded. A single
sequence name and integer object ID keep the original output layout. Each
object has its own metrics; the batch does not introduce a new cross-object or
cross-video averaging convention. The visual demo still selects one video/object
using `SEQUENCE` and `OBJECT_ID` at the top of `demo_video.py`.

## Try one video visually

Edit the settings at the top of `demo_video.py`, then run:

```bash
.venv/bin/python demo_video.py
```

The demo loads one sequence/object using the same dataset interface and SAM 2
settings as the experiment config. `SEQUENCE` and `OBJECT_ID` choose the target,
with anchors every 24 frames. Change `ANCHORS` to `[0, 24]` for a quicker one-second
test. The split and other experimental settings remain in `CONFIG`.

Each invocation creates a fresh `outputs/demo_...` directory, runs interpolation,
and exports these H.264 MP4 files under its `videos/` directory:

- `original.mp4`: RGB video without mask overlays.
- `interpolated.mp4`: RGB with generated object masks overlaid in red.
- `comparison.mp4`: three synchronized columns: original RGB, original DAVIS
  ground-truth mask overlay, and generated mask overlay. Manual anchors are
  labeled separately from intermediate predictions. Rejected candidates are
  labeled when acceptance filtering is configured.

Open the printed paths in your video player. `ffmpeg` with `libx264` is required
for export. Inference and evaluation finish before ground truth is read for
the comparison, so visualization does not feed withheld masks into the model.
Overlay opacity affects display only; original masks and scores remain unchanged.
The demo explicitly uses the `veryfast` x264 encoder preset for previews. Change
`ENCODER_PRESET` in the script to trade encoding time against MP4 file size;
this setting does not affect the saved masks, logits, or J/F scores.

All three videos contain the same anchored portion of the sequence, with shared
anchors rendered once. For the 82-frame `bear` sequence, regular 1 fps anchors
cover frames 0–72, yielding 73 rendered frames. Frames 73–81 are explicitly
reported as uncovered. There is no implicit final anchor or extrapolation.
`videos.json` records exactly which source frames were rendered. Playback FPS
must match uniform source timestamps; this exporter does not silently resample.

## Render saved propagation masks

```bash
.venv/bin/python scripts/render_masks.py outputs/davis_bmx-trees
.venv/bin/python scripts/render_masks.py outputs/davis_bmx-trees --masks-only
```

Pass the completed folder containing `run.json`, `summary.json`, and the saved
intervals. For batch results, pass one or more individual object folders. The
script reads the RGB images listed in `run.json` and writes `mask_overlay.mp4`
beside the run metadata.
Use `--masks-only` to write `masks.mp4` with white foreground on black using the
saved PNGs alone. Both modes use the saved timestamps and require uniform frame
spacing and FFmpeg with `libx264`. The previews include saved masks from rejected
intervals for inspection. Use `--overwrite` to replace the selected preview MP4.

For a completed DAVIS run, `--compare` writes `comparison.mp4` with ground truth
on the left and the saved masks on the right, both overlaid on RGB. Combine it
with `--masks-only` (also `--only-masks`) to write `masks_comparison.mp4`. The
comparison selects the run's object ID and displays DAVIS void pixels in gray.

For a three-panel comparison that also shows the original RGB, call
`export_comparison_videos` in `ego_exo_matting.video`, passing its
`AnnotatedSequence`, `run_dir`, a fresh `output_dir`, and `fps`.

## Experimental settings

Every setting affecting this implementation is visible in `configs/davis_sam2.json`:

- `dataset`: adapter, split (`"train"`, `"val"`, or `"all"` for their union),
  resolution, and timebase. DAVIS is explicitly set to 24 fps.
- `sequence`: one sequence name, a nonempty array of unique names, or `"all"`
  for the configured dataset/split.
- `object_id`: one positive integer, a nonempty array of unique positive IDs,
  or `"all"` for every annotated object in each selected video.
- `anchors`: zero-based frame positions. Alternatively, replace it with
  `"anchor_stride": 24` to use positions 0, 24, 48, … throughout the sequence.
  There is no implicit final anchor or extrapolation; uncovered frame indices
  are listed in the run metadata and dry-run output.
- `model`: explicit SAM 2 config, checkpoint, device, arithmetic precision,
  postprocessing, and memory offloading. Precision can be `float32` or CUDA
  `bfloat16`. There is no automatic CPU or precision fallback.
- `model.cache_image_features`: reuse each frame's RGB encoder outputs across
  the four passes of a clip. Enabled in the example config; uses more GPU memory.
  Prompt, mask-memory, and tracking state are still reset before every pass.
  `false` uses the upstream one-frame feature cache. The default for an older
  config omitting this field remains `false`.
- `logit_threshold`: the strict foreground cutoff; the example uses the official
  SAM 2 convention of logits > 0. Fusion always happens before thresholding.
- `allow_empty_anchors`: the examples explicitly set `true`, passing absent-object
  masks to normal propagation and keeping those intervals in evaluation. `false`
  (the default when omitted) rejects empty anchors.
- `anchor_void_policy`: `"background"` in the examples treats void pixels as
  background in binary anchor prompts, while evaluation still ignores void.
  `"error"` (the default when omitted) rejects anchors containing void pixels.
- `reconstruct`: whether to run midpoint-to-endpoint reconstruction passes.
- `acceptance_threshold`: `null` computes scores without filtering. A numeric
  value in [0, 1] retains an object–interval only when reconstruction J&F is
  **strictly greater** than the cutoff. VISOR's main text uses 0.85; choose and
  validate a cutoff for your adaptation before using it to construct a dataset.
- `boundary_tolerance`: explicitly passed to official DAVIS boundary F-measure;
  the example uses its standard 0.008 fraction of the image diagonal.
- `evaluate`: `true` requires dense intermediate reference masks. Set it to
  `false` for generation from a genuinely sparse dataset.
- `artifacts.logit_storage`: `"uncompressed"` (default) saves lossless float32
  `logits.npz` quickly. `"compressed"` retains the previous ZIP-compressed format,
  trading substantial CPU time for smaller files. `"none"` explicitly omits the
  archive while still saving masks and scores. This setting does not change inference.
- `seed`: seeds Python, NumPy, and PyTorch. Backend numerical settings are
  recorded; this is not a guarantee of identical results across hardware.

For timestamps t_a <= t <= t_b, fused logits are:

```text
z(t) = (t_b - t)/(t_b - t_a) * z_forward(t)
     + (t - t_a)/(t_b - t_a) * z_backward(t)
```

The midpoint is the lower central frame by index: `(frame_count - 1) // 2`.
For frames 0–24 it is frame 12. Both reconstruction passes use only this
predicted binary mask as their seed, with fresh tracking state. Their endpoint
J and F scores are averaged equally. Known foreground at the original anchors is
preserved in the exported masks, with void pixels zeroed under the background
prompting policy; raw model logits at those frames are retained separately.

Empty anchors are permitted only when `allow_empty_anchors` is explicitly enabled.
Anchors containing void pixels use the explicit `anchor_void_policy`. An empty
*predicted midpoint* is always reconstructed and scored.

This is a **VISOR-inspired adaptation**, not an exact reproduction: SAM 2 replaces
STM and its memory policy. Timestamp weighting supports nonuniform frame spacing;
it coincides with index weighting on uniformly sampled video. The implementation
currently processes one object at a time; it does not add rules for merging
overlapping object masks. Its reconstruction passes use normal SAM 2 propagation,
whereas VISOR reports using one STM memory frame for endpoint reconstruction.
There is no automatic VISOR 5-second gap cap; the configured anchors determine
which intervals run.

## Runtime and profiling

Each interval reports propagation/reconstruction, artifact saving, and evaluation
time in the terminal. `timings.json` saves the same measurements, plus model
loading and total run time. `videos/videos.json` records video export time.
Propagation timing includes frame loading and both reconstruction passes.

A local cProfile check on the RTX 3090, using `bike-packing`, object 1, anchors
0/24/48, SAM 2.1 tiny, and float32, measured 52.5 seconds before the performance
changes and 22.4 seconds afterward, including the three preview videos. Artifact
saving, including logits, fell from 23.1 seconds to 0.9 seconds. All forward/backward/fused logits,
predicted masks, reconstruction scores, and per-frame J/F scores matched exactly
between those two runs. These are measurements of one short demo on this machine.

The enabled optimizations are RGB feature caching, uncompressed lossless logit
archives, and faster preview encoding. Resolution, checkpoint, arithmetic precision,
four tracking passes, and evaluation metrics are unchanged. More GPU memory and
disk space are used in exchange for less recomputation and CPU compression.

With reconstruction enabled, a 25-frame interval emits 25 + 25 + 13 + 13 masks
across four passes. Its cost is roughly three forward passes, plus I/O and scoring.
The example keeps float32. Existing `model.precision: "bfloat16"` is an additional
speed option, but changes arithmetic and can change masks/scores; it is not enabled
by these optimizations. Compiling a model also adds startup cost, so compilation
is not enabled automatically for short demos.

## Shared dataset interface

The interpolation code consumes a `Video` containing only RGB frame paths and
timestamps, plus the two binary anchor masks. The model never receives annotation
paths or withheld labels.

```text
datasets/             model-independent inputs
  base.py             Video, Frame, ObjectMask, AnnotatedSequence, VideoDataset
  davis.py            original DAVIS 2017 indexed PNG annotations
  manifest.py         arbitrary image layouts with sparse/dense indexed masks
models/
  base.py             propagation model/session protocols
  sam2.py             official SAM 2 API adapter; resets state for every pass
  sam2_cached.py      optional clip-scoped cache of RGB encoder outputs
interpolation.py      bidirectional fusion and reconstruction
metrics.py            validated wrappers around official DAVIS metrics
experiment.py         config-driven orchestration and withheld-frame evaluation
artifacts.py          masks, logits, scores, provenance, and previews
```

A generic manifest is useful when a dataset has already been decoded to indexed
mask images. It has this structure, with **every RGB frame** listed in temporal order:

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
The adapter also accepts PNG RGB inputs; SAM 2 reads temporary numeric symlinks
through Pillow without recompressing the originals.

Use the manifest through the same experiment config:

```json
"dataset": {"type": "manifest", "path": "../my_data/manifest.json"}
```

Set `sequence`, `object_id`, and `anchors` for that dataset, and `evaluate: false`
when intermediate ground truth is unavailable. For a dataset with a different
annotation format, add an adapter returning the shared representation; the
propagation and interpolation modules stay unchanged.

## Run on one Ego-Exo4D take

The wrapper uses the [official Relations mask decoder](https://github.com/facebookresearch/Ego4d/blob/main/ego4d/research/util/masks.py)
and the frame-aligned MP4s referenced by `takes.json`. It runs the same
bidirectional SAM 2 propagation and weighted fusion as the DAVIS experiment,
independently for each selected camera. Install the optional dependencies into
the existing project environment and list the annotated tracks:

```bash
uv pip install --python .venv/bin/python -e '.[egoexo]'
.venv/bin/python scripts/propagate_egoexo.py --take uniandes_basketball_004_17 --list-tracks
```

Run one interval on the annotated ego and exo cameras:

```bash
.venv/bin/python scripts/propagate_egoexo.py \
  --take uniandes_basketball_004_17 --object basketball \
  --camera aria01_214-1 cam04 --frames 30 60 \
  --output-dir outputs/egoexo_basketball
```

The default dataset root is `datasets/egoexo` and the default annotations are
`annotations/relations_train.json` under that root. Override them with `--root`
and `--annotations`. `--frames` uses original frame numbers, with both endpoints
included. Omitting it uses each camera's annotated span. Anchors come from
`annotated_frames`. An annotated frame with no visible mask becomes an empty
anchor. Generation runs with dense evaluation disabled.

Each camera gets a `source.json` and the usual propagation artifacts under
`run/`. Extracted RGB frames use fast lossless PNG compression and are temporary.
The script reports frame preparation progress and elapsed time before SAM 2
starts. Logit archives are off by default to save disk space. Add
`--logit-storage compressed` to keep the forward, backward, and fused logits.

Add `--overwrite` to replace an existing `--output-dir` and all of its contents,
including any rendered videos in that directory.

Render the saved masks over the original camera videos with FFmpeg installed:

```bash
.venv/bin/python scripts/render_egoexo_masks.py \
  outputs/egoexo_basketball/aria01_214-1 outputs/egoexo_basketball/cam04
```

The script writes `mask_overlay.mp4` in each camera folder and uses the source
frame numbers and frame rate for the covered span. Use `--masks-only` to write
`masks.mp4` with white foreground on black. Both modes use the saved binary
PNGs directly.

## Saved results

Each object/sequence run writes:

```text
run.json                         config, frame identities, checkpoint hash, run status
environment.json                 package versions, SAM 2 revision, code hashes, backend settings
timings.json                     per-interval and overall execution timings
frame_scores.csv                 per-frame forward/backward/fused J, F, J&F (if evaluate=true)
summary.json                     frame means, interval decisions, and coverage
interval_000000_000024/
  interval.json                  source-frame mapping, reconstruction scores, acceptance flag
  logits.npz                     optional float32 forward/backward/fused arrays; shape [T, H, W]
  masks/000000.png               binary masks, 0 background / 255 foreground; local indices
  ...
  reconstructed_left.png
  reconstructed_right.png
  preview.jpg                    original and mask-overlay views at first/middle/last frames
```

Only intermediate frames contribute to evaluation. Scores use [0, 1], and the
summary is a **frame mean for the selected single object/sequence**, not a full
DAVIS leaderboard result. Ground-truth void pixels are excluded by the official
metric functions. Coverage counts intermediate frames retained by interval decisions.

Rejected candidates and their logits are kept for auditing, marked `accepted: false`;
downstream dataset construction must honor that flag. They are never replaced with
background masks. With filtering disabled, `accepted` is `null` and coverage is 1.

The copied DAVIS metric source is pinned and its BSD license is preserved under
`src/ego_exo_matting/vendor/`. A dry run and core dataset/interpolation tests do not
require SAM 2 or model weights. Tests that exercise the torch adapter/runner require
PyTorch and are skipped if it is unavailable.

## Summarize experiment scores

After a batch finishes, run:

```bash
.venv/bin/python evaluate_scores.py outputs/davis_all_run
```

The script reads the saved per-object `summary.json` files and prints J, F,
and J&F for forward, backward, and fused predictions. It runs without loading
SAM 2, the dataset, videos, or logits. It reports both averaging conventions:

- `object_mean`: each video/object pair's frame mean receives equal weight.
- `frame_mean`: each scored object/frame observation receives equal weight;
  objects evaluated on more frames have greater weight.

The default includes all evaluated intermediate predictions. Manual anchors and
uncovered tails remain excluded, so these are interpolation scores rather than
full DAVIS leaderboard results. Coverage reports how many object/frame observations
were retained by the configured reconstruction filtering.

Results are saved to `score_report/score_summary.json` and
`score_report/object_scores.csv` inside the supplied run directory. The CSV has
one row per video/object/method. Saved scores use [0, 1]; terminal scores use
percentages. Repeating the command regenerates these reports without modifying
the experiment outputs. `--output-dir PATH` changes the report destination.

To summarize only retained intervals:

```bash
.venv/bin/python evaluate_scores.py outputs/davis_all_run --retained-only
```

These reports use the `_retained` filename suffix. Objects with no retained
frames remain listed with empty CSV scores/null JSON scores; the number of objects
with scores and overall coverage are reported explicitly. Incomplete runs,
missing metrics, and duplicate object identities raise errors. A single-object
run directory is also accepted instead of a batch directory.
The console lists fully rejected objects and objects with some rejected intervals
by sequence name and object ID, with each object's retained intermediate-mask count.

To apply a new reconstruction cutoff to an existing run, without rerunning SAM 2:

```bash
.venv/bin/python evaluate_scores.py outputs/davis_all_run --acceptance-threshold 0.85
```

This reads each interval's cached endpoint reconstruction scores and accepts its
intermediate masks when the **mean endpoint reconstruction J&F is strictly greater
than 0.85**. It then recomputes performance on the retained subset using the saved
`frame_scores.csv` values. The intermediate DAVIS accuracy scores are used only
for evaluation; reconstruction scores determine which intervals pass. All three
prediction methods are evaluated on the same retained intervals.

`--acceptance-threshold` implies retained-only evaluation and replaces the saved
acceptance decisions for this report, so previously rejected candidates can be
reconsidered. `--retained-only` alone continues to use the original decisions.
The new report prints unfiltered and filtered aggregates, mask coverage, interval
coverage, and how many objects retain scored frames. Averages over retained
objects exclude objects with zero retained frames, while those objects remain
listed explicitly with null scores. Mask coverage and interval coverage can
differ when interval lengths vary.

The cutoff above writes separate `score_summary_threshold_0p85.json`,
`object_scores_threshold_0p85.csv`, and `interval_decisions_threshold_0p85.csv`
files under `score_report/`. The interval CSV records each object's interval,
reconstruction score, cutoff, and new acceptance decision. Existing predictions,
source statistics, saved acceptance flags, and unfiltered reports are unchanged.
Missing reconstruction scores or incomplete per-frame statistics cause an error;
this command never launches inference as a fallback.

## Checks

```bash
pytest -q
ruff check src tests
```
