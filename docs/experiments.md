# Running and inspecting experiments

Install the project as described in the [README](../README.md). If the project
was already installed before the CLI was added, refresh the editable install
with `uv pip install --no-deps -e .` in the active environment. Install PyYAML
if missing. Use `eem` or `python -m ego_exo_matting` from that environment.

## Choose a configuration

| File in `configs/experiments/` | Selection | Local run directory |
| --- | --- | --- |
| `davis.yaml` | bmx-trees, object 1, frames 0 and 72 | `outputs/davis_propagation/bmx-trees` |
| `davis_all.yaml` | All DAVIS validation objects, stride 24 | `outputs/davis_propagation/val_large` |
| `egoexo.yaml` | Basketball, two cameras, frames 30 to 60 | `outputs/egoexo_propagation/basketball` |
| `videomatte.yaml` | Both VideoMatte partitions, dense and propagated guidance | `outputs/videomatte_matting/paired_tiny` |

These example settings leave thesis baseline selection open. DAVIS and Ego-Exo4D use
the SAM 2.1 Large weights. The paired experiment uses SAM 2.1 Tiny and
SAM2Matting Tiny. Model files list the exact checkpoint names. Follow the
[installation notes](../README.md#install) and [matting setup](matting.md#run)
for dependencies and pretrained weights. The supplied inference settings request CUDA.
Validation checks data and checkpoint paths without loading weights. Ego-Exo4D
validation decodes the selected frames to temporary storage and removes them.

```bash
cfg=configs/experiments/davis.yaml
eem validate "$cfg"
eem run "$cfg" --dry-run
eem run "$cfg"
eem run "$cfg" --resume
eem run "$cfg" --run-id another_run
```

Use a new run ID when changing experimental settings. A fresh run refuses an
existing directory. With `--resume`, a missing run starts from scratch. An
existing run must match its resolved configuration and weights. Only one
writer can own a run at a time. Use a filesystem that supports advisory file
locks and atomic renames.

## Compose an experiment

The YAML fields `name` and `run_id` select the output directory. Quote numeric IDs.
The `type` selects `propagation`, `egoexo` or `matting`. The runner validates
`settings` using the existing dataset and method contracts.

An `include` reads a mapping relative to the file containing the include.
Sibling keys override individual top-level fields of that mapping. Nested
mappings are replaced as a whole. Duplicate keys in a file and circular
includes are errors. Change a single experiment's model by pointing its
`model.include` at another file in `configs/models/`. Edits to shared components
affect every future run that includes them. Each run stores its own resolved
JSON snapshot.

Use `${datasets}`, `${checkpoints}` and other environment profile keys for
paths. Paths inside a profile are relative to that profile. Plain relative
data and model paths are relative to the top-level experiment file. SAM 2
Hydra configuration names remain package-relative. For a manifest dataset,
set `dataset` to a mapping with `type: manifest` (or `alpha_manifest` for
paired matting) and `path` pointing to the JSON manifest. Frame paths in
manifests remain relative to the manifest.

## Select Ego-Exo4D takes

The common runner identifies ego and exo cameras from each capture's
`is_ego` metadata. It matches the exact Relations object key within a take.
A pair qualifies when both cameras have a mask entry for that object on
at least one identical source frame in the requested span. The selection
uses the keys of `annotation`. The larger set of `annotated_frames` can
include labeled absence and does not establish visibility.

Every qualifying object and camera pair is recorded in `selection.json`.
If the same object on one camera belongs to several qualifying pairs,
propagation runs once for that object and camera. Each view retains its
own sparse anchors, including annotated absences. Unannotated frames stay
unlabeled until inference. A shared mask on every frame is unnecessary.

Preview the exact selection, shared frame numbers and video paths using
only the metadata and annotations. This command does not load models,
require the MP4s, or write a run.

```bash
cfg=configs/experiments/egoexo.yaml
eem validate "$cfg" --metadata-only
```

The example explicitly selects one basketball take and limits the test
to original frames 30 through 60. To test multiple complete takes, copy
the YAML in the same directory, choose a new `run_id`, remove `frames` and
edit `settings.selection`. An explicit list accepts names or UIDs.

```yaml
  selection:
    strategy: explicit
    takes: [uniandes_basketball_004_17]
```

For a reproducible random subset, supply the count and selection seed.
These example values are separate from the model seed.

```yaml
  selection:
    strategy: random
    count: 10
    seed: 42
```

Random sampling is without replacement from sorted eligible take UIDs.
Each take has the same chance regardless of its number of tracks.
Use `selection: {strategy: all}` to process the entire eligible set.
If `frames` is present the eligibility check is limited to that range and
both endpoints must be annotated anchors for each selected track.
Without it each track uses its own annotated span.

Takes missing from `takes.json` have no verifiable camera roles. The plan
lists these under `missing_metadata` and prints a warning for random and
full selections. Unknown or ineligible explicit requests fail.
Normal validation and inference require all selected video files.
Missing files stop the run without substituting a different sample.
A resume checks the resolved selection against the saved manifest.

```bash
eem validate "$cfg"
eem run "$cfg" --resume
eem render outputs/egoexo_propagation/basketball --object basketball --camera cam04
```

## Local and cluster execution

The default profile is `configs/environments/local.yaml`. Use `--env cluster`
or supply a YAML path with `--env`. Named profiles are looked up in
`../environments/` relative to the experiment file. The cluster profile
reads the following variables. Unset variables used by the experiment fail
explicitly.

| Variable | Meaning |
| --- | --- |
| `DATASET_ROOT` | Directory containing DAVIS, egoexo or videomatte_512x288 |
| `CHECKPOINT_ROOT` | Pretrained weights directory |
| `OUTPUT_ROOT` | Persistent experiment storage |
| `SCRATCH_ROOT` | Temporary space accessible to the job |
| `THIRD_PARTY_ROOT` | Parent of the SAM2Matting checkout for the paired example |
| `MATTING_PYTHON` | Absolute Python executable for the paired model worker |

Set these to paths available on the execution node. The runner reads mounted
or staged data. It does not download datasets. Keep source and output paths
stable across retries. Scratch can change between attempts.

Submit from the repository root with your site's account, partition, GPU,
time and memory options. The launcher leaves resource requests to the submitter.
It uses `.venv/bin/python` and the cluster profile unless `EEM_PYTHON` or
`EEM_PROFILE` are set. It always passes `--resume`.

```bash
eem validate configs/experiments/davis.yaml --env cluster
sbatch slurm/experiment.sbatch configs/experiments/davis.yaml
sbatch --array=0-1 slurm/experiment.sbatch \
    configs/experiments/davis.yaml configs/experiments/egoexo.yaml
```

Each zero-based array index selects one independent config argument. Give
each task a distinct run directory and an explicit selection. This launcher
does not divide a dataset or assign train, validation or test splits.

## Inspect a run

```text
<outputs>/<name>/<run_id>/
    config.json            resolved settings, paths and model options
    run.json               status, stage, attempts, job IDs and weight hashes
    logs/run.log           progress and failures
    predictions/           per-object intervals, camera runs or float mattes
    evaluation/            summary and applicable reports
    visualizations/        videos and frame metadata
```

Propagation retains its interval details, original frame IDs, masks, optional
logits, reconstruction, per-frame scores, environment and timings under
`predictions/`. A batch has one folder per sequence and object. Ego-Exo4D
uses `predictions/<take UID>/<object>/<camera>/` with `source.json` and `run/`.
Names are percent-encoded on disk. Pass the original object name to `--object`. Matting also saves
`experiment.json`, `sequences/` and `requests/` for the paired inputs, upstream
propagation, model requests and worker logs.

```bash
run=outputs/davis_propagation/bmx-trees
eem status "$run"
eem evaluate "$run"
eem evaluate "$run" --retained-only
eem evaluate outputs/videomatte_matting/paired_tiny
```

The status is the last persisted state. A killed job can still say running
until resumed. Check the scheduler for live job status. Propagation commits
a complete interval by directory rename after saving its masks, scores and
checksums. Resume validates inputs, software and committed artifacts, then
rebuilds the reports from saved and new scores. A partially written interval
is recomputed. Matting saves one complete sequence per guidance source per
model. An incomplete prediction restarts that sequence and guidance source
from its beginning. Incomplete preparation is repeated. Scratch and hidden
staging directories can remain after a forced kill. Resume does not consume
unpublished predictions. Hash checks add I/O, especially for uncompressed logits.

Propagation evaluation aggregates saved J and F scores. Optional
`--acceptance-threshold VALUE` applies a user-supplied reconstruction threshold
to saved scores and writes a separate report. The original decisions are
preserved. Ego-Exo4D has sparse prompts and no dense evaluation. Paired
matting recomputes metrics against the original soft references over the
same intermediate frames. See [protocol details](matting.md#chosen-protocol).

## Render a saved run

Rendering uses the run directory and reads no model weights. Retain the
source images, annotations and camera videos at the recorded paths.
FFmpeg with libx264 is required. Ego-Exo4D video decoding also requires PyAV.

Leave `--object`, `--camera` or `--panels` empty and press Enter to list
available values without rendering. Combine empty flags to see several
lists at once. A supplied object, camera or sequence narrows the choices.

```bash
run=outputs/egoexo_propagation/basketball
eem render "$run" --object --camera --panels
eem render "$run" --camera cam04 --object
eem render "$run" --object basketball --camera
```

```bash
eem render outputs/davis_propagation/bmx-trees --panels rgb gt_mask mask
eem render outputs/davis_propagation/val_large --sequence bear --object 1 --panels overlay
eem render outputs/egoexo_propagation/basketball --camera cam04 --panels rgb overlay mask
eem render outputs/videomatte_matting/paired_tiny --sequence videomatte_motion/0000 \
    --model sam2matting_tiny --panels rgb gt_alpha dense_alpha alpha
eem render outputs/videomatte_matting/paired_tiny --sequence videomatte_static/0000 \
    --panels rgb gt_cutout dense_cutout cutout
```

Panel order is left to right. Omitting selectors renders all matching
objects, views or sequences. The default propagation panel is `overlay`.
Use `mask` for binary output, `gt_mask` and `gt_overlay` for dense references.
DAVIS void pixels appear gray. Shared anchors appear once. Multi-panel
captions mark anchors and rejected candidates. Rendering includes candidates
even if a downstream selection policy rejects them.

The default matting layout is `rgb gt_alpha dense_alpha alpha`. The `gt_`
prefix means reference, `dense_` means the dense-mask arm, and plain
`alpha` or `cutout` means the propagated-mask arm. Cutouts use input RGB
over a checkerboard. Video quantization is for inspection only.

Use `--fps` for playback speed without resampling, `--opacity` for overlay
strength, `--output-dir` to redirect previews and `--overwrite` to refresh
a preview. Each MP4 has a JSON file with panel order, source timestamps,
frame IDs and playback settings. Inference and evaluation files are unchanged.

## Adding models

For a compatible propagation adapter set `model` to a mapping containing
`backend: package.module:factory`, `checkpoint` and `options`. The factory
receives a checkpoint Path and the options mapping. It returns a
`PropagationModel` as defined in `models/base.py`. Each interval must start
independently and each directional pass must reset prompt state. The runner
seeds Python, NumPy and PyTorch. Only use interval resume with a backend whose
results are independent of earlier intervals, including random draws.

Matting models have separate Python workers and use `matting/base.py`.
A custom `module:factory` receives the model options and must reset temporal
state on each call. Only select trusted local model code. New architectures
that require a different inference protocol need a separate method.
These checkpoints track inference progress. Training, optimizer recovery
and dataset release policies remain separate future work.
