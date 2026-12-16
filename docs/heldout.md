# Held-out Ego-Exo4D mask propagation

Use the [experiment YAML](../configs/experiments/egoexo_heldout.yaml) with the
same environment profiles as the other experiments. This protocol scores
sparse **Relations train** masks. It does not estimate accuracy on unannotated
RGB frames or on an independent test split.

## Inspect the subset first

```bash
cfg=configs/experiments/egoexo_heldout.yaml
run=outputs/egoexo_heldout/relations_train_100
eem run "$cfg" --dry-run --resume
eem status "$run"
```

The dry run requires `takes.json` and the configured Relations JSON. It
validates compressed masks on CPUs and writes a prepared run. No MP4,
checkpoint, Torch or SAM 2 is required. Set `metadata_workers` to match
the CPUs available. The first pass over the full training metadata can
take several minutes. Use `eem validate "$cfg" --metadata-only` for a
report without writing a run.

- `config.json` records the resolved YAML, model, input paths and seeds.
- `selection.json` records metadata hashes, the sampling pool size, missing
  metadata, selected take UIDs, scenarios, relative video paths, object
  names, synchronized pairs, source frame schedules, states and invalid
  mask reasons. Only videos under each take's `videos` need staging.
- `statistics.json` gives overall, ego and exo counts, including the
  parent-task and detailed scenario distributions, annotation frequencies
  and all eight configurations. Percentages use windows with three known states.
- `excluded.csv` lists each excluded window with source IDs and the reason
  (`unknown`, `AVA` or `AAA`). Filter on `AVA` for cross-view follow-up.

## Run or resume

After staging the original frame-aligned MP4s and SAM 2 checkpoint, use
the same output root and resolved config as the dry run.

```bash
eem run "$cfg" --resume
eem status "$run"
eem evaluate "$run"
```

On Slurm, set `DATASET_ROOT`, `OUTPUT_ROOT`, `CHECKPOINT_ROOT` and
`SCRATCH_ROOT` as in the [cluster profile](../configs/environments/cluster.yaml).
Use node-local scratch for temporary PNGs. To take a locally inspected
subset to the cluster, copy `selection.json` to the cluster and replace
the selection block in a copy of the experiment YAML.

```yaml
  selection:
    strategy: manifest
    manifest: /path/to/selection.json
```

```bash
eem run "$cfg" --env cluster --dry-run --resume
eem run "$cfg" --env cluster --resume
eem status "$OUTPUT_ROOT/egoexo_heldout/relations_train_100"
```

Set `cfg` to the copied YAML when using a manifest. Metadata content
hashes must match. A new experiment can use this same manifest with a new
`--run-id`. To inspect one named take, use
`selection: {strategy: explicit, takes: [fair_bike_02_11]}` with a new run ID.

Only one writer can use a run directory. Each completed window commits
its four scalar result rows together in `windows.sqlite`. A restart checks
the configuration, selection, metadata, model weights, environment, code
and video hashes. It skips committed windows and retries unfinished ones.
Missing videos, incompatible resolutions and inference failures stop the
run. The run log is in `logs/run.log`. By default, no full logits, predicted
masks or RGB files are retained. The rolling RGB cache lives on scratch. Long
windows at 0.1 annotation fps can span 601 frames. The supplied YAML
offloads video and tracking state to CPU and disables the extended
GPU feature cache for this reason. Budget CPU RAM, scratch and GPU time
for long clips. Resume in successive jobs if necessary.

## Sampling and counting

Sample takes without replacement from those having at least one valid
synchronized visible mask for the same object in an ego and an exo stream.
Camera roles come from `takes.json`. Matching uses the existing Relations
loader and exact source frame indices. Missing take metadata prevents
verification. The default `selection.count` is 100 and `selection.seed` is 0.
Reserve one take per parent task when feasible, then assign each remaining
slot to the largest deficit from its proportional quota. Seeded shuffling
breaks ties. Draw randomly within each stratum from sorted take UIDs.

Use each camera participating in a qualifying pair once per object.
A single shared visible frame suffices. Keep all synchronized tracks for
the annotation and exclusion audit. Count contributing takes, videos,
objects and tracks only when they have at least one eligible window.

| Unit | Identity |
| --- | --- |
| Video | take UID, camera stream |
| Object | take UID, original Relations object key |
| Track | object and camera stream |
| Scheduled annotation | track and scheduled source index |
| Sample | track and withheld source index, once across methods |
| Unique evaluated frame | video and withheld source index, once across objects |
| Synchronized pair | object, qualifying ego/exo camera combination and common eligible target index, regardless of target visibility |

Each track uses its own sorted `annotated_frames`. An explicit mask with
valid dimensions, complete COCO runs and nonzero foreground is V. A scheduled
index omitted from an existing mask map is A. Missing maps, malformed or
empty mask entries are U. Unscheduled RGB frames have no known label and
never create extra anchors. Entries outside the schedule are recorded
separately. Never drop a U and bridge across it. Each consecutive triple
advances by one annotation. Unknown windows and windows without any
visible endpoint are excluded before inference.

## Predictions and confidence

Open a fresh SAM 2 session per window using all original RGB frames from
left to right. Reset tracking memory between prompts. Both directional
passes visit every source frame from their endpoint to the withheld
timestamp. Only their target logits are retained in memory.

| Method | Rule |
| --- | --- |
| `forward` | Available only with a visible left endpoint |
| `backward` | Available only with a visible right endpoint |
| `original` | Fuse both raw logits using the fraction of elapsed presentation time, including the original empty-mask pass |
| `visibility_aware` | Same fusion with two visible endpoints, otherwise use the visible direction alone |

Threshold with the existing strict logit cutoff. Only the original baseline
uses predictions from empty endpoint prompts. For each distinct target
prediction, reconstruct both endpoints in separate fresh passes. The
mean endpoint J&F is `confidence_jf`. This adapts the usual midpoint score
to the **actual withheld index**, even for unequal gaps. Equal binary
prompts reuse one confidence calculation within that window. The withheld
mask is decoded for scoring after all passes finish. No confidence cutoff
is applied. The window selection uses known labels, but neither ground-truth
target visibility nor its mask is a model input.

## Reports

The run automatically writes `evaluation/samples.csv`, `summary.csv` and
`summary.json` under `evaluation/`. The `eem evaluate` command rebuilds
these reports from the completed database without running the model.
Use the sample rows for post-hoc coverage analysis. An unavailable
prediction has blank scores and area. An available empty prediction has
zero predicted pixels. Compare methods on matching support where needed.

- On visible targets, report DAVIS J, F, J&F and the percentage with
  IoU at least 0.50, 0.75 or 0.90. Use the existing boundary tolerance.
- Any nonempty prediction counts as visible. False positive rate is the
  fraction of absent targets with a nonempty prediction. Mean false
  positive area includes zeros and is reported in pixels and image fraction.
- Visibility precision is TP/(TP+FP), recall is TP/(TP+FN), and balanced
  accuracy is the mean of recall and specificity. Undefined metrics are
  blank in CSV and null in JSON, including balanced accuracy on one-class groups.
- Frame averages pool available object-frame predictions. Object averages
  first compute each metric per object within the reporting group, pooling
  its cameras, then average the defined values equally. The support columns
  count contributing objects per metric. Counts always describe raw samples.

Overlapping windows share RGB frames and may reuse a target as a neighboring
window's endpoint. They are separate inference sessions, but their errors
can be correlated. The withheld gaps span two annotation intervals, which
is longer than propagation between adjacent annotations during generation.

## Sampled run

Submit the 6,000-window run from the repository root.

```bash
sbatch slurm/egoexo-heldout-sampled.sbatch
eem status outputs/egoexo_heldout/stratified_windows_6000
```

The [sampled configuration](../configs/experiments/egoexo_heldout_sampled.yaml)
draws 1,000 windows without replacement from each of the six eligible
visibility configurations, pooled across the same 100-take selection protocol.
The saved `window_sample.json` contains the exact sample and the population
count for each stratum. Overall averages describe the balanced sample. Use
per-configuration results when comparing to a run with natural prevalence.

All four methods are scored. The two fusion methods also retain reconstruction
confidence. The SAM 2 adapter decodes and preprocesses RGB in memory and keeps
a bounded per-video GPU cache of image encoder features across passes and
objects. Each pass resets SAM 2 tracking state.

To export results during a run or after a job timeout, use

```bash
eem evaluate outputs/egoexo_heldout/stratified_windows_6000 --partial
```

This writes `partial_*` reports under `evaluation/` and includes the count of
committed windows. Those windows follow video processing order and may have
uneven coverage across configurations. Resubmit the same job after a timeout
to continue from the last committed window.

## Inspect one window

Use the exact camera, Relations object name and original start and end
frame numbers from `window_sample.json` or `evaluation/samples.csv`.

```bash
eem run configs/experiments/egoexo_heldout_sampled.yaml \
  --take iiith_cooking_131_2 --camera cam01 \
  --object "green egg crate_0" --frames 8010 8070 \
  --run-id crate_cam01_8040
```

The same options work with `eem validate` and in the YAML `settings.inspect`
block. The take name or UID is optional for unique matches. Inspection
matches one eligible window after the configured sampling steps. A missing
or ambiguous match is an error. The full draw remains in `window_sample.json`
for sampled runs. Only the matching window runs inference and contributes to
the inspection reports. Use a distinct run ID per example. Omitting it appends
`_inspect` to the configured ID.

For this example, `masks/forward/` contains frames 8010–8039 and
`masks/backward/` contains 8070–8041. These binary PNGs show the existing
directional passes, including the seed frame. Even an empty seed participates
in the original fusion pass. At the target, `masks/8040_*.png` contains the
ground truth, each available directional prediction and both fusion results.
An unavailable direction has no target PNG. An absent ground truth is black.
Inspection uses the configured logit threshold and adds no propagation passes.
Resume verifies the saved masks against `mask_hashes.json`.

### Render the inspection

```bash
run=outputs/egoexo_heldout/crate_cam01_8040
eem render "$run" --panels rgb overlay mask
eem render "$run" --panels rgb overlay mask --fusion visibility_aware
```

The preview plays in chronological order. It uses forward masks before
the held-out frame and backward masks after it. At the target it shows the
saved `original` fusion by default. `--fusion visibility_aware` changes only
that frame. The multi-panel caption identifies the target and fusion method.
Each MP4 and its JSON frame list go under `visualizations/<fusion>/`.

The default panel is `overlay`. RGB and overlay panels require the original
video and verify its hash. A mask-only preview (`--panels mask`) works
without the video and uses uniform playback timing between the recorded
endpoints. Rendering checks the saved mask hashes and runs no inference.
Regular held-out runs have no saved masks to render.
