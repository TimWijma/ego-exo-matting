# Ego-exo matting

This thesis repository uses sparse object masks to generate dense masks
and soft alpha mattes. The `eem` CLI runs experiments from YAML, records
their inputs and intermediate results, and renders saved predictions.

| Experiment | Config in `configs/experiments/` | Models |
| --- | --- | --- |
| Ego-Exo4D basketball, both views | [egoexo_matting.yaml](configs/experiments/egoexo_matting.yaml) | SAM 2.1 Tiny → SAM2Matting Tiny |
| Ego-Exo4D mask propagation | [egoexo.yaml](configs/experiments/egoexo.yaml) | SAM 2.1 Large |
| [Held-out Ego-Exo4D evaluation](docs/heldout.md) | [egoexo_heldout.yaml](configs/experiments/egoexo_heldout.yaml) | SAM 2.1 Large |
| Single DAVIS clip | [davis.yaml](configs/experiments/davis.yaml) | SAM 2.1 Tiny |
| DAVIS validation split | [davis_all.yaml](configs/experiments/davis_all.yaml) | SAM 2.1 Large |
| VideoMatte guidance comparison | [videomatte.yaml](configs/experiments/videomatte.yaml) | SAM 2.1 Tiny → SAM2Matting Tiny |
| [VideoMatte mask imperfections](docs/matting.md#mask-imperfections) | [videomatte_imperfections.yaml](configs/experiments/videomatte_imperfections.yaml) | SAM 2.1 Tiny → SAM2Matting Tiny and binary baseline |

## Install

Run these commands from the repository root. The example environment uses
Python 3.12. Install Git for the pinned SAM 2 source and FFmpeg with libx264
for rendering. Choose PyTorch wheels compatible with the target GPU.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install 'setuptools>=75' torch==2.5.1 torchvision==0.20.1
SAM2_BUILD_CUDA=0 uv pip install --no-build-isolation -r requirements.txt
```

`requirements.txt` installs the editable project with the `sam2`, `egoexo`
and `dev` extras declared in [pyproject.toml](pyproject.toml). The separate
[lockfile](requirements-lock.txt) records their resolved versions on Linux
x86-64 with CUDA 12.4. To reproduce that environment, install the pinned
dependencies after the PyTorch step above and then install the project.

```bash
SAM2_BUILD_CUDA=0 uv pip install --no-build-isolation -r requirements-lock.txt
uv pip install --no-deps -e .
```

The supplied experiments request CUDA and disable SAM 2 hole filling.
`SAM2_BUILD_CUDA=0` omits the optional extension. For postprocessing, follow
the [upstream installation instructions](https://github.com/facebookresearch/sam2/blob/main/INSTALL.md).
The matting examples use bfloat16 and require a compatible GPU.

## Prepare data and models

The [local profile](configs/environments/local.yaml) expects datasets under
`datasets/`, weights under `checkpoints/` and the SAM2Matting checkout under
`third_party/`. Stage only the inputs needed for your experiment.

- Ego-Exo4D uses `datasets/egoexo/takes.json`, `annotations/relations_train.json`
  under the same root and the frame-aligned MP4s listed in the metadata.
  Preview [eligible takes](docs/experiments.md#select-ego-exo4d-takes) before staging videos.
- [DAVIS 2017 train/val 480p](https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip)
  uses `datasets/DAVIS/{JPEGImages,Annotations,ImageSets}/`.
- VideoMatte uses `datasets/videomatte_512x288/` with static and motion partitions.

Download the SAM 2.1 weights for the selected experiment. For example, choose
`tiny` for the basketball matting example or `large` for the full DAVIS run.

```bash
size=tiny
mkdir -p checkpoints
curl --fail --location --output "checkpoints/sam2.1_hiera_${size}.pt" \
  "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_${size}.pt"
```

For either matting experiment, the setup helper also fetches and verifies
the pinned SAM2Matting checkout and Tiny checkpoint.

```bash
python scripts/setup_sam2matting.py --config configs/experiments/egoexo_matting.yaml
```

## Run and inspect an experiment

```bash
cfg=configs/experiments/egoexo_matting.yaml
run=outputs/egoexo_matting/basketball

eem validate "$cfg" --metadata-only
eem validate "$cfg"
eem run "$cfg" --resume
eem status "$run"
eem render "$run" --object --camera --panels
eem render "$run" --panels rgb mask alpha cutout
```

This example propagates each shared object's masks independently in both
cameras and predicts alpha on frames 30 through 120, including anchors.
Ego-Exo4D has sparse mask annotations. For runs with dense references,
use `eem evaluate` on the run directory to recompute scores.

Use `--run-id` to keep multiple experiments. `--overwrite` deletes the
selected run's contents. Preserve the generated JSON files under `outputs/`
for resuming, provenance and rendering. `python -m ego_exo_matting` accepts
the same arguments as `eem`.

## Guides

- [Experiment configuration, subsets, Slurm, recovery and rendering](docs/experiments.md)
- [Bidirectional propagation, dataset manifests and DAVIS metrics](docs/propagation.md)
- [VideoMatte protocol, SAM2Matting inference and alpha metrics](docs/matting.md)

## Checks

```bash
python -m pytest -q
ruff check .
```
