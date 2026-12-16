#!/bin/bash
#SBATCH --job-name=videomatte-imperfections
#SBATCH --partition=main-gpu,dmb-gpu
#SBATCH --output=lgogs/eem-videomatte-%j.log
#SBATCH --gres=gpu:lovelace:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load nvidia/cuda-12.4
source .venv/bin/activate
source cluster_variables.sh

# The cluster profile expects the parent of videomatte_512x288.
export DATASET_ROOT="${VIDEOMATTE_DATASET_ROOT:-$DATASET_ROOT}"
export THIRD_PARTY_ROOT="${THIRD_PARTY_ROOT:-$PWD/third_party}"
export MATTING_PYTHON="${MATTING_PYTHON:-$PWD/.venv/bin/python}"
jobdir="/local/$SLURM_JOB_ID"
mkdir -p "$jobdir"
scratch=$(mktemp -d "$jobdir/eem-videomatte.XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
export SCRATCH_ROOT="$scratch" TMPDIR="$scratch"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

python -u -m ego_exo_matting run "${1:-configs/experiments/videomatte_imperfections.yaml}" \
    --env cluster --resume
