#!/bin/bash
#SBATCH --job-name=egoexo-sampled
#SBATCH --partition=main-gpu,dmb-gpu
#SBATCH --output=logs/eem-sampled-%j.log
#SBATCH --error=logs/eem-sampled-%j.err
#SBATCH --gres=gpu:lovelace:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load nvidia/cuda-12.4
source .venv/bin/activate
source cluster_variables.sh

jobdir="/local/$SLURM_JOB_ID"
mkdir -p "$jobdir"
scratch=$(mktemp -d "$jobdir/eem-sampled.XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
export SCRATCH_ROOT="$scratch" TMPDIR="$scratch"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

python -u -m ego_exo_matting run configs/experiments/egoexo_heldout_sampled.yaml \
    --env cluster --resume
