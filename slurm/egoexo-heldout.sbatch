#!/bin/bash
#SBATCH --job-name=egoexo-heldout
#SBATCH --partition=main-gpu,dmb-gpu
#SBATCH --output=logs/eem-%j.log
#SBATCH --error=logs/eem-%j.err
#SBATCH --gres=gpu:lovelace:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00

set -euo pipefail

# ============================================================
# Environment
# ============================================================

cd "$SLURM_SUBMIT_DIR"

module load nvidia/cuda-12.4

source .venv/bin/activate
source cluster_variables.sh

CONFIG="configs/experiments/egoexo_heldout.yaml"

# ============================================================
# Node-local scratch storage
# ============================================================

export SCRATCH_ROOT="/local/${SLURM_JOB_ID}/eem"

mkdir -p "$SCRATCH_ROOT"

cleanup() {
    echo "Cleaning up local scratch..."
    rm -rf -- "$SCRATCH_ROOT"
}

trap cleanup EXIT

# ============================================================
# Job information
# ============================================================

echo "============================================================"
echo "Job ID:       $SLURM_JOB_ID"
echo "Node:         $(hostname)"
echo "Start time:   $(date)"
echo "Dataset:      $DATASET_ROOT"
echo "Checkpoints:  $CHECKPOINT_ROOT"
echo "Outputs:      $OUTPUT_ROOT"
echo "Scratch:      $SCRATCH_ROOT"
echo "Python:       $(which python)"
echo "============================================================"

nvidia-smi
df -h "$SCRATCH_ROOT"

# ============================================================
# Run held-out evaluation
# ============================================================

python -u -m ego_exo_matting run "$CONFIG" \
    --env cluster \
    --resume

echo "============================================================"
echo "Experiment completed at $(date)"
echo "============================================================"
