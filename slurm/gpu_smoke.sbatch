#!/bin/bash
#SBATCH --job-name=eem-smoke
#SBATCH --partition=main-gpu,dmb-gpu
#SBATCH --output=logs/eem-smoke-%j.log
#SBATCH --gres=gpu:lovelace:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:05:00

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load nvidia/cuda-12.4
source .venv/bin/activate
source cluster_variables.sh

jobdir="/local/$SLURM_JOB_ID"
created=false
if [[ ! -d "$jobdir" ]]; then
    mkdir "$jobdir"
    created=true
fi
scratch=$(mktemp -d "$jobdir/eem-smoke.XXXXXX")
cleanup() {
    rm -rf -- "$scratch"
    if $created; then rmdir --ignore-fail-on-non-empty "$jobdir"; fi
}
trap cleanup EXIT
export SCRATCH_ROOT="$scratch" TMPDIR="$scratch"

echo "Job $SLURM_JOB_ID on $(hostname) using $(command -v python)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python -u scripts/gpu_smoke.py configs/experiments/gpu_smoke.yaml
