#!/usr/bin/env bash
#SBATCH --job-name=eem
#SBATCH --output=eem-%j.log
set -euo pipefail

# Submit from the checkout. Supply GPU, partition, account and time at submission.
# One argument per independent experiment when using a zero-based array.
cd "${SLURM_SUBMIT_DIR:-$PWD}"
configs=("$@")
index=${SLURM_ARRAY_TASK_ID:-0}
if (( $# == 0 || index >= $# )) || [[ -z "${SLURM_ARRAY_TASK_ID:-}" && $# != 1 ]]; then
    echo "Expected one configuration per task (array indices start at zero)." >&2
    exit 2
fi
exec "${EEM_PYTHON:-.venv/bin/python}" -m ego_exo_matting run "${configs[index]}" \
    --env "${EEM_PROFILE:-cluster}" --resume
