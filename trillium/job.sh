#!/bin/bash
set -eo pipefail
source trillium/env.sh
set -u
source "$M2_VENV/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS=4
echo "Job $SLURM_JOB_ID on $(hostname): $*"
exec "$@"
