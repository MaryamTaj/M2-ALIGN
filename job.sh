#!/bin/bash
# Run one command on a compute node with the project's environment.
# src/launch.py submits this with sbatch and passes the command as arguments,
# for example: job.sh python -m src.evaluate --approach direct ...
set -euo pipefail

# Some clusters do not pass the terminal's settings on to jobs, so load them here.
source otu/env.sh

# Ontario Tech's cluster has no modules. Its Python packages bring their own CUDA.
if [[ "${M2_CLUSTER:-}" != otu ]]; then
  module --force purge
  module load StdEnv/2023 python/3.11.5 gcc/12.3 cuda/13.2 arrow/18.1.0
fi
source "${M2_VENV:-$SCRATCH/venvs/m2-align}/bin/activate"

# Alliance compute nodes have no internet. Every model must already be in the cache.
export HF_HOME="$SCRATCH/huggingface"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

echo "job ${SLURM_JOB_ID:-local} on $(hostname): $*"
"$@"
