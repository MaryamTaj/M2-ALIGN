# Sourced on both GPU login and compute nodes. Keep the dataset isolated.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export M2_BASE="${SCRATCH:-/scratch/$USER}"
export M2_VENV="${M2_VENV:-$M2_BASE/venvs/m2-trillium}"
export HF_HOME="$M2_BASE/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets"
export XDG_CACHE_HOME="$M2_BASE/.cache/m2" UV_CACHE_DIR="$M2_BASE/.cache/uv"
export TORCH_HOME="$XDG_CACHE_HOME/torch" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export MODELSCOPE_CACHE="$M2_BASE/modelscope" PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
export PYTHONDONTWRITEBYTECODE=1
# Batch jobs source this file at runtime, including already queued stages.
# Transformers can request an uncached activation kernel on model.train().
export USE_HUB_KERNELS=0
unset TRANSFORMERS_CACHE
# Override module names together on submission and setup if needed.
if [[ -n "${M2_MODULES-StdEnv/2023 python/3.11 cuda}" ]]; then
    module load ${M2_MODULES-StdEnv/2023 python/3.11 cuda}
fi
# The staged directory contains isolated panels and links to shared weights.
export SCRATCH="$PWD"
