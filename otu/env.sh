# Load this in every new terminal, from the code folder:  source otu/env.sh
# Everything lives next to the code folder, so there is no path to edit.
export SCRATCH="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

export M2_CLUSTER=otu                       # use the OTU job settings in src/launch.py
export M2_VENV="$SCRATCH/venv"              # the Python environment
export HF_HOME="$SCRATCH/huggingface"       # the downloaded models
export USE_HUB_KERNELS=0                    # jobs run offline, so skip this online lookup

# The GPU for training: a 71 GB slice (h200_nvl_3g.71gb) or a whole card (h200_nvl).
export M2_TRAIN_GPU="${M2_TRAIN_GPU:-h200_nvl_3g.71gb}"

[[ -f "$M2_VENV/bin/activate" ]] && source "$M2_VENV/bin/activate" || true
