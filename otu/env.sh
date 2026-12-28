# Load this in every new terminal:  source otu/env.sh
# Change only this line. Pick a folder with at least 90 GB free that compute nodes can read.
export SCRATCH="$HOME/m2align"

export M2_CLUSTER=otu                       # use the OTU job settings in src/launch.py
export M2_VENV="$SCRATCH/venv"              # the Python environment
export HF_HOME="$SCRATCH/huggingface"       # the downloaded models
[[ -f "$M2_VENV/bin/activate" ]] && source "$M2_VENV/bin/activate" || true
