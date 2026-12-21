#!/bin/bash
# Cache the two source models and VFA fine-tune online. Merge offline on one GPU.
set -eo pipefail
source trillium/env.sh
set -u
source "$M2_VENV/bin/activate"
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE HF_DATASETS_OFFLINE
models="$PWD/M2-ALIGN/models"
if [[ -s "$models/llava-ov-8b-vfa/vfa_merge.json" ]]; then
    echo "Using existing merge. Run: bash trillium/submit.sh llava-ov-8b-vfa"
    exit 0
fi
python - <<'PY'
from src.build_vfa import BASE, VLM, HF_CACHE, snapshot_download
for model in (BASE, VLM):
    print(snapshot_download(model, cache_dir=HF_CACHE, ignore_patterns=["*.bin", "*.h5", "*.msgpack"]))
PY
dir=qwen3-8b-base-full-sft-multilingual_sft_99999-epoch1-bs128
ft=${VFA_FINETUNED:-$models/$dir}
if [[ -z ${VFA_FINETUNED:-} ]]; then
    # Isolate ModelScope dependencies from the evaluation environment.
    tools="$M2_BASE/venvs/m2-modelscope"
    python -m venv "$tools"
    "$tools/bin/python" -m pip install modelscope
    "$tools/bin/modelscope" download --model YQ0509/MMLM-via-Model-Merge \
        --include "$dir/*" --local_dir "$models"
fi
compgen -G "$ft/*.safetensors" >/dev/null || { echo "Missing VFA shards in $ft" >&2; exit 1; }
# Restore the cluster scratch path for the batch script's environment setup.
export SCRATCH="$M2_BASE"
id=$(env -u HF_TOKEN -u MODELSCOPE_API_TOKEN sbatch --parsable --account="${M2_ACCOUNT:-def-annielee}" --nodes=1 --ntasks=1 \
    --gpus-per-node=1 --time=02:00:00 --chdir="$PWD" --job-name=vfa-merge \
    --output="$PWD/vfa-merge_%j.log" trillium/job.sh python -m src.build_vfa --finetuned "$ft")
echo "VFA_JOB=${id%%;*} bash trillium/submit.sh llava-ov-8b-vfa"
