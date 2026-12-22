#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/.."
archive="${SCRATCH:-/scratch/$USER}/m2-train.tar"
if [[ ! -s M2-ALIGN/training.json ]]; then
    test -s "$archive" || { echo "Missing $archive"; exit 1; }
    tar -xf "$archive" -C M2-ALIGN
fi
source trillium/env.sh
source "$M2_VENV/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset HF_TOKEN MODELSCOPE_API_TOKEN
python - <<'PY'
from huggingface_hub import snapshot_download
from src.backbones import BACKBONES, HF_CACHE
from src.encoders import ENCODERS
for repo in (BACKBONES["qwen-8b"][1], ENCODERS["mt5-xl"][1]):
    print(snapshot_download(repo, cache_dir=HF_CACHE, local_files_only=True,
                            ignore_patterns=["*.h5", "*.msgpack", "*.ot", "onnx/*"]))
PY
# Batch jobs source env.sh again with the cluster's original SCRATCH.
export SCRATCH="$M2_BASE"
python -m trillium.train_seeds "$@"
