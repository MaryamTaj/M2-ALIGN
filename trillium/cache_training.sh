#!/bin/bash
set -eo pipefail
source trillium/env.sh
source "$M2_VENV/bin/activate"
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE HF_DATASETS_OFFLINE
python - <<'PY'
from huggingface_hub import snapshot_download
from src.backbones import BACKBONES, HF_CACHE
from src.encoders import ENCODERS
for model in [BACKBONES["qwen-8b"][1], ENCODERS["mt5-xl"][1]]:
    print(snapshot_download(model, cache_dir=HF_CACHE,
                            ignore_patterns=["*.h5", "*.msgpack", "*.ot", "onnx/*"]))
PY
