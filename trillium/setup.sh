#!/bin/bash
# Run on the GPU login node with Internet access.
set -eo pipefail
source trillium/env.sh
set -u
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE HF_DATASETS_OFFLINE
if [[ ! -f "$M2_VENV/bin/activate" ]]; then
    python3 -m venv "$M2_VENV"
fi
source "$M2_VENV/bin/activate"
python -m pip install --no-index torch torchvision
python -m pip install 'transformers>=5,<6' sentencepiece protobuf pillow tqdm
python -c 'import src.evaluate, torchvision, torch; assert torch.version.cuda, "CPU-only torch"'
python -m pip freeze > trillium-packages.txt
python - "$@" <<'PY'
import sys
from huggingface_hub import snapshot_download
from src.backbones import BACKBONES
for model in sys.argv[1:] or ["pangea-7b", "aya-vision-8b"]:
    if model not in ("pangea-7b", "aya-vision-8b"):
        raise SystemExit("Use bash trillium/vfa.sh for VFA")
    print(snapshot_download(BACKBONES[model][1], ignore_patterns=["*.bin", "*.h5", "*.msgpack", "onnx/*"]))
PY
