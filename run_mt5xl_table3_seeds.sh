#!/usr/bin/env bash
# Independent mapping initializations, fixed CG50 pools and no replay.
set -euo pipefail
cd "$(dirname "$0")"
export M2_VENV="${M2_VENV:-$HOME/venvs/m2-align}"
[[ -f "$M2_VENV/bin/activate" ]] || export M2_VENV="$SCRATCH/venvs/m2-align"
test -r "$M2_VENV/bin/activate" || { echo "Missing environment: $M2_VENV"; exit 1; }
export HF_HOME="$SCRATCH/huggingface"
export VISUAL_PIXELS=65536
if type module >/dev/null 2>&1; then
  module load StdEnv/2023 python/3.11.5 gcc/12.3 cuda/13.2 arrow/18.1.0
fi
"$M2_VENV/bin/python" -m data.prepare_table3
if [[ ! -s "$HF_HOME/hub/models--google--mt5-xl/refs/main" ]]; then
  echo "Caching google/mt5-xl for offline training"
  "$M2_VENV/bin/python" -c 'from huggingface_hub import snapshot_download; snapshot_download("google/mt5-xl", ignore_patterns=["*.h5", "*.msgpack", "*.ot", "onnx/*"])'
fi
for seed in 42 13 7; do
  python3 -m src.launch submit --approach mapping --backbone qwen-8b --encoder mt5-xl \
    --stages 1,2,3 --seed "$seed" --cg50 --no-replay --benchmarks xgqa,cvqa_mcq \
    --cvqa-pixels 602112 --skip-submitted "$@"
done
