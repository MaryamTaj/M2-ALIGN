#!/usr/bin/env bash
# Run from the existing Gemma code directory. No edits to Gemma's files.
set -eo pipefail
[[ -f otu/env.sh && -f src/launch.py ]] || { echo "Run from the Gemma code directory"; exit 1; }
source otu/env.sh
set -u
export USE_HUB_KERNELS=0 VISUAL_PIXELS=65536
unset HF_TOKEN MODELSCOPE_API_TOKEN
action=${1:-help}
shift || true
if [[ $# == 0 ]]; then set -- qwen-8b llava-ov-8b; fi
for model in "$@"; do
  case "$model" in
    qwen-8b|llava-ov-8b) ;;
    *) echo "Unsupported backbone: $model" >&2; exit 1 ;;
  esac
done
case "$action" in
  download)
    unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
    python - "$@" <<'PY'
import sys
from otu import download_models as d
extra = {
    "qwen-8b": ("Qwen/Qwen3-VL-8B-Instruct", "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"),
    "llava-ov-8b": ("lmms-lab/LLaVA-OneVision-1.5-8B-Instruct", "e137910552d616eb0f7305147ca054311a90c542"),
}
d.MODELS = dict(extra[name] for name in sys.argv[1:])
d.main()
PY
    ;;
  smoke)
    for model in "$@"; do
      sbatch --job-name="smoke-$model" --gres="gpu:$M2_TRAIN_GPU:1" --time=02:00:00 \
        --chdir="$PWD" --output="$SCRATCH/smoke_${model}_%j.log" job.sh \
        env USE_HUB_KERNELS=0 bash -ec '
          m=$1
          out="$SCRATCH/M2-ALIGN/smoke_test/$m/$SLURM_JOB_ID"
          flags=(--backbone "$m" --encoder mt5-xl)
          export VISUAL_PIXELS=65536
          python -m src.train "${flags[@]}" --stage 2 --max-steps 2 --one-epoch --save-to "$out/stage2/mapping.pt"
          python -m src.train "${flags[@]}" --stage 2 --max-steps 2 --one-epoch --save-to "$out/stage2/mapping.pt"
          python -m src.train "${flags[@]}" --stage 3 --max-steps 2 --one-epoch --cg50 --no-replay \
            --load-from "$out/stage2/mapping.pt" --save-to "$out/stage3/mapping.pt"
          for bench in xgqa cvqa cvqa_english; do
            if [[ "$bench" != xgqa ]]; then export VISUAL_PIXELS=602112; fi
            python -m src.evaluate --approach mapping "${flags[@]}" --checkpoint "$out/stage3/mapping.pt" \
              --benchmark "$bench" --langs bn --max-examples 5 --results "$out/$bench"
          done
          echo "SMOKE TEST PASSED: $m"
        ' bash "$model"
    done
    ;;
  preview|submit)
    extra=()
    if [[ "$action" == preview ]]; then extra=(--dry-run); fi
    for model in "$@"; do
      for seed in 42 13 7; do
        python3 -m src.launch submit --approach mapping --backbone "$model" --encoder mt5-xl \
          --stages 2,3 --seed "$seed" --cg50 --no-replay --epoch-jobs --skip-submitted \
          --benchmarks xgqa,cvqa,cvqa_english --cvqa-pixels 602112 ${extra[@]+"${extra[@]}"}
      done
    done
    ;;
  *) echo "Usage: bash otu-extra.sh download|smoke|preview|submit [qwen-8b] [llava-ov-8b]"; exit 1 ;;
esac
