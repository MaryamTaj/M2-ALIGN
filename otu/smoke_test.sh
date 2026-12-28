#!/usr/bin/env bash
# A few training steps of stages 2 and 3, then a few test questions. Submitted by step 6 of the guide.
set -euo pipefail
OUT="$SCRATCH/M2-ALIGN/smoke_test"
MODELS=(--backbone gemma-12b --encoder mt5-xl)
nvidia-smi

python -m src.train "${MODELS[@]}" --stage 2 --max-steps 2 \
  --save-to "$OUT/stage2/mapping.pt"
python -m src.train "${MODELS[@]}" --stage 3 --cg50 --no-replay --max-steps 2 \
  --load-from "$OUT/stage2/mapping.pt" --save-to "$OUT/stage3/mapping.pt"
python -m src.evaluate --approach mapping "${MODELS[@]}" --checkpoint "$OUT/stage3/mapping.pt" \
  --benchmark cvqa --langs bn --max-examples 5 --results "$OUT/results"
echo "SMOKE TEST PASSED"
