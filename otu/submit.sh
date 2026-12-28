#!/usr/bin/env bash
# Submit the whole experiment: 6 training jobs in a chain, then 3 evaluation jobs.
# Add --dry-run to print the jobs without submitting them.
set -euo pipefail
cd "$(dirname "$0")/.."
source otu/env.sh
python3 -m src.launch submit --approach mapping --backbone gemma-12b --encoder mt5-xl \
  --stages 2,3 --seed 42 --cg50 --no-replay --epoch-jobs \
  --benchmarks xgqa,cvqa,cvqa_english "$@"
