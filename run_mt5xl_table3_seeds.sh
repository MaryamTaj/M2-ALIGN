#!/usr/bin/env bash
# Submit the mT5-XL Table 3 evaluations on Rorqual.
set -euo pipefail
name=mapping_qwen-8b_mt5-xl_stages123_seed42_cg50_no_replay
root="${SWEEP_SCRATCH:-$SCRATCH}"
if [[ -z "${SWEEP_RUN:-}${SWEEP_SCRATCH:-}" ]]; then
  for candidate in "$SCRATCH" "${SHARED_SCRATCH:-/scratch/tajm}"; do
    if [[ -r "$candidate/M2-ALIGN/runs/$name/stage2/mapping.pt" ]]; then
      root="$candidate"
      break
    fi
  done
fi
sweep="${SWEEP_RUN:-$root/M2-ALIGN/runs/$name}"
if [[ ! -r "$sweep/stage2/mapping.pt" ]]; then
  echo "Missing Stage 2 checkpoint: $sweep/stage2/mapping.pt" >&2
  echo "Set SWEEP_RUN to the shared seed-42 run and SWEEP_SCRATCH to the directory containing M2-ALIGN/data." >&2
  exit 1
fi
s2="$sweep/stage2/mapping.pt"
code=$(cd "$(dirname "$0")" && pwd)
runner="$code/job.sh"
venv="${M2_VENV:-$HOME/venvs/m2-align}"
[[ -f "$venv/bin/activate" ]] || venv="$SCRATCH/venvs/m2-align"
require() { [[ -r "$1" && -s "$1" ]] || { echo "Missing or unreadable: $1" >&2; exit 1; }; }
for f in "$s2" "$sweep/stage3/mapping.pt" "$sweep/run.json" "$runner" "$code/src/train.py" "$venv/bin/activate"; do require "$f"; done
python3 - "$sweep/run.json" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    cfg = json.load(f)
expected = dict(seed=42, encoder="mt5-xl", backbone="qwen-8b", stages=[1,2,3], cg50=True, no_replay=True)
for k, v in expected.items():
    if cfg.get(k) != v:
        sys.exit(f"Unexpected {k}: {cfg.get(k)!r} (expected {v!r})")
PY
for lang in bn zh id pt ru ko; do require "$root/M2-ALIGN/data/stage3_cg50/$lang.jsonl"; done
for lang in en de ga jv mn si; do require "$root/M2-ALIGN/data/stage3/$lang.jsonl"; done
for lang in bn de id ko pt ru zh; do require "$SCRATCH/M2-ALIGN/data/eval/xgqa/$lang.jsonl"; done
for lang in bn ga id jv ko mn pt ru si zh; do require "$SCRATCH/M2-ALIGN/data/eval/cvqa/$lang.jsonl"; done
out="${TABLE3_OUT:-$SCRATCH/M2-ALIGN/table3-mt5xl-cg50}"
mkdir "$out" || { echo "Check existing submissions in $out/jobs.tsv before retrying." >&2; exit 1; }
echo "Outputs: $out"
# Use the sweep training inputs and our own model cache and evaluation panels.
train_root="$out/train-inputs"
mkdir -p "$train_root/M2-ALIGN"
ln -s "$root/M2-ALIGN/data" "$train_root/M2-ALIGN/data"
ln -s "$SCRATCH/huggingface" "$train_root/huggingface"
git -C "$code" rev-parse HEAD > "$out/code_commit.txt"
cp "$sweep/run.json" "$out/source_run.json"
printf '%s\n' "$sweep" > "$out/source_run_path.txt"
base=(--parsable --account=def-annielee --gres=gpu:1 --cpus-per-task=8 --mem=64G --chdir="$code")
export M2_VENV="$venv"
for seed in 42 13 7; do
  ckpt="$sweep/stage3/mapping.pt"
  eval_args=("${base[@]}")
  if [[ "$seed" != 42 ]]; then
    ckpt="$out/seed$seed/stage3/mapping.pt"
    job=$(SCRATCH="$train_root" VISUAL_PIXELS=65536 sbatch "${base[@]}" --export=ALL --time=3-00:00:00 \
      --job-name="mt5xl-s$seed-train" --output="$out/train-$seed-%j.log" \
      "$runner" python -m src.train --backbone qwen-8b --encoder mt5-xl --stage 3 \
      --cg50 --no-replay --seed "$seed" --load-from "$s2" --save-to "$ckpt")
    printf '%s\ttrain\t%s\n' "$seed" "$job" | tee -a "$out/jobs.tsv"
    eval_args+=(--dependency="afterok:${job%%;*}" --kill-on-invalid-dep=yes)
  fi
  for spec in xgqa:65536 cvqa_mcq:602112; do
    bench=${spec%:*}
    job=$(VISUAL_PIXELS="${spec#*:}" sbatch "${eval_args[@]}" \
      --export=ALL --time=1-00:00:00 --job-name="mt5xl-s$seed-$bench" --output="$out/$bench-$seed-%j.log" \
      "$runner" python -m src.evaluate --approach mapping --backbone qwen-8b --encoder mt5-xl \
      --checkpoint "$ckpt" --benchmark "$bench" --results "$out/seed$seed/$bench")
    printf '%s\t%s\t%s\n' "$seed" "$bench" "$job" | tee -a "$out/jobs.tsv"
  done
done
