#!/usr/bin/env bash
# Run inside a GPU allocation with the project's Python environment active.
# Usage: bash run_cvqa_english.sh qwen-8b [full_mapping.pt] [control_mapping.pt]
set -euo pipefail
cd "$(dirname "$0")"
: "${SCRATCH:?Set SCRATCH to the parent of M2-ALIGN/data and huggingface}"
root="$SCRATCH/M2-ALIGN"
model="${1:-qwen-8b}"
case "$model" in
    qwen-8b|gemma-12b) ;;
    *) echo "Expected qwen-8b or gemma-12b" >&2; exit 1 ;;
esac
encoder=${ENCODER:-mt5-xl}
seed=${SEED:-42}
full=${2:-$root/runs/mapping_${model}_${encoder}_stages123_seed${seed}_cg50_no_replay/stage3/mapping.pt}
control=${3:-}
for ckpt in "$full" "$control"; do
    if [[ -n "$ckpt" && ! -s "$ckpt" ]]; then
        echo "Missing $ckpt. Pass the matching mapping.pt path explicitly." >&2
        exit 1
    fi
done
export VISUAL_PIXELS=602112
export HF_HOME="$SCRATCH/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
out=$(mktemp -d "$root/cvqa-english-$model.XXXXXX")
echo "Results: $out"
printf 'backbone=%s\nencoder=%s\nfull=%s\ncontrol=%s\n' "$model" "$encoder" "$full" "$control" > "$out/settings.txt"
run() {
    local row=$1
    shift
    python -m src.evaluate --backbone "$model" --benchmark cvqa_english --results "$out/$row" "$@"
}
run direct --approach direct
run full --approach mapping --encoder "$encoder" --checkpoint "$full"
if [[ -n "$control" ]]; then
    run control --approach mapping --encoder "$encoder" --checkpoint "$control"
fi
python - "$out" <<'PY'
from pathlib import Path
from statistics import mean
import json, sys

counts = dict(bn=286, ga=326, id=412, jv=297, ko=290, mn=312, pt=284, ru=200, si=225, zh=311)
print("row", *counts, "macro", sep="\t")
for path in sorted(Path(sys.argv[1]).glob("*/summary.json")):
    summary = json.loads(path.read_text())
    if {k:v["n"] for k,v in summary.items()} != counts:
        raise SystemExit(f"Unexpected panel sizes in {path}")
    scores = [summary[k]["accuracy"] for k in counts]
    print(path.parent.name, *scores, f"{mean(scores):.2f}", sep="\t")
PY
