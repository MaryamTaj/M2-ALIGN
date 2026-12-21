#!/bin/bash
# Each benchmark is released only after its own smoke test succeeds.
set -euo pipefail
cd "$(dirname "$0")/.."
preview=false
if [[ ${1:-} == --dry-run ]]; then preview=true; shift; fi
resume=""
if [[ ${1:-} == --resume ]]; then
    resume=$(cd "${2:?Provide the results directory}" && pwd)
    [[ -s "$resume/jobs.tsv" ]] || { echo "Missing $resume/jobs.tsv" >&2; exit 1; }
    shift 2
    [[ $# -gt 0 ]] || { echo "Specify the model to resume" >&2; exit 1; }
fi
if [[ $# == 0 ]]; then set -- pangea-7b aya-vision-8b llava-ov-8b-vfa; fi
for model in "$@"; do
    case "$model" in
        pangea-7b|aya-vision-8b|llava-ov-8b-vfa) ;;
        *) echo "Unknown comparison model: $model" >&2; exit 1 ;;
    esac
done
out="$PWD/preview"
if ! $preview; then
    [[ -s M2-ALIGN/data/eval/xgqa/bn.jsonl && -s M2-ALIGN/data/eval/cvqa/bn.jsonl ]] || {
        echo "Run from a staged Trillium checkout with both datasets." >&2; exit 1;
    }
    out=${resume:-$(mktemp -d "$PWD/results.XXXXXX")}
    echo "Results: $out"
fi
submit() {
    local name=$1 limit=$2
    shift 2
    if [[ -n $resume ]]; then
        local saved
        saved=$(awk -v key="$name" '$1 == key {print $2}' "$resume/jobs.tsv")
        if [[ -n $saved ]]; then
            [[ $saved =~ ^[0-9]+$ ]] || { echo "Invalid or duplicate job for $name" >&2; return 1; }
            echo "Already submitted: $name $saved" >&2
            echo "$saved"
            return
        fi
    fi
    local cmd=(sbatch --parsable --account="${M2_ACCOUNT:-def-annielee}" --nodes=1 --ntasks=1
        --gpus-per-node=1 --time="$limit" --chdir="$PWD" --job-name="$name"
        --output="$out/${name}_%j.log" "$@")
    if $preview; then
        printf '%q ' "${cmd[@]}" >&2
        echo >&2
        echo 12345
    else
        local id
        id=$(env -u HF_TOKEN -u MODELSCOPE_API_TOKEN "${cmd[@]}") || return 1
        id=${id%%;*}
        [[ $id =~ ^[0-9]+$ ]] || return 1
        printf '%s\t%s\n' "$name" "$id" | tee -a "$out/jobs.tsv" >&2
        echo "$id"
    fi
}
for model in "$@"; do
    depends=()
    if [[ $model == llava-ov-8b-vfa && ! -s M2-ALIGN/models/llava-ov-8b-vfa/vfa_merge.json ]]; then
        if [[ ${VFA_JOB:-} =~ ^[0-9]+$ ]]; then
            depends=(--dependency="afterok:$VFA_JOB")
        elif ! $preview; then
            echo "VFA missing. Run bash trillium/vfa.sh and use the printed submission command." >&2
            exit 1
        fi
    fi
    for bench in xgqa cvqa_mcq; do
        pixels=65536
        limit=24:00:00
        if [[ $bench == cvqa_mcq ]]; then pixels=602112; limit=12:00:00; fi
        run=(trillium/job.sh env VISUAL_PIXELS="$pixels" python -m src.evaluate
             --approach direct --backbone "$model" --benchmark "$bench")
        smoke=$(submit "test-$model-$bench" 00:30:00 ${depends[@]+"${depends[@]}"} "${run[@]}" \
            --max-examples 1 --results "$out/smoke/$model/$bench")
        gate=(--dependency="afterok:$smoke")
        if [[ -n $resume && -s $resume/smoke/$model/$bench/summary.json ]]; then
            # A completed job can expire from Slurm's dependency database.
            state=$(sacct -X -n -P -j "$smoke" --format=State | head -n 1)
            if [[ $state == COMPLETED ]]; then gate=(); fi
        fi
        submit "$model-$bench" "$limit" ${gate[@]+"${gate[@]}"} \
            "${run[@]}" --results "$out/full/$model/$bench" >/dev/null
    done
done
