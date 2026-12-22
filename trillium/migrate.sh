#!/bin/bash
# Launch from the local checkout. Globus transports only the training archive.
set -euo pipefail
cd "$(dirname "$0")/.."
git archive HEAD src/train.py trillium/start_training.sh trillium/train_seeds.py trillium/pack_training.py trillium/cache_training.sh |
    ssh -T "${TRILLIUM_HOST:-santimn@trillium-gpu.scinet.utoronto.ca}" '
        set -eu
        cd /scratch/santimn/m2-trillium.qlGGBD
        test -s M2-ALIGN/data/eval/xgqa/bn.jsonl
        test -s M2-ALIGN/data/eval/cvqa/bn.jsonl
        tar xf -
        echo "Trillium training scripts installed in $PWD"
    '
git archive HEAD src/cultural.py trillium/pack_training.py trillium/pack.sh |
    ssh -o RemoteCommand=none -o RequestTTY=no "${RORQUAL_HOST:-rorqual_m2}" '
        set -eu
        cd "$(mktemp -d "$SCRATCH/m2-export.XXXXXX")"
        tar xf -
        module load StdEnv/2023 python/3.11.5
        python -m trillium.pack_training --submit
    '
