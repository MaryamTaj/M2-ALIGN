#!/usr/bin/env bash
# Put everything to send back into one file. Leaves out the large resume files.
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$SCRATCH/M2-ALIGN"
tar -czf "$SCRATCH/m2align_results.tar.gz" --exclude=training_state.pt runs
ls -lh "$SCRATCH/m2align_results.tar.gz"
