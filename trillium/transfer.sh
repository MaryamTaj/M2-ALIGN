#!/usr/bin/env bash
# Run locally. Never copy a virtualenv, credentials or the training corpus.
set -euo pipefail
cd "$(dirname "$0")/.."
source_host=${RORQUAL_HOST:-rorqual_m2}
target=${TRILLIUM_HOST:-santimn@trillium-gpu.scinet.utoronto.ca}
tmp=$(mktemp -d)
trap 'rm -f "$tmp/panels.tar" "$tmp/code.tar"; rmdir "$tmp"' EXIT
ssh -o RemoteCommand=none -o RequestTTY=no "$source_host" 'python3 -' \
    < trillium/export_panels.py > "$tmp/panels.tar"
tar -tf "$tmp/panels.tar" >/dev/null
# Stage the exact committed tree, including private repos, without GitHub credentials.
git rev-parse HEAD
git archive HEAD > "$tmp/code.tar"
tar -C "$tmp" -cf - panels.tar code.tar | ssh -T "$target" '
    set -eu
    cd "${SCRATCH:-/scratch/$USER}"
    dest=$(mktemp -d "$PWD/m2-trillium.XXXXXX")
    echo "Trillium working directory: $dest"
    cd "$dest"
    tar xf -
    mkdir -p ../huggingface ../M2-ALIGN/models M2-ALIGN
    ln -s ../huggingface huggingface
    ln -s ../../M2-ALIGN/models M2-ALIGN/models
    tar xf code.tar
    tar xf panels.tar -C M2-ALIGN
    rm panels.tar code.tar
    echo "cd $dest"
'
