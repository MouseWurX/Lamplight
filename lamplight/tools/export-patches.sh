#!/usr/bin/env bash
# Writes every Lamplight commit since lamplight/BASE as a numbered .patch file, for anyone who wants plain
# patch files to apply to an untouched llama.cpp checkout (git apply, in order).
#   lamplight/tools/export-patches.sh [out-dir]   (default: patches/)
set -euo pipefail
out=${1:-patches}
base=$(cut -d' ' -f2 lamplight/BASE)
mkdir -p "$out"
git format-patch -q --no-signature -o "$out" "$base..HEAD" -- . ':!lamplight' ':!.github' ':!README.md' ':!README-llama.cpp.md'
ls "$out" | wc -l
