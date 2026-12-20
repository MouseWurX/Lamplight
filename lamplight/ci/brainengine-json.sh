#!/usr/bin/env bash
# Lamplight 0337: writes bob-brainengine.json beside llama-server, so Bob reads the true build (handoffs #69: a folder
# without it reads as build 0 and Bob refuses Qwen 4). Run by .github/workflows/lamplight.yml for every download, and
# by hand for every engine folder built on a desktop (bash or Git Bash):
#   bash lamplight/ci/brainengine-json.sh <folder with llama-server> [<N>b<llama.cpp build>] [<llama.cpp tag>] [<commit>]
# Left out: N from lamplight/VERSION, the tag from lamplight/BASE, the commit from git, all read from this checkout.
set -euo pipefail
here="$(cd "$(dirname "$0")/../.." && pwd)"
dir="$1"
tag="${3:-$(awk '{print $1; exit}' "$here/lamplight/BASE")}"
bev="${2:-$(tr -d ' \r\n' < "$here/lamplight/VERSION")b${tag#b}}"
sha="${4:-$(git -C "$here" rev-parse HEAD 2>/dev/null || echo unknown)}"
ver="${bev%%b*}"
case "$ver" in ''|*[!0-9]*) echo "brainengine-json: bad version '$bev'" >&2; exit 1;; esac
case "${tag#b}" in ''|*[!0-9]*) echo "brainengine-json: bad llama.cpp tag '$tag'" >&2; exit 1;; esac
at="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
# Bob (handoffs #69): "version" is the release tag string (a plain number reads as engine 0); "base" the llama.cpp tag.
# Bob ignores the rest. "print" (the download's sha256) can't sit inside the download, so Bob fills it on install.
# 0359: BE_CUDA (set by the Linux pack step when the download carries our libggml-cuda.so) = the CUDA version it was
# built with, which is the official Ubuntu CUDA build to put it over (e.g. "12.8").
cuda=""
case "${BE_CUDA:-}" in '') ;; *[!0-9.]*) echo "brainengine-json: bad CUDA version '$BE_CUDA'" >&2; exit 1;; *) cuda=$(printf ',\n  "cuda": "%s"' "$BE_CUDA");; esac
printf '{\n  "version": "lamplight-%s",\n  "base": "%s",\n  "at": "%s",\n  "engine": "lamplight",\n  "name": "lamplight-%s",\n  "llamaBuild": %s,\n  "commit": "%s"%s\n}\n' \
  "$bev" "$tag" "$at" "$bev" "${tag#b}" "$sha" "$cuda" > "$dir/bob-brainengine.json"
cat "$dir/bob-brainengine.json"
