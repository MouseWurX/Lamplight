#!/usr/bin/env bash
# Writes every Lamplight commit since lamplight/BASE as a numbered .patch file, for anyone who wants plain
# patch files to apply to an untouched llama.cpp checkout (git apply, in order).
#   lamplight/tools/export-patches.sh [out-dir]   (default: patches/)
# Lamplight 0452: since the root cleanup llama.cpp's files live in llama.cpp/. Commits after that move are written
# relative to llama.cpp/ (so they still apply to a plain llama.cpp checkout); the move's own patch holds only its
# few real changes to llama.cpp's files, not the renames.
set -euo pipefail
out=${1:-patches}
base=$(cut -d' ' -f2 lamplight/BASE)
mkdir -p "$out"
move=$(git log --format=%H -1 --grep '^Lamplight 0452 root-cleanup' "$base..HEAD" || true)
if [ -z "$move" ]; then
  git format-patch -q --no-signature -o "$out" "$base..HEAD" -- . ':!lamplight' ':!.github' ':!README.md' ':!README-llama.cpp.md'
else
  git format-patch -q --no-signature -o "$out" "$base..$move^" -- . ':!lamplight' ':!.github' ':!README.md' ':!README-llama.cpp.md'
  # the move commit: only its real changes to llama.cpp's files (the old top tree against the new llama.cpp/ tree)
  n=$(ls "$out" | wc -l); n=$((n + 1))
  f=$(printf '%s/%04d-Lamplight-0452-root-cleanup.patch' "$out" "$n")
  { git log -1 --format='From %H Mon Sep 17 00:00:00 2001%nFrom: %an <%ae>%nDate: %aD%nSubject: [PATCH] %s%n%n%b%n---' "$move"
    git diff --stat "$move^" "$move:llama.cpp" -- . ':!lamplight' ':!.github/workflows' ':!README.md' ':!README-llama.cpp.md' ':!CLAUDE.md' ':!.gitattributes'
    git diff --binary "$move^" "$move:llama.cpp" -- . ':!lamplight' ':!.github/workflows' ':!README.md' ':!README-llama.cpp.md' ':!CLAUDE.md' ':!.gitattributes'
  } > "$f"
  git format-patch -q --no-signature --start-number $((n + 1)) --relative=llama.cpp -o "$out" "$move..HEAD" -- llama.cpp ':!llama.cpp/README.md'
fi
ls "$out" | wc -l
