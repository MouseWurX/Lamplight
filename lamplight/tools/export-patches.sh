#!/usr/bin/env bash
# Writes Lamplight's history since lamplight/BASE as numbered .patch files, for anyone who wants plain patch files to
# apply to an untouched llama.cpp checkout (git apply, in order).
#   lamplight/tools/export-patches.sh [out-dir]   (default: patches/)
# Lamplight 0454: one patch per commit on the main line (git log --first-parent); a merged pull request is one patch
# (its merge against its first parent). Flattening the side-branch commits instead (plain format-patch) gave patches
# that don't apply in order, as 0203's did.
# Lamplight 0452: llama.cpp's files live in llama.cpp/ since the root cleanup. Later patches are written relative to
# llama.cpp/; the move's own patch holds only its few real changes to llama.cpp's files, not the renames.
set -euo pipefail
out=${1:-patches}
base=$(tr -d '\r' < lamplight/BASE | cut -d' ' -f2)
mkdir -p "$out"
move=$(git log --format=%H -1 --grep '^Lamplight 0452 root-cleanup: llama.cpp' "$base..HEAD" || true)
OLD=(. ':!lamplight' ':!.github' ':!README.md' ':!README-llama.cpp.md' ':!CLAUDE.md' ':!.gitattributes')
n=0; after=0
for c in $(git log --first-parent --reverse --format=%H "$base..HEAD"); do
  [ "$c" = "$move" ] && after=1
  if [ "$c" = "$move" ]; then   # old top tree against the new llama.cpp/ tree
    a="$c^"; b="$c:llama.cpp"; spec=("${OLD[@]}"); rel=()
  elif [ "$after" = 1 ]; then
    a="$c^1"; b="$c"; spec=(llama.cpp ':!llama.cpp/README.md'); rel=(--relative=llama.cpp)
  else
    a="$c^1"; b="$c"; spec=("${OLD[@]}"); rel=()
  fi
  git diff --quiet "${rel[@]}" "$a" "$b" -- "${spec[@]}" && continue   # nothing for llama.cpp in this step
  n=$((n + 1))
  slug=$(git log -1 --format=%s "$c" | tr -c 'A-Za-z0-9.\n_-' '-' | sed 's/--*/-/g; s/^-//' | cut -c1-52 | sed 's/-$//')
  f=$(printf '%s/%04d-%s.patch' "$out" "$n" "$slug")
  { git log -1 --format="From %H Mon Sep 17 00:00:00 2001%nFrom: %an <%ae>%nDate: %aD%nSubject: [PATCH] %s%n%n%b%n---" "$c"
    git diff --stat "${rel[@]}" "$a" "$b" -- "${spec[@]}"; echo
    git diff --binary --full-index "${rel[@]}" "$a" "$b" -- "${spec[@]}"
  } > "$f"
done
echo "$n"
