#!/usr/bin/env bash
# For .github/workflows/lamplight-newer.yml: replays Lamplight's commits (everything since lamplight/BASE) onto a newer
# llama.cpp tag with git's three-way merge, in this checkout, on a throwaway branch (nothing is pushed).
# Usage: bash lamplight/ci/try-newer-ci.sh [NEW_TAG] [OUT_DIR]
#   NEW_TAG  default: the newest bNNNN tag on ggml-org/llama.cpp
#   OUT_DIR  default: ./try-newer; OUT_DIR/patches gets each moved commit as a patch file when all go on
# Prints "result=..." lines for the workflow; exits 0 when every commit went on, 3 when one needs a hand
# (OUT_DIR/conflict.txt says which), 4 when there is nothing newer. (By hand, use lamplight/tools/try-newer.sh.)
set -euo pipefail
url=https://github.com/ggml-org/llama.cpp.git
out=$(mkdir -p "${2:-try-newer}" && cd "${2:-try-newer}" && pwd)
cd "$(dirname "$0")/../.."
read -r old old_sha < <(tr -d '\r' < lamplight/BASE)
new=${1:-$(git ls-remote --tags "$url" 'b*' | sed -n 's#.*refs/tags/\(b[0-9]*\)$#\1#p' | sort -V | tail -1)}
echo "result.old=$old"
echo "result.new=$new"
if [ "${old#b}" -ge "${new#b}" ] 2>/dev/null; then echo "result=nothing-newer"; exit 4; fi
g() { git -c user.name="Lamplight check" -c user.email=lamplight@localhost -c advice.detachedHead=false "$@"; }
g fetch -q "$url" "refs/tags/$new:refs/tags/$new"
g cat-file -e "$old_sha^{commit}"
rm -rf "$out/patches"; mkdir -p "$out/patches"
g switch -q -c "try-$new"
# Lamplight 0454: one step per main-line commit (tools/replay.sh); a plain rebase flattened the merges and stopped on
# side-branch commits that need no hand.
export GIT_AUTHOR_NAME="Lamplight check" GIT_AUTHOR_EMAIL=lamplight@localhost GIT_COMMITTER_NAME="Lamplight check" GIT_COMMITTER_EMAIL=lamplight@localhost
rc=0; bash lamplight/tools/replay.sh "$new" > "$out/rebase.log" 2>&1 || rc=$?
if [ "$rc" != 0 ]; then
  name=$(g log -1 --format=%s CHERRY_PICK_HEAD 2>/dev/null || echo unknown)
  left=$(sed -n 's/.*(\([0-9]*\) of \([0-9]*\) steps left).*/\1 of \2/p' "$out/rebase.log")
  { echo "$name does not go onto llama.cpp $new on its own ($left steps left). These files need a hand:"; g diff --name-only --diff-filter=U; } > "$out/conflict.txt"
  g cherry-pick --abort 2>/dev/null || true; rm -f "$(git rev-parse --git-dir)/lamplight-replay-todo"
  cat "$out/conflict.txt"
  echo "result=needs-a-hand"
  echo "result.patch=$name"
  exit 3
fi
# Lamplight 0452: llama.cpp's files live in llama.cpp/. The replayed move commit took the old tag's files there (and
# git's directory-rename detection took new files inside moved folders); new top-level files of $new go in now.
bash lamplight/tools/llama-subfolder.sh > "$out/subfolder.log" 2>&1
if ! g diff --cached --quiet; then g commit -q -m "Lamplight 0452 root-cleanup: llama.cpp $new's new top-level files into llama.cpp/"; fi
g format-patch -q -o "$out/patches" "$new..HEAD"
echo "result=applied"
