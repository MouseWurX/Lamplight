#!/usr/bin/env bash
# For .github/workflows/lamplight-newer.yml: replays Lamplight's commits (everything since lamplight/BASE) onto a newer
# llama.cpp tag with git's three-way merge, in the checkout ./llama.cpp, on a throwaway branch (nothing is pushed).
# Usage: bash llama.cpp/lamplight/ci/try-newer-ci.sh [NEW_TAG] [OUT_DIR]
#   NEW_TAG  default: the newest bNNNN tag on ggml-org/llama.cpp
#   OUT_DIR  default: ./try-newer; OUT_DIR/patches gets each moved commit as a patch file when all go on
# Prints "result=..." lines for the workflow; exits 0 when every commit went on, 3 when one needs a hand
# (OUT_DIR/conflict.txt says which), 4 when there is nothing newer. (By hand, use lamplight/tools/try-newer.sh.)
set -euo pipefail
url=https://github.com/ggml-org/llama.cpp.git
out=$(mkdir -p "${2:-try-newer}" && cd "${2:-try-newer}" && pwd)
cd llama.cpp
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
if ! g rebase -q --onto "$new" "$old_sha" > "$out/rebase.log" 2>&1; then
  name=$(g log -1 --format=%s REBASE_HEAD 2>/dev/null || echo unknown)
  { echo "$name does not go onto llama.cpp $new on its own. These files need a hand:"; g diff --name-only --diff-filter=U; } > "$out/conflict.txt"
  g rebase --abort || true
  cat "$out/conflict.txt"
  echo "result=needs-a-hand"
  echo "result.patch=$name"
  exit 3
fi
g format-patch -q -o "$out/patches" "$new..HEAD"
echo "result=applied"
