#!/usr/bin/env bash
# Lamplight 0452 root-cleanup: merge Lamplight (or any branch) into a work branch made before or after 0452.
# Usage, from the repo's top folder: bash lamplight/tools/merge-lamplight.sh [branch]   (default: origin/lamplight)
# git alone flags each new file under a moved folder as a "file location" conflict, and a file changed a lot on both
# sides can lose its rename and show as modify/delete. This puts new files under llama.cpp/, three-way merges such a
# file into its llama.cpp/ copy, and sweeps anything left at the top into llama.cpp/. Real content conflicts stay for
# you, as in any merge. Nothing is committed while a conflict is left.
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
other=${1:-origin/lamplight}
git -c merge.renameLimit=30000 -c merge.directoryRenames=true merge --no-edit "$other"
rc=$?
[ "$rc" = 0 ] && { bash lamplight/tools/llama-subfolder.sh > /dev/null; git diff --cached --quiet || git commit -qm "Lamplight 0452 root-cleanup: new top-level files from $other into llama.cpp/"; exit 0; }
base=$(git merge-base HEAD MERGE_HEAD)
# modify/delete where one side moved the file into llama.cpp/: three-way merge both sides' changes into llama.cpp/<path>
side() { if git cat-file -e "$1:$2" 2>/dev/null; then git show "$1:$2"; else git show "$1:llama.cpp/$2" 2>/dev/null; fi; }
for p in $(git diff --name-only --diff-filter=U); do
  case "$p" in llama.cpp/*|lamplight/*|.github/*) continue;; esac
  git cat-file -e "HEAD:$p" 2>/dev/null && git cat-file -e "MERGE_HEAD:$p" 2>/dev/null && continue  # both kept it: a plain conflict
  t=$(mktemp -d)
  side HEAD "$p" > "$t/ours"; side MERGE_HEAD "$p" > "$t/theirs"; side "$base" "$p" > "$t/base"
  [ -s "$t/ours" ] && [ -s "$t/theirs" ] || { rm -rf "$t"; continue; }
  mkdir -p "llama.cpp/$(dirname "$p")"
  if git merge-file -L ours -L base -L theirs "$t/ours" "$t/base" "$t/theirs"; then
    cp "$t/ours" "llama.cpp/$p"; git add "llama.cpp/$p"; echo "merge-lamplight: $p merged into llama.cpp/$p"
  else
    cp "$t/ours" "llama.cpp/$p"; echo "merge-lamplight: $p merged into llama.cpp/$p WITH CONFLICTS; fix them there, then git add llama.cpp/$p"
  fi
  git rm -q --cached "$p" 2>/dev/null; rm -f "$p"; rm -rf "$t"
done
left=$(git diff --name-only --diff-filter=U)
[ -n "$left" ] && { echo "merge-lamplight: still to fix by hand:"; echo "$left"; echo "then: git add <files> && bash lamplight/tools/llama-subfolder.sh && git commit"; exit 1; }
bash lamplight/tools/llama-subfolder.sh > /dev/null
git commit -q --no-edit && echo "merge-lamplight: merged $other"
