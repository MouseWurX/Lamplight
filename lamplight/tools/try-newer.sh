#!/usr/bin/env bash
# Puts Lamplight's commits on a newer llama.cpp tag, on a new branch, without touching the current one.
#   lamplight/tools/try-newer.sh b12400
# Every Lamplight commit since lamplight/BASE is replayed with git's three-way merge, so a patch whose
# surrounding lines only moved still goes on. A commit that needs a hand stops the rebase and says which.
set -euo pipefail
tag=${1:?usage: lamplight/tools/try-newer.sh <llama.cpp tag, like b12400>}
base=$(cut -d' ' -f1 lamplight/BASE)
git remote get-url upstream >/dev/null 2>&1 || git remote add upstream https://github.com/ggml-org/llama.cpp
git fetch upstream "refs/tags/$tag:refs/tags/$tag" "refs/tags/$base:refs/tags/$base"
git switch -c "try-$tag"
# 0452: a new upstream file under a moved folder goes into llama.cpp/ (directoryRenames) instead of stopping
if git -c merge.directoryRenames=true -c merge.renameLimit=30000 rebase --onto "$tag" "$base"; then
  # Lamplight 0452: new top-level files of the newer tag go into llama.cpp/ too
  bash lamplight/tools/llama-subfolder.sh
  echo "$tag $(git rev-parse "$tag^{commit}")" > lamplight/BASE
  git add lamplight/BASE
  git commit -qam "Lamplight on llama.cpp $tag" && echo "All commits went on $tag. Build and test before merging."
else
  echo "Stopped on the commit above. Fix it, git add, git rebase --continue."
fi
