#!/usr/bin/env bash
# Gets the checked-out Lamplight tree ready to build (0452: run from the repository root; the code is in llama.cpp/), for .github/workflows/lamplight.yml.
#   - --version says the llama.cpp build it sits on (b12359), not the count of a shallow clone.
#   - WITHOUT="0102 0103" leaves out the commits for those patch numbers (git revert, newest first), for a before/after pair.
#   - With "env": writes TAG (llama.cpp tag) and BEV (the build name, like 46b12359) to $GITHUB_ENV.
# Run from the repository root.
set -euo pipefail
cd "$(dirname "$0")/../.."
C=.; [ -f llama.cpp/CMakeLists.txt ] && C=llama.cpp
read -r tag sha < <(tr -d '\r' < lamplight/BASE)
git cat-file -e "$sha^{commit}" || { echo "The llama.cpp commit under Lamplight ($sha) is not in this checkout: fetch deeper"; exit 1; }
sed -i "s/set(BUILD_NUMBER \${COUNT})/set(BUILD_NUMBER ${tag#b})/" "$C/cmake/build-info.cmake"
if [ -n "${WITHOUT:-}" ]; then
  git -c user.name=ci -c user.email=ci@localhost stash -q || true
  for n in $(echo "$WITHOUT" | tr ' ' '\n' | sort -r); do
    c=$(git log --format=%H --grep "^Lamplight $n " "$sha..HEAD")
    [ -n "$c" ] || { echo "No Lamplight commit for patch $n"; exit 1; }
    echo "left out: $(git log --no-walk --format=%s $c | tr '\n' ';')"
    git -c user.name=ci -c user.email=ci@localhost revert --no-edit $c
  done
  git -c user.name=ci -c user.email=ci@localhost stash pop -q || true
fi
# Lamplight 0321: no build goes out without 0298 (no data out), not even a before/after pair (WITHOUT)
bash lamplight/ci/check-no-data-out.sh
if [ "${1:-}" = env ]; then
  echo "TAG=$tag" >> "$GITHUB_ENV"
  echo "BEV=$(tr -d ' \r\n' < lamplight/VERSION)b${tag#b}" >> "$GITHUB_ENV"
fi
