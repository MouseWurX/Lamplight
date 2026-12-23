#!/usr/bin/env bash
# Lamplight 0452 root-cleanup: put llama.cpp's own files in llama.cpp/, so the top folder holds only Lamplight's:
#   .github/ (our workflows)  .gitattributes  .gitignore  CLAUDE.md  LICENSE  README.md  lamplight/  llama.cpp/
# Run from the repository root on a clean tree; it only does `git mv` (nothing is deleted) and is safe to run again:
# anything already in llama.cpp/ stays, anything new at the top that isn't ours moves in.
# lamplight/tools/try-newer.sh runs it after replaying our older commits onto a newer llama.cpp tag.
set -euo pipefail
[ -d lamplight ] && [ -e .git ] || { echo "run from the Lamplight repository root" >&2; exit 2; }
mkdir -p llama.cpp
keep=" .git .github .gitattributes .gitignore CLAUDE.md LICENSE README.md lamplight llama.cpp "
mv_in() { # mv_in <top-level path> [name inside llama.cpp/]
  local src=$1 dst=llama.cpp/${2:-$1}
  [ -e "$dst" ] && { echo "llama-subfolder: $dst already there, left $src" >&2; return 0; }
  mkdir -p "$(dirname "$dst")"; git mv -k "$src" "$dst"
}
# Upstream files that share a name with ours: their README and AGENTS.md, their .gitignore, their .github extras.
[ -e README-llama.cpp.md ] && mv_in README-llama.cpp.md README.md
if [ -e AGENTS.md ]; then mv_in AGENTS.md; fi
if [ -f .gitignore ] && ! grep -q '^# Lamplight top-level ignores' .gitignore; then
  mv_in .gitignore
  printf '# Lamplight top-level ignores (llama.cpp/.gitignore covers llama.cpp/)\n/build*/\n__pycache__/\n*.pyc\n.venv/\n' > .gitignore
  git add .gitignore
fi
for p in .github/*; do
  [ "$p" = .github/workflows ] && continue
  [ -e "$p" ] && mv_in "$p"
done
# LICENSE stays at the top unchanged (it covers the whole repo); llama.cpp's CMake installs llama.cpp/LICENSE.
if [ -f LICENSE ] && [ ! -e llama.cpp/LICENSE ]; then cp LICENSE llama.cpp/LICENSE; git add llama.cpp/LICENSE; fi
shopt -s dotglob nullglob
for p in *; do
  case "$keep" in *" $p "*) continue;; esac
  git ls-files --error-unmatch "$p" >/dev/null 2>&1 || continue   # untracked (a build folder): leave it
  mv_in "$p"
done
echo "llama-subfolder: top folder now: $(ls -A | grep -v '^\.git$' | tr '\n' ' ')"
