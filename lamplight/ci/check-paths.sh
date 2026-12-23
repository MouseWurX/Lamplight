#!/usr/bin/env bash
# Lamplight 0323 icm-cleanup: fails when a path that a workflow, CI script, kit or guide file names is missing.
# Catches a moved or renamed file before it breaks a live reader (workflows, the stand-in dispatcher and npc runner,
# pods). Run from the repository root. Plain greps, no build, a few seconds.
set -uo pipefail
fail=0
# Paths a tool writes (outputs), not reads.
WRITTEN='lamplight/ci/open-prs.txt lamplight/vulkan-tuning/'
miss() { echo "check-paths: $1 names '$2', which is missing"; fail=1; }

# 1. Full paths under lamplight/ named by workflows, CI scripts, tools and kits.
for f in .github/workflows/*.yml lamplight/ci/*.sh lamplight/ci/*.mjs lamplight/tools/* lamplight/bench/*/*.sh \
         lamplight/bench/*/*.mjs lamplight/bench/*/*.py; do
  [ -f "$f" ] || continue
  for p in $(grep -oE '(^|[^A-Za-z0-9_/$.{}-])lamplight/[A-Za-z0-9_./-]+' "$f" | sed -E 's#^[^l]##; s#[.,:;)]+$##' | sort -u); do
    case " $WRITTEN " in *" $p "*) continue;; esac
    case "$p" in *NAME*|*NNNN*|*XXXX*) continue;; esac  # placeholders in comments
    [ -e "$p" ] || [ -e "${p%/}" ] || miss "$f" "$p"
  done
done

# 2. Files the stand-in kit copies to pods and to the desktop runner (const KIT = [...] in each script).
for f in lamplight/bench/standin/dispatch.mjs lamplight/bench/standin/npc-runner.mjs; do
  [ -f "$f" ] || continue
  for k in $(grep -E '^const KIT = \[' "$f" | grep -oE '"[^"]+"' | tr -d '"'); do
    [ -e "lamplight/bench/standin/$k" ] || miss "$f" "lamplight/bench/standin/$k"
  done
done

# 3. Relative links in the guide files (AGENTS.md, README.md, CONTEXT.md under lamplight/).
for f in lamplight/AGENTS.md lamplight/README.md $(find lamplight -name CONTEXT.md) lamplight/_archive/README.md; do
  [ -f "$f" ] || continue
  d=$(dirname "$f")
  for l in $(grep -oE '\]\([^)#]+' "$f" | sed 's/^](//'); do
    case "$l" in http*|mailto:*) continue;; esac
    [ -e "$d/$l" ] || miss "$f" "$l"
  done
done

# 4. Lamplight 0452 root-cleanup: the top folder holds only these, and the front README's relative links and pictures
#    resolve. llama.cpp's files go in llama.cpp/ (lamplight/tools/llama-subfolder.sh puts new upstream ones there).
TOP=" .gitattributes .github .gitignore CLAUDE.md LICENSE README.md lamplight llama.cpp "
for e in $(git ls-tree --name-only HEAD 2>/dev/null); do
  case "$TOP" in *" $e "*) ;; *) echo "check-paths: '$e' is in the top folder; llama.cpp's files go in llama.cpp/ (run lamplight/tools/llama-subfolder.sh)"; fail=1;; esac
done
for l in $(grep -oE '(\]\(|src=")[^)"#]+' README.md | sed -E 's/^(\]\(|src=")//'); do
  case "$l" in http*|mailto:*) continue;; esac
  [ -e "$l" ] || miss README.md "$l"
done

[ "$fail" = 0 ] && echo "check-paths: every named path is there"
exit "$fail"
