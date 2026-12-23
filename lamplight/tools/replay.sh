#!/usr/bin/env bash
# Lamplight 0454 replay-first-parent: puts Lamplight's history since lamplight/BASE onto another llama.cpp commit, one
# step per commit on the main line (git log --first-parent). A merged pull request goes on as one step (its merge
# against its first parent), so side-branch commits that were fixed up in their merge are never replayed alone. That is
# why a plain `git rebase` used to stop on commits that need no hand (it flattens the merges).
#   bash lamplight/tools/replay.sh <onto>        start on the current branch (make a new branch first)
#   bash lamplight/tools/replay.sh --continue    after fixing a stop: git add the files, then run this
# Exits 0 when every step went on, 3 when one needs a hand (it says which and leaves the files to fix).
# Run from the repository's top folder. Used by tools/try-newer.sh and ci/try-newer-ci.sh.
set -uo pipefail
# the replay changes this very file in the work tree, so run from a copy
if [ -z "${LAMPLIGHT_REPLAY_COPY:-}" ]; then t=$(mktemp); cp "$0" "$t"; LAMPLIGHT_REPLAY_COPY=1 exec bash "$t" "$@"; fi
todo="$(git rev-parse --git-dir)/lamplight-replay-todo"
G=(git -c merge.directoryRenames=true -c merge.renameLimit=30000 -c core.editor=true)
if [ "${1:-}" = --continue ]; then
  [ -s "$todo" ] || { echo "replay: nothing to continue"; exit 1; }
  if git rev-parse -q --verify CHERRY_PICK_HEAD >/dev/null; then "${G[@]}" cherry-pick --continue || exit 3; fi
  sed -i 1d "$todo"
else
  onto=${1:?usage: replay.sh <onto> | --continue}
  base=$(tr -d '\r' < lamplight/BASE | cut -d' ' -f2)
  end=$(git rev-parse HEAD)
  git log --first-parent --reverse --format=%H "$base..$end" > "$todo"
  git -c advice.detachedHead=false reset -q --hard "$onto"
fi
total=$(wc -l < "$todo")
while [ -s "$todo" ]; do
  c=$(head -1 "$todo")
  m=(); [ "$(git rev-list --parents -n1 "$c" | wc -w)" -gt 2 ] && m=(-m 1)
  if ! "${G[@]}" cherry-pick "${m[@]}" --allow-empty --keep-redundant-commits "$c" > /dev/null 2>&1; then
    # a step that only moved files into llama.cpp/ can leave "file location" notes: those are settled already
    if [ -z "$(git diff --name-only --diff-filter=U)" ]; then "${G[@]}" cherry-pick --continue > /dev/null 2>&1 || git commit -q --allow-empty -C "$c"; else
      echo "replay: $(git log -1 --format=%s "$c") needs a hand ($(wc -l < "$todo") of $total steps left). Files:"
      git diff --name-only --diff-filter=U
      echo "Fix them, git add, then: bash lamplight/tools/replay.sh --continue"
      exit 3
    fi
  fi
  sed -i 1d "$todo"
done
rm -f "$todo"
echo "replay: all $total steps went on"
