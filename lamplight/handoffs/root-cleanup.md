# Handoff: 0452 root-cleanup (llama.cpp's files in `llama.cpp/`)

**Where it stands:** the move and every reader fix are in one commit, `Lamplight 0452 root-cleanup`. See
`ENGINE-MAP.md` section `0452-root-cleanup` for the full list of what changed and why.

**How readers find the code:** `llama.cpp/` when `llama.cpp/CMakeLists.txt` exists, else the top folder. Workflows,
`ci/prepare.sh`, `ci/check-no-data-out.sh`, `tools/capabilities.py`, the tests under `tests/` and the bench kits
(`code_dir` in each `pod-bench.sh`) all do this, so a pinned pre-move commit still builds and tests.

**Moving to a newer llama.cpp:** `tools/try-newer.sh` (or the weekly `ci/try-newer-ci.sh`) replays, then runs
`tools/llama-subfolder.sh` for new top-level upstream files. `tools/export-patches.sh` splits the patch series at the
0452 commit and makes later patches relative to `llama.cpp/`.

**Work branches made before the move:** run `bash lamplight/tools/merge-lamplight.sh` (fetch first; it merges
`origin/lamplight`). Plain `git merge` flags each new file under a moved folder as a "file location" conflict, and a
file changed a lot on both sides can come back as modify/delete; the script settles both (tested on all 19 open PRs:
what is left is only the conflicts they already had with Lamplight, plus `lamplight/tools/CONTEXT.md` for PR 194 and
`ci/check-no-data-out.sh` for PR 69). Check afterwards that `git ls-tree --name-only HEAD` shows only the
top-level entries `ci/check-paths.sh` allows; if anything new sits at the top, run `tools/llama-subfolder.sh` and
commit. Tests a branch adds under `tests/` should use the same code-root line as the others.

**Outside this repo:** the npc job scripts (build.cmd and friends) build from `<clone>/llama.cpp` when it exists
(runner thread, Dec 23). Per-job `run-*.ps1` scripts at post-move commits need `llama.cpp\` in code paths
(`tools\mtmd`, `gguf-py`, `include`); `lamplight\` paths are unchanged.

**Left for the owner (nothing deleted):** none of the moved files is dead; old links to
`github.com/MouseWurX/Lamplight/blob/lamplight/<path>` for code paths now need `llama.cpp/` in front.
