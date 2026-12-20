# Handoff: one main branch (Lamplight 0357)

Goal (owner, Dec 20, 2026): "Lamplight /is/ the main branch." `lamplight` is the one branch everything merges into;
every other branch is a work branch until it merges. Lamplight is separate from Lightsmith and from Bob.

## Where it stands
- The 0357 PR merges `lamplight-next` into `lamplight` (lamplight-next's files win; the release branch's own commits
  were cherry-picks of it), and points every reader at `lamplight`: `standin.yml`, `lamplight-newer.yml`,
  `dispatch.mjs` (`SELF_BRANCH`), `npc-runner.mjs` (`self_branch`), `tool-limits-desktop.ps1`, the batching kit,
  `capabilities.py`'s wording, AGENTS.md and the maps.
- `.github/workflows/mirror-next.yml` moves `lamplight-next` to every new `lamplight` commit (fast-forward only), so
  anything still reading the old name keeps working: a laptop dispatcher or desktop runner that hasn't reloaded yet,
  old work branches' kits, npc job scripts.

## Left
1. After merge: retarget every open PR's base from `lamplight-next` to `lamplight` (API, no code change).
2. The laptop dispatcher and the desktop runner reload themselves from `lamplight-next` (mirrored) and then read
   `lamplight` from the new default. A desktop `npc-runner.json` with `self_branch` set keeps that name.
3. Retire `lamplight-next` and `mirror-next.yml` once nothing reads it (grep this repo, project memory, npc job
   scripts, other projects' handoffs). Deleting the branch needs the owner's OK.

## Code map
PATCHES.md `0357-one-main-branch`; ENGINE-MAP.md `### 0357-one-main-branch`; llama-cpp-map.md, Lamplight's own files.
