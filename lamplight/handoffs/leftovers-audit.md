# Handoff: leftovers audit, code-map fixes and cleanup (Lamplight 0313, 0318), branch claude/project-thread-7nimcv

Goal (owner, Dec 7): is the engine a mess of leftovers? Audit read-only, propose keep / remove / unsure, nothing
removed without the owner's ok. Keep every patch, key and file code-mapped.

## Where it stands
- Dec 7 evening: audit done (project file audits/leftovers-2026-12-07.md). Map fixes committed here (0313): every
  patch number in PATCHES.md has an ENGINE-MAP section, every key our code reads is in a map, llama-cpp-map recounted
  from git (201 patches touch llama.cpp files).
- Dec 7 8:50 PM Edmonton: owner said go. Stand-in card test of the "might still win" keys requested from this branch (rows below, $3 cap).

- Dec 7 ~11 PM Edmonton: owner approved the cleanup proposal (project file audits/cleanup-proposal-2026-12-07.md),
  with Models' and Lightsmith's holds. Done in 0318 (the crash kit and qwen-tool-long-code handoff went in 0316, PR 95): removed 0194, 0224, 0227, 0229, 0277, 0280, 0282 (code, maps,
  "Removed patches" list in PATCHES.md), the crash kit bench/mtp-q4, tests/ckpt-lean.py, and the finished
  qwen-tool-long-code handoff (folded into ENGINE-MAP 0296). PATCHES and ENGINE-MAP openings tidied.
  Closed PRs 3, 5, 54. Kept on purpose: 0023 and 0106's depths (woven through later expert-cache code; they stay
  off), 0242 (0243/0244 build on its code), and everything Models/Lightsmith asked to keep.
- Branch deletes are refused from cloud sessions (GitHub proxy 403): the owner deletes the 42 merged branches
  (list: project file audits/deleted-branches-2026-12-07.txt) or a device session does it.

- Dec 8 06:52 UTC stand-in (5090, 27B, $0.45; runs/20261208-0652-claude-project-thread-7nimcv-69366c06-47974148122):
  0133 async inputs, 0026 mask from positions, 0197 alloc plan: same words, no speed change (all within 0.5%).
  0142 gate by time: slower (307/165/236 vs MTP 324/171/265) and changed explain and summary words against MTP
  without it -> removed in 0318. 0026 and 0197 exist to save memory, which this run didn't measure; they stay off.

- Dec 8 3:58 AM: owner asked to also measure 0026 and 0197 memory on this run (rows mem-base, mem-maskpos, mem-alloc: 32K chat, 4096 step; card memory from nvidia-smi, buffers from the server log).
- Dec 8 3:57 AM Edmonton: owner said go. MTP check of the removals requested (cu-g-plain, cu-g-mtp; words compared with the 69366c06 run).

## What's left
1. (Done Dec 8, see above.) Stand-in run from this branch (27B, 5090 held to 16 GB), commit lines:
   `Standin: go`, `Standin-Cap: 3`, `Standin-Runs: cu-g-plain cu-g-mtp cu-async cu-maskpos cu-alloc cu-gatetime`,
   `Standin-Rows:` async (0133 `GGML_CUDA_ASYNC_INPUTS=1`), maskpos (0026 `LLAMA_KQ_MASK_POS=1`, `-fa on`),
   alloc (0197 `GGML_ALLOC_PLAN=1`) against cu-g-plain; gatetime (0142 `LLAMA_SPEC_GATE_TIME=1`) against cu-g-mtp,
   each with `LLAMA_GUPPI=1 GGML_CUDA_FLYX_ROUNDS=1 GGML_CUDA_FLYX_STAGE_ONCE=1`.
2. MoE-only keys (0071 read ahead, 0191 n-gram gate first) need a 35B MoE run; the stand-in kit runs 27B only
   (PR #72's sweep kit does 35B).
3. Delete the 42 merged branches (see above). PR 46 closes only once 0307 loads WickTrim's busy/rare split files.
   Old PRs 2, 8, 9, 14, 45, 47: redo on lamplight-next with new numbers if still wanted.
4. Patch-number clashes to fix in their own PRs: #52 (0284), #46 (0172), #57 and #60 (0293).

## Results
- Audit: project file audits/leftovers-2026-12-07.md.
- Stand-in (when run): branch `standin-results`, `runs/<date>-claude-project-thread-7nimcv-<commit>-<run>/`.

## Code-map locations
- ENGINE-MAP.md: new sections 0193, 0194, 0217, 0218, 0281-0284; keys added under 0015, 0057, 0102, 0109, 0252;
  "Lamplight's own files outside the patches" (end of file).
- llama-cpp-map.md: layer table, file table, "Files our patches add". PATCHES.md: 0014, 0015, 0313.
