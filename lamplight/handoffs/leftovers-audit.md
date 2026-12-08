# Handoff: leftovers audit and code-map fixes (Lamplight 0313), branch claude/project-thread-7nimcv

Goal (owner, Dec 7): is the engine a mess of leftovers? Audit read-only, propose keep / remove / unsure, nothing
removed without the owner's ok. Keep every patch, key and file code-mapped.

## Where it stands
- Dec 7 evening: audit done (project file audits/leftovers-2026-12-07.md). Map fixes committed here (0313): every
  patch number in PATCHES.md has an ENGINE-MAP section, every key our code reads is in a map, llama-cpp-map recounted
  from git (201 patches touch llama.cpp files).
- Dec 7 8:50 PM Edmonton: owner said go. Stand-in card test of the "might still win" keys requested from this branch (rows below, $3 cap).

## What's left
1. Stand-in run from this branch (27B, 5090 held to 16 GB), commit lines:
   `Standin: go`, `Standin-Cap: 3`, `Standin-Runs: cu-g-plain cu-g-mtp cu-async cu-maskpos cu-alloc cu-gatetime`,
   `Standin-Rows:` async (0133 `GGML_CUDA_ASYNC_INPUTS=1`), maskpos (0026 `LLAMA_KQ_MASK_POS=1`, `-fa on`),
   alloc (0197 `GGML_ALLOC_PLAN=1`) against cu-g-plain; gatetime (0142 `LLAMA_SPEC_GATE_TIME=1`) against cu-g-mtp,
   each with `LLAMA_GUPPI=1 GGML_CUDA_FLYX_ROUNDS=1 GGML_CUDA_FLYX_STAGE_ONCE=1`.
2. MoE-only keys (0071 read ahead, 0191 n-gram gate first) need a 35B MoE run; the stand-in kit runs 27B only
   (PR #72's sweep kit does 35B).
3. Removals (0023, 0106 depths + 0108, 0224, 0227 + 0229, 0277, 0280 + 0282, 0242, 0194), the 42 merged branches and
   the old PRs wait for the owner's ok.
4. Patch-number clashes to fix in their own PRs: #52 (0284), #46 (0172), #57 and #60 (0293).

## Results
- Audit: project file audits/leftovers-2026-12-07.md.
- Stand-in (when run): branch `standin-results`, `runs/<date>-claude-project-thread-7nimcv-<commit>-<run>/`.

## Code-map locations
- ENGINE-MAP.md: new sections 0193, 0194, 0217, 0218, 0281-0284; keys added under 0015, 0057, 0102, 0109, 0252;
  "Lamplight's own files outside the patches" (end of file).
- llama-cpp-map.md: layer table, file table, "Files our patches add". PATCHES.md: 0014, 0015, 0313.
