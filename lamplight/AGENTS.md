# lamplight/AGENTS.md: handoff to the Lamplight project, and its standing rules

This is the handoff from the old "Local Agent" project to the new **Lamplight** project. Handoff `lamplight-2026-12-06`.
The top-level `AGENTS.md` is llama.cpp's own and is not about Lamplight. Read [CLAUDE.md](../CLAUDE.md),
[README.md](../README.md) and [ENGINE-MAP.md](ENGINE-MAP.md) too.

Private details (device names, folder paths, money, old thread links) are in a separate file the owner passes over by
hand: `handoff-lamplight-2026-12-06-private.md`. Nothing private goes in this public file.

## 1. Handshake (four steps; the owner retires old threads only when all four are ticked)

| Step | Who | What | Done |
|---|---|---|---|
| 1 | Old project | Wrote this file and the private file | yes, 2026-12-06 |
| 2 | Owner | Gave both files to the Lamplight project | yes, 2026-12-06 |
| 3 | Lamplight project | Read both; wrote its confirmation or questions in section 9 (a commit to this file) | yes, 2026-12-06 |
| 4 | Old project + its coordinator | Answered section 9 and ticked this row | yes, 2026-12-08 |

## 2. What the Lamplight project owns

The engine: llama.cpp b12359 plus our numbered patches, its builds and releases, and its speed. The app is Lightsmith
(its own project), and model making is the Models project. Both depend on Lamplight: rentals run on Lamplight builds,
and Lightsmith launches it.

**Top priority: speed** on the owner's desktop (RTX 5070 Ti 16 GB, 32 GB RAM, 9800X3D), with brains bigger than the card.

## 3. Rules (the owner's, all still in force)

- One change = one commit, subject `Lamplight NNNN <name>`, described in PATCHES.md. Merge patch PRs with "rebase" so
  the subjects survive. Next free number: check open PRs as well as PATCHES.md (0284 was the highest in use on 6 Dec).
- Everything new is off by default until a test on a real card shows a gain. Lossy tricks only behind Turbo and its
  quality gate (real jobs, not screens). A change that alters the words at temperature 0 is lossy, whatever it was meant to be.
- Every feature on every back end (CUDA, Vulkan, CPU), or say where it doesn't work.
- No thinking budgets as a speed fix.
- **All dials are set automatically** by whichever layer can decide fastest and cheapest (the engine, the conductor or
  GUPPI). The owner never has to tune flags. GUPPI belongs in the engine.
- Builds: `.github/workflows/lamplight.yml`, by hand only (the owner asked to stop the emails). Releases only by hand,
  only with the owner's go. Never push to `upstream-b12359`.
- Speed tests: log card temperature and clocks for each row, and cool down between rows. Report before and after
  numbers only. One GPU job at a time on the owner's desktop (there is a lock file; see the private file).
- Untested claims read "unproven in our lab, as we have yet to test". Credit ported ideas in the commit and in PATCHES.md.
- Keep people's names, folder paths, device names and addresses out of the repo.
- **Passing tests is not the same as working.** Check that the owner can actually use it before calling it done.
- Talk to the owner in plain words, short, in Edmonton time. Bring him only goal and money decisions.

## 4. State on 6 December 2026

**Branches.** `lamplight` (default) = Lamplight 47, released 1 Dec as pre-release `lamplight-47b12359`.
`lamplight-next` = 125 patches ahead, including Qwen 4, the FLYX ports, live-guard (GUPPI in the engine) and more.

**PR #51 (draft): Lamplight 48 = `lamplight-next` onto the default branch.** The owner asked for Qwen 4 in the main
engine, with no side builds. It brings 0192 qwen4-dense-prep, 0223 qwen4-qsa-ratio, 0276 qwen4-convert and 0281
upstream-qwen4. The merge is clean; not built from that branch yet. Next: build it by hand, check it on the owner's
desktop, then ask the owner to merge and release.

**Qwen 4 35B-A3B race on the owner's desktop, 64K context (finished 6 Dec):**

| Engine | Writing (tok/s) | Prompt reading (tok/s) |
|---|---|---|
| Lamplight, expert cache (`--moe-cache-mib 8000`), no MTP | about 100 | 460 to 570 |
| FLYX | 77 to 80 | 1,240 to 1,550 |

- Carry over: **FLYX's prompt-reading speed** into Lamplight (2 to 3 times ours), and **keep our expert cache** (it
  is why we write faster).
- **MTP is settled: no gain on this card** with Qwen 4 (experts in RAM make every check cost CPU). Plain
  `--spec-type draft-mtp` alone still crashes at load on CUDA (in the target's graph reserve for 4 tokens); low priority.
- Best known setup: `--fit on --fit-target 600 --moe-cache-mib 8000 --moe-cache-cpu-share 0`, q8 chat memory, no MTP,
  about 90 to 100 tok/s at 64K. `-ot table=CPU` breaks `--fit` (use mmap and `--lazy-mode on`). Never `--load-mode none`
  or mlock on qwen4exp brains. Only `ngram-mod,draft-mtp` runs; plain `draft-mtp` crashes at load.
- Qwen 4 chat memory is small: about 2.9 MiB per 1K tokens at q8_0 (11 attention layers, 2 KV heads, 4x compressed),
  so 1M tokens is about 2.9 GB. Context-limit runs are queued on the owner's desktop.
- Real builds must include RPC: the side build the old app runs Qwen 4 on was built without it, so every load first
  tried a networked spread and failed.
- Qwen 4 conversion and quantizing (from the rental runs): 6b24f41 wrote no qwen4exp merges, so 8465b72d is required;
  llama-quantize asserts on `per_layer_token_embd` with q4_K (blocks of 256, rows 128 wide), so use q4_0/q5_0/q8_0 or
  leave it out; the MTP block (blk.40) has no imatrix entries, which is harmless.
- WickTrim files (Models project) need patch 0139 (trellis); stock llama.cpp can't load them. The Models kits pin
  `lamplight-next` 8465b72d; the owner wants this in the main build (PR #51).
- Bob's Lab rental chat uses release `lamplight-47b12359`. Its Linux build needs CUDA 13 runtime libraries (the kit
  pip-installs them, falling back to building on the card); unproven in our lab, as we have yet to test.

**Speed defaults (PR #52, draft, 0284 lossless-defaults).** Six keys were turned on by default: backend sampling, 0271
grammar check, 0142 spec-gate-time, 0224 spec-width auto, 0193 reserve-at-load, 0194 ckpt-lean. The before/after on the
owner's desktop **failed**, so they stay off:
- one of the six changes the words on Qwen 4 even at temperature 0 (not yet known which);
- the 27B got 14 to 17% slower; first answers after a load got much slower (6 s up to 47 s);
- the guess pause didn't catch MTP's loss on Qwen 4 (62 tok/s with MTP against 92 without);
- Qwen 4 gained only 4 to 10%, inside the noise.

**The clear winner among the untested tricks: expert streaming (`LLAMA_MOE_STREAM_AHEAD`)**: prompts read 45% faster,
writing 6% faster, first word in 0.9 s instead of 3.1 s. `KQ_MASK_BUILD`, `PLE_GATE_FIRST` and `LOAD_STREAM` gained 4 to
6% (noise is about 5%). Losers on Qwen 4: `TABLE_DIRECT` -7.7%, `PREFETCH_EXPERTS` -3.5%, `PAGE_WARM` and `ALLOC_PLAN`
about -2%. A one-at-a-time test of the six is running on the owner's desktop; only the winners plus expert
streaming go on by default.

**Dense 27B against FLYX:** Lamplight 190 code / 102 explain / 160 summary tok/s since the head fix (0279; was
165 / 93 / 143 on 3 Dec) against FLYX 226 / 143 / 174.
The gap is the MTP loop (host round trips) and verify kernels; GPU idle between ~1,870 kernels a word (FLYX ~600) is
worth only about 2%.

**FLYX drafting port, lane 1 (dense 27B):** PR #39 is merged. The 165 tok/s base is cb77a9cf8, which skips the 1-bit
sign head in FLYX buffers. Putting the sign head into the combined tree (164b881bd) dropped speed to 4.5 tok/s (the Q1_0
head matmul took ~935 ms a round) and was reverted in d0b74a72a. Parked: profile it before any retry.

**Trellis prompt keys** (`LAMPLIGHT_TRELLIS_CUDA_Q8_MIN` / `_FUSED_MIN`): 16 and 64 were within 1.5% of the default,
with the same KLD, on the 5070 Ti. Inconclusive, because the test file had only 11 trellis tensors; retest on a fully
trellised file. Defaults unchanged. The Models project's WICK-2 file reads 12,461 tok/s against IQ2_XXS 10,726 on the
5070 Ti; on an L40S stock is ahead because its kernels scale better there.

**Patch numbers:** #53 (upstream Qwen 4 MTP fixes) merged as 0284, so #52 (lossless-defaults) must be renumbered 0285.

**Open draft PRs:** #2 (0152-0153), #3 (0162 mtp-adapt), #5 (0154/0163 tree guesses), #8 (0166 expert-tie), #9
(0168-0169), #14 (0170 SCUT repair), #45 (0278 cache-ram-live, pairs with Lightsmith #18), #46 (0172 expert-split:
busy and rare experts get their own types, for the Models project's I/K rule), #47 (0176-0179 looped cores), #51, #52.

## 5. Open work, in priority order

1. Finish PR #52: find which of the six changes the words and which slows the first answer; turn on only the winners,
   plus expert streaming.
2. PR #51: build Lamplight 48, check Qwen 4 in it on the owner's desktop, ask for merge and release.
3. Port FLYX's prompt reading (it reads Qwen 4 prompts 2 to 3 times faster).
4. **The phrase book (Qwen 4's 11.5 GB n-gram word table):** the engine must decide RAM or SSD placement itself; today
   it is left to Windows memory mapping, which doesn't plan for speed. Also check whether `--ple` lets the table ship as
   its own file (someone asked, to keep it on the SSD).
5. GUPPI fully in the engine (0175 live-guard is in `lamplight-next`, off; it tied Bob's own GUPPI on the laptop).
6. Close the 27B gap to FLYX (MTP loop on the card, verify kernels).
7. Fix the `draft-mtp`-alone crash at load (low).
8. Ideas not started (all off by default when built): forced-token skip (jump-forward; credit XGrammar); a draft table
   via the lookup caches (`-lcs`/`-lcd`), measuring acceptance offline with lookup-stats first; word-table bands for a
   tied word table (0150 bands only an untied head); a per-expert cache-hit counter for the app's cube (the owner asked).
9. Old Bob still shows "Brain Engine" in its screens (rename is the app's job; Lightsmith says Lamplight).

## 6. Where things are

- Patches and switches: [PATCHES.md](PATCHES.md). Hooks and rebase checklist: [ENGINE-MAP.md](ENGINE-MAP.md).
- Tested hardware and speeds: [TESTED.md](TESTED.md). Engine checks: [tests/](tests/) (Bob's old engine checks in
  `tests/bob-checks.mjs`).
- Weekly newer-llama.cpp check and the 13-engine watch: `lamplight-newer.yml`, [watch.json](watch.json).
- Result files from the owner's desktop and the private paths: the private file.

## 7. Lessons learned (don't repeat these)

- "Lossless" was claimed before testing; the before/after showed one key changes the words. Test words at temperature 0
  on the real model before calling anything lossless.
- A gain on one brain can be a loss on another (the 27B got slower). Test both the MoE and the dense brain.
- Compiling a kernel is not enough: check register use (`ptxas -v`) and run a self-test before long builds.
- Many patches merged off by default and never proven. Prove, then default, or drop.
- Two GPU jobs starting together caused a driver reset on the owner's desktop (3 Dec). Hold the lock file, and also wait
  for 3 quiet minutes on the card before starting.
- After a driver reset, a stuck GPU overlay window can black out the owner's screen (see the private file).

## 8. Notes from the old project

The old project's speed history is in the dissertation (chapter 5, "Running models fast", table 5.12; Bob repo draft
pull requests #330 and #446). The Models project keeps it; send it new speed results.

## 9. Confirmation from the Lamplight project

_(Lamplight project: write here what you understood, what you will do first, and any questions. Then the old project
answers and ticks step 4.)_

### Questions from the Lamplight project (6 Dec) and the old project's answers

1. Yes: PR #52 becomes 0285 (#53 merged as 0284).
2. PR #51 (Lamplight 48): yes, take it over now. PR #52: the old project's desktop thread is in the middle of the
   one-at-a-time test of the six keys on the owner's desktop; let it finish and post the results on #52, then take #52
   over. (This one changes your pick slightly, so two threads don't drive the desktop at once.)
3. Yes: steer the 27B work to the MTP loop and verify kernels. With PDL on, idle between kernels measured only ~0.87 ms a
   word (fusion worth about 2%).
4. Yes: 190 / 102 / 160 since 0279. This file is updated to match.
5. Yes: keep the queued Qwen 4 MTP check (it uses the newly ported fixes); park FLYX's 4-bit draft experts if it fails.
6. The handoff's order (section 5). The $6 batching bench still waits for the owner's "go bench".
7. Yes: the repo's 0279 kit branch is the real batching kit.
8. Yes: write your confirmation in this section as a commit on PR #54's branch. The old project ticks step 4 and leaves
   the merge to the owner.
9. Yes, under the GPU lock and only when the card is free.

### Lamplight project's confirmation (6 Dec)

We read this file and the private file, and we take the answers above as the owner's decisions.

- **Understood:** the engine and its speed on the owner's desktop are ours; Lightsmith and the Models project depend on
  us. The rules in section 3 hold, including rebase merges for patch PRs, one GPU job at a time (lock file plus 3 quiet
  minutes), and test words at temperature 0 before calling anything lossless.
- **Order of work:** section 5. The 27B work aims at the MTP loop and verify kernels, not kernel fusion. The queued
  Qwen 4 MTP check runs with 0284; FLYX's 4-bit draft experts are parked if it fails.
- **First:** take over PR #51 (Lamplight 48): build it by hand, check Qwen 4 in it on the owner's desktop, then ask the
  owner to merge and release. Take over PR #52 (renumbered 0285) only after the old project's one-at-a-time test posts
  its results there.
- **No open questions.** Step 3 is done; the old project can tick step 4.
