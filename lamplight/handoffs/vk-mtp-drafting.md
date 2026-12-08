# Handoff: Vulkan MTP drafting, fast and word-for-word exact

Branch `claude/project-thread-cgpvjv` (from `lamplight-next`). Updated as the work moves.

## Goal
MTP drafting through Vulkan as fast as on CUDA, with every answer word for word the same as plain decoding
(both with `GGML_VK_EXACT_ROUNDS=1`). Lossy tricks only behind Turbo.

## Where it stands (Dec 7)
- Run 4 (RTX 5090, Vulkan, 27B UD-IQ3_XXS + MTP, build 89aa3e7), tok/s code / explain / summary:
  plain exact 70.6 / 70.8 / 69.4; mtp3 exact 98.6 / 73.4 / 78.9; mtp7 exact 80.8 / 48.3 / 65.1;
  mtp7 exact + 0295 N=4 92.6 / 56.4 / 75.3 (N=2 and N=8 within 3%); mtp7 without exact 128.4 / 74.1 / 105.1 (words differ).
  0295 keeps the same drafts and words. `test-round-rows --exact` OK on that card with N=1 and N=4.
- Summary prompt flipped one word (char 451) with exact rounds on. Cause found with `llama-round-diff` on a tiny model
  on software Vulkan: the ADD+RMS_NORM partials merge only fires for one row, so a lone token sums its norm in another
  order. 0301 skips that merge under exact rounds; every round size and rollback then exact. 27B on a card: unproven.
- Why 8-row checks are slow (profile row): matmul is 87% of a 50 ms 8-wide check; per call n=8 costs 3.7-7.3x n=1
  (iq2_xxs 6144x5120: 13 -> 96 us; iq3_xxs 17408x5120: 33 -> 137 us); only the q4_K output layer batches well (1.7x).
  The activations are re-read per weight row. 0295 IQ3_XXS now reads them once per superblock half (exact, software
  test OK); the iq2_xxs / iq2_xs / iq2_s / iq1 kernels need the same change (most of this model's weights are iq2).
- Plain token: 14.5 ms, matmul 9.3 ms; ~5 ms of small kernels (launch-bound, as on CUDA).

## Where it stands (Dec 6)
- Exactness: done on Dec 3 by 0243 (explicit fma sums, flash attention K/V split at fixed 256 steps).
  npc build 6a0f020: MTP n3 + exact, explain 60.2 and summary 70.1 tok/s (plain 47), same words as plain.
  The q8_0 `test-round-rows` failure and the 18% `precise` loss were both on older builds (8e1381a, 88b7df3); the fma
  build 68423be passes `test-round-rows --exact` on npc. Code (prompt a) was not rerun on 6a0f020.
- Speed gap: n7 (8-row checks) on the exact kernels. npc Dec 3: n7 without the key 90.6 / 51.7 / 76.5 tok/s, words
  differ; n7 with 8-row rounds on the matrix-vector kernels (`GGML_VK_ROUND_ROWS=16`, what exact rounds force) only
  52-54 on code.
- 0295 (`GGML_VK_WIDE_ROWS=N`, off by default): more weight rows per workgroup for rounds of 2+ rows, so the round's
  activations are re-read less. Keeps exactness by construction. Software Vulkan: builds, `test-round-rows --exact`
  OK at N=1; N=2/4/8 pending. Real card: pending (pod run below).

- Run 5 (Dec 7, build 2d4a8bf): plain exact 80.5 / 79.5 / 79.3 (same words as run 4). round-diff on the 27B: every
  token of a round differs, first node `linear_attn_out-0` (6144 -> 5120 projection); nodes before it, incl. the
  delta-net core, exact. Cause: MMVQ (8-bit activations) for one row above k=4096 on NVIDIA. First fix (f96f2bd, no MMVQ
  under exact rounds): run 6 on the card exact (0 of 1604 nodes differ) but plain's own words changed (b, c) and
  plain was 7-10% slower (74.9 / 74.0 / 71.5). Replaced by columns as batches (one-column MMVQ kernel per column);
  needs a card run: round-diff, plain words vs run 5, mtp3.

- Run 5 rows: mtp3 exact 117.7 / 90.6 / 101.7 (best; +46/14/28% vs plain), mtp3 exact w4 95.8 / 73.8 / 82.9,
  mtp7 exact w4 86.2 / 50.8 / 69.4 (read-once loop hurt it). n=8 still costs 7-9x n=1 on iq2/iq3: the real fix is
  an exact tiled kernel (same tile and sum order for one token and a round).

- Run 6b (9c2e111, no MMVQ under exact): round-diff exact on the 27B (0 of 1604 nodes), mtp3 same words on all
  prompts (99.4 / 74.0 / 86.9) but plain's own words changed on b/c vs runs 4-5 and plain 74.9 / 74.0 / 71.5.
- Run 7 (ffae1fe, MMVQ kept, rounds as one-column batches): plain 81.8 / 81.7 / 81.0 with run 6b's words (still not
  run 5's on b/c, cause unknown: model sizes and driver ruled out); mtp3 103.6 / 75.7 / 90.5, summary differs at
  char 1299. Run 8 (9d61ad4 + GGML_VK_EXACT_TRACE) moves to the stand-in bench (commit line `Standin: go`, no typed
  go needed): rows vk-cal-plain, vk-cal-mtp (n3 exact), vk-nx-plain (no exact key), vk-trace-mtp3, rr-vk-exact.

## Next steps
- Run 5 (needs the owner's go, ~$1 left of today's $5): round-diff on the 27B, then plain-exact, mtp3-exact,
  mtp3-exact-w4, mtp7-exact-w4 with 0301 and the IQ3 change; summary words must all say yes.
- Read-once loop for IQ3/IQ2 tried and removed: run 5 mm-perf, iq3_xxs n=8 141.7 -> 170 us (register pressure). iq2/iq1 and k=6144 stay in test-round-rows. GATED_DELTA_NET / SSM_CONV matched in round-diff; could still go in
  `test-round-rows`.
- Bigger prize: an exact tiled path (same tile shape for one token and rounds) to reach the inexact 128 tok/s.
0. Runs now go through the stand-in bench (`lamplight/bench/standin`, PR 59): push a commit with `Standin: go` once the repo secret `RUNPOD_API_KEY` exists. Rows for this branch (names put them in the GUPPI group, so words are compared with `vk-g-plain`):
   `Standin-Runs: rr-vk-exact vk-g-plain vk-g-mtp vk-cal-plain vk-cal-mtp vk-g-n7x vk-g-n7x-w2 vk-g-n7x-w4 vk-g-n7x-w8 vk-g-n5x-w4`
   `Standin-Rows: g-n7x|vk|LLAMA_GUPPI=1 GGML_VK_EXACT_ROUNDS=1|-md $D --spec-type draft-mtp --spec-draft-n-max 7 --spec-draft-p-min 0.3;` and the same with `GGML_VK_WIDE_ROWS=2/4/8` (n7) and `=4` (n5).
   Patch renumbered 0288 -> 0295 (0288 is CUDA exact rounds on another branch).
1. Pod run (RTX 5090 through Vulkan, $5 cap, kit `lamplight/bench/vk-nvidia`): `test-round-rows --exact` with
   N=2/4/8, MUL_MAT us/run at 1/4/8/16 rows by N, then plain / n3 / n5 / n7 exact with and without 0295, words vs plain.
2. If 8-row rounds stay slow: profile (`GGML_VK_PERF_LOGGER=1` runs in the kit), then candidates: activations in shared
   memory for wide rounds; the 1-bit draft head and FLYX round chooser are already backend-neutral (0225/0230, on by
   default on a card).
3. Confirm on npc under the GPU lock (`C:\Unreal Projects\bob-test-lock.txt`), build with `-DGGML_VULKAN=ON`,
   same harness as Dec 3 (`Bob\tests\lamplight-src\harness\ab-one.ps1`, run.js prompts a/b/c).
4. Default on only after npc shows a gain with the same words.

## Results and logs
- npc Dec 3: `Bob\results\flyx-ab-dec3.md`, `Bob\tests\lamplight-src\logs\l3*` (C:\Unreal Projects); build
  `Bob\tests\lamplight-src\lane3\build` (6a0f020).
- Pod results: `S:\Bob\results\vk-nvidia-dec6\` on the laptop (summary.txt, vk-out.tgz). Rental driver: `S:\bob-test\rentals\jobs\vk-nvidia-dec6\vk-launch.ps1`. First try (Dec 6, $0.55) built nothing: no curl/python3 in the image, no libvulkan-dev; kit fixed. Second try ($0.05, RTX 4090): stopped at the web UI assets; the kit now builds without the UI (`-DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF`, llama-server checked to build that way in the cloud). npc is Squeak's until he says it is free. Run 3 ($1.28): built, but the stall rule stopped it in the long MUL_MAT timing and its files were lost; the kit now runs the deciding server rows first, writes summary.txt after each row, and keeps the kernel checks short. Run 4 ($2.00): complete, `run4` (live copies in `run4\live`).

## Code map
- `lamplight/ENGINE-MAP.md`: 0242, 0243, 0244, 0295, 0301 sections.
- `lamplight/PATCHES.md`: 0242, 0243, 0295, 0301 entries.
- `lamplight/llama-cpp-map.md`: Vulkan backend row.
- Code: `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (`ggml_vk_exact_rounds`, `ggml_vk_round_rows`, `ggml_vk_wide_rows`,
  `ggml_vk_mul_mat_vec_cols_fit`, the per-width loop in `ggml_vk_load_shaders`, `ggml_vk_should_use_mmvq`,
  `ggml_vk_get_dequantize_mul_mat_vec`), shaders `vulkan-shaders/mul_mat_vec*.comp`, test `tests/test-round-rows.cpp`,
  tool `examples/round-diff/round-diff.cpp` (RD_GEN, RD_FILTER, RD_CAPTURE=0 keeps fusion), ADD+RMS_NORM merge test in
  `ggml_vk_build_graph` (0301).

## Links
- AMD kit this one is built from: PR #56 (`lamplight/bench/amd`).
- CUDA MTP wins for comparison: 0279 (PR #48), 0232 FLYX rounds, 0225/0230 1-bit draft head.
