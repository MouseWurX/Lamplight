# Handoff: Vulkan MTP drafting, fast and word-for-word exact

Branch `claude/project-thread-cgpvjv` (from `lamplight-next`). Updated as the work moves.

## Goal
MTP drafting through Vulkan as fast as on CUDA, with every answer word for word the same as plain decoding
(both with `GGML_VK_EXACT_ROUNDS=1`). Lossy tricks only behind Turbo.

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

## Next steps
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
- Pod results: `S:\Bob\results\vk-nvidia-dec6\` on the laptop (summary.txt, vk-out.tgz). Rental driver: `S:\bob-test\rentals\jobs\vk-nvidia-dec6\vk-launch.ps1`. First try (Dec 6, $0.55) built nothing: no curl/python3 in the image, no libvulkan-dev; kit fixed. Second try ($0.05, RTX 4090): stopped at the web UI assets; the kit now builds without the UI (`-DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF`, llama-server checked to build that way in the cloud). npc is Squeak's until he says it is free. Run 3 ($1.28): built, but the stall rule stopped it in the long MUL_MAT timing and its files were lost; the kit now runs the deciding server rows first, writes summary.txt after each row, and keeps the kernel checks short.

## Code map
- `lamplight/ENGINE-MAP.md`: 0242, 0243, 0244, 0295 sections.
- `lamplight/PATCHES.md`: 0242, 0243, 0295 entries.
- `lamplight/llama-cpp-map.md`: Vulkan backend row.
- Code: `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (`ggml_vk_exact_rounds`, `ggml_vk_round_rows`, `ggml_vk_wide_rows`,
  `ggml_vk_mul_mat_vec_cols_fit`, the per-width loop in `ggml_vk_load_shaders`, `ggml_vk_should_use_mmvq`,
  `ggml_vk_get_dequantize_mul_mat_vec`), shaders `vulkan-shaders/mul_mat_vec*.comp`, test `tests/test-round-rows.cpp`.

## Links
- AMD kit this one is built from: PR #56 (`lamplight/bench/amd`).
- CUDA MTP wins for comparison: 0279 (PR #48), 0232 FLYX rounds, 0225/0230 1-bit draft head.
