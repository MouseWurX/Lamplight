# Handoff: branch claude/project-thread-o0shwe (speed shortfalls, exact NVIDIA checks)

Goal (owner, Dec 6): every speed change that gave less than expected gets an expected-gain target and is fixed to beat it,
with plain's exact words. Bar: FLYX on the same card (owner's 5070 Ti: MTP 226.9 / 150.0 / 171.1, DFlash2 273.7 / 144.4 / 199.5,
plain 69.7; Lamplight MTP best 190 / 102 / 160, plain ~64).

## State (update as work moves)
- Dec 8 run 4 (RTX 5080, runs/20261208-1352-...-65535b48-*): 0319 confirmed (all words = plain). vs FLYX best:
  plain 69 vs 73, code 246 vs 296 (FLYX DFlash2), explain 130 vs 160, summary 180 vs 219. Timeline (ns-gaps.py):
  guess-ahead card busy 65% vs FLYX 94% (idle between draft and check = the gap: keep the round on the card);
  plain busy 93% vs 98%, but 1557 kernels a word vs FLYX 612 (fuse). Qwen 4 rows: Standin-Runs names need the
  cu-/vk- prefix (cu-q4-plain cu-q4-mtp3); the first try ran nothing.
- Dec 8 runs (standin-results runs/20261208-0652-...-16b08726-*, runs/20261208-0829-...-cfc15646-*; RTX PRO 6000):
  best vs FLYX code 329 (df15E) vs 450, explain 183 (mtp3) vs 218, summary 237 (df15E) vs 320, plain 99 vs 112,
  first token 0.82 vs 0.32 s. DFlash2 exact = plain words. ngram keys 12/8: no gain. MTP summary word flip ->
  round-graph --spec found it -> 0319 (exact FA blocks at fixed 256 positions). Profile: nsys now traces graph nodes;
  ns-gaps.py gives busy vs idle a word (next run, preset 0dfbadf).
- Dec 8: branch now holds lamplight-next (stand-in system). Rent the cuda-stack kit with a commit carrying the lines
  `Standin: go`, `Standin-Runs: cuda-stack`, `Standin-Cap: 4`; lamplight/bench/standin/start.sh hands the pod to
  lamplight/bench/cuda-stack/start.sh (next-run.env picks the rows); results on branch standin-results.
- Dec 6 cloud results (RTX 5090, tok/s code / explain / summary; both pods deleted, about $2.15 of $12 spent today):
  - FLYX 0.2.3: plain 128 / 129 / 128; MTP 407 / 277 / 341; DFlash2 505 / 270 / 378; first token 0.032 s. Same words as its plain.
  - Lamplight: plain 103-106, plainS/E 113-114; L-XE-all (exact keys + MTP n7) 648 / 252 / 927; L-XS-fuse 896 / 172 / 492; first token 0.45-0.5 s.
  - Words: every Lamplight guess-ahead run differed from plain, most also between their own two timed runs.
    `test-round-rows --exact`: flash attention exact (0288 works), every MUL_MAT / MUL_MAT_ID check differs (166).
- Lamplight 0288 cuda-exact-rounds: attention exact on the card. Number clashes with PR #58 (vk-wide-rows); renumber whichever merges second.
- Lamplight 0289 mtp-fuse-state-row (on, a fix): CPU test passes. On the card LLAMA_MTP_FUSE=1 is now even with plain chain (L-XE-fuse 630-649 vs 638).
- Lamplight 0290 draft-head-top1: CPU same drafts.
- Lamplight 0292 cuda-exact-products (with GGML_CUDA_EXACT_ROUNDS=1): few-row products split into one-row products, expert products word by word, matrix-product fusions off. Host and device code pass a clang CUDA syntax check; not yet built with nvcc or run on a card. (0291 is taken by PR #59.)
- 0292 on the 5090 (Dec 7, $0.44): round-rows exact everywhere; round-graph 0 rows / 0 of 3993 steps differ (E keys, 8 and 16 rows).
  Words: L-XE* match plainE on summary but not code/explain, and timed runs still differ (so something outside the round's
  math: state rollback, sampling, catch-up). Speed fell: L-XE 130 / 120 / 170, L-XE-emb 494 / 203 / 764; first token 0.6-1.5 s.
  Fix pushed: MMVQ takes 4 rows a launch (same warps, same bits), prompts keep fusions. Next run (preset next-run.env) adds
  isolation runs (L-plainE-bs, L-XE-mtp, L-XE-ngram, L-XE-cpusamp, L-XE-nolean) and nsys of L-XE.
- 5090 guesser run (Dec 7, $0.62): MTP-only runs (L-XE-mtp, -mtp3) now match plainE on all prompts and agree run to run.
  Every run with ngram-mod still varied: ngram-mod drafts 48-64 by default, past the 16 exact rows. Fix: 0293 (cap 15).
  Explain: n-max 3 is best (235 vs 208 at 7; code 454, summary 683); p-min 0.5/0.7 worse; full draft head same as 1-bit
  (the guesser's precision isn't the gap); no 8-bit MTP file published. Plain 110 (E) / 114 (E + backend sampling) vs FLYX 126.
  0292 cost: L-XE-emb 508 / 208 / 781 vs 646 / 248 / 941 before, even on summary (64-row rounds, untouched by the split),
  so the cost is likely the unfused draft model steps; knobs GGML_CUDA_EXACT_PRODUCTS=0 / _UNFUSE=0 measure it next.
  L-XE without the token-table placement (EMB) collapses to 122 / 115 / 164: always run with EMB. nsys didn't run (no nsys on the pod).
- 5090 run 4 (Dec 7, $0.39): with 0293 every run had plainE's words and agreed run to run (first time for ngram-mod).
  But ngram-mod barely drafted (75 a prompt): cut from 64 to 15, its acceptance check saw 15/64 and reset the table.
  Fixed in 0293 (drafts at most the cap). Speeds then: L-XE-noprod 340 / 200 / 293, L-XE-n3noprod 305 / 228 / 267,
  FLYX MTP 400 / 279 / 341, plain 114 vs 128. Products off was 5-6% faster everywhere: 0294 turns exactness off
  for drafter contexts only. Owner's own test PC (Dec 6 night, uncapped): 27B writing tied with FLYX ~175 (140-390
  swing), reading FLYX +14% (1925 vs 1690); Qwen 4 35B Lamplight ahead (2394 vs 1920 reading, 98 vs 82 writing).
- 4090 run 5 (Dec 7, $0.43): BENCH ARTIFACT found. With exact words every repeat of a prompt is the same text, and
  ngram-mod (its table lives across requests) copied the previous reply whole: 465/465 kept on all prompts, ~270 tok/s
  everywhere. The earlier code/summary "wins" (502/502 kept) were largely the same effect. Fixed in the kit: FRESH=1
  (default) starts a fresh server for every timed reply after an unrelated warm-up. Fair 4090 numbers from run 5:
  plain 66 vs FLYX 72; MTP-only n3 183 / 138 / 163 vs FLYX MTP 238 / 156 / 206. ngram-mod needs a 24-token match
  (n_match), so on a fresh server it rarely copies from the prompt.
- New tool `lamplight/tests/round-graph.cpp`: round of N vs one by one on the real brain, `--nodes` names the first differing step. The kit's RG run builds it and runs it with plain, exact, S and E keys.
- Next: rerun `ONLY="RG L-plainE L-XE L-XE-all L-XE-emb fx-mtp fx-plain"` on this branch; then the remaining gaps below.

## Basalt ideas (jesdga95/basalt, MIT; owner's rule Dec 8: port what we lack, and where theirs is better find out why and fix ours)
Basalt is its own CUDA engine (sm_120, Qwen4-35B DFlash 2), so each idea is rebuilt for ggml and every backend, off by
default, card-tested, on through GUPPI if it wins. Basalt's own 5090 gains are per verify round.
1. a18bf69 drafter kernels as PDL dependents + fused elementwise tails (conv half + pack, conv half + residual, SwiGLU + pack):
   -1.3 to -2.7%. Ours: ggml_cuda_kernel_launch gives PDL to 31 of 79 .cu files (mmvq, fattn, mmvf yes; mmq, mmf, mmid,
   softmax, argsort, top-k, convert, set/get-rows paths no). Port: PDL on the kernels the nsys round shows without it.
2. 09dd8fc solo draft attention with every split, the drafter's context K/V for all layers in one launch: about -1%.
   Ours: one K/V product per drafter layer. Port: one grouped product for all layers' K/V (graph-level concat of weights).
3. 7e84cb3 commit of all T rows beside the head before the host knows what it keeps: -0.8 to -1.8%. Ours: the server
   already calls common_speculative_process (drafter catch-up on every checked row) right after the target decode and
   before sampling, so the order matches; unknown whether the drafter's stream really overlaps the target's head
   (cross-context sync). Check in nsys, then fix the sync if it serializes.
4. 2cbb9cc + ef1803b draft head over the draft vocabulary + 1024 context rows (int8 top-k): drafts change, words don't.
   Ours: d2t for DFlash/EAGLE files that carry it; MTP scores all 248,320 rows with the 1-bit head (0225/0230).
   Port: a short-vocab MTP head (frequent tokens from a table + recent prompt tokens).
5. 017639c a request starts from another slot's checkpoint. Ours: RAM prompt cache only. Port for Qwen 3.8 snapshots.
Vulkan parity (owner, Dec 8): every port lands on CUDA and Vulkan in the same work. Vulkan has no PDL; its match is
fewer pipeline barriers between dependent dispatches and the same fused tails in the shaders.
6. Bigger batch rounds + more graphs per slot: ours keeps a CUDA graph per first-node; exact rounds stop at 16 rows.

## Ranked shortfalls (targets)
1. MTP draft step ~0.9 ms vs ~0.35-0.45 ms expected from bytes read; draft part 7.5 ms of a 28 ms round (owner's nsys notes,
   flyx-profile lean-dec4 head-once). Target 226 / 143 / 174.
2. 0227 fused catch-up: expected +4%, measured -38% and kept 48% -> 30%. Bug found and fixed (0289, src/llama-context.cpp nextn extraction).
3. Wider rounds (n-max 15, 0224 auto width, DFlash 15, trees) changed words: 0288 (attention) and 0292 (products) are the fix. Target +10% over #1, same words.
4. First token 0.45 s vs FLYX 0.032 s on a repeated prompt (5090): FLYX reuses the cached prompt; ours likely re-reads it
   (delta-net state can't step back without a checkpoint at the prompt's end). Target under 0.05 s on a repeat.
5. Explain (the honest MTP test, few repeats): 252 vs FLYX 277 (5090). Target 290.
6. Plain 64 vs FLYX 70 (5070 Ti), 114 vs 128 on the 5090: ~20 stream syncs and 8 graph launches per token vs FLYX's few (owner's flyx-profile sync notes, Dec 3).
7. 0078 doorbell expert-sum fusion: +4% but words differ; make it exact.
8. Batching 8 slots = 1.3x one slot; H200 kit waits for the owner's "go bench" (memory batching-bench).

## Code-map locations
- CUDA flash attention choice: `ggml/src/ggml-cuda/fattn.cu` (`ggml_cuda_get_best_fattn_kernel_any`, `..._mma_f16_switch_ncols1`).
- Stream-K split: `ggml/src/ggml-cuda/fattn-common.cuh` (`launch_fattn`), kernel `kbc` formula in `fattn-mma-f16.cuh`.
- Few-row products (0292): `ggml/src/ggml-cuda/ggml-cuda.cu` (`ggml_cuda_mul_mat`, `ggml_cuda_mul_mat_id`, `ggml_cuda_exact_ids_split`, `ggml_cuda_should_fuse_mul_mat*`); MMVQ warps per row count: `mmvq.cu` (`calc_nwarps`). FLYX round kernels (exact by design): `ggml/src/ggml-cuda/flyx/gemm_blocks_round_impl.cuh`.
- Head placement: `src/llama-model-loader.cpp` (`select_weight_buft`, 0279 and 0288).
- MTP drafter, fused catch-up, on-card chain: `common/speculative.cpp` (`common_speculative_impl_draft_mtp`), `src/models/qwen35.cpp` (0277/0280).
- Draft head: `src/llama-graph.cpp` (`build_draft_head`), `src/llama-model.cpp` (`make_output_sign`).
- Maps: lamplight/ENGINE-MAP.md (0288 section after 0279), lamplight/PATCHES.md, lamplight/llama-cpp-map.md.

## Links
- Thread: https://claude.ai/code/project/chan_01Co15d2uj598D3qqANW8Een?thread=cmsg_01Co15d2uj598D3qqANW8EenFw7ESNUw6RmQZdEkxCcTSc
- Vulkan counterpart: 0243 (ENGINE-MAP "0243-vk-exact-rounds"). FLYX: https://github.com/enwove/flyx
- Owner's card results: flyx-profile notes (README, summary-B, fusion-dec4 verify-kernels) and the FLYX vs Lamplight clean results, kept outside the repo.
