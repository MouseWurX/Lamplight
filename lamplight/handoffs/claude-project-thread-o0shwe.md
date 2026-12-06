# Handoff: branch claude/project-thread-o0shwe (speed shortfalls, exact NVIDIA checks)

Goal (owner, Dec 6): every speed change that gave less than expected gets an expected-gain target and is fixed to beat it,
with plain's exact words. Bar: FLYX on the same card (npc 5070 Ti: MTP 226.9 / 150.0 / 171.1, DFlash2 273.7 / 144.4 / 199.5,
plain 69.7; Lamplight MTP best 190 / 102 / 160, plain ~64).

## State (update as work moves)
- Lamplight 0288 cuda-exact-rounds (`GGML_CUDA_EXACT_ROUNDS=1`, off): written, CPU build OK, CUDA build and card test pending.
- Lamplight 0289 mtp-fuse-state-row (on, a fix): found 0227's bug (draft context copied the first row's MTP state, not the last); CPU test mtp-fuse-drafts.py passes (fails before). Card gain of 0227 pending (pass 2 run L-XE-fuse).
- Lamplight 0290 draft-head-top1: the on-card chain picks from the 1-bit head's K exact scores (lean's 0.23 ms a round of argmax). CPU: same drafts in all 223 rounds.
- Untried lever in pass 2: token tables on the card (`-ot/-otd token_embd`, `nextn.embed_tokens`) to drop the processor split in every verify and draft step (npc split listing: lean-dec4\splits-dec4\splits.md).
- Bench kit `lamplight/bench/cuda-stack/` (RunPod RTX 5090 stand-in for npc): pass 1 (lamplight-next, every exact key stacked,
  FLYX 0.2.3 on the same card, nsys of one round set) running on pod garhyt5r1i2o9y since 2:28 PM Edmonton, $1.39/h, cap $6.
  Results land in the laptop's S:\bob-test\rentals\cuda-stack-dec6\ (summary.txt, cs-out.tgz).
- Pass 2 (to do): same kit with `LAMPLIGHT_REF=claude/project-thread-o0shwe`, `ONLY="L-plainS L-plainE L-XE L-XE-n15 L-XE-width L-XE-lean L-XE-fuse L-XE-emb L-XE-all L-XE-leanemb L-df15E L-dftreeE fx-mtp"`.

## Ranked shortfalls (targets)
1. MTP draft step ~0.9 ms vs ~0.35-0.45 ms expected from bytes read; draft part 7.5 ms of a 28 ms round (npc nsys:
   C:\Unreal Projects\Bob\results\flyx-profile\lean-dec4\head-once.md). Target 226 / 143 / 174.
2. 0227 fused catch-up: expected +4%, measured -38% and kept 48% -> 30%. Bug found and fixed (0289, src/llama-context.cpp nextn extraction).
3. Wider rounds (n-max 15, 0224 auto width, DFlash 15, trees) changed words: 0288 is the fix. Target +10% over #1, same words.
4. Plain 64 vs FLYX 70: ~20 stream syncs and 8 graph launches per token vs FLYX's few (flyx-profile\sync-dec3.txt).
5. 0078 doorbell expert-sum fusion: +4% but words differ; make it exact.
6. Batching 8 slots = 1.3x one slot; H200 kit waits for the owner's "go bench" (memory batching-bench).

## Code-map locations
- CUDA flash attention choice: `ggml/src/ggml-cuda/fattn.cu` (`ggml_cuda_get_best_fattn_kernel_any`, `..._mma_f16_switch_ncols1`).
- Stream-K split: `ggml/src/ggml-cuda/fattn-common.cuh` (`launch_fattn`), kernel `kbc` formula in `fattn-mma-f16.cuh`.
- Head placement: `src/llama-model-loader.cpp` (`select_weight_buft`, 0279 and 0288).
- MTP drafter, fused catch-up, on-card chain: `common/speculative.cpp` (`common_speculative_impl_draft_mtp`), `src/models/qwen35.cpp` (0277/0280).
- Draft head: `src/llama-graph.cpp` (`build_draft_head`), `src/llama-model.cpp` (`make_output_sign`).
- Maps: lamplight/ENGINE-MAP.md (0288 section after 0279), lamplight/PATCHES.md, lamplight/llama-cpp-map.md.

## Links
- Thread: https://claude.ai/code/project/chan_01Co15d2uj598D3qqANW8Een?thread=cmsg_01Co15d2uj598D3qqANW8EenFw7ESNUw6RmQZdEkxCcTSc
- Vulkan counterpart: 0243 (ENGINE-MAP "0243-vk-exact-rounds"). FLYX: https://github.com/enwove/flyx
- npc results: C:\Unreal Projects\Bob\results\flyx-profile\ (README.md, summary-B.md, fusion-dec4\verify-kernels.md),
  C:\Unreal Projects\flyx-test\results-clean.md (FLYX vs Lamplight on npc).
