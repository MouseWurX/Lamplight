# Handoff: Qwen 4 35B-A3B's new MTP heads (Dec 8 2026)

The Models project's ask (handoffs issue #20): Qwen updated the MTP head in its own Qwen 4 35B-A3B repo
("Update MTP weights (1207)", Dec 7) and kept the main weights. Check that Lamplight loads the new head, measure
it against the shipped head on a real card per draft length, then with quantized mains (stock UD-Q4_K_XL first,
WickBook files from Models next). The new head becomes the default only if it beats the current one on a real card,
with the same words as plain decoding.

## Where it stands (update as work moves)
- HF (read Dec 8): the commit rewrote only the last 3 of 33 shards (model-00031..33, ~9.8 GB) and the README.
  Shards 1-30 are unchanged from the first upload. The n-gram table (`layers.1.ple.ple_embedding.ngram_embedding.shard_0..127`,
  20B values, ~42 GB in BF16) lives in shards 1-11, so this update leaves it alone.
- Engine: qwen4exp loads an MTP-only GGUF as a draft (`nextn_flags`, `src/llama-model.cpp`: a file without the
  first trunk layer is MTP-only); the converter writes one with `--mtp` (`conversion/qwen.py` `_QwenMtpMixin`,
  `conversion/qwen4exp.py`). Unsloth's file carries the shipped head inside (`blk.40.*`).
- Stand-in support (this branch): `$Q4OLD` / `$Q4NEW` in an extra row (see `lamplight/bench/standin/README.md`).
- Run 1 (e173f19, RTX 5090, 16 GB held, `--n-cpu-moe 32`; standin-results `runs/20261208-0847-...-e173f190-48014557836`):
  - Qwen pushed the head update TWICE: e45bb95 (Dec 7 12:22 UTC) and c93e56b (Dec 8 06:25 UTC). The two are the same
    bytes (only the README changed). Run 1 compared those two, so its "old" rows are the new head too (wasted rows).
  - Main model unchanged: 1,238 tensors hashed in shards 31-33, 0 changed; all 33 shards keep their LFS ids. The MTP head is 31 tensors.
  - Our converter needed a newer transformers than the pinned 4.57.6 (the script retries with the newest, which worked).
  - The shipped head inside Unsloth's UD-Q4_K_XL is Q5_K (token_embd IQ4_NL, output Q6_K). Unsloth re-uploaded every
    quant on Dec 7 ("Official Qwen4 MTP update"), so today's UD-Q4_K_XL already carries the NEW head.
  - CPU experts (`--n-cpu-moe 32`) made it slow (CUDA plain 14 tok/s, Vulkan 3) and broke exact words (ship2 != plain on both).
  - ship2 (new head, Unsloth's file): CUDA 23.2/18.7/19.5 vs plain 14.3/14.4/12.9, kept 87%/58%/77%; Vulkan 16.3/11.3/14.2 vs 3.0/3.2/7.7.
- Run 2 (fix): old = the upload before the first MTP update (849378c), new = the newest; whole card (`HOLD=off`, `-ngl 99`,
  no CPU experts) so the speed is the card's and the words can match.

## Next steps
1. Exact words for Qwen 4 MTP: find the first op that differs on Vulkan with exact rounds (round-diff / GGML_VK_EXACT_TRACE
   from the Vulkan MTP thread, PR #58) and land PR #57 for CUDA. Until then MTP on Qwen 4 stays off by default.
2. The head default comes from the file: Unsloth's files from Dec 7 on carry the new head, so re-downloading is the
   whole switch. Older files keep the old head; `-md` with an MTP-only file (q4-heads.sh makes one) swaps it.
3. 16 GB placement numbers (run 1 is slow there: CPU experts), once the exact-words issue is fixed.
4. WickBook mains when Models sends them (same rows, `Q4_REPO` / `Q4_QUANT`).
5. A higher-precision main (Q8_0) needs a bigger card than 16 GB: an RTX PRO 6000 run without the hold.

## Results
- Branch `standin-results`, `runs/<date>-claude-project-thread-040byl-<sha>-<run>/` (summary.txt, q4heads-check.txt in out.tgz).

## Code-map locations
- `lamplight/PATCHES.md` 0291-standin-bench entry; `lamplight/ENGINE-MAP.md` 0291 section, "Qwen 4 MTP heads";
  `lamplight/llama-cpp-map.md` stand-in line.
- `lamplight/bench/standin/q4-heads.sh`, `q4-heads.py`, `pod-bench.sh` (extra rows), `summarize.py`.
- Engine: `src/models/qwen4exp.cpp` (MTP block, `graph_mtp`), `src/llama-model.cpp` `nextn_flags`; converter
  `conversion/qwen4exp.py`, `conversion/qwen.py`.

## Links
- https://huggingface.co/Qwen/Qwen4-35B-A3B/commits/main
- Earlier Qwen 4 MTP findings: PR #70 (0300), PR #57 (CUDA exact rounds), PR #94 (qwen4 stand-in rows).
