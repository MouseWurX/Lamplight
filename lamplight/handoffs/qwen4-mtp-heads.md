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
- First run: pushed with `Standin: go` (rows below). Results: unproven in our lab, as we have yet to test.

## The run (one push, cap $4)
Main: unsloth UD-Q4_K_XL, one placement for every row (`--fit off -ngl 99 --n-cpu-moe 32`, 16 GB held), greedy,
prompts a b c, a fresh server per pass. Heads: shipped (inside the file), old and new (Qwen's BF16, converted by us,
quantized to the shipped head's tensor types). Draft length 1, 2, 3 (`--spec-draft-p-min 0.3`). CUDA and Vulkan
(`GGML_VK_EXACT_ROUNDS=1`). CUDA MTP words are known to differ from plain on lamplight-next without PR #57's exact
rounds; Vulkan with exact rounds matched plain on the 27B.

## Next steps
1. Read `standin-results` for this branch: `q4heads-check.txt` (main unchanged?), then the table (kept a,b,c and tok/s).
2. Table heads x main x draft length -> the coordinator (for Models' issue #20).
3. If the new head wins on a real card: the default comes from the file, so the default changes when Unsloth (or we)
   ship a GGUF with the new head. Offer Models a re-made UD-Q4_K_XL with the new head grafted in.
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
