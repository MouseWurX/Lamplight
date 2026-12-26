# Handoff: Progressive Memory on Qwen 4 (0543, was 0293 in PR 60)

**Where it stands (Dec 26):** merged code, off unless `LLAMA_KV_TIERS` is set. Processor, Vulkan (lavapipe) and
rented-card CUDA checks were done on the work branch (Dec 8; see PR 60). After it was brought up to date with Lamplight,
`tests/kv-tiers-qsa.py` passed 19 of 19 again on the processor.

**Still to do:**
1. Join it up with 0420 (several slot tables) and 0444 (lists of picked cells). Right now `qsa_tiers_way` in
   `src/models/qwen4exp.cpp` returns 0 for those graphs (main cache only; the rings are still written). GUPPI turns 0444
   on for Qwen 4 with MTP on CUDA, so that setup doesn't read the rings yet.
2. The QSA "past 65536 cells reads the main cache" log line fires at graph reserve (worst-case size), not at the real
   read. Make the line say so, or log at the first real graph.
3. Desktop check, through the runner thread and only with the owner's WickTrim Qwen 4 file: 256K and 1M, flat q4_0
   against tiers (Turbo shape `q8_0:8192,q4_0:65536` over q3_0; indexer at q4_0 or q8_0). Report card memory, same words
   as flat q4_0, and read and write tok/s. Expected at 1M: flat q4_0 about 5.9 GB KV, tiers about 5.2 GB, plus the
   indexer. Not measured yet.
4. GUPPI picking `LLAMA_KV_IDX_TYPE` and the rings for Qwen 4 (rings below 8 bits only behind Turbo).

**Code map:** ENGINE-MAP.md `0543-kv-tiers-qsa` and the 0039 section. Kit: `../bench/kv-tiers-qsa/`. Tests:
`../tests/kv-tiers-qsa.py` (needs `../tests/tiny-qwen4-mtp-brain.py`; set `LLAMA_GUPPI=0` for server rows, because GUPPI
clears `LLAMA_KV_TIERS`).
