# Grow-load bench (patch 0299)

Runs on the stand-in kit's rented card: push a commit with the lines

    Standin: go
    Standin-Runs: kit:grow-load

The pod runs `pod-bench.sh`, which builds `llama-server` and `llama-grow-get` (CUDA, OpenSSL) from the commit (from
`llama.cpp/`), then `run.py`:

- **plain:** curl every part of Qwen4-35B-A3B UD-Q4_K_XL (one stream a part), then a full load (`-ngl 99`), then two prompts.
- **grow:** `llama-grow-get` into a fresh folder while `llama-server` loads it with `LLAMA_LOAD_GROW=1`
  (`-ot exps=CPU --moe-cache-mib <whole brain> --moe-cache-cpu-share 0`). Time to ready, first answer, download end;
  the prompts again once the download ends.
- **grow-ref:** the grow layout on the finished file.

Checks: grow's words equal grow-ref's and plain's; ready and answered before the download ended; the file is byte
for byte the plain one. `summary.txt` (first line PASS or CHECK) and `summary.json` stream back live on
`standin-results`. The card is not held to 16 GB (the serverless shape). `MODEL_REPO`, `MODEL_QUANT`, `MODEL_URLS`,
`GROW_CTX`, `GROW_EXTRA_ARGS` change the run (local dry run: `GROW_EXTRA_ARGS="--rpc host:port"` with a stand-in card).

## Runs
- Dec 7, 12:14 UTC (commit fde65e1, request 47812946778): not run, no RTX 5090 free on RunPod; nothing spent.
- Dec 7, 13:10 UTC (commit 5de327a, request 47823520159): not run, no RTX 5090 free again; nothing spent.
- Dec 7, 13:32 UTC (commit a74aba0, request 47828013053): not run, no RTX 5090 free; nothing spent. (The bench now builds for any card: CUDA arch native.)
- Dec 7, 14:23 UTC (commit 344cfaf, request 47836477952): not run, no RTX 5090 free; nothing spent.
- Dec 7, 14:35 UTC: asked a last time today.
- Dec 7, 14:58 UTC (commit 9dd5ab1, request 47843593834): not run, no RTX 5090 free; nothing spent.
- Dec 8: branch merged lamplight-next, so the dispatcher's own card list (5080, L40S, 5090, ...) and per-card CUDA build apply; asked again with `Standin-Where: cloud` (the download speed of a cloud host is the point).
- Dec 8, 17:05 UTC (commit 52a8166, request 48107605281): not run, the $0.39/h pod never answered (no status for 25 min, about $0.17). At that price it was likely a 16 GB RTX 5080, too small for plain's "all on the card": run.py now sizes the cache to the card and plain uses the grow layout when the brain does not fit (`GROW_CARD_MIB` overrides). Dry run with a stand-in card: PASS.
- Dec 26: brought into Lamplight (PR 69's work); the bench now runs as `kit:grow-load`. Not run: no rentals for now.
