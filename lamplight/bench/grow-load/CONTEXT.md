# bench/grow-load/: answer while the brain still downloads (0299)

- **In:** a stand-in pod (`Standin-Runs: kit:grow-load`), the tested commit (`LAMPLIGHT_REF`). `MODEL_REPO`,
  `MODEL_QUANT`, `MODEL_URLS`, `GROW_CTX`, `GROW_EXTRA_ARGS` change the run.
- **Process:** `pod-bench.sh` builds `llama-server` + `llama-grow-get`, then `run.py`: plain (download, then a full load),
  grow (`LLAMA_LOAD_GROW=1` while `llama-grow-get` downloads) and grow-ref (the grow layout on the finished file).
- **Out:** `summary.txt` (first line PASS or CHECK) and `summary.json`: time to ready, first answer, download end, same
  words.
- **Rules:** a rented run needs the owner's go above the standing cap. The card is not held to 16 GB (serverless shape).
