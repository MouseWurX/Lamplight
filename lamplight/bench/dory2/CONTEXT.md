# bench/dory2/: NVIDIA's Dory 2.0 on one rented card (0489)

- **In:** a commit with `Standin: go`, `Standin-Runs: kit:dory2` (the stand-in runs this folder's `pod-bench.sh` and
  `summarize.py` from the tested commit). Row names after `kit:dory2` pick rows (else `D2_ROWS`, else all).
- **Process:** downloads NVIDIA's BF16 GGUF (8.2 GB, pinned), builds Lamplight for CUDA and Vulkan and the reference
  (llama.cpp #32766's head, pinned) for CUDA, then runs the steps of `../../tests/dory2-check.py` on each.
- **Out:** the stand-in results folder (branch `standin-results`): `summary.txt` (first line PASS/CHECK/RUNNING),
  `summary.json`, per row `<row>.log` and `<row>.meta.txt`.
- **Rules:** bench only; the card is not held to 16 GB.
