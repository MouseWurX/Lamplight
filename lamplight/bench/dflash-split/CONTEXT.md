# bench/dflash-split/: guess-ahead with the brain split over two cards (0482)

- **In:** a commit with `Standin: go`, `Standin-Runs: kit:dflash-split` and a two-card `Standin-Card:` (0485). Row names
  after the kit in `Standin-Runs` pick rows.
- **Process:** downloads Qwen 3.8 27B (UD-Q4_K_M, 15.4 GB) and its DFlash2 guesser (Q8_0, 1.9 GB), builds Lamplight for
  CUDA and Vulkan, runs a fresh server per row (`load.py`), then `tests/dflash-split.py` and `test-llama-archs` on both cards.
- **Out:** `summary.txt` (speed, guesses kept, words against the row without a guesser), `summary.json` (with the words),
  per row `.err.txt`, `.meta.txt`, `.mem.txt`, on branch `standin-results`, live after every row.
- **Rules:** bench only. It stops before the build when the pod has fewer than two cards.
