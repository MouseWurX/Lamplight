# bench/stockrace/: Lamplight against stock llama.cpp on the main brain (0391)

- **In:** a commit with `Standin: go`, `Standin-Runs: kit:stockrace` (row names after it pick rows, else `SR_ROWS`, else
  all), `Standin-Where: cloud`, `Standin-Card: 5080|5090@4`. Optional env: `UP_REF` (stock llama.cpp tag, default b13565).
- **Process:** downloads Qwen 4 35B-A3B GSQ-RCO IQ3_XXS abliterated (two parts, 37.3 GB, pinned revisions, sha256 checked);
  builds Lamplight (the tested commit) and stock llama.cpp, CUDA and Vulkan, on the pod; holds the card to 16 GB; runs rows
  Lc Sc Lv Sv Tc Tv Hc Hv (top of `pod-bench.sh`), a fresh server each, `load.py`'s code write, 48K read and 3 writes. Rows asked by name only: N4c/N5c/N5v (MTP
  draft length 4 / 5) and M1c/M2c/M3c/M1v/M3v (8 slots, `slots.py`, fetched by `pod-bench.sh` itself: each slot reads ~6K
  tokens at once, then writes 128; 0411's `LLAMA_IDX_MULTI_SEQ_MAX`).
- **Out:** the stand-in results folder (branch `standin-results`): `summary.txt` (speeds, drafts kept, words against the
  Lamplight row), `summary.json`, per row `<row>.json`, `.err.txt`, `.notes.txt`, `.mem.txt`, `.meta.txt`.
- **Rules:** bench only: stock llama.cpp (MIT) is built and run on the pod, never shipped. Rows in order of importance, so
  the money cap cuts the least useful ones. Disk: ~55 GB of the pod's 90. Pod RAM is bigger than the desktop's 32 GB.
