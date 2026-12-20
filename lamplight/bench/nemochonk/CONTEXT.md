# bench/nemochonk/: Mistral 5 Nano on one rented card (0356)

- **In:** a commit with `Standin: go`, `Standin-Runs: kit:nemochonk` and `Standin-Cap: 3.5` (the stand-in's
  `pod-bench.sh` runs this folder's `pod-bench.sh` and `summarize.py` from the tested commit). Optional env: `NC_ROWS`,
  `UP_REF` (stock llama.cpp, default master), `CHONK_REF` (chonk.cpp, default main).
- **Process:** downloads NemoChonk-Nano-95B-A7B MXFP4 (53.4 GB) and its MTP sidecar (3.5 GB); builds Lamplight (CUDA and
  Vulkan), stock llama.cpp and chonk.cpp (its own `scripts/build_linux_cuda.sh --v2`) on the pod; holds the card to 16 GB;
  runs rows l1 c1 l2 u1 r1 r2 c2 u2 v1 v2 x2 (see the top of `pod-bench.sh`), a fresh server each.
- **Out:** the stand-in results folder (branch `standin-results`): `summary.txt` (speeds, words checks, `routed ahead` lines),
  `summary.json`, per row `<row>.json`, `.err.txt`, `.notes.txt`, `.mem.txt`, `.meta.txt`.
- **Rules:** bench only: stock llama.cpp and chonk.cpp (MIT) are built and run on the pod, never shipped. Rows are in order of
  importance so the stand-in's soft cap (pod life at most 90 min) cuts the least useful ones. Disk: ~66 GB of the pod's 90.
