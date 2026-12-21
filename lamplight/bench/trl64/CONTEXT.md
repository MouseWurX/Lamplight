# bench/trl64/: coded experts with 64-point sides on one rented card (0410)

- **In:** a commit with `Standin: go`, `Standin-Runs: kit:trl64` (the stand-in runs this folder's `pod-bench.sh` and
  `summarize.py` from the tested commit). Row names after `kit:trl64` pick rows (else `T64_ROWS`, else all).
- **Process:** no model download. Builds `test-trellis` and `test-backend-ops` for CUDA (the card's arch) and Vulkan,
  then: correctness (test-trellis, test-backend-ops -o TRELLIS) on CUDA's card path, CUDA's old host path and Vulkan;
  speed (test-backend-ops perf) of Cascade 3's experts as Models' WickTrim codes them (128 experts, 6 used, up
  2688 -> 1856 with 128-in/64-out sides, down 1856 -> 2688 with 64-in/128-out) on the card path, the old host path,
  Vulkan fused and apart, and the same shapes as Q2_0 experts.
- **Out:** the stand-in results folder (branch `standin-results`): `summary.txt` (first line PASS/CHECK/RUNNING),
  `summary.json`, per row `<row>.log` and `<row>.meta.txt`.
- **Rules:** bench only; no card held to 16 GB (kernel tests, small memory).
