# bench/fa-back/: the flash attention backward pass on one rented card (0403-0405)

- **In:** a commit with `Standin: go` and `Standin-Runs: kit:fa-back` (the stand-in runs this folder's `pod-bench.sh`
  and `summarize.py` from the tested commit). No model download.
- **Process:** builds the commit with CUDA (the card's arch) and Vulkan (when the pod has an NVIDIA Vulkan device), shared
  libs, tests on; runs test-backend-ops `FLASH_ATTN_EXT_BACK` on CUDA0 and Vulkan0, grad mode on CUDA0,
  `lamplight/tests/fa-back.py` (CPU, CUDA0, Vulkan0; installs torch for the processor), and a perf pass on CUDA0.
- **Out:** the stand-in results folder: `summary.txt` (first line PASS / CHECK / RUNNING), `summary.json`, a `.log` and
  `.exit` per step, `build.log`.
- **Rules:** test only, nothing shipped. Each step's result is saved as it ends.
