# tools/: hand-run tools

- `try-newer.sh <tag>`: replay our commits onto a newer llama.cpp tag on a new branch.
- `export-patches.sh`: write our commits out as `.patch` files.
- `vk-tune.py`: Vulkan tuning tables (named in `ggml-vulkan-tuning.h` and `tests/test-backend-ops.cpp`).
- `refusal-calibrate.py` (0440): thresholds for the refusal dial from harmless prompts, written into a copy of the
  direction file; needs a running `llama-server --refusal-dial`.
  With `--harmful` (0449): thresholds for `"cut": "latch"`, only at places where the two kinds separate.
- `capabilities.py`: writes `../CAPABILITIES.md`; re-run after merges and releases.
- **Rules:** tools run from the repo root. A tool a workflow also runs (try-newer.sh) keeps its path.
