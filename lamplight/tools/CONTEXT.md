# tools/: hand-run tools

- `try-newer.sh <tag>`: replay our commits onto a newer llama.cpp tag on a new branch.
- `export-patches.sh`: write our commits out as `.patch` files.
- `vk-tune.py`: Vulkan tuning tables (named in `ggml-vulkan-tuning.h` and `tests/test-backend-ops.cpp`).
- `llama-subfolder.sh`: puts llama.cpp's top-level files into `llama.cpp/` (0452; `git mv` only, safe to run again). `try-newer.sh` runs it after a replay.
- `replay.sh`: puts Lamplight's main-line history onto another llama.cpp commit, one merged PR per step (0454); `--continue` after fixing a stop. `try-newer.sh` and `ci/try-newer-ci.sh` use it.
- `merge-lamplight.sh`: merges Lamplight into a work branch across the 0452 move (new files go under `llama.cpp/`, a lost rename is merged into the moved copy). Use it instead of a plain `git merge` on branches made before Dec 23.
- `capabilities.py`: writes `../CAPABILITIES.md`; re-run after merges and releases.
- **Rules:** tools run from the repo root. A tool a workflow also runs (try-newer.sh) keeps its path.
