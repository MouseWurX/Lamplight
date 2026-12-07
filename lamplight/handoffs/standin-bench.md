# Handoff: stand-in bench (Lamplight 0291), branch claude/project-thread-clx00k

Goal (owner, Dec 6): make sure Lamplight is good without the owner's desktop; threads stop queueing on one computer.
Cloud pods are the default for every thread, several at once. The desktop only confirms, when the owner says so.

## Where it stands (update as work moves)
- Dec 6: kit + workflow written. `summarize.py` checked on made-up results. Pushed with `Standin: build` so GitHub
  builds CUDA and Vulkan for free. Dec 7 00:19 UTC: both GitHub builds PASS (Vulkan 8 min, CUDA 29 min). No pod rented yet.
- Blocker: the repo secret `RUNPOD_API_KEY` (owner adds it once; it must be able to read the balance).

## Next steps
1. Done: GitHub builds pass. Still to confirm on the first pod: the Vulkan build found coopmat2 (cmake.log in the run).
2. Owner adds `RUNPOD_API_KEY`. Then one `Standin: go` run on this branch ($4 cap): that run is the calibration and the
   end-to-end check (5090 rented, memory held, all rows, tests, results on `standin-results`, pod deleted).
3. Merge into lamplight-next so every new branch carries the workflow. Threads with older branches merge lamplight-next.
4. When the owner says the desktop is free: one desktop run of the same rows; update `calibration.json` and record how
   close the estimate was.
Later: a 4090 fallback (needs sm_89 in the CUDA build), a small-card row (laptop 6 GB stand-in via a 6 GB hold).

## Results
- `standin-results` branch, `runs/<date>-<branch>-<commit>-<run>/summary.txt`; full logs in the run's artifact.

## Code-map locations
- `lamplight/ENGINE-MAP.md` section 0291-standin-bench; `lamplight/PATCHES.md` 0291 entry; `lamplight/llama-cpp-map.md`
  "Files our patches add".
- Engine parts it relies on: GUPPI `tools/server/server-guppi.cpp` (0287, PR #55), `tests/test-round-rows.cpp`,
  Vulkan exact rounds (0243, `ggml/src/ggml-vulkan/ggml-vulkan.cpp`), FLYX rounds keys (`ggml/src/ggml-cuda/ggml-cuda.cu`).

## Links
- Kits it reuses: `lamplight/bench/vk-nvidia` (PR #58), `lamplight/bench/cuda-stack` (PR #57), `lamplight/bench/amd`
  (PR #56), batching kit (0279 branch).
- RunPod REST: https://docs.runpod.io/api-reference/openapi.json
