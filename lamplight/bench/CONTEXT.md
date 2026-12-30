# bench/: rented-card and desktop bench kits

- One folder per kit, each with a README (how to start, cost cap) and a CONTEXT.md.
- `standin/`: the default test path for every change (cloud pods or the owner's desktop queue).
- `pinned/`: another project's kit fetched by pinned URL and sha256 (`Standin-Runs: kit:pinned`, 0358).
- `batching/`: why 8 slots gave only ~1.3x of one slot (0279); runs on the stand-in.
- `stockrace/`: Lamplight against stock llama.cpp on Qwen 4 GSQ-RCO, CUDA and Vulkan, one card held to 16 GB (0391); runs on the stand-in.
- `nemochonk/`: Mistral 5 Nano, Lamplight against stock llama.cpp and chonk.cpp on one card held to 16 GB (0356); runs on the stand-in.
- `dflash-split/`: DFlash2 guess-ahead with the brain split by tensor over two cards, CUDA and Vulkan (0482); runs on the stand-in with a two-card pod (0485).
- `amd/`: Lamplight on AMD graphics, ROCm pods and Windows Vulkan (the Legion Go's 780M) (0542).
- `kv-tiers-qsa/`: Progressive Memory on Qwen 4 at 256K and 1M, one NVIDIA pod (0543).
- `grow-load/`: answer while the brain still downloads, against a plain download and load (0299); runs on the stand-in.
- `together/`: several changes in one set of runs, on/off in a planned mix, on the desktop's job queue (0645).
- `gemma4cu/`: Gemma 4 E4B words on CUDA, Lamplight release against stock, and the position-mask op test (handoffs #89, 0506).
- **Rules:** money caps live in the kit (`standin/budget-limit.txt` can only lower what is left). Results stream back
  live to branch `standin-results`, never only at the end. Every kit stops the processes it starts.
