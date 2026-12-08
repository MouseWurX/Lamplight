# Lamplight 0293 cloud check (Progressive Memory on Qwen 4)

One NVIDIA pod (RTX 5090, sm_120; cap $4). Image with nvcc, e.g. `runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04`,
container disk 80 GB, HTTP port 8000. Start command:

    bash -c "curl -fsSL https://raw.githubusercontent.com/MouseWurX/Lamplight/claude/project-thread-7z6oef/lamplight/bench/kv-tiers-qsa/start.sh -o /start.sh && bash /start.sh; sleep infinity"

It builds CUDA, runs `tests/kv-tiers-qsa.py` on the card, downloads unsloth's Qwen 4 35B-A3B UD-Q4_K_XL and runs short rows
at 256K and 1M (flat q4_0, an 8-bit ring, the Turbo shape, small rings, flat q3_0): card memory, same words as flat q4_0,
read and write tok/s. Fetch `http://<pod>-8000.proxy.runpod.net/summary.txt` (and the rest of the folder) once `DONE`
exists, then delete the pod. Results are not the desktop's: the 5090 has 32 GB, so placement differs.
Run 1 (Dec 8, 2:08 AM Edmonton, $0.22): the brain is in two files and only the first came down; fixed. Run 2 follows.
