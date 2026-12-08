# CUDA stack bench (NVIDIA pod, stand-in for npc's 5070 Ti)

Every exact trick Lamplight has, stacked, on the npc tests: Qwen3.8-27B UD-IQ3_XXS + MTP Q4_0 (+ DFlash2 Q4_K_M) from
unsloth/Qwen3.8-27B-GGUF, code / explain / summary, ctx 4096, greedy, 512 tokens, thinking off, 1 warm-up + 2 timed runs.
Words are compared with plain decoding with the same kernels (`L-plain`, `L-plainF`, `L-plainS`). FLYX 0.2.3
(enwove/flyx, Apache-2.0, its Linux release) runs on the same card as the bar to beat. nsys of one code reply each for
Lamplight's stack and FLYX MTP.

Runs: L-plain (nothing on), L-plainF (FLYX rounds + stage once), L-plainS (plus norm/SWIGLU staging merges, alloc plan,
reserve at load), L-X (npc's best mix today), L-XS (best mix + the whole stack), L-XS-lean (0280), L-XS-fuse (0227),
L-XS-n15, L-XS-width (0224), L-mtp7S, L-df7S, L-df15S, L-dftreeS (0262 trees), fx-plain, fx-mtp, fx-dflash2.

## Launch (RunPod, one RTX 5090; keep $20 free)
Image `runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04`, container disk 80 GB, port `8000/http`,
env `CAP_USD` (default 6), `PRICE_PER_HR` (the pod's price), start command:

    bash -c 'curl -fsSL https://raw.githubusercontent.com/MouseWurX/Lamplight/claude/project-thread-o0shwe/lamplight/bench/cuda-stack/start.sh -o /cs-start.sh && bash /cs-start.sh'

Optional env: `LAMPLIGHT_REF` (branch to build, default lamplight-next), `ONLY` (space-separated run names), `ARCH` (120).
`https://<pod id>-8000.proxy.runpod.net/STATUS` shows each phase; `summary.txt` and `out.tgz` when STATUS says DONE. Rented through the stand-in dispatcher: push a commit with the lines `Standin: go`, `Standin-Runs: cuda-stack` and `Standin-Cap: 4`; results land on branch standin-results.
The pod removes itself at the cap and 30 minutes after DONE. Remove it yourself as soon as the files are saved.
