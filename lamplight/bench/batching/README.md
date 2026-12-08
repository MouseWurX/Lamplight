# Batching bench (Lamplight 0279)

Why do 8 slots give only ~1.3x of 1 slot? One H200 run answers it. Cost about $4, cap $6 (the pod stops itself at the cap).

What it measures, all on the same GGUF:
- Engine alone, `llama-batched-bench`, 1/4/8/16/32 slots, 8K and 32K prompts, 128 decode tokens:
  A stock q8_0 `-kvu`, B stock q8_0 per-slot (today's gather), C stock f16 `-kvu`, D stock f16 per-slot,
  E Lamplight q8_0 `-kvu`, F Lamplight f16 per-slot, G Lamplight q8_0 per-slot, H Lamplight q8_0 `-kvu` with 0187 on (`GGML_CUDA_FA_VEC_ROWS=1`).
- Server loop, `llama-server` with real parallel clients (`load.py`), 1/8/16 slots, stock and Lamplight.
  If the engine scales but the server does not, the loss is in the server loop (sampling, per-slot work, syncs).
- Graph splits per config, GPU power each second, and nsys kernel summaries at 1 and 8 slots when nsys is present.
- `summary.txt` puts it in one table: total t/s, per-slot t/s, ms per step, gain over 1 slot.

## Modes (`MODE`, set in pod-bench.sh's default or the pod env)
- `fuse` (default): 0208's kernel checks, prefill and decode speed, greedy words, `GGML_CUDA_INKLING_FUSE` off and on.
- `prefill`: prompt reading by ubatch size, nsys kernel tables for one prefill and 16-slot decode.
- anything else: the full batching run (engine at 1-32 slots, server with parallel clients, `VARIANTS`).
Findings so far: lamplight/PATCHES.md, 0279 and 0208.

## Launch (the usual way: the stand-in dispatcher on the owner's laptop)
Push a commit on a branch that has `.github/workflows/standin.yml`, with these lines in its message:

    Standin: go
    Standin-Runs: kit:batching
    Standin-Cap: 6

The stand-in pod (RTX 5090 or the next free card) then runs this kit instead of its own rows: it builds stock and the
pushed commit for the card it got, and streams STATUS and summary.txt to branch `standin-results`. `FULL=1` is not
reachable that way; 8K prompts only. The same hook takes any kit folder under `lamplight/bench/` with a `pod-bench.sh`.

## Launch by hand (an H200 like the gather's)
Keep $20 free on RunPod after the cap. `MODEL_URL` is the gather teacher GGUF (from the gather kit's settings).

    runpodctl create pod --name lamplight-batchbench --gpuType "NVIDIA H200" --gpuCount 1 --secureCloud \
      --imageName runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04 --containerDiskSize 60 --volumeSize 120 \
      --ports "8000/http" --env "MODEL_URL=<gguf url>" --env "CAP_USD=6" --env "PRICE_PER_HR=<pod price>" --env "QUICK=1" \
      --args "bash -c 'curl -fsSL https://raw.githubusercontent.com/MouseWurX/Lamplight/claude/project-thread-8uljbu/lamplight/bench/batching/start.sh -o /bb-start.sh && bash /bb-start.sh'"

Port 8000 serves the output folder from the first second: `https://<pod id>-8000.proxy.runpod.net/STATUS` shows each phase
(booting, building, builds-done, each bench run, server-loop, nsys, DONE) and `run.log` the full log. Check STATUS about
5 minutes in; if it does not answer, remove the pod at once. When STATUS says DONE, fetch `summary.txt` and `bb-out.tgz`.
Money: 10 minutes before `CAP_USD` the bench is stopped and summarized as it stands; at `CAP_USD` the pod removes itself.
After a normal finish it serves the results for up to 45 minutes (never past the cap), then removes itself.
`QUICK=1` runs the 8K prompts only (needed to fit $6 at $5.29/h).
