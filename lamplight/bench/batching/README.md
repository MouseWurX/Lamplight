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

## Launch (from a computer with `runpodctl` signed in)
Keep $20 free on RunPod after the cap. `MODEL_URL` is the gather teacher GGUF (from the gather kit's settings).

    runpodctl create pod --name lamplight-batchbench --gpuType "NVIDIA H200" --gpuCount 1 --secureCloud \
      --imageName runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04 --containerDiskSize 60 --volumeSize 120 \
      --ports "8000/http" --env "MODEL_URL=<gguf url>" --env "CAP_USD=6" --env "PRICE_PER_HR=<pod price>" \
      --args "bash -c 'curl -fsSL https://raw.githubusercontent.com/MouseWurX/Lamplight/claude/project-thread-8uljbu/lamplight/bench/batching/start.sh | bash'"

When `https://<pod id>-8000.proxy.runpod.net/DONE` answers, fetch `summary.txt` and `bb-out.tgz` from the same address.
The pod removes itself 45 minutes after it finishes; `runpodctl remove pod <pod id>` ends it sooner.
`QUICK=1` runs the 8K prompts only (about half the time).
