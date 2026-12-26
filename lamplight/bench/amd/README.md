# AMD bench (Lamplight on Radeon / Instinct cards)

Same tests as npc: Qwen3.8-27B UD-IQ3_XXS (unsloth/Qwen3.8-27B-GGUF) with its MTP file, the three prompts of the npc harness
(code / explain / summary), ctx 4096, greedy, 512 tokens, thinking off, 1 warm-up + 2 timed runs, median shown.
Runs on ROCm (HIP) and on Vulkan (RADV, when the card has a Vulkan driver): plain, MTP n3, MTP n7, the npc best mix
(ngram-mod,draft-mtp n7 with `--backend-sampling`, `LLAMA_RS_REPLAY=1`), and FLYX's Vulkan ports (`GGML_VK_EXACT_ROUNDS=1`,
`GGML_VK_ROUND_ROWS=16`), plus `test-round-rows` on the card. Every drafted answer is compared word for word with plain.
FLYX itself is CUDA-only, so it does not run on AMD. The prompt-c text (`readme-excerpt.txt`) is an excerpt of FLYX's README
(enwove/flyx, Apache-2.0), kept byte for byte so the prompt is the same 1362 tokens as on npc.

## Launch on RunPod (from a machine whose RunPod key is set up; keep $20 free)
Image: a ROCm Ubuntu 24.04 dev image (for example `rocm/dev-ubuntu-24.04`), container disk 60 GB, port `8000/http`,
env `CAP_USD` (default 8), `PRICE_PER_HR` (the pod's price), start command:

    bash -c 'curl -fsSL https://raw.githubusercontent.com/MouseWurX/Lamplight/claude/project-thread-pw6pf8/lamplight/bench/amd/start.sh -o /amd-start.sh && bash /amd-start.sh'

`https://<pod id>-8000.proxy.runpod.net/STATUS` shows each phase; `summary.txt` and `amd-out.tgz` when STATUS says DONE.
The pod removes itself at the cap, and 30 minutes after DONE. Remove it yourself as soon as the files are saved.
