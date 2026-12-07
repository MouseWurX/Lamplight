# NVIDIA Vulkan bench (Lamplight through Vulkan on a rented NVIDIA card)

Same tests as npc (5070 Ti through Vulkan): Qwen3.8-27B UD-IQ3_XXS with its MTP file, prompts code / explain / summary,
ctx 4096, greedy, 512 tokens, 1 warm-up + 2 timed runs, median. Plain and MTP n3/n5/n7 with `GGML_VK_EXACT_ROUNDS=1`,
n7 without it, the npc best mix, `test-round-rows` on the card, MUL_MAT speed by row count, and a per-op profile.
Every drafted answer is compared word for word with plain (same keys). Pass mark: the same words as plain.
Built from the same scripts as the AMD kit (lamplight/bench/amd on PR #56).

## Launch on RunPod (keep $20 free on the account)
Image `nvidia/cuda:12.8.1-devel-ubuntu24.04`, one RTX 5090 (Blackwell like the 5070 Ti), container disk 80 GB, port `8000/http`,
env `NVIDIA_DRIVER_CAPABILITIES=all` (needed for the driver's Vulkan library), `CAP_USD` (default 5), `PRICE_PER_HR`
(the pod's price), optional `RUNS_LIST` / `LAMPLIGHT_REF`. Start command:

    bash -c 'apt-get update -qq && apt-get install -y -qq curl python3 >/dev/null; curl -fsSL https://raw.githubusercontent.com/MouseWurX/Lamplight/claude/project-thread-cgpvjv/lamplight/bench/vk-nvidia/start.sh -o /vk-start.sh && bash /vk-start.sh'

`https://<pod id>-8000.proxy.runpod.net/STATUS` shows each phase; `summary.txt` and `vk-out.tgz` once STATUS says DONE.
The pod removes itself at the cap and 30 minutes after DONE (only if runpodctl or the pod's `RUNPOD_API_KEY` works inside the pod, so the launching machine must delete it too);
remove it yourself as soon as the files are saved.

The CUDA images carry no curl or python3, hence the apt-get in the start command. Dec 6 first try: the build lacked libvulkan-dev (fixed in pod-bench.sh).
