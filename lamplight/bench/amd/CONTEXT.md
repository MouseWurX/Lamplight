# bench/amd/: Lamplight on AMD graphics, ROCm and Vulkan (0542)

- **In:** a RunPod ROCm pod (`start.sh`, then `pod-bench.sh`), or a Windows PC with AMD graphics and a build from
  `.github/workflows/amd-bench-vulkan.yml` (`go-bench.ps1`, or `run-go-bench.ps1` for headless runs with a heat stop).
- **Process:** the npc prompts (code / explain / summary, ctx 4096, greedy, 512 tokens), plain and MTP, every drafted
  answer compared word for word with plain.
- **Out:** `summarize.py` / the scripts' summary in the run's output folder.
- **Rules:** a rented run needs the owner's go above the standing cap. `readme-excerpt.txt` is prompt c, byte for byte.
  Open AMD work: `../../handoffs/amd-bench.md`.
