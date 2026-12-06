# Handoff: branch claude/project-thread-pw6pf8 (PR #56, AMD bench kit)

Kept up to date as the work moves; the same text is in PR #56.
**Where it stands (Dec 6):** kit written; Windows Vulkan build done ([run 47696191960](https://github.com/MouseWurX/Lamplight/actions/runs/47696191960), artifact `lamplight-amd-bench-win-vulkan`, 7-day retention). No AMD numbers yet.
**Decisions:** Squeak picked the Legion Go (Radeon 780M, RDNA 3) over renting; no RunPod spend. RunPod's AMD cards are MI300X ($2.39/h) and MI350X ($5.49/h) only, no Radeons. npc's RunPod key can no longer make pods (403); the laptop's key works but the laptop's auto mode blocks spending.
**What's left:**
1. Legion Go run: Squeak allows Remote Control on the Go; it downloads the artifact, picks the 27B UD-IQ3_XXS if it fits the 780M (else a smaller quant of the same repo), runs `test-round-rows` (plain and `--exact`) and `go-bench.ps1`. Results stay on the Go (summary.txt).
2. Put the numbers here and on the Rival engine benchmarks page; say whether 0242 / 0243 help or hurt on AMD (on npc's NVIDIA Vulkan 0242 lost, 0243 gave exact words and MTP n3 81/61/71 vs plain ~47).
3. Optional: a ROCm run (HIP on Windows for gfx1103 is not official; the pod kit covers ROCm on Linux if a rental is approved).
**Not possible:** FLYX on AMD (FLYX is CUDA-only).
**Code map:** [Bench kits: lamplight/bench/amd](https://github.com/MouseWurX/Lamplight/blob/claude/project-thread-pw6pf8/lamplight/ENGINE-MAP.md#L1669), [0242 vk-round-rows](https://github.com/MouseWurX/Lamplight/blob/claude/project-thread-pw6pf8/lamplight/ENGINE-MAP.md#L1643), [0243 vk-exact-rounds](https://github.com/MouseWurX/Lamplight/blob/claude/project-thread-pw6pf8/lamplight/ENGINE-MAP.md#L1651) in `lamplight/ENGINE-MAP.md`; kit files `lamplight/bench/amd/`, build `.github/workflows/amd-bench-vulkan.yml`.
**Links:** [PATCHES.md 0242/0243](https://github.com/MouseWurX/Lamplight/blob/claude/project-thread-pw6pf8/lamplight/PATCHES.md), [kit README](https://github.com/MouseWurX/Lamplight/blob/claude/project-thread-pw6pf8/lamplight/bench/amd/README.md), [Rival engine benchmarks page](https://claude.ai/artifact/8EwRpqriZYJJyWVMuFrZ8E).
