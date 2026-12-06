## Key Features

- **Up to 6× faster generation** — Built-in speculative decoding (MTP, DFlash2, DSpark, and prompt lookup): **565.5 tok/s** on Qwen3.8-27B and **438.9 tok/s** on Inkling-2-Mini on an RTX 5090 ([Performance](#performance)).
- **Up to 1M native context on a consumer PC** — Runs Inkling-2-Mini at 1M context on 16 GB VRAM + 32 GB RAM.
- **Tuned per GPU, zero manual flags** — Ships measured kernel tuning tables for 16 NVIDIA GPUs and automatically sizes context length, K/V precision, and GPU/RAM placement from available memory. No guessing offload counts, batch sizes, or cache types.
- **No install, no dependencies, ~60 MB** — CUDA and C++ runtimes are linked in; only the NVIDIA driver (≥ 580) is required. No CUDA Toolkit, Python, or Docker. Single ~60 MB `.exe` on Windows (double-click to run), or a tarball on Linux.
- **Built-in web dashboard & terminal monitor** — Starts straight into a browser UI (7 languages) with guided next-step hints to search/download Hugging Face or local models, chat (text & images), read localized API docs, and watch live throughput, VRAM/RAM split, sessions, requests, and logs ([monitor guide](docs/monitor.md)).
- **One-click coding agent integration** — Speaks OpenAI (Chat Completions, Responses) and Anthropic Messages with tool calls and multi-turn prompt reuse. Launch **Claude Code** or **Codex CLI** straight into your project folder from **Integration** (Windows), or copy ready-to-run commands for **DeepSeek Harness, OpenCode, and Pi**.
- **Verified accuracy** — Every GPU kernel is tested against a `float64` reference; default FP8 K/V stays within **KL 0.0009–0.0016** of 16-bit on 27B; speculative decoding is **token-for-token identical** to plain decoding ([numerics](docs/design/numerics.md)).

## Updates

- **`v0.2.3`** — **Faster long context, `.flyx` packs, Qwen4Exp, and documents**:
  - **Long context** — Inkling-2-Mini decodes plain at **145.3 tok/s** at 200K context on an RTX 5090 (**2.07×** v0.2.2's 70.2). `--kv-method auto` now switches to the 2-bit copy where the session's real GPU placement says, measured at load when a drafter runs.
  - **`flyx pack`** — a GGUF with its drafters, vision projector and measured settings in one `.flyx` file, its blocks byte for byte; the dashboard lists a repository's `.flyx` tiers.
  - **New models** — Qwen4Exp (text and vision, with every drafter family) and image input for Inkling-2-Mini.
  - **Documents** — PDF, Word, PowerPoint, Excel and text files in the OpenAI and Anthropic APIs, read in process.
  - **Still zero dependencies** — one Windows `.exe`, ~60 MB.
- **`v0.2.2`** — **EAGLE-4, DSpine and DFlash drafters, LoRA adapters, and a tighter VRAM fit**:
  - **More drafters** — EAGLE-4 (with EAGLE-2 draft trees), DSpine, DFlash and DeepSpec's DSpark join MTP, DFlash2 and DSpark. Qwen3.8-27B + DFlash2 writes code at **546.6 tok/s** on an RTX 5090 (**5.84×** plain decoding).
  - **LoRA** — PEFT adapters from `--lora` or the dashboard's **LoRA** tab, run unmerged on a fused CUDA path.
  - **Tighter fit** — loads into ~440 MiB less free VRAM on Windows; Linux packages for Ubuntu 22.04+ at about half the download size.
  - **Dashboard** — a dark theme, one-click LAN access and `--chat-template-kwargs`.
- **`v0.2.1`** — **Speeds verified on four GPUs, Inkling-2-Mini with DSpark, and image input**:
  - **Qwen3.8-27B + DFlash2** writes code at **565.5 tok/s** on an RTX 5090 (**6.03×** plain decoding), **305.7** on an RTX 4090, **332.8** on a 16 GB RTX 5070 Ti, and **234.1** on an RTX 3090. `NVFP4` W4A4 prefill on the 5090 runs at **15,496 tok/s**.
  - **Inkling-2-Mini + DSpark** — a new sparse-MoE model, with DSpark attached automatically: **438.9 tok/s** on code on the 5090 (**1.92×** plain decoding), **322.4** on the 4090, **276.2** on the 5070 Ti, and **222.0** on the 3090.
  - **Vision** — image input from the CLI, the OpenAI and Anthropic APIs, and dashboard paste / drop, for vision-capable models with an `mmproj` projector.
  - **Still zero dependencies** — one Windows `.exe`, now ~57 MB.
- **`v0.2.0`** — **Initial open-source release of FLYX**: standalone ~59 MB zero-dependenc