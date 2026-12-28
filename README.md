<p>
<picture>
<source media="(prefers-color-scheme: dark)" srcset="lamplight/brand/lamplight-name-dark.svg">
<img src="lamplight/brand/lamplight-name-light.svg" width="280" alt="Lamplight">
</picture>
</p>

<p>
<a href="lamplight/README.md"><img src="https://img.shields.io/badge/Docs-guide-c2700c" alt="Docs"></a>
<a href="https://github.com/MouseWurX/Lamplight/releases"><img src="https://img.shields.io/github/v/release/MouseWurX/Lamplight?include_prereleases&label=Download&color=c2700c" alt="Download the newest release"></a>
<a href="https://huggingface.co/MouseWurX"><img src="https://img.shields.io/badge/Hugging_Face-MouseWurX-c2700c?logo=huggingface&logoColor=white" alt="MouseWurX on Hugging Face"></a>
<a href="lamplight/tests"><img src="https://img.shields.io/badge/Tests-in_the_repo-c2700c" alt="Tests"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-666666" alt="MIT licence"></a>
</p>

# The engine that runs AI models at home

Lamplight is [llama.cpp](https://github.com/ggml-org/llama.cpp) with our own speed and memory
work on top, and it keeps the same files, flags and server API. [Lightsmith](https://github.com/MouseWurX/Lightsmith) and [Bob](https://github.com/MouseWurX/Bob) run on it,
and it works without them too. It is not an official llama.cpp build.

## Why use it instead of llama.cpp?

- **It sets itself up.** GUPPI, our fitter, picks the chat size, reading step and memory split for your card, and keeps
  adjusting them while you chat.
- **It runs models bigger than your card.** The busiest experts stay on the graphics card and the rest wait in RAM.
- **It isn't only for NVIDIA.** We build our speed work for Vulkan as well as CUDA, for AMD and Intel cards too. On those
  two in a desktop it is unproven in our lab, as we have yet to test.
- **It runs more models**, including Qwen 4 with its built-in guesser (MTP), Mistral Nano 5 and Muse Glimmer 1.5.
- **It keeps to itself.** No usage data and no phone-home.

## How do I run it?

1. **Get Lamplight.** The newest is [**lamplight-59b12359**](https://github.com/MouseWurX/Lamplight/releases/tag/lamplight-59b12359), for Windows x64
   and Linux x64. It is a test build, like all our releases so far. Check the download against its `.sha256` file.
2. **Unpack it** into a folder of its own. It holds the whole engine, so AMD, Intel and processor-only computers need
   nothing else.
3. **On an NVIDIA card, add NVIDIA's CUDA runtime** to use CUDA (without it Lamplight uses the card through Vulkan):
   - **Windows:** download the `cudart` zip for CUDA 13 from the official [llama.cpp **b12359** release](https://github.com/ggml-org/llama.cpp/releases/tag/b12359)
     and unpack it into the same folder.
   - **Linux:** install the CUDA 12 runtime (`libcudart.so.12` and `libcublas.so.12`).
4. **Start it** with a model file, then open http://127.0.0.1:8080 in your browser:

```
llama-server -m your-model.gguf
```

If Windows says that `VCRUNTIME140.dll` is missing, install Microsoft's
[Visual C++ runtime](https://aka.ms/vs/17/release/vc_redist.x64.exe).

That is the whole command. GUPPI sets the rest for your model and your computer. You don't need Lightsmith, Bob or any
other app, and any app that talks to a llama.cpp server can use it.

Up to release 59, delete `ggml-vulkan` from the folder if you use CUDA, or the same card is counted twice.

## Will it work on my computer?

| Backend | Builds | Status |
|---|---|---|
| CUDA (NVIDIA) | Windows x64, Linux x64 | Main target. Tested on RTX 5070 Ti, 3060 Laptop, and rented 4090, 5090, L40S, A100, H200. |
| Vulkan (AMD, Intel, NVIDIA) | Windows x64, Linux x64, our own `ggml-vulkan` | Every Lamplight feature runs on it (0135). Tested on rented 5090s through Vulkan; AMD and Intel desktop cards unproven in our lab, as we have yet to test. |
| CPU | Windows x64, Linux x64 | Tested on an AMD handheld (16 GB shared memory). |
| ROCm (AMD) | not in releases | Bench kit only (PR 56). |
| Metal, Android, other ARM | not in releases | Unproven in our lab, as we have yet to test. |

## How fast is it?

It depends on the card and the model, and we are not the fastest everywhere. This is Qwen3.8 27B (UD-IQ3_XXS) on a rented
RTX 5090, in tokens per second, beside [FLYX](https://github.com/enwove/flyx), a rival engine that is ahead of us here:

| | Code | Explain | Summary | First token |
|---|---|---|---|---|
| Lamplight, plain | 111 | 111 | 110 | 0.75 s |
| Lamplight, best (not in a release yet) | 302 | 196 | 247 | 0.8 s |
| FLYX, best | **464** | **241** | **350** | **0.33 s** |

On a home card, an RTX 5070 Ti 16 GB, the same model writes **64** tokens a second on CUDA and **46** on Vulkan, without
guessing. Every other number, with its date, card and method, is in [All the speed tests](#all-the-speed-tests).

## Does it change the answers?

- **Speed fixes don't.** A speed fix must give exactly the words that plain decoding gives, or it doesn't count as one.
- **Guessing ahead on Qwen 4 can word things differently.** With Qwen 4's built-in guesser we ask only that the same
  question gives the same words each time, which may not be the words of plain decoding. `LLAMA_GUPPI_MTP=0` keeps GUPPI from
  turning it on. The repeat guesser beside it copies from text the server has already read or written (in RAM only), so the same
  question asked later in a session may be worded differently; `LLAMA_GUPPI_REPEAT=0` turns that one off.
- **From the next release, one more thing can.** When old messages drop out of a long chat, GUPPI moves the rest instead of
  reading it again, on models whose memory allows it (not Qwen 4). That can word an answer a little differently.
  `LLAMA_GUPPI_REUSE=0` turns it off.
- **Turbo can.** Smaller chat memory and stand-in experts can change an answer, so they stay off unless you turn them on.

New tricks start switched off. A key or flag turns each one on, and it becomes the default only after a test on a real card
shows a gain. GUPPI is on from the start because the owner asked for that.

## What is GUPPI?

GUPPI stands for **Governor of Unified Placement, Paging, and Inference**. It sets the dials you would otherwise tune by
hand: chat size, chat memory type, reading step, expert cache, card split, guessing ahead and how far to guess, and when to
reuse a prompt it has already read. It gives the chat more room as it grows by shrinking the expert cache, and settles on the reading step that is
fastest on your card. It lives in the engine and is on by default.

**Your own settings win.** From the next release, anything you set yourself stays as you set it, such as `-c 32768` or
`--spec-type none`, and GUPPI plans the rest around it.

<details>
<summary><b>GUPPI's switches</b></summary>

| Key | What it does |
|---|---|
| `LLAMA_GUPPI=0` | GUPPI off: plain llama.cpp settings and your own flags |
| `LLAMA_GUPPI_MTP=0` | don't turn the model's own guesser on |
| `LLAMA_GUPPI_MTP_ARCHS=all` | turn it on for other models that have one, not only Qwen 4 (not yet measured on a card) |
| `LLAMA_GUPPI_GUESS=1` | let the server time how far to guess on those models (not yet measured on a card) |
| `LLAMA_GUPPI_REUSE=0` | read the rest again when old messages drop out |
| `LLAMA_GUPPI_HAND=0` | let GUPPI pick over your own flags too |
| `LLAMA_GUPPI_STEP_TUNE=0` | turn the reading-step ramp off |
| `LLAMA_GUPPI_RAM=1` | pin busy experts in RAM, keep 3 GB free |
| `LLAMA_GUPPI_GAME=1` | leave the card when a game needs it, finish with the same words after |
| `LLAMA_GUPPI_HEAT=0` | turn the heat guard off |
| `LLAMA_GUPPI_YARN=1` | allow chat past the model's native size, where memory allows |
| `LLAMA_GUPPI_TURBO=1` | lossy chat memory (Turbo only) |

</details>

## What else can it do?

<details>
<summary><b>The full feature list</b></summary>

What works in any client, with nothing but `llama-server`:

- **Bug fixes and lossless speed-ups ported from newer llama.cpp**, and fixed tool-call parsers. Always on.
- **More model families:** Qwen 4 (with its MTP guesser), Mistral Nano 5, Muse Glimmer 1.5 with pictures and video,
  Raon-1 mini and nano, Inkling 2 and Inkling 2 Mini with the DSpark drafter. Banded output files (0150) and trellis
  weights (0139) load only in Lamplight.
- **Server endpoints:** switch experts off (`/expert-mask`), turn parts of a model up or down (`/dials`), experts per
  word, the expert trace, prompt scoring, and `POST /context` to resize the context without reloading.
- **Expert cache and memory keys** for models bigger than the card or the RAM (`LLAMA_MOE_CACHE_*`, `LLAMA_KV_TIERS`,
  `LLAMA_KV_SPLIT`, `LLAMA_KV_SINK`).
- **Guessing gates** that pause MTP, n-gram or draft-model guessing when it stops paying off (`LLAMA_SPEC_GATE`).
- **Card sharing** between two Lamplight builds over the network (SCUT, opt-in on both ends).
- **FLYX's CUDA kernels** (Apache-2.0) for the round of checks a guesser needs.
- **Turbo**, the lossy tricks: 4-bit and smaller chat memory, expert stand-ins (0043, 0053), kv-strata (0252) and the
  mode-biased accept (0120). Their keys are off unless set. Bob sets them only when you pick Turbo and its quality check
  passed.

</details>

[Every key and what it does](lamplight/PATCHES.md) · [every change in one table, with its default](lamplight/CAPABILITIES.md)

## What else do you make?

<table>
<tr><td width="80" height="64"><img src="lamplight/brand/lightsmith-tile.svg" width="48" height="48" alt="Lightsmith logo"></td><td><a href="https://github.com/MouseWurX/Lightsmith"><b>Lightsmith</b></a>, our local AI assistant. It runs its models on Lamplight.</td></tr>
<tr><td width="80" height="64"><img src="lamplight/brand/lamplight-tile.svg" width="48" height="48" alt="Lamplight logo"></td><td><a href="https://github.com/MouseWurX/Lamplight"><b>Lamplight</b></a>, the engine. You are here.</td></tr>
<tr><td width="80" height="64"><img src="lamplight/brand/wicktrim-tile.svg" width="48" height="48" alt="WickTrim logo"></td><td><a href="https://github.com/MouseWurX/WickTrim"><b>WickTrim</b></a>, which squeezes a model to the size you need and keeps it close to the original.</td></tr>
<tr><td width="80" height="64"><img src="lamplight/brand/bob-tile.svg" width="48" height="48" alt="Bob logo"></td><td><a href="https://github.com/MouseWurX/Bob"><b>Bob</b></a>, the assistant that came before Lightsmith. Lamplight started here.</td></tr>
</table>

Our models are on [Hugging Face](https://huggingface.co/MouseWurX).

---

## All the speed tests

All numbers are tokens per second for writing an answer (higher is better), and seconds to the first token. Every row
gave the same words as plain decoding unless it says otherwise. All were run with Turbo off.

<details>
<summary><b>Qwen3.8 27B (UD-IQ3_XXS), RTX 5090, CUDA</b></summary>

Dec 7, 2026, 8:39 PM Edmonton, rented RTX 5090 32 GB, brain fully on the card. Three short prompts (code, explain,
summary), 512 tokens written each. **A fresh server for every timed answer**, so no guesser can copy an earlier reply.
FLYX measured the same way on the same card.

| | Code | Explain | Summary | First token |
|---|---|---|---|---|
| Lamplight, plain | 111 | 111 | 110 | 0.75 s |
| Lamplight, best (MTP + n-gram guessing, exact-rounds build, PR 57) | 302 | 196 | 247 | 0.8 s |
| FLYX, best (MTP, DFlash2 trained guesser) | 464 | 241 | 350 | 0.33 s |

FLYX is ahead on every prompt. Where the gap is: each plain step costs us about 12% more (111 vs FLYX's 126), FLYX's
best code and summary come from DFlash2, a separate trained guesser, and our prompt reading is about half FLYX's speed.
The "best" row runs on PR 57's branch and is not in a release yet.

</details>

<details>
<summary><b>Qwen 4 35B-A3B (UD-Q4_K_XL), RTX 5090 held to 16 GB, CUDA</b></summary>

Dec 7, 2026, rented RTX 5090 with 16 GB of its memory held back so it acts like a 16 GB card; experts that don't fit
stay in RAM. Lamplight build `1b74cb5` with GUPPI on (PR 55) and Turbo off; Avalon with `-ub 16384` and 8-bit chat memory.
Short prompt, 512 tokens written; reading is a 43K-token prompt.

| | Writing | Reading 43K | First token (43K) |
|---|---|---|---|
| Lamplight, GUPPI, no guessing | 114 | 1,637 | 26.3 s |
| Avalon, plain (`-ub 16384`) | 155 | 7,958 | 5.4 s |
| Avalon, MTP 2 (its words change) | 238 | 11,242 | 3.9 s |

Lamplight's MTP row did not start in this run (a GUPPI memory bug). GUPPI's memory plan for MTP has changed since
(0328), and this table has not been run again yet. Avalon has CUDA kernels for this brain
that we don't have yet; the Avalon port (PR 72) works on that gap. Results: branch `standin-results`,
`runs/20261207-1033-…-1b74cb51-…/out.tgz`.

</details>

<details>
<summary><b>Qwen3.8 27B (UD-IQ3_XXS), RTX 5090, Vulkan</b></summary>

Dec 7, 2026, rented RTX 5090 through Vulkan, PR 58's branch (build `2d4a8bf`), exact rounds on, same prompts as above.

| | Code | Explain | Summary |
|---|---|---|---|
| Lamplight, plain | 80.5 | 79.5 | 79.3 |
| Lamplight, MTP 3 ahead | 117.7 | 90.6 | 101.7 |

Not in a release yet. The handoff is `lamplight/handoffs/vk-mtp-drafting.md` on PR 58's branch.

</details>

<details>
<summary><b>A home card: RTX 5070 Ti 16 GB</b></summary>

Dec 7, 2026, the owner's desktop (Ryzen 7 9800X3D, 32 GB), Qwen3.8 27B UD-IQ3_XXS, plain decoding, build `22d374a`:
**64** tok/s on CUDA and **46** on Vulkan. Older desktop numbers for other brains (Qwen3.6 35B-A3B writes 112 and
reads 4,593 on this card) are in [lamplight/TESTED.md](lamplight/TESTED.md), with their dates.

</details>

<details>
<summary><b>Numbers we no longer quote</b></summary>

Before Dec 7, MTP + n-gram numbers (such as 189.8 on the 5070 Ti, or 494 and 764 on the 5090) were run against one
warm server. With exact words every repeat is the same answer, so the n-gram guesser copied the previous reply and
the numbers came out too high. The tables above use a fresh server per answer. Please don't cite the older ones.

</details>

## Where is everything?

<details>
<summary><b>Files, branches and builds</b></summary>

| What | Where |
|---|---|
| Lamplight, the main branch | `lamplight` (releases are tags on it or on a release branch made from it) |
| Untouched llama.cpp b12359 (commit `b1b770d90d94cad9e9ea5b993bdbc383a522fb28`) | branch `upstream-b12359` |
| Every capability in one list (keys, defaults, release, tested) | [lamplight/CAPABILITIES.md](lamplight/CAPABILITIES.md) |
| What each patch is for, and its keys | [lamplight/PATCHES.md](lamplight/PATCHES.md) |
| Where each patch hooks into llama.cpp, and the rebase checklist | [lamplight/ENGINE-MAP.md](lamplight/ENGINE-MAP.md) |
| Map of llama.cpp itself, and which parts we touch | [lamplight/llama-cpp-map.md](lamplight/llama-cpp-map.md) |
| Tested hardware, models and speeds | [lamplight/TESTED.md](lamplight/TESTED.md) |
| Everything else Lamplight adds (checks, bench kits, CI, tools) | [lamplight/README.md](lamplight/README.md) |
| llama.cpp's files, with our patches in them (build from here) | [llama.cpp/](llama.cpp/) |
| llama.cpp's own README | [llama.cpp/README.md](llama.cpp/README.md) |

Release names are `lamplight-<N>b<llama.cpp build>`, so 54 on b12359 is `lamplight-54b12359`. Releases are made by hand
only: `.github/workflows/lamplight.yml` builds Windows x64 and Linux x64 (CPU, CUDA and Vulkan) when it is started.
llama.cpp's own CI workflows are not run here.

`lamplight/tools/try-newer.sh b<NNNNN>` replays every Lamplight commit onto a newer llama.cpp tag with git's three-way
merge, on a new branch. A weekly check (`lamplight-newer.yml`) does the same and reports. `lamplight/tools/export-patches.sh`
writes every commit as a plain `.patch` file.

</details>

## What is the licence?

MIT, like llama.cpp. llama.cpp is Copyright (c) 2023-2026 The ggml authors, and its licence is [LICENSE](LICENSE),
unchanged. Lamplight's changes are by MouseWurX under the same licence. Some code comes from other projects under
their own licences, kept next to it: FLYX's kernels (Apache-2.0, `llama.cpp/ggml/src/ggml-cuda/flyx/`), libtrellis (Apache-2.0,
`llama.cpp/ggml/src/ggml-cuda/libtrellis/`), exllamav3 (MIT, `llama.cpp/licenses/LICENSE-exllamav3`) and
Strata-HotRod (MIT, `llama.cpp/licenses/LICENSE-strata-hotrod`). [PATCHES.md](lamplight/PATCHES.md) credits each idea we
ported.
