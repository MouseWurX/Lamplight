<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="media/lamplight-name-dark.svg">
    <img alt="Lamplight" src="media/lamplight-name-light.svg" width="420">
  </picture>
</p>

# Lamplight

Lamplight is a speed-focused build of [llama.cpp](https://github.com/ggml-org/llama.cpp): llama.cpp **b12359**
(commit `b1b770d90d94cad9e9ea5b993bdbc383a522fb28`) with about 200 Lamplight changes on top, each one its own commit.
It is the engine behind [Bob](https://github.com/MouseWurX/Bob), a personal assistant that runs on your own computer,
and it works on its own too: the same files, flags and server API as llama.cpp. It is not an official llama.cpp build.

Three rules hold for every change:

- **Same words.** A speed fix must give exactly the words plain decoding gives. If it changes the answer, it isn't a
  speed fix.
- **Off until proven.** Every new trick is off by default. An environment key or flag turns it on, and it only becomes
  the default after a real-card test shows a gain with the same words.
- **Lossy only behind Turbo.** Anything that can change the answer (smaller chat memory, expert stand-ins) runs only
  when you pick Turbo and its quality check passes.

Lamplight also sends nothing out: no usage data, no phone-home (patch 0298).

## Install

1. Get the latest release from [Releases](https://github.com/MouseWurX/Lamplight/releases). Today that is
   **lamplight-49b12359** (Dec 7, 2026), for Windows x64 and Linux x64. Lamplight 50 (49 plus a `/health` answer while
   the brain loads, patch 0303) is built and waiting for release.
2. Download the official llama.cpp **b12359** release for your card (CUDA, Vulkan or CPU).
3. Unpack Lamplight's zip or tarball over it, replacing the files with the same names. Lamplight ships its own ggml,
   so its CPU, CUDA and Vulkan backend files replace the official ones. On an NVIDIA card over the CUDA download, leave
   out `ggml-vulkan` and `lamplight-vulkan.json`; over any other download, leave out `ggml-cuda`.
4. Check the download against its `.sha256` file, then run `llama-server`, `llama-cli` or `llama-bench` as usual.

Bob does all of this for you (Get models, Engines). Release names are `lamplight-<N>b<llama.cpp build>`, so 49 on
b12359 is `lamplight-49b12359`. Releases are made by hand only.

## Backends

| Backend | Builds | Status |
|---|---|---|
| CUDA (NVIDIA) | Windows x64, Linux x64 | Main target. Tested on RTX 5070 Ti, 3060 Laptop, and rented 4090, 5090, L40S, A100, H200. |
| Vulkan (AMD, Intel, NVIDIA) | Windows x64, Linux x64, our own `ggml-vulkan` | Every Lamplight feature runs on it (0135). Tested on rented 5090s through Vulkan; AMD and Intel desktop cards unproven in our lab, as we have yet to test. |
| CPU | Windows x64, Linux x64 | Tested on an AMD handheld (16 GB shared memory). |
| ROCm (AMD) | not in releases | Bench kit only (PR 56). |
| Metal, Android, other ARM | not in releases | Unproven in our lab, as we have yet to test. |

## Speed

All numbers are tokens per second for writing an answer (higher is better), and seconds to the first token. Every row
below gave the same words as plain decoding unless it says otherwise. Each table says its date, card and method.

### Qwen3.8 27B (UD-IQ3_XXS), RTX 5090, CUDA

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

### Qwen 4 35B-A3B (UD-Q4_K_XL), RTX 5090 held to 16 GB, CUDA

Dec 7, 2026, rented RTX 5090 with 16 GB of its memory held back so it acts like a 16 GB card; experts that don't fit
stay in RAM. Lamplight build `1b74cb5` with GUPPI on (PR 55) and Turbo off; Avalon with `-ub 16384` and 8-bit chat memory.
Short prompt, 512 tokens written; reading is a 43K-token prompt.

| | Writing | Reading 43K | First token (43K) |
|---|---|---|---|
| Lamplight, GUPPI, no guessing | 114 | 1,637 | 26.3 s |
| Avalon, plain (`-ub 16384`) | 155 | 7,958 | 5.4 s |
| Avalon, MTP 2 (its words change) | 238 | 11,242 | 3.9 s |

Lamplight's MTP row did not start (a GUPPI memory bug, open on PR 55). Avalon has CUDA kernels for this brain
that we don't have yet; the Avalon port (PR 72) works on that gap. Results: branch `standin-results`,
`runs/20261207-1033-…-1b74cb51-…/out.tgz`.

### Qwen3.8 27B (UD-IQ3_XXS), RTX 5090, Vulkan

Dec 7, 2026, rented RTX 5090 through Vulkan, PR 58's branch (build `2d4a8bf`), exact rounds on, same prompts as above.

| | Code | Explain | Summary |
|---|---|---|---|
| Lamplight, plain | 80.5 | 79.5 | 79.3 |
| Lamplight, MTP 3 ahead | 117.7 | 90.6 | 101.7 |

Not in a release yet. The handoff is `lamplight/handoffs/vk-mtp-drafting.md` on PR 58's branch.

### A home card: RTX 5070 Ti 16 GB

Dec 7, 2026, the owner's desktop (Ryzen 7 9800X3D, 32 GB), Qwen3.8 27B UD-IQ3_XXS, plain decoding, build `22d374a`:
**64** tok/s on CUDA and **46** on Vulkan. Older desktop numbers for other brains (Qwen3.6 35B-A3B writes 112 and
reads 4,593 on this card) are in [lamplight/TESTED.md](lamplight/TESTED.md), with their dates.

### Numbers we no longer quote

Before Dec 7, MTP + n-gram numbers (such as 189.8 on the 5070 Ti, or 494 and 764 on the 5090) were run against one
warm server. With exact words every repeat is the same answer, so the n-gram guesser copied the previous reply and
the numbers came out too high. The tables above use a fresh server per answer. Please don't cite the older ones.

## Key features

What works in any client, with nothing but `llama-server`:

- **Bug fixes and lossless speed-ups ported from newer llama.cpp**, and fixed tool-call parsers. Always on.
- **More brain families:** Qwen 4 (with its MTP guesser), Raon-1 mini and nano, Inkling 2 and Inkling 2 Mini with the
  DSpark drafter. Banded output files (0150) and trellis weights (0139) load only in Lamplight.
- **Server endpoints:** switch experts off (`/expert-mask`), turn parts of a brain up or down (`/dials`), experts per
  word, the expert trace, prompt scoring, and `POST /context` to resize the context without reloading.
- **Expert cache and memory keys** for brains bigger than the card or the RAM (`LLAMA_MOE_CACHE_*`, `LLAMA_KV_TIERS`,
  `LLAMA_KV_SPLIT`, `LLAMA_KV_SINK`), each off until set.
- **Guessing gates** that pause MTP, n-gram or draft-brain guessing when it stops paying off (`LLAMA_SPEC_GATE`).
- **Card sharing** between two Lamplight builds over the network (SCUT, opt-in on both ends).
- **FLYX's CUDA kernels** (Apache-2.0) for the round of checks a guesser needs.

### GUPPI: every dial set for you

GUPPI picks the chat size, chat memory type, reading step, expert cache size, RAM pinning and card split for your
hardware, and keeps adjusting them while you chat: it shrinks the expert cache as the chat grows, ramps the reading
step up and settles on the fastest, and gives the card back when a game starts. Today GUPPI lives in Bob and drives the
engine through `POST /context` and the keys above. **GUPPI inside the engine** (patches 0286, 0287 and 0324) is on by
default (the owner, Dec 13); `LLAMA_GUPPI=0` turns it off for hand-set runs:

| Key | What it does |
|---|---|
| `LLAMA_GUPPI=0` | GUPPI off: the hand-set flags apply (on by default) |
| `LLAMA_GUPPI_STEP_TUNE=0` | turn the reading-step ramp off |
| `LLAMA_GUPPI_RAM=1` | pin busy experts in RAM, keep 3 GB free |
| `LLAMA_GUPPI_GAME=1` | leave the card when a game needs it, finish with the same words after |
| `LLAMA_GUPPI_HEAT=0` | turn the heat guard off |
| `LLAMA_GUPPI_YARN=1` | allow chat past the brain's native size, where memory allows |
| `LLAMA_GUPPI_TURBO=1` | lossy chat memory (Turbo only) |

### Turbo

Turbo holds the lossy tricks: 4-bit and smaller chat memory, expert stand-ins (0043, 0053), kv-strata (0252) and the
mode-biased accept (0120). Their keys are off unless set. Bob sets them only when you pick Turbo and its quality check
passed. Benchmarks above are all with Turbo off.

Every key and what it does is in [lamplight/PATCHES.md](lamplight/PATCHES.md); one row per patch, with defaults and release, in [lamplight/CAPABILITIES.md](lamplight/CAPABILITIES.md).

## Where things are

| What | Where |
|---|---|
| Untouched llama.cpp b12359 | branch `upstream-b12359` |
| The last release | branch `lamplight` |
| The next release | branch `lamplight-next` |
| Every capability in one list (keys, defaults, release, tested) | [lamplight/CAPABILITIES.md](lamplight/CAPABILITIES.md) |
| What each patch is for, and its keys | [lamplight/PATCHES.md](lamplight/PATCHES.md) |
| Where each patch hooks into llama.cpp, and the rebase checklist | [lamplight/ENGINE-MAP.md](lamplight/ENGINE-MAP.md) |
| Map of llama.cpp itself, and which parts we touch | [lamplight/llama-cpp-map.md](lamplight/llama-cpp-map.md) |
| Tested hardware, brains and speeds | [lamplight/TESTED.md](lamplight/TESTED.md) |
| Everything else Lamplight adds (checks, bench kits, CI, tools) | [lamplight/README.md](lamplight/README.md) |
| llama.cpp's own README | [README-llama.cpp.md](README-llama.cpp.md) |

The top-level folders are llama.cpp's own and keep llama.cpp's layout, so moving to a newer llama.cpp stays a clean
replay of our commits. Everything that is only Lamplight's lives under `lamplight/`.

## Builds and newer llama.cpp

`.github/workflows/lamplight.yml` builds Windows x64 (CPU, CUDA and Vulkan) and Linux x64 on every push to `lamplight`.
llama.cpp's own CI workflows are not run here.

`lamplight/tools/try-newer.sh b<NNNNN>` replays every Lamplight commit onto a newer llama.cpp tag with git's three-way
merge, on a new branch. A weekly check (`lamplight-newer.yml`) does the same and reports. `lamplight/tools/export-patches.sh`
writes every commit as a plain `.patch` file.

## Licence

MIT, like llama.cpp. llama.cpp is Copyright (c) 2023-2026 The ggml authors, and its licence is [LICENSE](LICENSE),
unchanged. Lamplight's changes are by MouseWurX under the same licence. Some code comes from other projects under
their own licences, kept next to it: FLYX's kernels (Apache-2.0, `ggml/src/ggml-cuda/flyx/`), libtrellis (Apache-2.0,
`ggml/src/ggml-cuda/libtrellis/`) and exllamav3 (MIT, `licenses/LICENSE-exllamav3`). PATCHES.md credits each idea we
ported.
