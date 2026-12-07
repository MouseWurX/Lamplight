# Lamplight

Lamplight is the engine behind [Bob](https://github.com/MouseWurX/Bob), a personal assistant that runs on your own computer.
It is [llama.cpp](https://github.com/ggml-org/llama.cpp) **b12359** (commit `b1b770d90d94cad9e9ea5b993bdbc383a522fb28`)
with about a hundred changes on top, each one its own commit. It is not an official llama.cpp build.

Everything llama.cpp does, Lamplight does the same way: the same files, flags and server API. The changes add to it.
Almost every new trick is **off unless you turn it on**, so a plain `llama-server` run behaves like stock llama.cpp b12359
plus the bug fixes listed below.

## Where things are

| What | Where |
|---|---|
| Untouched llama.cpp b12359 | branch `upstream-b12359` (llama.cpp's full history is in this repo) |
| Lamplight, every patch applied | branch `lamplight` |
| What one patch changed | its commit; or compare `upstream-b12359...lamplight` for all of them |
| What each patch is for, and its switches | [lamplight/PATCHES.md](lamplight/PATCHES.md) |
| Where each patch hooks into llama.cpp, and the rebase checklist | [lamplight/ENGINE-MAP.md](lamplight/ENGINE-MAP.md) |
| Map of llama.cpp b12359 itself, and which parts we touch | [lamplight/llama-cpp-map.md](lamplight/llama-cpp-map.md) |
| The patches as plain `.patch` files | `lamplight/export-patches.sh`, and on every release |
| Engine checks | [lamplight/tests/](lamplight/tests/) |
| Tested hardware, brains and speeds | [lamplight/TESTED.md](lamplight/TESTED.md) |
| llama.cpp's own README | [README-llama.cpp.md](README-llama.cpp.md) |

## What works without Bob

Run `llama-server`, `llama-cli` or `llama-bench` as you would with llama.cpp. On top of stock you get:

- **Bug fixes and lossless speed-ups ported from newer llama.cpp** (0100, 0101, 0126, 0127; on Vulkan 0102, 0103), and
  fixed tool-call parsers (0104). These are always on.
- **New brain families:** Raon-1 mini and nano with the nano's draft head (0080 to 0082), Inkling 2 and Inkling 2 Mini
  (0090, 0091, 0111, 0093), and Inkling 2's DSpark drafter (0092).
- **Smaller chat memory types:** 3-bit `-ctk q3_0 -ctv q3_0` (0038, 0044) and 2-bit `q2_kv` (0046).
- **Server endpoints, usable by any client:** switch experts off (`/expert-mask`, 0001), turn parts of a brain up or
  down (`/dials`, 0003), change experts per word (`/experts-per-word`, 0013), the expert trace (0002, 0007, 0009, 0010,
  0018, 0021), prompt scoring (0015), load progress lines (0012), and `POST /context` to resize the context without
  reloading the brain (0035, 0037, 0047, 0086, 0087).
- **Expert cache and memory switches** for brains bigger than the card or the RAM: environment keys such as
  `LLAMA_MOE_CACHE_*`, `LLAMA_KV_TIERS`, `LLAMA_KV_SPLIT`, `LLAMA_KV_SINK`. Each is off until set, and PATCHES.md
  describes each one.
- **Card sharing over Wi-Fi** between two Lamplight builds (0004, 0011, 0014; SCUT 0005, 0006, 0008, opt-in on both ends).

## What needs Bob (or a client that does what Bob does)

These live in Lamplight, but they only help when something drives them. Bob does this; any other program can too, by
sending the same calls.

- **GUPPI**, the fitter: picks the context, reading step, cache sizes and card split for your hardware, then moves
  them live through `POST /context` and the cache keys. It is moving into the engine: with `LLAMA_GUPPI=1` (patch
  0287, off until the PC tests show a gain) the engine sets those dials itself. Without it you set those flags yourself.
- **Live dials and `/context`:** the endpoints work for anyone (above). Bob's sliders and the Conductor are what change
  them while you chat.
- **Per-chat engine cache:** the engine keeps prompt caches within a RAM floor (0121). Bob decides which chat owns
  which cache and when to save or restore it.
- **Turbo:** lossy tricks such as expert stand-ins (0043, 0053) and the mode-biased accept (0120). They are off unless
  their keys are set, and Bob sets them only when you pick Turbo and its quality check passed.
- **The guesser (drafting):** n-gram, MTP and draft-brain guessing are llama.cpp's own. Lamplight adds gates that pause
  guessing when it stops paying off (`LLAMA_SPEC_GATE`, 0034; `LLAMA_SPEC_GATE_TIME`, 0142). Bob's Engine tuning box sets them.
- **The cube and Lab views** read the expert trace. The trace is plain JSON, but only Bob draws it.

## Files only Lamplight loads

Stock llama.cpp refuses these, or reads them wrong:

- **Banded output** ("bits by word", 0150): a GGUF with `output.band0.weight` ... `output.bandN.weight` and
  `output.band_pos` instead of one `output.weight`.
- **3-bit and 2-bit chat memory** (`q3_0`, `q2_kv`): these are memory types, not file types, but saved prompt caches
  that use them only load in Lamplight.
- Coming in the next build: **trellis** weights (NariQ) and the `ptq1_0` ternary type. Each one gets listed here when
  it lands.

## Recent additions

Added from build 44 on. Built and in testing; unproven in our lab, as we have yet to test them on real jobs. Anything that could change a brain's answers stays off.

| | |
|---|---|
| 🧰 **Tool calls read right** | llama.cpp's own fixes for reading tool calls. A Gemma 4 call made before its thinking ends now arrives as a call instead of being kept as thinking. Same prompts and tool lists for every brain Bob ships with. |
| 🔢 **FP4 brains** | A brain that comes as FP4 runs as it is, on the RTX 50-series cards' FP4 units, with no switch. Turning another brain's experts into FP4 is a Lab job you start yourself, and won't be a default until it passes the real-jobs test. |
| 🧠 **Inkling 2 Mini, quicker** | Its loop layers run in fewer steps with exactly the same numbers. |
| 🏎 **Smarter expert guessing** | Off unless set: the engine guesses the next experts two or four layers ahead, learns from the brain's real picks, and keeps its expert caches in a better order. Copying guesses (prompt lookup) can work next to MTP. Same answers either way. |
| 🧱 **Faster expert reads from memory** | Off unless set: experts kept in the computer's memory are shared with the card in place, so they move at the link's full speed. An idea from the Avalon project (MIT), with our own code. |

The next build (47, branch `lamplight-next`) adds patches 0123 and 0128 to 0135, including Lamplight's own features on Vulkan cards. Each one is described at the end of [PATCHES.md](lamplight/PATCHES.md).

## Builds

`.github/workflows/lamplight.yml` builds Windows x64 (CPU and our own CUDA and Vulkan ggml) and Linux x64 on every push
to `lamplight`. A release is made by hand only. Releases are named `lamplight-<N>b<llama.cpp build>`; `lamplight/VERSION`
holds N, so build 46 on b12359 is **46b12359**. Bob downloads one pinned release.

llama.cpp's own CI workflows are not run here. They are still in its history, on branch `upstream-b12359`.

## Moving to a newer llama.cpp

`lamplight/try-newer.sh b<NNNNN>` replays every Lamplight commit onto the new tag, on a new branch, using git's three-way
merge. Then build, run the checks in ENGINE-MAP.md, and merge.

## Tested

**[lamplight/TESTED.md](lamplight/TESTED.md)** lists the tested hardware, the brains proven on Lamplight with their job
and photo scores, and the best measured speeds per device class. In short:

- **Hardware:** a 16 GB RTX 5070 Ti desktop, a 6 GB RTX 3060 laptop, a 16 GB shared-memory AMD handheld (processor), and
  rented RTX 4090, L40S, A100 and H200 cards.
- **Best measured:** Qwen3.6 35B-A3B on the 16 GB card reads 4,593 and writes 112 tokens a second, with the first word
  in 1.1 s.
- **Speed tests:** [test results](https://github.com/MouseWurX/Bob/tree/main/app/docs/test-results) and
  [brain races](https://github.com/MouseWurX/Bob/blob/main/app/docs/BRAIN-RACES.md) in Bob's repo.

Unproven in our lab, as we have yet to test: AMD and Intel graphics cards on Vulkan, Mac, iPhone, Raspberry Pi, and
12 GB cards.

## Licence

MIT, like llama.cpp. llama.cpp is Copyright (c) 2023-2026 The ggml authors, and its licence is [LICENSE](LICENSE),
unchanged. Lamplight's changes are by MouseWurX under the same licence. Some patches port ideas from other MIT projects,
and PATCHES.md credits each one.
