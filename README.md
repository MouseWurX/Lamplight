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

- **GUPPI**, Bob's fitter: picks the context, reading step, cache sizes and card split for your hardware, then moves
  them live through `POST /context` and the cache keys. The engine just obeys. Without GUPPI you set those flags yourself.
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
- **Tied experts** (0166): a GGUF with `<arch>.expert_tie`, where some layers use an earlier layer's routed experts
  and the file stores them once (the size half of a looped brain). `expert_tie.py apply --twin` writes a plain copy.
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

The brains proven on Lamplight, and the best measured speeds per kind of computer. The tested hardware is listed in
**[lamplight/TESTED.md](lamplight/TESTED.md)**, and every speed run has its own page in Bob's
[test results](https://github.com/MouseWurX/Bob/tree/main/app/docs/test-results).

### Which brain for which computer

The best brain for each kind of computer, with the best speeds we measured on that kind of computer. Best read, best write and quickest first word can come from different settings. **Jobs** is Bob's 65 held-out tool jobs (inbox 28, Office 14, repo 12, web 11), never used for tuning. **Photos** is a test that turns photos of a machine's screen into a spreadsheet (56 values). A dash means not measured; "unproven" means unproven in our lab, as we have yet to test.

| Computer | Best brain | Jobs /65 | Photos /56 | Read | Write | First word | Measured on |
|---|---|---|---|---|---|---|---|
| 24 GB card or more | Inkling 2 Mini UD-Q4_K_M | 60 | 46 | 127 | 67.8 | - | rented L40S 48 GB, Lamplight 46 |
| 16 GB card, 32 GB RAM | Qwen3.6 35B-A3B UD-Q4_K_XL (Bob's default) | 49 | 45 | 4,593 | 112.1 | 1.1 s | RTX 5070 Ti desktop, Lamplight 8 to 15 |
| 16 GB card, photos | Qwen3.6 27B UD-Q3_K_XL (Bob's eyes pick) | - | 54 | - | 20.1 | - | 16 GB stand-in (rented 24 GB card, 8 GB held back), Lamplight 46 |
| 12 GB card | Underdog Saluki 27B IQ2 | 57 | 35 | - | - | - | unproven on a real 12 GB card |
| 8 GB card | Ternary Bonsai 2.5 27B PTQ1_0 (6 GB file) | 58 | - | - | - | - | unproven on a real 8 GB card |
| 6 GB card, 32 GB RAM | Inkling 2 Mini UD-Q2_K_XL | 60 at Q4 | - | 125 | 14.9 | - | RTX 3060 Laptop, Lamplight test build with 0151 (next build) |
| 6 GB card, photos | Qwen3.5 4B | - | 33 | - | - | - | rented cards only |
| Handheld, 16 GB shared | Qwen3 4B, on the graphics | - | - | - | 28 | - | Ryzen Z1 Extreme handheld, engine of 23 Nov |
| Android phone | Gemma 4 E2B | 11 | 0 | - | 11.3 | - | Galaxy S22, Bob 1.5.83 |
| iPhone | Gemma 4 E2B | - | - | - | - | - | unproven on a real iPhone |
| Processor only, Mac, Raspberry Pi | no pick yet | - | - | - | - | - | unproven |

**Also good:**

- **16 GB, tool jobs:** Inkling 2 Mini Q4 (60 of 65) beats the default, but its speed on a 16 GB card is unproven.
- **12 GB:** ISTA Qwen3.8 27B IQ2_XS (59) and Ternary Bonsai 2.5 27B (58) are smaller than Saluki and score a little higher. Saluki is non-commercial.
- **6 GB:** Qwen3 4B reads 1,116, writes 20.8 and gives its first word in 7.2 s on the RTX 3060 Laptop (Lamplight 46). Without the next build's fix, Inkling 2 Mini there reads 29 and writes 11.9.
- **Handheld:** Inkling 2 Mini Q2 on the processor reads 15.8 and writes 10.6 on short chats, but ran out of memory on a 2,500-token paste. Qwen3.5 2B on the graphics reads 1,147 and writes 53, but scores only 23 of 65.
- **Phone, tool jobs:** Dory 1.0 4B scores 40 of 65, the best phone-size brain, but it hasn't run on a real phone yet. Gemma 4 E2B stays the phone pick: it runs on a real phone and reads receipts (5 of 6), though it scores only 11 at tool jobs.
- **Uncensored** (Naughty list on): Qwen 3.8 27B Abliterated (58) for 24 GB, or 16 GB with part in RAM. Qwen3.8 Flash Next Abliterated (57) is 111 GB, for rented cards only.

### Which brains work where

**Yes** means the brain ran with real results in our tests on that backend. A dash means unproven in our lab, as we have yet to test. **No** means it can't load there. **Plain llama.cpp** is stock b12359.

| Brain | Jobs /65 | Photos /56 | NVIDIA (CUDA) | Vulkan (AMD, Intel, handhelds) | Processor only | Mac (Metal) | Plain llama.cpp |
|---|---|---|---|---|---|---|---|
| Inkling 2 Mini | 60 | 46 | Yes | Yes (handheld, slower than its processor) | Yes (handheld) | - | No (Lamplight adds the family) |
| ISTA Qwen3.8 27B IQ2_XS | 59 | - | Yes | - | - | - | - |
| Ternary Bonsai 2.5 27B PTQ1_0 | 58 | - | Yes | - (software Vulkan test only) | - | - | No (needs Lamplight's PTQ1_0) |
| Ternary Bonsai 2.5 27B Q2_0 | 57 | - | Yes | - | - | - | - |
| Underdog Saluki 27B | 57 | 35 | Yes | loads on a handheld, needs about 8.2 GB free | - | - | Yes, same words |
| Qwen3.6 35B-A3B (default) | 49 | 45 | Yes | - | - | - | Yes, same words and speed |
| Raon 1 mini | 46 | - | Yes | - | - | - | No (Lamplight adds the family) |
| Raon 1 nano | 16 | - | Yes | - | - | - | No (Lamplight adds the family) |
| Qwen3.6 27B | - | 54 (Q3_K_XL) | Yes | - | - | - | - |
| Gemma 4 31B | - | 46 | Yes | - | - | - | - |
| Qwen 3.8 27B UD-Q3_K_XL | - | 40 | Yes | - | - | - | - |
| Gemma 4 12B | - | 34 | Yes | - | - | - | - |
| Qwen3.5 4B | - | 33 | Yes | - | - | - | - |
| Gemma 4 26B | - | 30 | Yes | - | - | - | - |
| Ministral 3 14B | - | 27 | Yes | - | - | - | - |
| Qwen3.5 9B | - | 16 | Yes | - | - | - | - |
| Mistral Small 3.2 24B | - | 7 to 10 | Yes | - | - | - | - |
| Qwen2.5 VL 7B | - | 0 | Yes | - | - | - | - |
| Qwen3 4B Instruct 2507 | - | - | Yes | Yes (handheld) | - | - | - |
| Qwen 3.8 27B, Qwen3 Coder 30B, gpt-oss 20B, Qwen2.5 Coder 7B, Gemma 4 E4B | - | - | Yes | - | - | - | - |
| Ling 3.2 Air (124B, rented cards) | checks passed | - | Yes | - | - | - | Yes |
| NariQ Qwen3.8 27B (2.5 and 3.0 bit) | 56 on Nari's own engine | - | maths checks only | maths checks only | - | - | No |
| **Phone-size** | | | | | | | |
| Dory 1.0 4B | 40 | no pictures | Yes | - | Yes (phone engine) | - | No (needs our patch) |
| Ternary Bonsai 2 4B PTQ1 / Q2 | 30 / 27 | 3 | Yes | - | - | - | - |
| Qwen3.5 2B | 23 | 1 | Yes | Yes (handheld) | - | - | - |
| Gemma 4 E2B | 11 | 0 | Yes | Yes (handheld) | - | - | Yes (Bob's phone app, Galaxy S22) |
| Ternary Bonsai 2 2B PTQ1 / Q2 | 8 / 7 | 0 | Yes | - | - | - | - |
| **Uncensored** | | | | | | | |
| Qwen 3.8 27B Abliterated | 58 | - | Yes | - | - | - | - |
| Qwen3.8 Flash Next Abliterated (111 GB) | 57 | - | Yes | - | - | - | - |
| Inkling 2 Mini Abliterated | 53 of 61 reached | - | Yes | - | - | - | - |
| Ternary Bonsai 2.5 27B Uncensored | 50 | - | Yes | - | - | - | - |
| Qwen3.6 35B Abliterated | 40 | - | Yes | - | - | - | - |
| Qwen3.5 9B Abliterated | 33 | - | Yes | - | - | - | - |
| Qwen3.5 2B Abliterated | 18 | - | Yes | - | - | - | - |
| Raon 1 nano Abliterated | 18 | - | Yes | - | - | - | - |
| Qwen3.5 4B Abliterated | 13 | - | Yes | - | - | - | - |
| Qwen3.5 0.8B Abliterated | 4 | - | Yes | - | - | - | - |

Every other brain in Bob's catalogue is unproven in our lab, as we have yet to test.

**Where the numbers come from**

- **Jobs:** rented L40S, RTX 4090 and H200 cards on Lamplight 46, 26 to 27 Nov 2026, one run per brain, so a gap of a few jobs may be chance (Bob's default scored 49, 41 and 38 in three runs). Web scores were rescored on 28 Nov after a scorer fix: Bob opening a pasted link himself now counts as reading it, which moved most brains up by 1.
- **Photos:** rented A100, L40S and RTX 4090 cards on Lamplight, 27 Nov 2026.
- **Speeds:** the RTX 5070 Ti desktop's 771 fitter runs (Nov 16 to 18), RTX 3060 Laptop runs (23 to 28 Nov), handheld runs (by 23 Nov), and Bob's own speed test on a Galaxy S22 (4 Nov). The 16 GB photo-brain speed is from a rented 24 GB card with 8 GB held back to act as a 16 GB card.
- **Vulkan:** Lamplight's Vulkan features pass on software Vulkan and on one AMD handheld. Desktop AMD and Intel cards are unproven in our lab, as we have yet to test.

## Licence

MIT, like llama.cpp. llama.cpp is Copyright (c) 2023-2026 The ggml authors, and its licence is [LICENSE](LICENSE),
unchanged. Lamplight's changes are by MouseWurX under the same licence. Some patches port ideas from other MIT projects,
and PATCHES.md credits each one.
