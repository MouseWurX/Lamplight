# Lamplight capabilities, patch by patch

> Made by `lamplight/tools/capabilities.py` from PATCHES.md, ENGINE-MAP.md and git. Re-run it after every merge; don't
> edit the tables by hand. The hand-written part is the short guide at the top.

Lamplight is llama.cpp b12359 (stock, branch `upstream-b12359`) plus the patches below. Anything not listed here is
plain llama.cpp and works as llama.cpp documents it. Every row is something Lamplight adds or changes on top.

## Read this first (for Lightsmith and other callers)

Written Dec 8, 2026 (Edmonton). The tables below are generated; this part is by hand, so check it against them.

**Which build has what.**

- **Release 50** (`lamplight-50b12359`, Dec 7) is what a caller should assume today. Rows marked `in 50`.
- **lamplight-next** (the next release) adds only a few engine features over 50: 0296 (Qwen tool calls carry long
  code whole, on), 0312 (Amazon Ergo and cut Ergo files), 0315 (live control vector and `llama-act-dump`, lab only,
  off). The rest of its new commits are maps, the test kit and tidying. Rows marked `next only`.
- **Open pull requests are in no build** (list at the bottom). That includes GUPPI inside the engine (PR 55),
  Progressive Memory on Qwen 4 (PR 60), answering while the brain downloads (PR 69), WickBook weights (PR 79), the
  word-table row mask and hot rows (PR 83), the quality dials (PR 84), six lossless keys on by default (PR 52), exact
  CUDA rounds (PR 57), exact MTP checks on Vulkan (PR 58) and the Qwen 4 MTP head check (PR 100). Their keys do
  nothing on 50.
- **0298 no-data-out is on lamplight-next again** (Dec 8, 0321): it had reached release 50 through the release branch only.
  A build or push without it now fails (`lamplight/ci/check-no-data-out.sh`).

**Things callers get wrong.**

1. **GUPPI in the engine is not released.** `LLAMA_GUPPI=1` does nothing on 50. Today the caller sets the dials
   itself: chat size and the rest through `POST /context` (0035, 0037, 0171), and the keys in the tables. The
   "GUPPI sets" column says which keys GUPPI will set once PR 55 merges.
2. **Qwen 4 MTP on by default** (Squeak, Dec 8) lives in GUPPI (PR 55). On 50, ask for it yourself:
   `--spec-type draft-mtp --spec-draft-n-max 3` with a Qwen 4 file that carries its MTP head.
3. **Card-tested winners still off by default:** `LLAMA_MOE_REGISTER_RAM=1` (0109) and `LLAMA_MOE_PINNED_UPLOAD=1`
   (0057) when experts sit in RAM. Same words, faster on a 5090 held to 16 GB. Set them yourself until GUPPI merges.
4. **Removed keys do nothing** (list under Removed patches): `LLAMA_SPEC_GATE_TIME`, `LLAMA_CKPT_LEAN`,
   `LLAMA_SPEC_WIDTH`, `LLAMA_MTP_FUSE`, `LLAMA_MTP_CHAIN`. A build ignores keys it doesn't know, so sending them is
   harmless but pointless.
5. **Lossy means Turbo only:** 4-bit and smaller chat memory (`q4_0`, `q3_0` 0038, `q2_kv` 0046, lossy tiers in
   0039), expert stand-ins (0043, 0053), kv-strata (0252), mode-biased accept (0120), sealed blocks (0123). 8-bit
   (`q8_0`) chat memory is fine without Turbo.
6. **Speed numbers:** quote only the README's dated tables (fresh server per answer). Older MTP + n-gram numbers
   (189.8, 494, 764) are retired.
7. **Vulkan:** every Lamplight feature is meant to run there (0135), but the `Backend` column flags CUDA-named
   patches. Known gaps: FLYX's CUDA kernels (0232-0234, 0283) are CUDA only, with their own Vulkan ports (0242-0244);
   flash attention over `kv_rows` (0187) has no Vulkan version yet.
8. **Not proven is not broken:** many rows say `not on a card yet` or `tests only`. That means unproven in our lab,
   as we have yet to test, not that it fails.

Unknowns: where the Default or Tested column says `?`, the patch note doesn't say; PATCHES.md has the full text.

## How to read the tables

- **Where**: `in 50` = in the published release lamplight-50b12359. `+ next` = also on lamplight, the main branch (the next
  release). `next only` = merged on lamplight, not released yet. Open pull requests are listed separately below;
  they are in no build.
- **Turn on**: the environment key, flag or route the patch note names (first five; `+N` = more in PATCHES.md).
  An environment key that a build doesn't know is ignored, so a stale key does nothing (it does not fail).
- **Default**: read from the patch note. `on` = always active, `off` = only when its key is set, `?` = the note
  doesn't say plainly (check PATCHES.md).
- **GUPPI sets**: keys that GUPPI in the engine (PR 55, `LLAMA_GUPPI=1`) sets by itself. PR 55 is not merged, so
  today nothing in a release sets these for you; Bob's own GUPPI sets some of them through `POST /context` and env.
- **Tested**: read from the patch note's own words. `card` = the note reports a run on a real graphics card (test PC
  or rented). `tests only` = only the engine's own tests (processor, lavapipe, CI). This is a pointer, not a
  verdict: a card run may have covered only part of the patch.
- **Backend**: from the patch's name only. `CUDA` = a CUDA-named patch (check its note for a Vulkan twin),
  `all` = not backend-specific by name. Not a parity verdict.
- **From**: where the idea or code came from (upstream llama.cpp pull requests by number, FLYX, Avalon, ...).

## Index by area

- [Card sharing (RPC, SCUT)](#card-sharing-rpc-scut) (9)
- [Lab: look inside and steer](#lab-look-inside-and-steer) (21)
- [Brain families and file types](#brain-families-and-file-types) (38)
- [Guessing ahead (MTP, drafts, n-gram, trees)](#guessing-ahead-mtp-drafts-n-gram-trees) (35)
- [Expert cache and expert memory (MoE)](#expert-cache-and-expert-memory-moe) (94)
- [Chat memory (KV cache) and context](#chat-memory-kv-cache-and-context) (28)
- [Server and API](#server-and-api) (92)
- [Kernels and backends (CUDA, Vulkan, CPU)](#kernels-and-backends-cuda-vulkan-cpu) (63)
- [Loading, RAM and power](#loading-ram-and-power) (15)
- [Tools, maps and test kits](#tools-maps-and-test-kits) (27)
- [Other](#other) (97)
- [Removed patches](#removed-patches) (8)
- [In open pull requests, in no build](#in-open-pull-requests-in-no-build)

## Card sharing (RPC, SCUT)

| Patch | What it adds over llama.cpp | Turn on | Default | GUPPI sets | Backend | Tested | From | Where |
|---|---|---|---|---|---|---|---|---|
| 0004 rpc-wifi | card sharing re-sends almost nothing | `GGML_RPC_HASH_MIN` | on | - | card sharing | ? (note says nothing) | upstream | in 50 + next |
| 0005 scut | Bob's own fast link over Wi-Fi (experimental) | `GGML_RPC_SCUT=1`, `GGML_RPC_SCUT_MBPS`, `GGML_RPC_SCUT_AWAKE=0`, `GGML_RPC_SCUT_PUBLIC_PORT`, `GGML_RPC_SCUT_FEC=0` | off (its key turns it on) | - | card sharing | card | Lamplight | in 50 + next |
| 0006 scut-seal | every SCUT packet signed and scrambled | `GGML_RPC_SCUT_KEY`, `GGML_RPC_SCUT_KEYS="host:port=key,..."` | off (needs a SCUT key) | - | card sharing | tests only (no card noted) | Lamplight | in 50 + next |
| 0008 scut-live | the link log, and SCUT that retunes itself | `GGML_RPC_STATS`, `GGML_RPC_SCUT_TUNE=0` | off (its key turns it on) | - | card sharing | ? (note says nothing) | Lamplight | in 50 + next |
| 0011 rpc-read-ahead | one trip a word instead of several | `GGML_RPC_AHEAD=0` | on | - | card sharing | card | Forge | in 50 + next |
| 0014 rpc-any-version | card sharing across Lamplight builds | - | on | - | card sharing | tests only (no card noted) | Lamplight | in 50 + next |
| 0212 rpc-typed-requests | on, lossless (the wire is unchanged). Upstream #32651 (Aman Gupta, MIT). The lent card (ggml-rpc-server) checks every request in one place... | - | on | - | card sharing | ? (note says nothing) | upstream #32651 | in 50 + next |
| 0213 rpc-one-request-context | on, lossless. Upstream #32896 (Aman Gupta, MIT). The lent card keeps one small context for the tensors of each request instead of making... | - | on | - | card sharing | ? (note says nothing) | upstream #32896 | in 50 + next |
| 0214 rpc-supports-op | off unless GGML_RPC_SUPPORTS_OP=1 on the borrowing side. Upstream #32532 (Radoslav Gerganov, with Kevin Hopper, ZihaoMu and Yonghye Kwon,... | `GGML_RPC_SUPPORTS_OP=1` | off | - | card sharing | card (partly; note says some is unmeasured) | upstream #32532 | in 50 + next |

## Lab: look inside and steer

| Patch | What it adds over llama.cpp | Turn on | Default | GUPPI sets | Backend | Tested | From | Where |
|---|---|---|---|---|---|---|---|---|
| 0001 expert-mask | switch experts off without reloading | `GET /expert-mask`, `POST /expert-mask` | on request (route, request field or flag) | - | all | ? (note says nothing) | Lamplight | in 50 + next |
| 0002 expert-trace | report which experts (or neurons) fired | `POST /completion`, `POST /v1/chat/completions` | on request (route, request field or flag) | - | all | ? (note says nothing) | Lamplight | in 50 + next |
| 0003 dials | turn a part up or down without reloading | `GET /dials`, `POST /dials` | on request (route, request field or flag) | - | all | ? (note says nothing) | Lamplight | in 50 + next |
| 0007 expert-trace-stream | the trace while the reply is written | - | on request (route, request field or flag) | - | all | tests only (no card noted) | Lamplight | in 50 + next |
| 0009 expert-mass | how much each expert really wrote (REAP) | `--by` | on request (route, request field or flag) | - | all | card | Forge | in 50 + next |
| 0010 expert-trace-once | the trace read once per word | - | on request (route, request field or flag) | - | all | card | Lamplight | in 50 + next |
| 0013 experts-per-word | more or fewer experts per word, live | `--override-kv`, `GET /experts-per-word`, `POST /experts-per-word` | on request (route, request field or flag) | - | all | not on a card yet | Lamplight | in 50 + next |
| 0015 prompt-odds | score the prompt itself | `LLAMA_ARG_PROMPT_ODDS_MAX`, `--prompt-odds-max` | on request (route, request field or flag) | - | all | tests only (no card noted) | Lamplight | in 50 + next |
| 0018 expert-trace-every | the live trace every N words | - | on request (route, request field or flag) | - | all | not on a card yet | Lamplight | in 50 + next |
| 0021 expert-trace-kept | the trace read from kept copies, no callback | `GGML_ASSERT` | on request (route, request field or flag) | - | all | card (partly; note says some is unmeasured) | Lamplight | in 50 + next |
| 0029 split-timing | where a word's time goes | `GGML_SCHED_TIMING=N` | off | - | all | tests only (no card noted) | Lamplight | in 50 + next |
| 0033 sched-overlap-log | does the processor already work while the card does? | `GGML_SCHED_OVERLAP_LOG=N` | off (its key turns it on) | - | all | tests only (no card noted) | upstream | in 50 + next |
| 0315 live-cvec-act-dump | a control vector set live, and the hidden state after every layer (lab only, off) | `LAMPLIGHT_LIVE_CONTROL_VECTOR=1`, `--control-vector`, `--control-vector-scaled`, `GET /control-vector`, `POST /control-vector` +1 | off (lab only) | - | all | card | Forge | next only |
| 0332 act-dump-qwen4 | act-dump's stream on Qwen 4 (hc mean), and the stream entering a layer (lab only) | `--act-at` | off (lab only) | - | all | not on a card yet | Lamplight | next only |
| 0336 cvector-qwen4 | llama-cvector-generator reads Qwen 4's wide layer output | `--control-vector` | on | - | all | not on a card yet | Lamplight | next only |
| 0347 cvector-layer-slots | llama-cvector-generator keeps each layer by its number | `GGML_ASSERT`, `--cpu-moe` | on | - | all | tests only (no card noted) | Lamplight | next only |
| 0385 vk-mem-trace | card memory outside the Vulkan backend's buffers, per graph (GGML_VK_MEM_TRACE=1) | `GGML_VK_MEM_TRACE=1`, `GGML_VK_MEMORY_LOGGER` | off | - | Vulkan | card | upstream | next only |
| 0529 focus-trace | a record of what each count saw | `LLAMA_MOE_FOCUS_TRACE=<file>`, `LLAMA_MOE_FOCUS_LEARN=1000000000` | off | - | all | card | Lamplight | next only |
| 0551 trace-whole | the trace's mass, neurons and heads worked out on the card, without stops | `LLAMA_EXPERT_TRACE=stop` | off (its key turns it on) | - | all | card | Lamplight | next only |
| 0644 trace-why | the expert trace lives through a read done again, and a missing one says why | - | ? | - | all | tests only (no card noted) | Lamplight | not in a commit (notes only) |
| 0647 trace-stop-once | the trace that stops at every layer reads a layer's picks once | `LLAMA_EXPERT_TRACE=stop` | off (its key turns it on) | - | all | tests only (no card noted) | Lamplight | next only |

## Brain families and file types

| Patch | What it adds over llama.cpp | Turn on | Default | GUPPI sets | Backend | Tested | From | Where |
|---|---|---|---|---|---|---|---|---|
| 0080 raon1-mini | KRAFTON Raon-1 mini | - | on for that brain's files | - | all | tests only (no card noted) | Forge | in 50 + next |
| 0081 raon1-nano | KRAFTON Raon-1 nano | - | on for that brain's files | - | all | tests only (no card noted) | Lamplight | in 50 + next |
| 0082 raon1-nano-mtp | the nano's draft head | - | on for that brain's files | - | all | not on a card yet | Lamplight | in 50 + next |
| 0090 inkling2 | Thinking Machines' Inkling 2 and Inkling 2 Mini | - | on for that brain's files | - | all | card (partly; note says some is unmeasured) | upstream #32217, #32294, #32366 | in 50 + next |
| 0091 moe-cache-loops | the MoE cache on looped brains | - | on for that brain's files | - | all | card | Lamplight | in 50 + next |
| 0092 inkling2-dspark | DSpark guess-ahead for Inkling 2 only | - | on for that brain's files | - | all | tests only (no card noted) | upstream #32773 | in 50 + next |
| 0093 inkling2-thinking-off | Bob's "thinking off" reaches Inkling | - | on for that brain's files | - | all | card | Lamplight | in 50 + next |
| 0111 inkling2-loop-fuse | Inkling's loop in fewer steps, the same numbers | `LLAMA_INKLING_FUSE=0` | on for that brain's files | - | all | card (partly; note says some is unmeasured) | Forge | in 50 + next |
| 0132 yarn-keys | read the YaRN keys for every brain family (`LLAMA_YARN_KEYS=1`) | `LLAMA_YARN_KEYS=1` | off | - | all | ? (note says nothing) | upstream #33032 | in 50 + next |
| 0136 ptq1_0-ternary | PTQ1_0, PrismML's ternary brain type | - | on for that brain's files | - | all | not on a card yet | upstream #29672, #29676, PrismML | in 50 + next |
| 0137 vulkan-ptq1_0 | PTQ1_0 on Vulkan | - | on for that brain's files | - | Vulkan | card (partly; note says some is unmeasured) | PrismML | in 50 + next |
| 0138 dory | NVIDIA's looped Dory brain | `--override-kv` | on for that brain's files | - | all | not on a card yet | upstream #30306 | in 50 + next |
| 0139 nariq-trellis | NariQ trellis-coded weights (TRL1-6) on every backend | `LAMPLIGHT_TRELLIS_CUDA=own`, `LAMPLIGHT_TRELLIS_CPU=nari\|exact\|b16`, `LAMPLIGHT_TRELLIS_VK_MM_MIN`, `LAMPLIGHT_TRELLIS_CUDA_MM_MIN`, `LAMPLIGHT_TRELLIS_CUDA_Q8_MIN` +16 | on for that brain's files | - | all | card (partly; note says some is unmeasured) | Nari | in 50 + next |
| 0150 output-bands | the output head in bands (bits by word) | - | on for that brain's files | - | all | card (partly; note says some is unmeasured) | Nari, Forge | in 50 + next |
| 0151 loop-copy-per-pass | a looped brain's experts copied per pass, not kept for the whole loop | `GGML_SCHED_WEIGHT_COPY_PER_SPLIT=1` | off | - | all | card (partly; note says some is unmeasured) | Lamplight | in 50 + next |
| 0169 glm-turn-ends | `<\|user\|>` and `<\|observation\|>` end a GLM turn (off; `LLAMA_GLM_TURN_ENDS=1`) | `LLAMA_GLM_TURN_ENDS=1` | off | - | all | card (partly; note says some is unmeasured) | upstream | not in a commit (notes only) |
| 0190 ple-conv-matmul | qwen4exp's n-gram conv as one matrix product (upstream #33380) | `LLAMA_PLE_CONV_F32=0` | on | - | all | not on a card yet | upstream #33380 | in 50 + next |
| 0191 ple-gate-first | the n-gram gate queued first (`LLAMA_PLE_GATE_FIRST=1`, Avalon 64d4edd3) | `LLAMA_PLE_GATE_FIRST=1` | off | - | all | card: maybe a small gain (35B sweep), not proven | Avalon | in 50 + next |
| 0192 qwen4-dense-prep | a dense qwen4exp block and `LLAMA_QWEN4_NORM_TOPK=0` | `LLAMA_QWEN4_NORM_TOPK=0` | off | - | all | not on a card yet | upstream | in 50 + next |
| 0207 inkling2-graph-order | Inkling 2's graph in upstream's order (on, lossless) | - | on for that brain's files | - | all | card | upstream #33060, #33186 | in 50 + next |
| 0208 inkling2-cuda-fuse | upstream's CUDA fused chains for Inkling 2 (`GGML_CUDA_INKLING_FUSE=1`) | `GGML_CUDA_INKLING_FUSE=0` | on | - | CUDA | card | upstream #33060, #33141, #33504 | in 50 + next |
| 0209 inkling2-dflash2 | DFlash2 drafts for Inkling 2 Mini | - | on for that brain's files | - | all | not on a card yet | upstream #33073 | in 50 + next |
| 0210 moe-cache-loop-tick-once | a looped layer's experts age once a word (`LLAMA_MOE_CACHE_LOOP_TICK_ONCE=1`) | `LLAMA_MOE_CACHE_LOOP_TICK_ONCE=1` | off | - | all | not on a card yet | upstream, ik_llama | in 50 + next |
| 0223 qwen4-qsa-ratio | trunk QSA ratios kept (converter) and repaired (engine) | `GGML_ASSERT` | on | - | all | card | upstream | in 50 + next |
| 0276 qwen4-convert | Qwen 4 and Qwen 4 MoE checkpoints convert to qwen4exp | `LLAMA_QWEN4_NORM_TOPK=0`, `--mmproj` | on | - | all | not on a card yet | upstream #51678 | in 50 + next |
| 0658 latent-groups | latent experts behind several down/up pairs (Edge0-120B, 145B) | - | on for that brain's files | - | all | not on a card yet | Edge0's design | next only |
| 0659 edge0-convert | Edge0 packs to one GGUF (`lamplight/tools/edge0-to-gguf.py`) | `--dense`, `--table`, `--no-mtp` | tool | - | all | not on a card yet | Lamplight | next only |
| 0669 one-copy | layers a file repeats (Agnes 3.1 Flash) are loaded once, same words and odds | `LLAMA_ONE_COPY=1` | off | - | all | not on a card yet | Lamplight | next only |
| 0670 guppi-one-copy | GUPPI counts repeated layers once | follows 0669 | with 0669 | - | all | not on a card yet | Lamplight | next only |
| 0671 one-rounding | a copy of a file whose repeated layers share one rounding (`lamplight/tools/one-rounding.py`) | - | tool | - | all | not on a card yet | Lamplight | next only |
| 0657 agnes-convert | Agnes 3.1 checkpoints convert to qwen4exp | `--mmproj` | on | - | all | not on a card yet | Preyazz (GGUF repo's patch) | next only |
| 0281 upstream-qwen4 | Qwen4 35B-A3B tokenizer, template and parser (upstream #33626) | - | on for that brain's files | - | all | not on a card yet | upstream #33626 | in 50 + next |
| 0284 upstream-qwen4-mtp | Qwen4's MTP head as the reference runs it (upstream #33778, #33702) | - | on for that brain's files | - | all | card (partly; note says some is unmeasured) | upstream #33778, #33702, #33734, Avalon | in 50 + next |
| 0312 ergo | Amazon Ergo, and cut Ergo with a different expert count per layer | - | on for that brain's files | - | all | card (partly; note says some is unmeasured) | upstream #33485, #33735, Forge | next only |
| 0322 inkling-f16-bias | on by default since its card test (lossless and faster); LLAMA_INKLING_F16_BIAS=0 turns it off. With flash attention and an f16 mask,... | `LLAMA_INKLING_F16_BIAS=0` | on | - | all | card | Lamplight | not in a commit (notes only) |
| 0330 refusal-dial-inkling | Inkling 2 gets control vectors and the refusal dial; the dial's names are kept (off) | `--control-vector`, `POST /context` | off | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0410 trellis-had64 | coded experts with 64-point sides and K % 128 == 64 on the card path (CUDA), fused input side on Vulkan | `LAMPLIGHT_TRELLIS_VK_Q8_RUNS=0` | on for that brain's files | - | all | not on a card yet | Lamplight | not in a commit (notes only) |
| 0412 qwen4-tree-rounds | Qwen 4 checks guess trees in one pass, several chats at once; open rounds can grow (no key; callers ask) | `LLAMA_RS_REPLAY=1`, `LLAMA_TREE_GDN=1` | off | - | all | not on a card yet | FLYX | next only |
| 0459 upstream-qwen4-fixes | Qwen 4 and Inkling 2 fixes from newer llama.cpp | - | on | - | all | card | upstream #34916, #34461, #33853 | next only |
| 0469 gemma4-prune-mask-pos | Gemma 4 keeps every row when the attention mask is positions (on) | `LLAMA_KQ_MASK_POS=1`, `GGML_ASSERT` | off (its key turns it on) | - | all | not on a card yet | upstream | next only |
| 0487 dory2 | NVIDIA's looped Dory 2.0 | `--override-kv` | on request (route, request field or flag) | - | all | card | upstream #32766 | next only |
| 0488 dory2-lab | imatrix sees every Dory 2.0 matrix and every loop | - | on | - | all | card | Lamplight | next only |
| 0489 dory2-bench | Dory 2.0 on a rented card (no engine change) | - | no engine change | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0654 guppi-vk-dory2-q8 | off unless LLAMA_GUPPI_VK_Q8_CHAT=1. A brain of the listed kinds (LLAMA_GUPPI_VK_Q8_CHAT_ARCHS, a comma list or all; default dory2) whole... | `LLAMA_GUPPI_VK_Q8_CHAT=1`, `LLAMA_GUPPI_VK_Q8_CHAT_ARCHS`, `LLAMA_GUPPI_KV_FLOOR=f16` | off | - | Vulkan | card (partly; note says some is unmeasured) | Lamplight | not in a commit (notes only) |
| 0655 guppi-vk-q8-chat-on | turns 0654 on by default (LLAMA_GUPPI_VK_Q8_CHAT=0 turns it off); still only Dory 2 by default (LLAMA_GUPPI_VK_Q8_CHAT_ARCHS). Why:... | `LLAMA_GUPPI_VK_Q8_CHAT=0`, `LLAMA_GUPPI_VK_Q8_CHAT_ARCHS` | on | - | Vulkan | card (partly; note says some is unmeasured) | Lamplight | not in a commit (notes only) |

## Guessing ahead (MTP, drafts, n-gram, trees)

| Patch | What it adds over llama.cpp | Turn on | Default | GUPPI sets | Backend | Tested | From | Where |
|---|---|---|---|---|---|---|---|---|
| 0034 spec-gate | drafts only while they pay | `LLAMA_SPEC_GATE=rate` | off (its key turns it on) | - | all | ? (note says nothing) | Strata | in 50 + next |
| 0086 context-change-mtp-order | a context change lets go of the MTP draft first | `GGML_ASSERT`, `POST /context` | on | - | all | card | Lamplight | in 50 + next |
| 0120 spec-mode-biased-accept | keep a rejected guess the brain likes as much (Turbo only) | `LLAMA_SPEC_MB=1`, `LLAMA_SPEC_MB_KL=N`, `--spec-draft-sampling` | off (Turbo only) | - | all | not on a card yet | Lamplight | in 50 + next |
| 0130 gdn-replay | delta-net MTP replay, less recurrent memory when guessing ahead (`LLAMA_RS_REPLAY=1`) | `LLAMA_RS_REPLAY=1` | off | - | all | tests only (no card noted) | upstream #31669, #32721 | in 50 + next |
| 0225 draft-sign-head | drafts read a 1-bit copy of the head first (`LLAMA_DRAFT_HEAD=sign`) | `LLAMA_DRAFT_HEAD=sign`, `LLAMA_DRAFT_HEAD_K` | off | - | all | card (partly; note says some is unmeasured) | FLYX | in 50 + next |
| 0226 spec-lookup-rounds | lookups beside the model drafter (`LLAMA_SPEC_LOOKUP_REST=1`) | `LLAMA_SPEC_LOOKUP_REST=1`, `--spec-type`, `--spec-draft-n-max` | off | - | all | card (partly; note says some is unmeasured) | FLYX | in 50 + next |
| 0230 draft-sign-head-default | 0225's 1-bit draft head is on by default on a card | `LLAMA_DRAFT_HEAD=full`, `GGML_CUDA_FLYX_ROUNDS=1` | on | - | all | card | FLYX | in 50 + next |
| 0232 flyx-rounds | FLYX's 1-16 row kernels on GGUF block weights (`GGML_CUDA_FLYX_ROUNDS=1`) | `GGML_CUDA_FLYX_ROUNDS=1` | off | - | CUDA | card (partly; note says some is unmeasured) | FLYX | in 50 + next |
| 0243 vk-exact-rounds | a row's result does not depend on its round (`GGML_VK_EXACT_ROUNDS=1`) | `GGML_VK_EXACT_ROUNDS=1` | off | - | Vulkan | card (partly; note says some is unmeasured) | FLYX | in 50 + next |
| 0260 tree-rounds | guess trees checked in one pass (no caller yet; delta-net brains behind LLAMA_TREE_GDN=1) | `LLAMA_TREE_GDN=1`, `LLAMA_RS_REPLAY=1` | off (only 0262's key uses it) | - | all | card (partly; note says some is unmeasured) | FLYX | in 50 + next |
| 0261 dflash2-trees | DFlash2 guesses as a tree (a caller asks: 0262) | `LLAMA_SPEC_TREE` | off | - | all | not on a card yet | FLYX | in 50 + next |
| 0262 server-tree-rounds | llama-server checks guess trees (off unless LLAMA_SPEC_TREE) | `LLAMA_SPEC_TREE=<guesses>`, `LLAMA_RS_REPLAY=1`, `LLAMA_TREE_GDN=1`, `LLAMA_TRACE=1`, `LLAMA_SPEC_TREE_TEST_TRUTH=<file>` | off | - | all | not on a card yet | Lamplight | in 50 + next |
| 0263 eagle4-drafter | EAGLE-4 drafters as eagle3 files | `--spec-type`, `--target-model-dir` | off | - | all | card (partly; note says some is unmeasured) | FLYX | in 50 + next |
| 0264 eagle-trees | EAGLE-2 trees from EAGLE-3/EAGLE-4 drafters (off unless LLAMA_SPEC_TREE) | `LLAMA_SPEC_TREE`, `LLAMA_EAGLE_TREE=BEAMxSTEPS` | off | - | all | card (partly; note says some is unmeasured) | FLYX | in 50 + next |
| 0265 dspine-drafter | Tencent's DSpine drafters as dflash files | `--spec-type` | off | - | all | not on a card yet | FLYX | in 50 + next |
| 0266 drafter-rings | a drafter's memory as a sliding ring (off unless LLAMA_DRAFT_WINDOW) | `LLAMA_DRAFT_WINDOW=<positions>` | off | - | all | not on a card yet | FLYX, Strata | in 50 + next |
| 0267 drafter-requant | draft weights quantized once into a cached copy (off unless LLAMA_DRAFT_WEIGHTS) | `LLAMA_DRAFT_WEIGHTS=q8_0\|q6_k\|q5_k\|q4_k\|q4_0`, `LLAMA_DRAFT_WEIGHTS_DIR` | off | - | all | not on a card yet | FLYX | in 50 + next |
| 0319 mtp-head-id | which MTP head a GGUF carries (no engine change) | - | no engine change | - | all | tests only (no card noted) | Lamplight | not in a commit (notes only) |
| 0328 guppi-mtp-fit | on with GUPPI. Asked by the owner via Bob (Dec 13, #54: "GUPPI must fit MTP on 16 GB"; the least used experts go to RAM first) and #53.... | `LLAMA_GUPPI_CHAT_FLOOR`, `LLAMA_GUPPI_HOME_CHAT=native`, `LLAMA_GUPPI_STEP_MAX`, `LLAMA_GUPPI_TEST_OVER_MIB`, `LLAMA_GUPPI_WHOLE_CHAT_MIN` +8 | ? | - | all | card (partly; note says some is unmeasured) | Forge | next only |
| 0342 guppi-mtp-ram-share | MTP off when most experts live in RAM (Lightsmith, handoffs #77 card run) | `LLAMA_GUPPI_MTP_RAM_SHARE=0`, `LLAMA_GUPPI_MTP_RAM_SHARE`, `--n-cpu-moe` | off (its key turns it on) | - | all | not on a card yet | Lamplight | next only |
| 0413 mtp-trees | trees of guesses from an MTP head, likeliest branches first, learned as it goes (off unless LLAMA_SPEC_TREE) | `LLAMA_SPEC_TREE=<guesses>`, `LLAMA_RS_REPLAY=1`, `LLAMA_TREE_GDN=1`, `LLAMA_MTP_TREE=BEAM`, `LLAMA_SPEC_TREE` +4 | off | - | all | card | FLYX | next only |
| 0414 server-tree-slots | every writing chat gets a guess tree, checked in one batch beside prompts (off unless LLAMA_SPEC_TREE) | `LLAMA_SPEC_TREE` | off (its key turns it on) | - | all | card | Lamplight | next only |
| 0415 tree-min-worth | guesses worth less than LLAMA_SPEC_TREE_MIN stay out of an MTP tree (off) | `LLAMA_SPEC_TREE_MIN=0..1`, `LLAMA_SPEC_TREE`, `--spec-draft-p-min` | off | - | all | card | Lamplight | next only |
| 0465 dflash-attn-tap | DFlash drafts that read the attention's input (qwen4exp) | - | ? | - | all | not on a card yet | upstream #33695, #34791, #29286 | next only |
| 0482 dflash-tensor-split | DFlash2, DSpark and LiLiCorr guessers with split mode tensor (on, a fix) | `GGML_ASSERT`, `GGML_BACKEND_SPLIT_AXIS_0`, `--split-mode` | on | - | all | card | upstream #28777, #27819, #27858 | next only |
| 0483 draft-one-card | a guesser on one card or on the processor beside a split target (on, fixes) | `--split-mode` | on | - | all | tests only (no card noted) | upstream #35226, #35642, #34901 | next only |
| 0552 cuda-exact-rounds | a row's result does not depend on its round on NVIDIA cards (`GGML_CUDA_EXACT_ROUNDS=1`) | `GGML_CUDA_EXACT_ROUNDS=1`, `GGML_CUDA_EXACT_PRODUCTS=0`, `GGML_CUDA_EXACT_UNFUSE=0`, `GGML_CUDA_FLYX_ROUNDS=1`, `GGML_CUDA_FLYX_STAGE_ONCE=1` +1 | off | - | CUDA | card | FLYX | next only |
| 0554 vk-rounds-q8 | 8-bit activations for IQ2 and IQ3 rounds (`GGML_VK_ROUNDS_Q8=1`) | `GGML_VK_ROUNDS_Q8=1`, `GGML_VK_SLOW_INT_DOT=1` | off | - | Vulkan | card | FLYX | next only |
| 0555 guppi-dense-rounds | GUPPI turns the exact rounds on for dense brains with a DFlash guesser (CUDA 0552 + 0232 + 0233; Vulkan 0243 + 0554) | `GGML_CUDA_EXACT_ROUNDS`, `GGML_CUDA_FLYX_ROUNDS`, `GGML_CUDA_FLYX_STAGE_ONCE`, `GGML_VK_EXACT_ROUNDS`, `GGML_VK_ROUNDS_Q8` +1 | off (its key turns it on) | - | all | card | FLYX | next only |
| 0556 spec-suffix | the repeat guesser (`--spec-type ngram-suffix`) | `LLAMA_SPEC_SUFFIX_TOKENS`, `LLAMA_RS_REPLAY=1`, `LLAMA_SPEC_SUFFIX_N_MAX`, `LLAMA_SPEC_SUFFIX_COST=row`, `LLAMA_SPEC_SUFFIX_ALWAYS=1` +1 | off | - | all | tests only (no card noted) | Lamplight | next only |
| 0560 spec-gate-test | the test of 0034's draft gate, brought up to date; no engine code changes. The tiny brain it used now loops, so its drafts were mostly... | - | ? | - | all | tests only (no card noted) | Lamplight | next only |
| 0568 dflash-rows-early | the rows kept for a DFlash guesser are copied as soon as they exist (`LLAMA_DFLASH_ROWS_EARLY=1`, GUPPI sets it with 0567) | `LLAMA_DFLASH_ROWS_EARLY=1` | off | - | all | card | Lamplight | next only |
| 0584 spec-prompt-skip | a DFlash guesser reads only the end of a prompt (`LLAMA_SPEC_PROMPT_SKIP=1`) | `LLAMA_SPEC_PROMPT_SKIP=1` | off | - | all | card (partly; note says some is unmeasured) | Avalon | next only |
| 0618 nano-mtp-rollback | the rollback keeps the state at the end of each word for Nano's 3 updates per word | `LLAMA_RS_REPLAY=1`, `--spec-type` | on | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0629 guppi-mtp-any | MTP heads in a file beside the brain, and for brains other than Qwen 4 (`LLAMA_GUPPI_MTP_ARCHS=all`, off) | `LLAMA_GUPPI_MTP=0`, `LLAMA_GUPPI_MTP_FILE=0`, `LLAMA_GUPPI_MTP_ARCHS=a`, `LLAMA_GUPPI_MTP_CHAT_MIN`, `--spec-type` | on request (route, request field or flag) | - | all | card (partly; note says some is unmeasured) | Strata | next only |

## Expert cache and expert memory (MoE)

| Patch | What it adds over llama.cpp | Turn on | Default | GUPPI sets | Backend | Tested | From | Where |
|---|---|---|---|---|---|---|---|---|
| 0016 moe-cache-ranking | the expert cache filled at load | `LLAMA_MOE_CACHE_RANKING`, `LLAMA_MOE_CACHE_LOG_EVERY=N`, `--moe-cache-mib`, `--moe-cache-cpu-share` | on request (route, request field or flag) | - | all | card (partly; note says some is unmeasured) | Lamplight | in 50 + next |
| 0017 moe-cache-split-guard | the expert cache's lookup always starts a new split | - | on | - | all | card | Lamplight | in 50 + next |
| 0019 expert-prefetch | the next layer's experts copied ahead | `LLAMA_PREFETCH_EXPERTS=1` | off | - | all | card (partly; note says some is unmeasured) | Lamplight | in 50 + next |
| 0020 expert-tiers | warm experts pinned in RAM, cold experts read whole | `LLAMA_EXPERT_WARM_MIB=N`, `LLAMA_EXPERT_WARM_RANKING`, `LLAMA_MOE_CACHE_RANKING`, `LLAMA_EXPERT_READ_WHOLE=1`, `LLAMA_EXPERT_READ_WINDOW` | off | - | all | card (partly; note says some is unmeasured) | Lamplight | in 50 + next |
| 0022 lend-cache-to-reading | the cache lent to long reads, back for writing | `LLAMA_MOE_CACHE_LEND=N`, `LLAMA_MOE_CACHE_LEND=4096` | off | - | all | card | Lamplight | in 50 + next |
| 0023 lend-refill-behind | the lent cache refilled behind the writing | `LLAMA_MOE_CACHE_LEND_BEHIND=K` | off | - | all | card | Lamplight | in 50 + next |
| 0024 cache-read-layout | whole layers in the cache for long reads | `LLAMA_MOE_CACHE_READ_LAYERS=N` | off | - | all | card | Lamplight | in 50 + next |
| 0027 moe-cache-refuses-nkvo | no expert cache with the KV cache in RAM | `--moe-cache-mib` | on request (route, request field or flag) | - | all | card | Lamplight | in 50 + next |
| 0031 moe-cache-learn | the hot-experts cache learns while writing | `LLAMA_MOE_CACHE_LEARN=N`, `--moe-cache-cpu-share` | on request (route, request field or flag) | - | all | card | Strata | in 50 + next |
| 0032 moe-cache-cpu-read | prompts read through the cache, misses on the processor | `LLAMA_MOE_CACHE_CPU_READ=N` | off (its key turns it on) | - | all | card | Strata | in 50 + next |
| 0040 moe-cpu-round | the expert cache's processor part rounds like the card | `LLAMA_MOE_CACHE_CPU_ROUND=0` | on | - | all | tests only (no card noted) | Lamplight | in 50 + next |
| 0041 moe-lookahead | the expert cache uploads the next layer's guessed experts ahead | `LLAMA_MOE_LOOKAHEAD=M`, `LLAMA_MOE_LOOKAHEAD_INLINE=1`, `--moe-cache-cpu-share` | off | - | all | card (partly; note says some is unmeasured) | Strata | in 50 + next |
| 0042 moe-doorbell | the card's experts and the processor's misses at the same time, joined once a layer | `LLAMA_MOE_DOORBELL=1`, `LLAMA_MOE_DOORBELL_TIMEOUT_MS`, `LLAMA_MOE_DOORBELL`, `LLAMA_MOE_DOORBELL_CPU_RING=1`, `--moe-cache-cpu-share` | off | - | all | card (partly; note says some is unmeasured) | Strata | in 50 + next |
| 0043 moe-standins | an expert already on the card plays a missed one while writing (lossy, Turbo only) | `LLAMA_MOE_STANDIN`, `LLAMA_MOE_STANDIN_MAX=K` | off (Turbo only) | - | all | card (partly; note says some is unmeasured) | Strata | in 50 + next |
| 0048 moe-cache-borrow | reading steps borrow the expert cache's coldest slots | `LLAMA_MOE_CACHE_BORROW=1`, `LLAMA_MOE_CACHE_BORROW_UB` | off | - | all | tests only (no card noted) | Avalon | in 50 + next |
| 0049 moe-cache-tail-shelf | evicted experts kept in the chat memory's unused tail | `LLAMA_MOE_CACHE_TAIL=1`, `LLAMA_MOE_CACHE_TAIL_KEEP`, `LLAMA_MOE_CACHE_TAIL_STEP` | off | - | all | tests only (no card noted) | Avalon | in 50 + next |
| 0050 moe-drive-tier-hot-set | cold experts read straight from the drive, and the hot set saved for the next start | `LLAMA_MOE_DRIVE=1`, `LLAMA_MOE_CACHE_SAVE=<path>`, `LLAMA_MOE_CACHE_RANKING` | off | - | all | tests only (no card noted) | Lamplight | in 50 + next |
| 0051 moe-borrow-every-bank | borrowed reading lends from every bank, not just the first | - | follows its parent patch's key | - | all | card | Lamplight | in 50 + next |
| 0052 moe-borrow-whole-blocks | the striped slot is a whole number of blocks of every bank's type | - | follows its parent patch's key | - | all | ? (note says nothing) | Lamplight | in 50 + next |
| 0053 moe-drive-standins | stand-ins only for experts on the drive alone | `LLAMA_MOE_STANDIN=drive` | off | - | all | ? (note says nothing) | Lamplight | in 50 + next |
| 0054 moe-ram-floor | keep some RAM free for the system while a brain bigger than RAM streams | `LLAMA_MOE_RAM_FLOOR_MIB` | off (its key turns it on) | - | all | card | Lamplight | in 50 + next |
| 0055 moe-cpu-round-fast | 0040's round-like-the-card product in whole numbers | - | follows its parent patch's key | - | all | tests only (no card noted) | Lamplight | in 50 + next |
| 0056 moe-borrow-rewarm | dropped experts put back before writing, and a 1 GiB spare on NVIDIA | - | follows its parent patch's key | - | all | ? (note says nothing) | Avalon | in 50 + next |
| 0057 moe-pinned-upload | long reads' uploads from RAM through a pinned ring | `LLAMA_MOE_PINNED_UPLOAD=1` | off | - | all | card WIN: +10% write, +33% read (Qwen 4 35B, 5090 held to 16 GB, same words) | Avalon | in 50 + next |
| 0058 moe-borrow-next-to-doorbell | borrowed reading and the shelf next to a processor share, the doorbell and the learning cache | - | follows its parent patch's key | - | all | tests only (no card noted) | Avalon | in 50 + next |
| 0059 moe-stream-ahead | a long read sends a layer's other expert weights ahead on a second stream | `LLAMA_MOE_STREAM_AHEAD=1`, `LLAMA_MOE_STREAM_AHEAD_MIB` | off | - | all | tests only (no card noted) | Avalon | in 50 + next |
| 0060 moe-ram-cache | Bob's own RAM cache for experts | `LLAMA_MOE_RAM_CACHE_MIB=N`, `LLAMA_MOE_DRIVE=1` | off | - | all | tests only (no card noted) | Avalon | in 50 + next |
| 0061 moe-cache-fill-card | the copy cache grows into the free card memory | `LLAMA_MOE_CACHE_FILL=1`, `LLAMA_MOE_CACHE_FILL_SPARE_MIB`, `--moe-cache-mib` | off | - | all | tests only (no card noted) | Lamplight | in 50 + next |
| 0062 moe-ram-floor-alone | the RAM floor on its own | `LLAMA_MOE_RAM_FLOOR_MIB` | off (its key turns it on) | - | all | card | Lamplight | in 50 + next |
| 0063 moe-borrow-last-row | nothing is filled into lent slots while a read runs | - | follows its parent patch's key | - | all | tests only (no card noted) | Lamplight | in 50 + next |
| 0064 moe-step-fit-equal-parts | the reading step fitted to a line, and reads cut into equal parts | `LLAMA_MOE_STEP_FIT=1`, `LLAMA_EQUAL_PARTS=1` | off | - | all | tests only (no card noted) | Avalon | in 50 + next |
| 0065 moe-borrow-write | borrowed writing buffers | `LLAMA_MOE_CACHE_BORROW_WRITE=1` | off | - | all | tests only (no card noted) | Avalon | in 50 + next |
| 0066 moe-borrow-only-when-step-grows | borrowing only when the reading step really grows | `LLAMA_MOE_CACHE_BORROW_ALWAYS=1` | on | - | all | tests only (no card noted) | Lamplight | in 50 + next |
| 0067 moe-stream-next | the next layer streamed ahead, and copies from the RAM cache | `LLAMA_MOE_STREAM_NEXT=1` | off | - | all | tests only (no card noted) | Avalon | in 50 + next |
| 0069 moe-read-in-place | long reads use the cached experts where they sit | `LLAMA_MOE_CACHE_READ_IN_PLACE=0` | off (its key turns it on) | - | all | tests only (no card noted) | Avalon | in 50 + next |
| 0070 moe-stream-ahead-check | stream ahead's checks, and its zones taken from the copy cache | `LLAMA_MOE_STREAM_AHEAD_VERIFY=1`, `LLAMA_MOE_STREAM_AHEAD_TEST_THREAD=1` | off | - | all | card | Lamplight | in 50 + next |
| 0071 moe-read-ahead | read ahead inside the in-place long read | `LLAMA_MOE_CACHE_READ_AHEAD=1` | off | - | all | tests only (no card noted) | Avalon | in 50 + next |
| 0072 moe-cache-fill-leaves-work-room | a filled cache leaves room for the working memory | `--moe-cache-mib` | on request (route, request field or flag) | - | all | card | Lamplight | in 50 + next |
| 0073 cuda-doorbell-fuses-like-share1 | the doorbell's experts fuse like share 1's | `GGML_CUDA_DOORBELL_SHARED_FUSION=1`, `GGML_CUDA_FUSION_OFF=shared` | off (its key turns it on) | - | CUDA | tests only (no card noted) | Lamplight | in 50 + next |
| 0074 moe-borrow-all-groups | borrowed reading lends from every group of the cache | `LLAMA_MOE_CACHE_BORROW_ALL_GROUPS=1` | off | - | all | tests only (no card noted) | Avalon | in 50 + next |
| 0075 moe-read-ahead-default-on | read ahead on by default | `LLAMA_MOE_CACHE_READ_AHEAD=0` | off (its key turns it on) | - | all | card | Lamplight | in 50 + next |
| 0076 moe-tail-in-place | in-place long reads take misses from the shelf | `LLAMA_MOE_CACHE_TAIL=1` | on | - | all | tests only (no card noted) | Lamplight | in 50 + next |
| 0078 cuda-doorbell-no-reduce-fusion | the doorbell's join skips the weighted-sum fusion | `GGML_CUDA_DOORBELL_REDUCE_FUSION=1` | off (its key turns it on) | - | CUDA | card | Lamplight | in 50 + next |
| 0085 moe-cache-fill-step | the filled cache leaves room for borrowed reading and for a bigger step to come | `LLAMA_MOE_CACHE_FILL_STEP=N` | off (its key turns it on) | - | all | card | Lamplight | in 50 + next |
| 0106 moe-lookahead-deep-learned | the look-ahead 2 and 4 layers deep, and learned | `LLAMA_MOE_LOOKAHEAD=M`, `LLAMA_MOE_LOOKAHEAD_DEPTH=1`, `LLAMA_MOE_LOOKAHEAD_LEARN=1`, `LLAMA_MOE_LOOKAHEAD_RANK`, `--moe-cache-cpu-share` | off | - | all | tests only (no card noted) | Strata | in 50 + next |
| 0107 moe-cache-lfru | the expert caches in LFRU order | `LLAMA_MOE_CACHE_ORDER=lfru`, `LLAMA_MOE_CACHE_LFRU_PROTECT`, `LLAMA_MOE_CACHE_LFRU_WINDOW` | off | - | all | card | Strata | in 50 + next |
| 0108 moe-lookahead-deep-cap | the deeper guesses capped | `LLAMA_MOE_LOOKAHEAD_DEPTH`, `LLAMA_MOE_LOOKAHEAD_DEEP_MAX` | on | - | all | card | Lamplight | in 50 + next |
| 0109 moe-register-ram | the brain map's experts in RAM registered with the card | `LLAMA_MOE_REGISTER_RAM=1`, `LLAMA_MOE_REGISTER_RAM_KEEP_MIB`, `LLAMA_MOE_REGISTER_RAM_MIB`, `--load-mode` | off | - | all | card WIN: +15% write, +62% read (Qwen 4 35B, 5090 held to 16 GB, same words) | Avalon | in 50 + next |
| 0110 moe-read-stop-meter | how long a long read stops the card at each layer | - | follows its parent patch's key | - | all | card | Avalon | in 50 + next |
| 0185 moe-cache-picks-elsewhere | the MoE cache when the experts are picked on another card (on) | `GGML_ASSERT` | on | - | all | card (partly; note says some is unmeasured) | upstream #33133, ik_llama | in 50 + next |
| 0286 warm-pin-live | the warm tier pinned and unpinned live (POST /context `trim_ram` `unpin` / `pin`) | `LLAMA_EXPERT_WARM_MIB`, `LLAMA_EXPERT_WARM_HEADROOM_MIB`, `--load-mode` | on request (route, request field or flag) | - | all | card (partly; note says some is unmeasured) | Strata | next only |
| 0326 moe-lora-share | LoRAs on expert weights next to the processor share, and heal adapters for stand-ins | `LLAMA_MOE_CACHE_LORA_SHARE=0`, `LLAMA_MOE_STANDIN_HEAL=1`, `LLAMA_MOE_STANDIN`, `--moe-cache-cpu-share` | on | - | all | card | Lamplight | next only |
| 0327 act-experts | what each expert really sees, per layer and per expert files (lab only, off) | `LLAMA_MOE_STANDIN`, `--act-layers`, `--act-step` | off (lab only) | - | all | card | Lamplight | next only |
| 0340 guppi-ot-experts | GUPPI sends experts home beside hand-set -ot (Lightsmith, handoffs #77 follow-up) | `LLAMA_GUPPI_OT_EXPERTS=0`, `--n-cpu-moe`, `--fit` | off (its key turns it on) | - | all | not on a card yet | Lamplight | next only |
| 0343 moe-touch-ram | the experts in RAM are read into memory right after load (LLAMA_MOE_TOUCH_RAM=1, off) | `LLAMA_MOE_TOUCH_RAM=1` | off | - | all | tests only (no card noted) | Lamplight | not in a commit (notes only) |
| 0345 vk-lend-measure | the fused ops are settled before the MoE cache measures the working memory (on; LLAMA_FUSED_EARLY=0 off) | `LLAMA_FUSED_EARLY=0` | on | - | Vulkan | tests only (no card noted) | Lamplight | not in a commit (notes only) |
| 0346 vk-lend-all | after 0339's split every run of the cache lends (Vulkan lending) | `LLAMA_MOE_CACHE_BORROW_ALL_GROUPS=0` | off (its key turns it on) | - | Vulkan | not on a card yet | Lamplight | not in a commit (notes only) |
| 0348 vk-lend-groups | on Vulkan every group lends, and groups that can't be laid out slot by slot are left out | `LLAMA_MOE_CACHE_BORROW_ALL_GROUPS=0`, `LLAMA_MOE_CACHE_BORROW_SKIP_GROUPS=0`, `LLAMA_GUPPI_VK_LEND=1` | off (its key turns it on) | - | Vulkan | not on a card yet | Lamplight | not in a commit (notes only) |
| 0351 moe-route-ahead | experts picked before the mixer go up while it runs (off, LLAMA_MOE_ROUTE_AHEAD=1) | `LLAMA_MOE_ROUTE_AHEAD=1`, `LLAMA_GUPPI_ROUTE_AHEAD=1`, `LLAMA_MOE_LOOKAHEAD`, `--moe-cache-cpu-share` | off | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0358 pinned-kit | other projects' kits on the stand-in by pinned URL and sha256 (no engine change) | - | no engine change | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0366 moe-cache-in-graph | the card plans the expert cache and copies its misses inside the graph (LLAMA_MOE_CACHE_IN_GRAPH=1) | `LLAMA_MOE_CACHE_IN_GRAPH=1`, `GGML_INTERNAL_OP_PARAMS`, `LLAMA_MOE_CACHE_IN_GRAPH`, `GGML_CUDA_MOE_FILL_BLOCKS`, `GGML_VK_MOE_FILL_GROUPS` | off | - | all | card (partly; note says some is unmeasured) | upstream | next only |
| 0374 guppi-pinned-off | 0371's pinned load opt-in; 0200's keys read live | `LLAMA_GUPPI_PINNED=1`, `LLAMA_GUPPI_IN_GRAPH=0`, `LLAMA_GUPPI_PINNED=0`, `LLAMA_LOAD_STREAM`, `LLAMA_LOAD_MEM_REPORT` | off (its key turns it on) | - | all | card | Lamplight | next only |
| 0375 moe-in-graph-striped | the in-graph fill copies by both strides; the host takes the card's state before lending | `LLAMA_GUPPI_PINNED=1`, `LLAMA_MOE_CACHE_IN_GRAPH=1` | ? | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0377 guppi-pinned-stream | a pinned load reads the experts past the file cache (LLAMA_GUPPI_PINNED_STREAM) | `LLAMA_GUPPI_PINNED=1`, `LLAMA_LOAD_STREAM=1`, `LLAMA_GUPPI_PINNED_STREAM=0`, `LLAMA_LOAD_STREAM` | off (its key turns it on) | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0378 guppi-pinned-cuda | pinned load on by default again, not on Vulkan (LLAMA_GUPPI_PINNED) | `LLAMA_GUPPI_PINNED=0` | ? | - | CUDA | card | Lamplight | next only |
| 0380 vk-pinned-not-spill | Vulkan's pinned host memory isn't counted as a spill | - | ? | - | Vulkan | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0382 moe-drive-layer-copy | long reads' layer copies read from the drive tier, not the map (LLAMA_MOE_DRIVE_LAYER_COPY) | `LLAMA_MOE_DRIVE_LAYER_COPY=0`, `LLAMA_GUPPI=0` | off (its key turns it on) | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0383 guppi-vk-pinned | pinned load on by default on Vulkan too, with a bigger cache-fill spare (LLAMA_GUPPI_VK_PINNED_SPARE_MIB) | `LLAMA_GUPPI_VK_PINNED_SPARE_MIB`, `LLAMA_GUPPI_VK_PINNED_DEFAULT=0`, `LLAMA_GUPPI_PINNED=0`, `LLAMA_GUPPI_MARGIN_MIB` | on | - | Vulkan | card | Lamplight | next only |
| 0396 nemotron-cut-experts | cut Nemotron-H MoE brains (WickTrim) with a different expert count per layer | - | ? | - | all | card (partly; note says some is unmeasured) | upstream, Forge | not in a commit (notes only) |
| 0406 moe-backward | the expert routing backward pass (GGML_OP_MUL_MAT_ID_BACK, batched GET_ROWS_BACK) | - | ? | - | all | card | upstream | next only |
| 0407 moe-backward-cuda | MUL_MAT_ID_BACK and batched GET_ROWS_BACK on CUDA | - | ? | - | CUDA | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0408 moe-backward-vulkan | MUL_MAT_ID_BACK and batched GET_ROWS_BACK on Vulkan | - | ? | - | Vulkan | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0421 guppi-register-probe | no 0109 where the driver refuses to register the map (LLAMA_GUPPI_REGISTER_PROBE) | `LLAMA_GUPPI_REGISTER_PROBE=0`, `LLAMA_MOE_REGISTER_RAM=1`, `LLAMA_GUPPI_TEST_REGISTER_REFUSED=1` | off (its key turns it on) | - | all | card (partly; note says some is unmeasured) | Lamplight | not in a commit (notes only) |
| 0433 vk-moe-fuse | an expert layer in two kernels (GGML_VK_MOE_FUSE=1; GUPPI on for Qwen 4 with MTP on Vulkan) | `LLAMA_GUPPI_VK_MOE_FUSE=0`, `GGML_VK_MOE_FUSE=1`, `GGML_VK_MOE_GATE_UP_TOKENS=1..8` | off | - | Vulkan | card (partly; note says some is unmeasured) | upstream #33745 | next only |
| 0436 moe-down-sum | off unless GGML_CUDA_MOE_DOWN_SUM=1. On CUDA an expert layer ended with two kernels: the down products of the picked experts, written to... | `GGML_CUDA_MOE_DOWN_SUM=1` | off | - | all | card | upstream #33745, FLYX, Avalon | next only |
| 0438 expert-tiles | off unless GGML_CUDA_EXPERT_TILES=1. While reading a prompt on CUDA, the work on an expert's words is cut into tiles; the leftover tile of... | `GGML_CUDA_EXPERT_TILES=1` | off | - | all | card | upstream #34805 | next only |
| 0472 minicpm5-moe | MiniCPM5 MoE | - | ? | - | all | not on a card yet | upstream #32644, #35397, #35450 | not in a commit (notes only) |
| 0500 pinned-refused-honest | plain RAM handed back under the pinned name is counted as plain | - | on | - | all | tests only (no card noted) | Lamplight | next only |
| 0511 moe-scratch-lend | the working memory only big reading steps use holds experts while writing | `LLAMA_MOE_CACHE_SCRATCH=1`, `LLAMA_MOE_CACHE_SCRATCH_MARGIN_MIB` | off (its key turns it on) | - | all | card | upstream #33473 | next only |
| 0512 moe-scratch-alias | 0511's slots count as weights to the backends | `LLAMA_MOE_CACHE_SCRATCH=1` | off (its key turns it on) | - | all | card | Lamplight | next only |
| 0513 guppi-scratch-lend | GUPPI lends the reading memory to the expert cache on CUDA | `LLAMA_GUPPI_SCRATCH_LEND=0`, `LLAMA_GUPPI_SCRATCH_LEND_ARCHS`, `LLAMA_MOE_CACHE_SCRATCH=1` | off (its key turns it on) | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0514 guppi-lend-hy4 | the same for Hy4.1 flash, on CUDA and Vulkan | `LLAMA_GUPPI_SCRATCH_LEND=1`, `LLAMA_GUPPI_SCRATCH_LEND_ARCHS` | ? | - | all | card | Lamplight | next only |
| 0515 scratch-lend-more | small batches keep only what cached reading needs | `LLAMA_MOE_CACHE_SCRATCH=1` | off (its key turns it on) | - | all | card | Lamplight | next only |
| 0516 guppi-lend-nano-vk | Mistral 5 Nano lends its reading memory on Vulkan too | `LLAMA_MOE_CACHE_SCRATCH=1` | ? | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0521 hy4-lend-off-rows | no engine change. Two new rows in the Hy4.1 flash kit, g0 (CUDA) and v0 (Vulkan): g1 and v1 without the reading memory lent, which GUPPI... | - | no engine change | - | all | ? (note says nothing) | Lamplight | next only |
| 0527 moe-focus | learn which experts matter, then stop streaming the others | `LLAMA_MOE_FOCUS=1`, `LLAMA_MOE_FOCUS_LEARN`, `LLAMA_MOE_FOCUS_LOSS`, `LLAMA_MOE_FOCUS_MARGIN`, `LLAMA_MOE_FOCUS_READ_MARGIN` +1 | off (Turbo only) | - | all | not on a card yet | Lamplight | next only |
| 0533 moe-fill-async | CUDA copies missing experts next to the other kernels | `GGML_CUDA_MOE_FILL_ASYNC=1`, `GGML_CUDA_MOE_FILL_ASYNC=2` | off | - | all | card (partly; note says some is unmeasured) | upstream #34267, #35512 | next only |
| 0534 vk-moe-fill-async | Vulkan copies missing experts next to the other kernels | `GGML_VK_MOE_FILL_ASYNC=1`, `GGML_VK_HOST_DEVICE_LOCAL=1` | off (its key turns it on) | - | Vulkan | card | Lamplight | next only |
| 0540 focus-warmup | nothing is learned from the warm-up | - | ? | - | all | card | Lamplight | next only |
| 0574 moe-drive-trim | the drive tier leaves no second copy of experts in RAM | `LLAMA_MOE_DRIVE_TRIM=1`, `LLAMA_MOE_DRIVE=1` | off | - | all | card | Lamplight | next only |
| 0582 vk-moe-fuse-q8 | 0433's merged expert kernels with 8-bit activations (`GGML_VK_MOE_FUSE=1 GGML_VK_ROUNDS_Q8=1`) | `GGML_VK_MOE_FUSE=1`, `GGML_VK_ROUNDS_Q8=1` | off | - | Vulkan | card | Lamplight | next only |
| 0591 guppi-vk-home-experts | GUPPI turns 0572 on only for brains with experts; dense brains on Vulkan go without it (LLAMA_GUPPI_VK_HOME=1 sets it for every brain, 0... | `LLAMA_GUPPI_VK_HOME=1`, `LLAMA_GUPPI_VK_WHOLE_SPARE_MIB` | off (its key turns it on) | - | Vulkan | card | Lamplight | next only |
| 0598 lora-expert-products | on (GGML_CUDA_LORA_EXPERTS=0 turns it off), by the owner's choice (Dec 29) though it can change words and one check of the agreed rule... | `GGML_CUDA_LORA_EXPERTS=0`, `GGML_FLOAT_MUL_F32=1` | on | - | all | card | Lamplight | next only |
| 0602 lora-expert-card | off without GUPPI (LLAMA_LORA_EXPERTS_CARD=1 turns it on), on with it (0603). The part of a LoRA on experts kept in RAM goes to the card... | `LLAMA_LORA_EXPERTS_CARD=1` | off (its key turns it on) | - | all | card | Lamplight | next only |

## Chat memory (KV cache) and context

| Patch | What it adds over llama.cpp | Turn on | Default | GUPPI sets | Backend | Tested | From | Where |
|---|---|---|---|---|---|---|---|---|
| 0025 kq-mask-from-positions | the attention mask made on the card | `LLAMA_KQ_MASK_BUILD=1` | off (its key turns it on) | - | all | tests only (no card noted) | Lamplight | in 50 + next |
| 0026 kq-mask-positions-no-table | flash attention reads positions, no mask table | `LLAMA_KQ_MASK_POS=1` | off | - | all | card: no gain on the 27B (GUPPI still turns it on) | Lamplight | in 50 + next |
| 0028 kq-mask-mrope-text | 0025 and 0026 work on Qwen 3.5 / 3.6 | - | ? | - | all | card | Lamplight | in 50 + next |
| 0035 context-change | a new context size without loading the brain again | - | on request (route, request field or flag) | - | all | ? (note says nothing) | Lamplight | in 50 + next |
| 0036 kv-split | the chat memory split between the card and RAM | `LLAMA_KV_SPLIT=N` | off (its key turns it on) | - | all | card | Lamplight | in 50 + next |
| 0037 context-change-more | the rest of the context's settings, changed without loading the brain again | `LLAMA_KV_SPLIT`, `POST /context` | on request (route, request field or flag) | - | all | tests only (no card noted) | Lamplight | in 50 + next |
| 0038 kv-q3 | a 3-bit chat memory type (q3_0) | - | off | - | all | not on a card yet | Lamplight | in 50 + next |
| 0039 kv-tiers | Progressive Memory (the newest words kept sharper) | `LLAMA_KV_TIERS="q8_0:8192,q4_0:65536"` | off | - | all | ? (note says nothing) | Lamplight | in 50 + next |
| 0044 kv-q3-fast-reads | 3-bit chat memory read faster in flash attention (CUDA) | - | follows its parent patch's key | - | all | tests only (no card noted) | Lamplight | in 50 + next |
| 0045 kv-tiers-fast-writing | Progressive Memory writes without a second pass over the main cache | `LLAMA_KV_TIERS` | follows its parent patch's key | - | all | tests only (no card noted) | Lamplight | in 50 + next |
| 0046 kv-q2 | a 2-bit chat memory type (q2_kv) | `LLAMA_KV_TIERS=q8_0:8192` | off | - | all | tests only (no card noted) | upstream | in 50 + next |
| 0047 context-free-memory | a context change names each card's free memory | - | on | - | all | tests only (no card noted) | Lamplight | in 50 + next |
| 0087 context-change-keep-fit | a context change keeps the first fit's placement | `LLAMA_ARG_FIT_TARGET=<stand-in`, `POST /context` | on request (route, request field or flag) | - | all | card | Lamplight | in 50 + next |
| 0122 kv-sink | the sharp start (the chat's first tokens kept at 16-bit) | `LLAMA_KV_SINK=f16:128`, `LLAMA_KV_TIERS`, `LLAMA_ATTN_ROT_K_NROT`, `LLAMA_ATTN_ROT_V_NROT` | off | - | all | ? (note says nothing) | upstream, SJ-KVaRN | in 50 + next |
| 0123 kv-body-sjkvarn | sealed blocks (SJ-KVaRN records for old words), first step | `LLAMA_KV_BODY=4/4\|3/3\|3/2`, `LLAMA_KV_TIERS` | off | - | all | not on a card yet | SJ-KVaRN | in 50 + next |
| 0171 context-change-live-dials | load-time settings changed live | `--no-repack` | on request (route, request field or flag) | - | all | not on a card yet | Lamplight | in 50 + next |
| 0183 upstream-kv-fixes | node budget for KV rotation, shared SWA cells reused (on, lossless) | - | on | - | all | tests only (no card noted) | upstream #33382, #32309 | in 50 + next |
| 0186 rs-in-place | recurrent states read from the cache (on; `LLAMA_RS_IN_PLACE=0` turns it off) | `LLAMA_RS_IN_PLACE=0`, `LLAMA_RS_REPLAY=1` | on | - | all | card (partly; note says some is unmeasured) | upstream #30139, #28841 | in 50 + next |
| 0187 cuda-fa-vec-kv-rows | the vec FA kernel reads K/V through kv_rows (`GGML_CUDA_FA_VEC_ROWS=1`) | `GGML_CUDA_FA_VEC_ROWS=1`, `GGML_CUDA_FA_QUANTS` | off | - | CUDA | card (partly; note says some is unmeasured) | upstream #32520 | in 50 + next |
| 0252 kv-strata | StrataFlux past the split (`LLAMA_KV_STRATA`, Turbo only) | `LLAMA_KV_STRATA=<type>`, `LLAMA_KV_SPLIT=N`, `LLAMA_KV_STRATA_DENOM`, `LLAMA_KV_STRATA_RECENT`, `LLAMA_KV_STRATA_ROWS` +3 | off (Turbo only) | - | all | not on a card yet | upstream, FLYX, Strata | in 50 + next |
| 0254 kv-split-vulkan-quant | the split runs on Vulkan with a quantized cache (on, a fix) | `GGML_ASSERT` | on | - | Vulkan | not on a card yet | Lamplight | in 50 + next |
| 0255 cuda-q2_kv-mmvq | a CUDA vector kernel for the 2-bit copy (on, speed only) | - | on | - | CUDA | not on a card yet | Lamplight | in 50 + next |
| 0256 vulkan-q2_kv-dmmv | Vulkan vector products for q2_kv and q3_0 (on) | - | on | - | Vulkan | tests only (no card noted) | Strata | in 50 + next |
| 0447 sparse-quant-kv | sparse attention over a quantized chat memory (GGML_CUDA_SPARSE_QUANT_KV=1; Vulkan with 0445) | `GGML_CUDA_SPARSE_QUANT_KV=1` | off | - | all | card (partly; note says some is unmeasured) | upstream #33682, #34421 | next only |
| 0484 one-kv-head-split | split mode tensor with a single key/value head (on, a fix) | `--split-mode` | on | - | all | tests only (no card noted) | Lamplight | next only |
| 0524 kv-one-buffer | chat memory past a card's limit for one buffer | - | ? | - | all | ? (note says nothing) | Lamplight | next only |
| 0543 kv-tiers-qsa | Progressive Memory on Qwen 4's QSA attention and MTP block (with `LLAMA_KV_TIERS`) | `LLAMA_KV_TIERS`, `LLAMA_KV_TIERS_QSA_ROUND`, `LLAMA_KV_TIERS_QSA_OVERLAY`, `LLAMA_KV_TIERS_QSA=gather\|overlay`, `LLAMA_KV_IDX_TYPE=<type>` | off | - | all | not on a card yet | Lamplight | next only |
| 0570 ckpt-fork | a context checkpoint where two prompts part | `LLAMA_CKPT_FORK=1`, `--ctx-checkpoints` | off | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |

## Server and API

| Patch | What it adds over llama.cpp | Turn on | Default | GUPPI sets | Backend | Tested | From | Where |
|---|---|---|---|---|---|---|---|---|
| 0012 load-progress | how far a brain has loaded | - | on | - | all | ? (note says nothing) | Lamplight | in 50 + next |
| 0104 tool-call-parsers | upstream's tool-call parser fixes | - | on | - | all | tests only (no card noted) | upstream #32232, #32497, #29307 | in 50 + next |
| 0121 prompt-cache-ram-floor | the chat cache keeps the RAM floor, and a cut-short chat file is refused | `LLAMA_MOE_RAM_FLOOR_MIB`, `GGML_ASSERT`, `LLAMA_PROMPT_CACHE_TEST_AVAIL_MIB`, `--cache-ram` | on | - | all | card (partly; note says some is unmeasured) | upstream | in 50 + next |
| 0129 prompt-cache-fixes | the chat cache restores without a copy and picks the better saved chat (on) | - | on | - | all | tests only (no card noted) | upstream #32828, #28992 | in 50 + next |
| 0134 named-tool-choice | `tool_choice` can name one tool (on) | - | on | - | all | ? (note says nothing) | upstream #31564 | in 50 + next |
| 0167 grammar-any-order | a tool's optional JSON fields in any order (`LLAMA_GRAMMAR_ANY_ORDER=1`) | `LLAMA_GRAMMAR_ANY_ORDER=1` | off | - | all | not on a card yet | upstream | in 50 + next |
| 0172 responses-tools | every tool a client can run, on /v1/responses (`LLAMA_RESPONSES_ALL_TOOLS=1`) | `LLAMA_RESPONSES_ALL_TOOLS=1` | off | - | all | not on a card yet | upstream | in 50 + next |
| 0173 fold-system | system messages a template refuses, folded (`LLAMA_FOLD_SYSTEM=1\|auto`) | `LLAMA_FOLD_SYSTEM=1`, `LLAMA_FOLD_SYSTEM=auto` | off | - | all | not on a card yet | upstream | in 50 + next |
| 0174 tool-lock | forced valid tool calls (`LLAMA_TOOL_LOCK=1`) | `LLAMA_TOOL_LOCK=1` | off | - | all | not on a card yet | Lamplight | in 50 + next |
| 0175 live-guard | GUPPI's live part in the engine (`LLAMA_LIVE_GUARD=1`) | `LLAMA_LIVE_GUARD=1`, `LLAMA_LIVE_GUARD_RAMP=1`, `LLAMA_LIVE_GUARD_STEP_TILE`, `LLAMA_LIVE_GUARD_CHAT_STEP` | off | - | all | card (partly; note says some is unmeasured) | Lamplight | in 50 + next |
| 0180 upstream-server-grammar | three upstream fixes (on, lossless) | `--json-schema` | on | - | all | tests only (no card noted) | upstream #33373, #29497, #33404 | in 50 + next |
| 0181 upstream-jinja | six template fixes (on) | - | on | - | all | tests only (no card noted) | upstream #33319, #33370, #33336 | in 50 + next |
| 0184 upstream-tokenizer-gguf | case classes, faster splitting, GGUF zero bytes (on) | - | on | - | all | tests only (no card noted) | upstream #33403, #33164, #33355 | in 50 + next |
| 0219 reasoning-none | reasoning_effort "none" reaches templates that have it (`LLAMA_REASONING_NONE=1`) | `LLAMA_REASONING_NONE=1` | off | - | all | not on a card yet | upstream #32763 | in 50 + next |
| 0220 jinja-scope-chain | template scopes look up through their parents (on, lossless) | - | ? | - | all | tests only (no card noted) | upstream #32396 | in 50 + next |
| 0221 bpe-faster | faster BPE tokenizing (on, lossless) | - | on | - | all | tests only (no card noted) | upstream #30962, #32859 | in 50 + next |
| 0222 httplib-0.69 | cpp-httplib 0.66.0 -> 0.69.0 | - | on | - | all | tests only (no card noted) | upstream #32563, #33259, #33310 | in 50 + next |
| 0253 prompt-cache-disk | the prompt cache spills to disk (`LLAMA_CACHE_DISK`) | `LLAMA_CACHE_DISK=DIR[:GiB]`, `LLAMA_CACHE_DISK=...`, `--kv-disk`, `--cache-ram` | off | - | all | not on a card yet | FLYX | in 50 + next |
| 0268 session-keys | a slot per named session (`LLAMA_SESSION_KEY=1`), from FLYX | `LLAMA_SESSION_KEY=1` | off | - | all | card (partly; note says some is unmeasured) | FLYX | in 50 + next |
| 0269 queue-limits | bounded wait for a slot (`LLAMA_QUEUE_LIMIT`, `LLAMA_QUEUE_TIMEOUT_MS`), from FLYX | `LLAMA_QUEUE_LIMIT=N`, `LLAMA_QUEUE_TIMEOUT_MS=MS` | off | - | all | ? (note says nothing) | FLYX | in 50 + next |
| 0270 supersede | a retry ends the request it repeats (`LLAMA_SUPERSEDE=1`), from FLYX | `LLAMA_SUPERSEDE=1`, `LLAMA_SESSION_KEY=1` | off | - | all | ? (note says nothing) | FLYX | in 50 + next |
| 0271 grammar-check | backend sampling kept with a grammar, the host checks each word (`LLAMA_GRAMMAR_CHECK=1`), from FLYX | `LLAMA_GRAMMAR_CHECK=1`, `--backend-sampling` | off | - | all | not on a card yet | FLYX | in 50 + next |
| 0272 documents | PDF and Office documents in chat requests (`LLAMA_DOCUMENTS=1`), FLYX's readers | `LLAMA_DOCUMENTS=1` | off | - | all | ? (note says nothing) | FLYX | in 50 + next |
| 0287 guppi | GUPPI in the engine (on by default since 0324; `LLAMA_GUPPI=0` off) | `LLAMA_GUPPI=1`, `LLAMA_GUPPI_YARN=1`, `LLAMA_GUPPI_TURBO=1`, `LLAMA_GUPPI_KV_FLOOR=f16`, `LLAMA_GUPPI_MARGIN_MIB` +35 | off | - | all | card (partly; note says some is unmeasured) | Avalon, Nari | next only |
| 0296 qwen-tool-long-code | Qwen tool calls carry long code whole | `LLAMA_TOOL_ARG_LOOKAHEAD=0`, `LLAMA_TOOL_KEEP_TAIL=0` | on | - | all | not on a card yet | Lamplight | next only |
| 0297 tool-limits | how big a tool result and how long a reply a brain handles well (no engine change) | - | no engine change | - | all | card | Lamplight | next only |
| 0298 no-data-out | nothing goes out unless the owner asks (on) | `LAMPLIGHT_NET_REFRESH=1`, `LAMPLIGHT_REMOTE_MEDIA=1`, `LLAMA_USE_PREBUILT_UI`, `--mcp-servers-config`, `--ui-mcp-proxy` +2 | on | - | all | card (partly; note says some is unmeasured) | upstream | in 50 + next |
| 0303 health-loading | the health check says "starting" while the model loads (`LAMPLIGHT_HEALTH_LOADING`) | `LAMPLIGHT_HEALTH_LOADING=204`, `GET /health` | off | - | all | not on a card yet | Lamplight | in 50 + next |
| 0324 guppi-default-on | GUPPI (0287) is on by default (the owner, Dec 13: "turn him on, and get him fucking working!"; his rule since Dec 6: every dial set by... | `LLAMA_GUPPI=0`, `LLAMA_GUPPI_TURBO`, `LLAMA_GUPPI_YARN`, `LLAMA_GUPPI_RAM`, `LLAMA_GUPPI_GAME` +2 | off (Turbo only) | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0325 guppi-desktop-fixes | on with GUPPI (fixes from the first default-on desktop run, Dec 13, 5070 Ti, 31 GB RAM with ~17 GB free). (1) A whole brain with no room... | `LLAMA_MOE_REGISTER_RAM`, `LLAMA_GUPPI_RAM_FREE_MIB`, `LLAMA_GUPPI_TEST_STEP` | ? | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0335 guppi-vk-parity | GUPPI on Vulkan as on CUDA (the owner, Dec 17) | `LLAMA_GUPPI_HEAT_SLOW_C`, `LLAMA_GUPPI_HEAT_C`, `LLAMA_VK_SCRATCH_LOG=1`, `LLAMA_WARMUP_FULL_STEP=1`, `LLAMA_GUPPI_VK_WARM=0` +7 | off (its key turns it on) | - | Vulkan | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0341 guppi-static-exps | experts RAM can't hold stay on the card (Lightsmith, handoffs #77 card run) | `LLAMA_GUPPI_STATIC_EXPS=0`, `LLAMA_GUPPI_STATIC_EXPS_MIB=N`, `LLAMA_GUPPI_TEST_RAM_AVAIL_MIB`, `--n-cpu-moe` | off (its key turns it on) | - | all | not on a card yet | Lamplight | next only |
| 0350 guppi-drive | drive tier for a brain bigger than RAM plus card (off, LLAMA_GUPPI_DRIVE=1) | `LLAMA_GUPPI_DRIVE=1`, `LLAMA_MOE_DRIVE=1`, `LLAMA_MOE_RAM_CACHE_MIB`, `LLAMA_GUPPI_RAM_FREE_MIB` | off | - | all | not on a card yet | Lamplight | next only |
| 0353 guppi-mmproj | GUPPI leaves the picture reader its room (owner, Dec 20, for Muse Glimmer 1.5) | `LLAMA_GUPPI_MMPROJ=0`, `LLAMA_GUPPI_TEST_MMPROJ_MIB`, `--mmproj` | on request (route, request field or flag) | - | all | not on a card yet | Lamplight | next only |
| 0361 guppi-mmproj-ram | a dense brain that can't fit beside the picture reader sends it to RAM (Dec 20, Glimmer 1.5 card run) | `LLAMA_GUPPI_MMPROJ_RAM=0` | off (its key turns it on) | - | all | card | Lamplight | next only |
| 0362 guppi-threads | processor threads capped when the experts run on the card (on with GUPPI, LLAMA_GUPPI_THREADS) | `LLAMA_GUPPI_THREADS`, `--moe-cache-cpu-share` | on request (route, request field or flag) | - | all | card | Lamplight | next only |
| 0363 guppi-drive-default | drive tier on by default when the experts don't fit RAM (LLAMA_GUPPI_DRIVE=0 off) | `LLAMA_GUPPI_DRIVE=0` | on | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0371 guppi-in-graph | GUPPI loads the experts pinned and plans the cache inside the graph (LLAMA_GUPPI_PINNED, LLAMA_GUPPI_IN_GRAPH) | `LLAMA_GUPPI_RAM_FREE_MIB`, `LLAMA_MOE_CACHE_IN_GRAPH=1`, `LLAMA_GUPPI_PINNED=0`, `LLAMA_GUPPI_IN_GRAPH=0` | off (its key turns it on) | - | all | card | Lamplight | not in a commit (notes only) |
| 0372 guppi-load-stream | the drive tier brings the load stream with it (LLAMA_GUPPI_LOAD_STREAM) | `LLAMA_LOAD_STREAM=1`, `LLAMA_GUPPI_LOAD_STREAM=0`, `LLAMA_LOAD_STREAM` | off (its key turns it on) | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0373 guppi-vk-ring | GUPPI sends Vulkan's uploads from RAM through the host ring, read-ahead on its own thread (LLAMA_GUPPI_VK_RING) | `LLAMA_GUPPI_VK_RING=0`, `GGML_VK_UPLOAD_RING_MIB`, `LLAMA_MOE_CACHE_READ_AHEAD_THREAD`, `GGML_VK_UPLOAD_RING_MIB=256`, `LLAMA_MOE_CACHE_READ_AHEAD_THREAD=1` | off (its key turns it on) | - | Vulkan | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0381 guppi-static-exps-far | no expert layers kept on the card when RAM is far short (LLAMA_GUPPI_STATIC_EXPS_DRIVE) | `LLAMA_GUPPI_STATIC_EXPS_DRIVE=1`, `LLAMA_GUPPI_STATIC_EXPS_MIB` | off (its key turns it on) | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0386 guppi-ram-cache-live | the RAM cache gives RAM back and takes it again while running (LLAMA_GUPPI_RAM_CACHE_LIVE) | `LLAMA_GUPPI_RAM_CACHE_LIVE=0`, `LLAMA_MOE_RAM_CACHE_CHUNK_MIB`, `LLAMA_GUPPI_RAM_FREE_MIB`, `LLAMA_GUPPI_RAM_CACHE_STEP_MIB`, `LLAMA_GUPPI_RAM_CACHE_GROW_GAP_MIB` +1 | on | - | all | not on a card yet | Lamplight | next only |
| 0387 guppi-ram-trim-live | mapped expert pages go back under the free line, any brain (LLAMA_GUPPI_RAM_TRIM) | `LLAMA_GUPPI_RAM_TRIM=0`, `LLAMA_GUPPI_RAM_FREE_MIB`, `LLAMA_GUPPI_RAM_TRIM_EVERY_MS`, `LLAMA_GUPPI_RAM=1` | off (its key turns it on) | - | all | not on a card yet | Lamplight | next only |
| 0392 guppi-vk-driver-share | the spare held for the Vulkan driver goes back to the expert cache once its share is in | `LLAMA_GUPPI_VK_DRIVER_GIVE=0`, `LLAMA_GUPPI_VK_PINNED_SPARE_MIB`, `LLAMA_GUPPI_VK_DRIVER_SEEN_MIB`, `LLAMA_GUPPI_VK_DRIVER_MAX_MIB` | off (its key turns it on) | - | Vulkan | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0422 guppi-cuda-own-step-all | Mistral 5 Nano on CUDA reads too with its own step, no borrowed reading | `LLAMA_GUPPI_CUDA_BORROW=1`, `LLAMA_GUPPI_CUDA_OWN_STEP_ARCHS` | on | - | CUDA | card | Lamplight | next only |
| 0423 guppi-pin-live | pinned and registered experts give RAM back under GUPPI's free line, for any brain | `LLAMA_GUPPI_PIN_LIVE=1`, `LLAMA_PINNED_PIECES=1`, `LLAMA_GUPPI_RAM_FREE_MIB`, `LLAMA_GUPPI_RAM_CACHE_HOLD_MS`, `LLAMA_GUPPI_RAM_CACHE_GROW_GAP_MIB` | off | - | all | not on a card yet | Lamplight | next only |
| 0424 guppi-idx-slot-pools | GUPPI turns 0420 on with several slots | `LLAMA_GUPPI_IDX_SLOT_POOLS=0`, `LLAMA_IDX_SLOT_POOLS=1` | on | - | all | tests only (no card noted) | Lamplight | not in a commit (notes only) |
| 0425 guppi-cuda-own-step | Qwen 4 on CUDA reads with its own step, no borrowed reading | `LLAMA_GUPPI_CUDA_BORROW=1`, `LLAMA_MOE_CACHE_BORROW=0`, `LLAMA_MOE_CACHE_BORROW`, `LLAMA_GUPPI_TEST_BACKEND=CUDA` | on | - | CUDA | card | Lamplight | next only |
| 0427 guppi-slot-chat-floor | several chats share one chat memory (-kvu) with the one-chat floor | `LLAMA_GUPPI_SLOT_UNIFIED=0`, `LLAMA_GUPPI_SLOT_CHAT_FLOOR=0`, `LLAMA_GUPPI_SLOT_CHAT_FLOOR`, `LLAMA_GUPPI_CHAT_FLOOR`, `LLAMA_GUPPI_SHELF=1` +1 | on | - | all | card | upstream | next only |
| 0463 upstream-server-fixes | server and chat fixes from newer llama.cpp | - | on | - | all | tests only (no card noted) | upstream #33777, #30367, #30997 | next only |
| 0476 guppi-vk-whole-spare | on Vulkan, a whole-card plan keeps room for the driver's share (on with GUPPI) | `LLAMA_GUPPI_VK_WHOLE_SPARE_MIB` | off (its key turns it on) | - | Vulkan | not on a card yet | Lamplight | next only |
| 0486 guppi-tensor-split | GUPPI plans split mode tensor card by card, and counts DFlash guessers (on, fixes) | `GGML_ASSERT`, `LLAMA_GUPPI=0`, `--split-mode`, `--fit` | on | - | all | card | Lamplight | not in a commit (notes only) |
| 0496 guppi-pin-cap | GUPPI plans for the driver's pinned-memory cap (half of the RAM on Windows) | `LLAMA_GUPPI_TEST_PIN_CAP_MIB` | ? | - | all | card | Lamplight | next only |
| 0506 guppi-mask-swa | GUPPI keeps the mask table for brains with a sliding window (on with GUPPI) | `LLAMA_GUPPI_MASK_POS_SWA=1`, `LLAMA_KQ_MASK_POS` | off (its key turns it on) | - | all | card | Lamplight | next only |
| 0509 guppi-own-step-hy4 | on by default; LLAMA_GUPPI_CUDA_BORROW=1 borrows again. Hy4.1 flash joins 0422's list: on a CUDA card with the experts in RAM it reads... | `LLAMA_GUPPI_CUDA_BORROW=1` | on | - | all | card | Lamplight | not in a commit (notes only) |
| 0518 guppi-vk-pin-cap | GUPPI counts the pinning cap on Vulkan too | `LLAMA_GUPPI_VK_PIN_CAP=0` | off (its key turns it on) | - | Vulkan | tests only (no card noted) | Lamplight | next only |
| 0520 guppi-vk-tight | Vulkan off coopmat2 with a small spare when RAM is short of the experts | `LLAMA_GUPPI_VK_TIGHT=0`, `GGML_VK_DISABLE_COOPMAT2=1`, `GGML_VK_DISABLE_COOPMAT2`, `LLAMA_GUPPI_VK_PINNED_SPARE_MIB` | off (its key turns it on) | - | Vulkan | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0525 guppi-split-files | GUPPI reads every file of a split brain | `LLAMA_GUPPI_SPLIT_FILES=0` | off (its key turns it on) | - | all | ? (note says nothing) | Lamplight | next only |
| 0526 guppi-guesser-home | a guesser's experts go to RAM when the card is short | `LLAMA_GUPPI_GUESSER_HOME=0`, `LLAMA_GUPPI_SCRATCH_LEND_ARCHS=deepseek41`, `LLAMA_MOE_CACHE_BORROW=0` | off (its key turns it on) | - | all | not on a card yet | Lamplight | next only |
| 0528 guppi-focus | GUPPI turns 0527 on, Turbo only | `LLAMA_GUPPI_FOCUS=1`, `LLAMA_GUPPI_TURBO=1`, `LLAMA_MOE_FOCUS=1` | off | - | all | not on a card yet | Lamplight | next only |
| 0530 guppi-check-until-fits | the plan's real check goes on until the chat fits | `LLAMA_GUPPI_CHECK_ALL=0` | off (its key turns it on) | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0532 guppi-focus-on | on with Turbo on CUDA cards (LLAMA_GUPPI_FOCUS=0 off; Turbo itself is off unless asked for). When the drive tier is in use, GUPPI turns... | `LLAMA_GUPPI_FOCUS=0`, `LLAMA_GUPPI_FOCUS=1` | off | - | all | tests only (no card noted) | Lamplight | next only |
| 0535 guppi-vk-fill-async | GUPPI turns 0534 on (GGML_VK_MOE_FILL_ASYNC=1) on Vulkan whenever it turns on the expert plan inside the graph (0366); numbers in 0534.... | `GGML_VK_MOE_FILL_ASYNC=1`, `LLAMA_GUPPI_VK_FILL_ASYNC=0` | on | - | Vulkan | tests only (no card noted) | Lamplight | next only |
| 0537 guppi-guesser-share | no guesser file when most experts can't be on the card | `LLAMA_GUPPI_GUESSER_RAM_SHARE=0`, `LLAMA_GUPPI_GUESSER_RAM_SHARE` | off (its key turns it on) | - | all | ? (note says nothing) | Lamplight | next only |
| 0541 guppi-focus-vulkan | on with Turbo on Vulkan cards too (LLAMA_GUPPI_FOCUS=0 off), as 0532 on CUDA. Card run (npc focus4, Dec 25, the same test as focus3 on... | `LLAMA_GUPPI_FOCUS=0` | off (its key turns it on) | - | Vulkan | card | Lamplight | next only |
| 0610 guppi-standin | GUPPI turns 0608 on with Turbo and expert focus | `LLAMA_GUPPI_STANDIN=1` | off | - | all | not on a card yet | Lamplight | next only |
| 0612 guppi-standin-alone | with 0610, stand-ins take the place of expert focus's stops; 0608's limit is 0.5% | `LLAMA_GUPPI_STANDIN=1` | off (with 0610) | - | all | not on a card yet | Lamplight | next only |
| 0614 guppi-grow-turbo | with Turbo too the chat starts small and grows into the expert cache; a chat can grow beside the drive tier and the RAM cache | `LLAMA_GUPPI_GROW_TURBO=0` | on with GUPPI and Turbo | - | CUDA, Vulkan | card | Lamplight | next only |
| 0547 guppi-drive-cpu-share | no processor share of the misses beside the drive tier | `LLAMA_GUPPI_DRIVE_CPU_SHARE=1`, `--moe-cache-cpu-share` | on request (route, request field or flag) | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0557 guppi-repeat | on by GUPPI since 0559. GUPPI puts the repeat guesser (0556) beside Qwen 4's MTP head, and lets the delta-net memory go back by replay... | `LLAMA_RS_REPLAY=1` | off (its key turns it on) | - | all | ? (note says nothing) | Lamplight | next only |
| 0559 guppi-repeat-on | on with GUPPI for Qwen 4 when MTP guesses; LLAMA_GUPPI_REPEAT=0 turns the repeat guesser off. Card-tested on the 5070 Ti with Qwen 4 35B... | `LLAMA_GUPPI_REPEAT=0` | off (its key turns it on) | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0566 release-lab-tools | the downloads carry llama-imatrix and llama-act-dump | - | ? | - | all | ? (note says nothing) | Lamplight | next only |
| 0567 guppi-lean-guesser | a DFlash guesser takes less of the card (`LLAMA_GUPPI_GUESSER_LEAN=0` off) | `LLAMA_GUPPI_GUESSER_LEAN=0`, `LLAMA_GUPPI_STEP_CHAT_MIN`, `LLAMA_GUPPI_ROUNDS_SPARE_MIB`, `--spec-draft-n-ubatch` | on request (route, request field or flag) | - | all | card | Lamplight | next only |
| 0571 guppi-vk-home | GUPPI turns 0572 on (GGML_VK_HOME_CHECK=1) on Vulkan, since 0591 only for brains with experts (LLAMA_GUPPI_VK_HOME=0 off, a hand-set key... | `GGML_VK_HOME_CHECK=1`, `LLAMA_GUPPI_VK_HOME=0` | on | - | Vulkan | card | Lamplight | next only |
| 0575 guppi-repeat-ram | on with GUPPI. The plan counts the repeat guesser's RAM (0559): 512 MiB comes off the free RAM before the experts and the chat are placed,... | `LLAMA_GUPPI_REPEAT_RAM_MIB` | ? | - | all | card | Lamplight | next only |
| 0576 guppi-chats-line | saved chats keep GUPPI's free RAM (on with GUPPI) | `LLAMA_GUPPI_CHATS_LINE=0`, `LLAMA_GUPPI_RAM_FREE_MIB`, `LLAMA_CACHE_DISK`, `--cache-ram` | on request (route, request field or flag) | - | all | card | upstream | next only |
| 0577 guppi-repeat-asked | on with GUPPI, a fix. --spec-type draft-mtp set by hand (or LLAMA_ARG_SPEC_TYPE) kept GUPPI from adding the repeat guesser (0559), because... | `LLAMA_ARG_SPEC_TYPE`, `--spec-type`, `--spec-draft-n-max` | on request (route, request field or flag) | - | all | not on a card yet | Lamplight | not in a commit (notes only) |
| 0587 guppi-vk-q8 | on with GUPPI on Vulkan, on one card, for brains with experts and for dense brains without a guesser (0555 decides for the others);... | `LLAMA_GUPPI_VK_Q8=0`, `GGML_VK_ROUNDS_Q8` | off (its key turns it on) | - | Vulkan | tests only (no card noted) | Lamplight | next only |
| 0588 guppi-prompt-skip | on with GUPPI for a DFlash guesser on a card, CUDA and Vulkan; LLAMA_GUPPI_PROMPT_SKIP=0 turns it off, a hand-set LLAMA_SPEC_PROMPT_SKIP... | `LLAMA_GUPPI_PROMPT_SKIP=0`, `LLAMA_SPEC_PROMPT_SKIP` | off (its key turns it on) | - | all | tests only (no card noted) | Lamplight | next only |
| 0592 guppi-vk-guesser-room | on with GUPPI for a dense brain with a DFlash guesser on one Vulkan card (LLAMA_GUPPI_VK_GUESSER_ROOM=0 off, back to 0591). Such a brain... | `LLAMA_GUPPI_VK_GUESSER_ROOM=0`, `LLAMA_GUPPI_VK_HOME`, `LLAMA_GUPPI_VK_WHOLE_SPARE_MIB` | off (its key turns it on) | - | Vulkan | card | Lamplight | next only |
| 0593 guppi-vk-guesser-out | off; LLAMA_GUPPI_VK_GUESSER=0 leaves a DFlash guesser out beside a dense brain on Vulkan, so the plan and the speed are those of the brain... | `LLAMA_GUPPI_VK_GUESSER=0` | off (its key turns it on) | - | Vulkan | tests only (no card noted) | Lamplight | next only |
| 0594 guppi-drive-trim | 0574 and the uncut small pieces on by themselves | `LLAMA_GUPPI_DRIVE_TRIM=0`, `LLAMA_CKPT_MIN_PIECE=64`, `GGML_MOE_OFFLOAD_MIN_BATCH` | off (its key turns it on) | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0615 cvec-nano-dory | control vectors and the refusal dial on Mistral 5 Nano and Dory 2 | `--refusal-dial`, `--live-control-vector`, `--control-vector` | off | - | all | npc (5070 Ti, CUDA and Vulkan): the real Nano, tiny Dory 2 | Lamplight | next only |
| 0616 cvec-refuse | a model type that can't use a control vector or the dial answers a clear error; the dial lists only places the model has | - | on (a fix) | - | all | tests only (no card noted) | Lamplight | next only |
| 0617 cvector-pairs | `llama-cvector-generator` stops when its two lists differ in length | - | on (a fix) | - | all | tests only (no card noted) | Lamplight | next only |
| 0603 guppi-lora-card | on with GUPPI when the expert cache is planned, no misses go to the processor, and a LoRA is named at start or --live-lora is given;... | `LLAMA_GUPPI_LORA_CARD=0`, `--live-lora` | on request (route, request field or flag) | - | all | tests only (no card noted) | Lamplight | next only |
| 0606 guppi-lookahead | on for Mistral Nano 5 on CUDA with one chat or the server's own four slots (LLAMA_GUPPI_LOOKAHEAD=0 off, =M another number a layer;... | `LLAMA_GUPPI_LOOKAHEAD=0`, `LLAMA_GUPPI_LOOKAHEAD_ARCHS`, `LLAMA_MOE_LOOKAHEAD=5`, `LLAMA_MOE_LOOKAHEAD` | off (its key turns it on) | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0623 guppi-embd-map | OFF by default; with LLAMA_GUPPI_EMBD_MAP=1, GUPPI sets LLAMA_EMBD_MAP=1 when RAM is tight (tight = free RAM less the pinned experts, the... | `LLAMA_GUPPI_EMBD_MAP=1`, `LLAMA_EMBD_MAP=1`, `LLAMA_GUPPI_RAM_RUN_MIB` | off | - | all | card | Lamplight | next only |
| 0626 input-sums-tool | `llama-input-sums` writes those sums for a text (lab only) | `--sums-layers`, `--sums-match`, `--sums-mib`, `--sums-half`, `--sums-ram` | off (lab only) | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0632 guppi-guess-limit | the server times its own guessing limit (`LLAMA_GUPPI_GUESS=1`, off unless set) | `LLAMA_GUPPI_GUESS=1`, `--spec-draft-n-max`, `POST /context` | off | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0633 guppi-prompt-reuse | llama.cpp's prompt reuse, turned on by GUPPI (`LLAMA_GUPPI_REUSE=0` off) | `LLAMA_GUPPI_REUSE=0`, `--cache-reuse` | on request (route, request field or flag) | - | all | tests only (no card noted) | Lamplight | next only |
| 0635 guppi-grow | GUPPI plans the biggest chat the card can grow to (`LLAMA_GUPPI_GROW`, on by itself on CUDA and Vulkan) | `LLAMA_GUPPI_GROW=1`, `LLAMA_GUPPI_GROW_CACHE_MIB`, `LLAMA_KV_GROW` | off | - | all | tests only (no card noted) | Lamplight | next only |
| 0638 guppi-grow-on | the growing chat is GUPPI's plan on CUDA (`LLAMA_GUPPI_GROW=0` off) | `LLAMA_GUPPI_GROW=0` | off (its key turns it on) | - | all | tests only (no card noted) | Lamplight | next only |
| 0640 guppi-grow-vk | the growing chat is GUPPI's plan on Vulkan too (`LLAMA_GUPPI_GROW=0` off) | `LLAMA_GUPPI_GROW=0` | on with GUPPI | - | Vulkan | card (Vulkan) | Lamplight | next only |
| 0648 guppi-static-exps-cards | with several cards the experts kept are spread over all of them (`LLAMA_GUPPI_STATIC_EXPS_SPREAD=0` off) | `LLAMA_GUPPI_STATIC_EXPS_SPREAD=0` | off (its key turns it on) | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0650 guppi-vk-guesser-true-free | on with GUPPI for the brains of 0592 (LLAMA_GUPPI_TRUE_FREE=0 or LLAMA_GUPPI_VK_GUESSER_ROOM=0 off): the plan counts what other programs... | `LLAMA_GUPPI_TRUE_FREE=0`, `LLAMA_GUPPI_VK_GUESSER_ROOM=0` | off (its key turns it on) | - | Vulkan | card | Lamplight | next only |
| 0651 guppi-vk-guesser-tight | on with GUPPI, same brains: if less than 32768 tokens of chat fit beside the guesser (LLAMA_GUPPI_VK_GUESSER_CHAT_MIN), GUPPI leaves the... | `LLAMA_GUPPI_VK_GUESSER_CHAT_MIN`, `LLAMA_GUPPI_TRUE_FREE=1`, `LLAMA_GUPPI_VK_GUESSER=1` | off (its key turns it on) | - | Vulkan | tests only (no card noted) | Lamplight | next only |
| 0652 guppi-vk-dense-others | on with GUPPI for every other dense brain on one Vulkan card (LLAMA_GUPPI_TRUE_FREE=0 off): the plan counts what other programs hold on... | `LLAMA_GUPPI_TRUE_FREE=0`, `LLAMA_GUPPI_VK_WHOLE_SPARE_MIB` | off (its key turns it on) | - | Vulkan | card (partly; note says some is unmeasured) | Lamplight | next only |

## Kernels and backends (CUDA, Vulkan, CPU)

| Patch | What it adds over llama.cpp | Turn on | Default | GUPPI sets | Backend | Tested | From | Where |
|---|---|---|---|---|---|---|---|---|
| 0068 cuda-wddm-budget | on Windows, plan card memory by WDDM's budget | `GGML_CUDA_WDDM_BUDGET=1` | off | - | CUDA | ? (note says nothing) | Avalon | in 50 + next |
| 0100 upstream-fixes | bug fixes from newer upstream llama.cpp | - | on | - | all | tests only (no card noted) | upstream #31913, #32505, #31617 | in 50 + next |
| 0101 upstream-cuda-speed | CUDA speed-ups from newer upstream llama.cpp | `GGML_CUDA_FUSION_OFF=normmul` | off | - | CUDA | not on a card yet | upstream #32065, #32566, #32454 | in 50 + next |
| 0102 vulkan-upstream-speed | four upstream Vulkan speed-ups | `GGML_VK_DISABLE_GDN_CHUNKED=1` | on | - | Vulkan | card (partly; note says some is unmeasured) | upstream #31323, #31990, #30207 | in 50 + next |
| 0103 vulkan-amd-windows-fa-fixes | two upstream fixes for AMD's Windows driver | - | on | - | Vulkan | card | upstream #32415, #32466 | in 50 + next |
| 0126 upstream-fixes-2 | more bug fixes from newer upstream llama.cpp (to b12779) | - | on | - | all | tests only (no card noted) | upstream #32965, #33044, #32854 | in 50 + next |
| 0127 upstream-speed-2 | lossless speed-ups from newer upstream llama.cpp (to b12779) | - | on | - | all | card | upstream #29557, #32023, #32514 | in 50 + next |
| 0128 cuda-fuse-mrope | the bigger upstream picks (to b12779), most behind keys | `GGML_CUDA_FUSE_MROPE=1` | off | - | CUDA | tests only (no card noted) | upstream #32500 | in 50 + next |
| 0131 vulkan-mixed-dot | the Vulkan mixed-sign integer dot (`GGML_VK_MIXED_DOT=1`) | `GGML_VK_MIXED_DOT=1` | off | - | Vulkan | card | upstream #31045 | in 50 + next |
| 0133 cuda-async-inputs | CUDA copies its inputs without waiting (`GGML_CUDA_ASYNC_INPUTS=1`) | `GGML_CUDA_ASYNC_INPUTS=1` | off | - | CUDA | card: no gain (27B sweep) | upstream #30685 | in 50 + next |
| 0135 vulkan-lamplight | Lamplight's own features on Vulkan cards | `LLAMA_RS_REPLAY=1` | off (its key turns it on) | - | Vulkan | card (partly; note says some is unmeasured) | Lamplight | in 50 + next |
| 0182 upstream-cuda-fixes | six CUDA fixes (on, lossless) | - | on | - | CUDA | tests only (no card noted) | upstream #33136, #33162, #33140 | in 50 + next |
| 0188 cuda-f16-rows | only the listed rows converted to F16 (on) | - | on | - | CUDA | card (partly; note says some is unmeasured) | upstream #33427 | in 50 + next |
| 0197 alloc-plan | the compute buffer placed offline (`GGML_ALLOC_PLAN=1`) | `GGML_ALLOC_PLAN=1` | off | - | all | card: no gain (27B sweep) | upstream, Avalon | in 50 + next |
| 0203 vulkan-upstream-fixes | three upstream Vulkan fixes (on) | - | on | - | Vulkan | card (partly; note says some is unmeasured) | upstream #33232, #32876, #32957 | in 50 + next |
| 0204 vulkan-upstream-speed-2 | three upstream Vulkan speed-ups (on) | - | on | - | Vulkan | card (partly; note says some is unmeasured) | upstream #32097, #32528, #33197 | in 50 + next |
| 0205 vulkan-fa-qtok-fold | several query tokens in one flash-attention row tile (`GGML_VK_FA_QTOK_FOLD=1`) | `GGML_VK_FA_QTOK_FOLD=1`, `GGML_VK_FA_QTOK_FOLD_DISABLE` | off | - | Vulkan | card (partly; note says some is unmeasured) | upstream #30190, #32898, #33063 | in 50 + next |
| 0215 mmq-few-nvfp4 | few-row MMQ for NVFP4 (upstream #32610) | `GGML_CUDA_MMQ_FEW_NVFP4=1`, `GGML_CUDA_MMQ_PREC=q4` | off | - | CUDA | card (partly; note says some is unmeasured) | upstream #32610, #28898, #32533 | in 50 + next |
| 0233 flyx-stage-once | one 8-bit staging per shared input (`GGML_CUDA_FLYX_STAGE_ONCE=1`) | `GGML_CUDA_FLYX_STAGE_ONCE=1`, `GGML_CUDA_FLYX_ROUNDS=1` | off | - | CUDA | card (partly; note says some is unmeasured) | FLYX | in 50 + next |
| 0234 flyx-norm-q8 | residual add + RMS norm + 8-bit staging in one kernel (`GGML_CUDA_FLYX_NORM_Q8=1`) | `GGML_CUDA_FLYX_NORM_Q8=1` | off | - | CUDA | card (partly; note says some is unmeasured) | FLYX | in 50 + next |
| 0242 vk-round-rows | rounds of up to 16 rows on Vulkan's matrix-vector kernels (`GGML_VK_ROUND_ROWS=N`) | `GGML_VK_ROUND_ROWS=N` | off | - | Vulkan | card (partly; note says some is unmeasured) | upstream, FLYX | in 50 + next |
| 0244 vk-tuning-tables | per-card Vulkan tuning tables (`GGML_VK_TUNING=<file>`) | `GGML_VK_TUNING=<file>` | off | - | Vulkan | card (partly; note says some is unmeasured) | FLYX | in 50 + next |
| 0279 head-out-of-flyx | the output head stays out of CUDA's FLYX buffer type | `GGML_CUDA_FLYX_ROUNDS=1`, `LLAMA_DRAFT_HEAD=full`, `LLAMA_SPEC_WIDTH=auto`, `LLAMA_RS_REPLAY=1`, `--backend-sampling` +1 | off (its key turns it on) | - | CUDA | card | FLYX | in 50 + next |
| 0283 flyx-glu-q8 | SWIGLU and the next FLYX round's 8-bit staging in one kernel (`GGML_CUDA_FLYX_GLU_Q8=1`) | `GGML_CUDA_FLYX_GLU_Q8=1` | off | - | CUDA | card: merges fire, no gain (parked) | FLYX | in 50 + next |
| 0300 cuda-arange-check | CUDA's support check of ARANGE reads no source (on, a fix) | `LLAMA_RS_REPLAY=1`, `LLAMA_TEST_N_RS_SEQ=N`, `--fit` | on | - | CUDA | card | Lamplight | in 50 + next |
| 0339 vk-upload-ring | Vulkan uploads from RAM without a wait per piece (Models, handoffs #76) | `GGML_VK_UPLOAD_RING_MIB=N`, `LLAMA_MOE_PINNED_UPLOAD_VK=1`, `LLAMA_MOE_PINNED_UPLOAD=1`, `LLAMA_GUPPI_VK_PINNED=0`, `GGML_VK_PERF_LOGGER` +2 | off | - | Vulkan | card | upstream | next only |
| 0354 vk-perf-ring | Vulkan's op timer runs next to the pinned ring (GGML_VK_PERF_LOGGER, debug only) | `GGML_VK_PERF_LOGGER` | off | - | Vulkan | not on a card yet | upstream | next only |
| 0355 vk-scratch-presize | Vulkan scratch buffers sized up front (GGML_VK_PREALLOC_*_MIB, diagnosis, off) | `GGML_VK_PREALLOC_X_MIB`, `GGML_VK_PREALLOC_Y_MIB`, `GGML_VK_PREALLOC_SPLIT_K_MIB` | off | - | Vulkan | not on a card yet | Lamplight | next only |
| 0359 linux-cuda-12 | the Linux CUDA backend matches the official Ubuntu CUDA build Bob installs (Bob, handoffs #92) | - | on | - | CUDA | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0368 vk-range-check | Vulkan descriptors checked against their buffer (GGML_VK_RANGE_CHECK, diagnosis, off) | `GGML_VK_RANGE_CHECK=1`, `LLAMA_GUPPI_VK_LEND=1`, `GGML_VK_SERIALIZE_SUBMISSIONS` | off | - | Vulkan | not on a card yet | upstream | next only |
| 0369 vk-range-check-dispatch | every Vulkan dispatch binding checked (GGML_VK_RANGE_CHECK, diagnosis, off) | `GGML_VK_RANGE_CHECK=1`, `LLAMA_MOE_CACHE_BORROW_ALL_GROUPS=0` | off | - | Vulkan | not on a card yet | Lamplight | next only |
| 0401 linattn-back-cuda | the same on CUDA | - | ? | - | CUDA | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0402 linattn-back-vulkan | the same on Vulkan | - | ? | - | Vulkan | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0405 fa-back-check | flash attention gradients against the non-flash path and PyTorch | - | ? | - | all | card | Lamplight | next only |
| 0417 gdn-fuse | a delta-net layer's conv state and inputs in the kernels that read them, CUDA (GGML_CUDA_GDN_FUSE=0 off) | `GGML_CUDA_GDN_FUSE=0` | on | - | all | card | upstream #33868, #34076, #34386 | next only |
| 0418 vk-gdn-fuse | the same on Vulkan (GGML_VK_GDN_FUSE=0 off) | `GGML_VK_GDN_FUSE=0`, `LLAMA_GUPPI_STEP_SHARE` | on | - | Vulkan | card | Lamplight | next only |
| 0419 vk-gdn-slots-cm | long steps with rollback slots on the chunked delta-net kernel (GGML_VK_GDN_SLOTS_CM=1) | `GGML_VK_GDN_SLOTS_CM=1` | off | - | Vulkan | card | Lamplight | next only |
| 0430 hc-gate-fuse | sigmoid and scale inside the hyper-connection kernel when the input scale is shared (off unless GGML_CUDA_HC_GATE_FUSE=1, GGML_VK_HC_GATE_FUSE=1) | `GGML_CUDA_HC_GATE_FUSE=1`, `GGML_VK_HC_GATE_FUSE=1` | off | - | all | card | upstream #33707, #33710 | next only |
| 0431 vk-top-k-mask | Qwen 4's selection mask in one Vulkan kernel (GGML_VK_TOP_K_MASK=0 off) | `GGML_VK_TOP_K_MASK=0` | on | - | Vulkan | card | Lamplight | next only |
| 0432 vk-graph-replay | a graph that repeats submits its recorded commands again (GGML_VK_GRAPH_REPLAY=1) | `GGML_VK_GRAPH_REPLAY=1`, `GGML_VK_PERF_LOGGER` | off | - | Vulkan | card | upstream #34011 | next only |
| 0441 vk-short-rows | off unless GGML_VK_SHORT_ROWS=1. A row lookup on Vulkan ran 512 threads along one row, so short rows (the sparse attention's 128-wide... | `GGML_VK_SHORT_ROWS=1` | off | - | Vulkan | card | upstream #34419 | next only |
| 0442 vk-topk-regs | off unless GGML_VK_TOPK_REGS=1. The Vulkan kernel that picks a word's experts looped up to a count that the driver only knew at run time... | `GGML_VK_TOPK_REGS=1` | off | - | Vulkan | card | upstream #33170 | next only |
| 0445 vk-fa-rows | Vulkan flash attention over row lists (GGML_VK_FA_ROWS=1) | `GGML_VK_FA_ROWS=1` | off | - | Vulkan | card | upstream #33172 | next only |
| 0446 vk-top-k-rows | the lists made on the card, and faster tiles over them | `LLAMA_QSA_ROWS=1`, `GGML_VK_FA_ROWS=1`, `GGML_VK_FA_QTOK_FOLD_DISABLE=1` | off (its key turns it on) | - | Vulkan | card | upstream #34421 | next only |
| 0450 vk-topk-ballot | top-k search counts its ranges with subgroup ballots (GGML_VK_TOPK_BALLOT=1, off) | `GGML_VK_TOPK_BALLOT=1` | off | - | Vulkan | card | Lamplight | next only |
| 0461 upstream-cuda-fixes | CUDA fixes from newer llama.cpp | - | on | - | CUDA | tests only (no card noted) | upstream #34163, #35567, #35572 | next only |
| 0462 upstream-vulkan-fixes | Vulkan fixes from newer llama.cpp | - | on | - | Vulkan | tests only (no card noted) | upstream #32725, #32727, #34489 | next only |
| 0464 upstream-host-fixes | planner and scheduler fixes from newer llama.cpp | - | on | - | all | card | upstream #30523, #34898, #33716 | next only |
| 0467 vk-gdn-cm2-v2 | llama.cpp's newer delta-net shader for RTX cards | `GGML_VK_GDN_CM2_V2=1` | off | - | Vulkan | card | upstream #32860 | not in a commit (notes only) |
| 0475 share-work-vulkan | GUPPI turns 0466 on for Qwen 4 with MTP on Vulkan | `LLAMA_GUPPI_SHARE_WORK=0` | off (its key turns it on) | - | Vulkan | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0504 cuda-top-k-ties | a top-k of one or two rows is the same run to run on CUDA | `GGML_CUDA_TOP_K_CUB=1` | on | - | CUDA | card | Lamplight | next only |
| 0508 release-cuda-note | release notes say which CUDA each download needs | - | no engine change | - | CUDA | tests only (no card noted) | Lamplight | next only |
| 0517 vk-host-not-device | pinned host memory never lands on the card's own memory | `GGML_VK_HOST_DEVICE_LOCAL=1` | on | - | Vulkan | card | Lamplight | next only |
| 0519 vk-fa-no-cm2 | a lab key that keeps flash attention off coopmat2 | `GGML_VK_FA_NO_COOPMAT2=1` | off | - | Vulkan | card | Lamplight | next only |
| 0522 sched-names-node | the scheduler names the step no backend can run | `GGML_ASSERT` | off (its key turns it on) | - | all | ? (note says nothing) | Lamplight | next only |
| 0553 vk-exact-8bit | 0243 for 8-bit activations and the norm fusion (`GGML_VK_EXACT_ROUNDS=1`) | `GGML_VK_EXACT_ROUNDS=1`, `GGML_VK_WIDE_ROWS`, `GGML_VK_SLOW_INT_DOT=1`, `GGML_VK_FORCE_MMVQ=1` | off (its key turns it on) | - | Vulkan | card | Lamplight | next only |
| 0569 vk-keep-home | tell the Vulkan driver what to keep on the card (`GGML_VK_KEEP_HOME=1`) | `GGML_VK_KEEP_HOME=1`, `GGML_VK_MEM_TRACE=1` | off | - | Vulkan | card | Lamplight | next only |
| 0572 vk-home-check | is a new card buffer really on the card (`GGML_VK_HOME_CHECK=1`) | `GGML_VK_HOME_CHECK=1`, `GGML_VK_HOME_CHECK_MIB`, `GGML_VK_SUBALLOCATION_BLOCK_SIZE`, `GGML_VK_HOME_CHECK_TEST=<n>` | off (its key turns it on) | - | Vulkan | card | Lamplight | next only |
| 0581 vk-grid-q8 | 8-bit activations for IQ4_NL and for IQ2, IQ3 and IQ4_NL experts (`GGML_VK_ROUNDS_Q8=1`) | `GGML_VK_ROUNDS_Q8=1` | off | - | Vulkan | card | upstream #34121 | next only |
| 0585 vk-gdn-one-sum | one reduction a token in the delta net (`GGML_VK_GDN_ONE_SUM=1`) | `GGML_VK_GDN_ONE_SUM=1` | off | - | Vulkan | card | upstream #35618 | next only |
| 0600 vk-lora-tail | on (GGML_VK_LORA_TAIL=0 turns it off). 0599 for Vulkan: a LoRA's second product, its strength, the mask for own picks (0326) and the add... | `GGML_VK_LORA_TAIL=0` | on | - | Vulkan | card | Lamplight | next only |
| 0639 vk-trim | Vulkan lets go of its scratch before the chat memory changes its size | - | ? | - | Vulkan | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0653 cuda-runtime-download | NVIDIA's CUDA runtime as a download of its own on each release | - | no engine change | - | CUDA | ? (note says nothing) | Lamplight | next only |

## Loading, RAM and power

| Patch | What it adds over llama.cpp | Turn on | Default | GUPPI sets | Backend | Tested | From | Where |
|---|---|---|---|---|---|---|---|---|
| 0030 table-window | big lookup tables read unbuffered, in a window of their own | `LLAMA_TABLE_DIRECT=1`, `LLAMA_TABLE_DIRECT_MIB` | off (its key turns it on) | - | all | ? (note says nothing) | Strata | in 50 + next |
| 0140 power-throttling-off | Windows doesn't slow the engine (after PolyStrata) | `LLAMA_POWER_THROTTLING_OFF=1` | off | - | all | not on a card yet | upstream, Strata | in 50 + next |
| 0141 page-warm | the brain file's pages read once after load (after PolyStrata) | `LLAMA_PAGE_WARM=1`, `LLAMA_MOE_DRIVE`, `LLAMA_MOE_RAM_FLOOR_MIB`, `--load-mode`, `--no-mmap` | off | - | all | tests only (no card noted) | upstream, Strata | in 50 + next |
| 0193 reserve-at-load | graph reservations made at server start (`LLAMA_RESERVE_AT_LOAD=1`) | `LLAMA_RESERVE_AT_LOAD=1` | off | - | all | card (partly; note says some is unmeasured) | Avalon | in 50 + next |
| 0200 load-stream | card weights read past the mapping (`LLAMA_LOAD_STREAM=1`) | `LLAMA_LOAD_STREAM=1`, `LLAMA_LOAD_MEM_REPORT=1`, `--load-mode`, `--check-tensors` | off | - | all | card (partly; note says some is unmeasured) | ik_llama | in 50 + next |
| 0201 ram-trim | mapped weight pages given back live (POST /context `trim_ram`) | `LLAMA_EXPERT_WARM_MIB`, `LLAMA_EXPERT_WARM_HEADROOM_MIB`, `--mlock` | on request (route, request field or flag) | - | all | card (partly; note says some is unmeasured) | Strata | not in a commit (notes only) |
| 0278 cache-ram-live | the RAM cache of chats sized live (POST /context `cache_ram_mib`) | `--cache-ram` | off | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0299 grow-load | a brain loaded while it downloads (`LLAMA_LOAD_GROW=1`) | `LLAMA_LOAD_GROW=1`, `LLAMA_MOE_CACHE_CPU_READ` | off | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0376 ram-cache-fit | the drive tier's RAM cache fits the RAM free after the load; the memory report shows in the server log | `LLAMA_MOE_RAM_CACHE_MIB`, `LLAMA_MOE_RAM_CACHE_KEEP_MIB`, `LLAMA_LOAD_MEM_REPORT=1`, `LLAMA_MOE_RAM_CACHE_TEST_AVAIL_MIB`, `LLAMA_GUPPI=0` | off (its key turns it on) | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0384 ram-cache-keep-8g | the RAM cache keeps 8 GB free after the load (LLAMA_MOE_RAM_CACHE_KEEP_MIB) | `LLAMA_MOE_RAM_CACHE_KEEP_MIB` | off (its key turns it on) | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0390 ram-cache-keep-4g | the RAM cache keeps 4 GB free after the load again (LLAMA_MOE_RAM_CACHE_KEEP_MIB) | `LLAMA_MOE_RAM_CACHE_KEEP_MIB` | off (its key turns it on) | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0393 ram-cache-pressure | the RAM cache gives RAM back by itself mid-step (LLAMA_MOE_RAM_CACHE_FREE_MIB) | `LLAMA_GUPPI_RAM_CACHE_LIVE=0`, `LLAMA_MOE_RAM_CACHE_FREE_MIB`, `LLAMA_GUPPI_RAM_FREE_MIB`, `LLAMA_GUPPI_RAM_CACHE_HOLD_MS`, `LLAMA_MOE_RAM_CACHE_FREE_TEST_AVAIL_MIB` | on | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0394 ram-cache-pressure-log | 0393's report line once per give-back | - | ? | - | all | card | Lamplight | next only |
| 0479 table-window-maps | the word-table window stays one mapping (on with 0030) | `LLAMA_TABLE_DIRECT=1` | off (its key turns it on) | - | all | tests only (no card noted) | Lamplight | next only |
| 0502 rc-class-reserve | the RAM cache's size classes never move after their lists are made | - | on | - | all | card | Lamplight | next only |

## Tools, maps and test kits

| Patch | What it adds over llama.cpp | Turn on | Default | GUPPI sets | Backend | Tested | From | Where |
|---|---|---|---|---|---|---|---|---|
| 0217 quantize-target-size | llama-quantize picks types to hit a size (`--target-bpw`, `--target-size`) | `--target-bpw`, `--target-size`, `--state-file`, `--target-exclude`, `--tensor-type` +2 | off | - | all | not on a card yet | upstream #15550, #32902, #33014 | in 50 + next |
| 0218 iq2-quantize-cache | faster IQ2 quantizing, same bytes | - | on | - | all | tests only (no card noted) | upstream #31910 | in 50 + next |
| 0228 msvc-log-ifdef | the moe-cache warning builds with MSVC's default preprocessor | - | on | - | all | card | Lamplight | in 50 + next |
| 0291 standin-bench | the cloud stand-in for the owner's desktop (no engine change) | `--mtp` | no engine change | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0294 trainable-arch-map | every architecture's GGUF to HF map, measured (no engine change) | - | no engine change | - | all | not on a card yet | Lamplight | next only |
| 0313 code-map-audit | every patch, key and file in the maps (no engine change) | - | no engine change | - | all | ? (note says nothing) | FLYX | next only |
| 0314 readme-tidy | front README and the lamplight/ folder (no engine change) | - | no engine change | - | all | ? (note says nothing) | Lamplight | next only |
| 0316 tidy-removals | finished kit and handoff removed (no engine change) | - | no engine change | - | all | ? (note says nothing) | Lamplight | next only |
| 0318 remove-losers | seven losing patches taken out | - | no engine change | - | all | tests only (no card noted) | Lamplight | not in a commit (notes only) |
| 0320 capabilities | every patch's capability in one list (no engine change) | - | no engine change | - | all | tests only (no card noted) | Lamplight | next only |
| 0321 no-data-out-guard | no build or push without 0298 (no engine change) | - | no engine change | - | all | tests only (no card noted) | Lamplight | next only |
| 0323 icm-cleanup | routing guide, folder contracts, named-paths check (no engine change) | - | no engine change | - | all | ? (note says nothing) | Lamplight | next only |
| 0357 one-main-branch | `lamplight` is the one main branch (no engine change) | - | no engine change | - | all | card | Lamplight | next only |
| 0360 standin-cards | a stand-in request picks its cards (Standin-Card, no engine change) | - | no engine change | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0409 cascade3-bench | Nemotron-Labs Cascade 3 on one rented card (stand-in kit, no engine change) | - | no engine change | - | all | card | Lamplight | not in a commit (notes only) |
| 0451 readme-look | no engine change. The front README rewritten to match the WickTrim model cards (the owner, Dec 23): logo, badge row, headings a visitor... | - | no engine change | - | all | ? (note says nothing) | Lamplight | next only |
| 0453 standin-life | a chosen-card pod with its own cap lives by its real price (no engine change) | - | no engine change | - | all | card | Lamplight | next only |
| 0455 standin-card-order | a request's own cards are tried card first, each on both clouds (no engine change) | - | no engine change | - | all | card | Lamplight | next only |
| 0456 standin-one-pod | a chosen-card pod with its own cap gets no second pod (no engine change) | - | no engine change | - | all | card | Lamplight | next only |
| 0458 standin-cpu-disk | a CPU pod asks for 80 GB of container disk (no engine change) | - | no engine change | - | all | card | Lamplight | next only |
| 0480 standin-host-log | each stand-in pod logs its host (no engine change) | - | no engine change | - | all | card | Lamplight | next only |
| 0485 standin-two-cards | a stand-in pod can have several cards (no engine change) | - | no engine change | - | all | card | Lamplight | next only |
| 0491 hy4-bench | Hy4.1 flash on a rented card, and a pod's disk size (no engine change) | - | no engine change | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0493 hy4-bench-ref | no engine change. The Hy4.1 flash kit asked GitHub for newer llama.cpp by a short commit id, which it refuses, so its first run had no... | - | no engine change | - | all | tests only (no card noted) | Lamplight | next only |
| 0510 hy4-bench-control | no engine change. The Hy4.1 flash kit's new row ks measures llama.cpp against itself with only the reading step changed; the odds check... | - | no engine change | - | all | tests only (no card noted) | Lamplight | not in a commit (notes only) |
| 0542 amd-bench-kit | Lamplight on AMD graphics, ROCm and Vulkan (no engine change; from PR 56) | - | no engine change | - | all | card | Lamplight | next only |
| 0622 embd-map | off unless LLAMA_EMBD_MAP=1 (with --load-mode none; GUPPI sets it, 0623). The word table (token_embd.weight) loads into a buffer of its... | `LLAMA_EMBD_MAP=1`, `LLAMA_EMBD_MAP_WARM=0`, `--load-mode` | off | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |

## Other

| Patch | What it adds over llama.cpp | Turn on | Default | GUPPI sets | Backend | Tested | From | Where |
|---|---|---|---|---|---|---|---|---|
| 0168 dense-node-room | more graph room for dense brains with few tensors a layer (a fix, on) | `--fit` | ? | - | all | card | Lamplight | next only |
| 0305 table-keep | a live row mask for the word-pair table (`LLAMA_TABLE_KEEP`, Models ask A11) | `LLAMA_TABLE_KEEP=<file>`, `LLAMA_TABLE_KEEP_TILE=N`, `LLAMA_TABLE_KEEP_TOP=P`, `LLAMA_TABLE_COUNT=<out.u32>`, `LLAMA_TABLE_DIRECT=1` +2 | off | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0329 refusal-dial | Bob's live refusal dial, a gated projection set without a reload (off) | `LAMPLIGHT_REFUSAL_DIAL=1`, `--control-vector`, `--control-vector-scaled`, `GET /props`, `POST /context` | off | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0331 ple2 | a second hash head into freed rows of the word-pair table (Models, word-table model 1b) | - | off | - | all | not on a card yet | Lamplight | next only |
| 0333 ple2-layers | the second hash head adds at every listed layer (Models #65) | - | off | - | all | not on a card yet | Lamplight | next only |
| 0334 ple2-table | the second hash head's own table (Models #65, spec section 1c) | - | off | - | all | not on a card yet | Lamplight | next only |
| 0337 bob-brainengine-json | the build marker Bob reads, in every engine folder (Bob, handoffs #69) | - | ? | - | all | ? (note says nothing) | Lamplight | next only |
| 0338 fit-overrides | --fit next to hand-set -ot (Lightsmith, handoffs #77) | `--fit`, `--n-cpu-moe`, `--fit-target` | on | - | all | not on a card yet | Lamplight | next only |
| 0344 prompt-prefetch | the word-table rows of a whole prompt are read in the background (LLAMA_PROMPT_PREFETCH=1, off) | `LLAMA_PROMPT_PREFETCH=1`, `LLAMA_PROMPT_PREFETCH_THREADS=N`, `LLAMA_GUPPI_PROMPT_PREFETCH=0` | off | - | all | tests only (no card noted) | Lamplight | not in a commit (notes only) |
| 0349 nemochonk | Mistral 5 Nano / Flash (upstream #35028, #35052, #35206) | `LLAMA_RS_REPLAY=1` | ? | - | all | card (partly; note says some is unmeasured) | upstream #35028, #35052, #35206 | next only |
| 0352 muse-glimmer-15 | Muse Glimmer 1.5 pictures and video (owner, Dec 20; llama.cpp #35153, #35170, #35195) | - | ? | - | all | not on a card yet | upstream #35153, #35170, #35195 | next only |
| 0364 nemochonk-no-mask-pos | Mistral 5 Nano keeps the mask table (0026 off for it) | `LLAMA_KQ_MASK_POS=1` | off (its key turns it on) | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0365 route-ahead-after-long-read | no route-ahead slots while a long read's zone is out | `LLAMA_MOE_ROUTE_AHEAD=1` | off (its key turns it on) | - | all | card | Lamplight | next only |
| 0367 prefetch-mmproj | 0344's prefetch is skipped on a server with a picture reader (crash fix, Dec 20) | `--mmproj` | on | - | all | ? (note says nothing) | Lamplight | next only |
| 0370 borrow-sync | queued cache copies finish before a borrowed step's inputs are set (on) | `LLAMA_MOE_CACHE_BORROW_SYNC=0` | on | - | all | card (partly; note says some is unmeasured) | Lamplight | not in a commit (notes only) |
| 0379 mem-watch | RAM report lines while answering (LLAMA_LOAD_MEM_REPORT=1) | `LLAMA_LOAD_MEM_REPORT=1`, `LLAMA_LOAD_MEM_WATCH_MIB` | off (its key turns it on) | - | all | card | Lamplight | next only |
| 0389 lookahead-drive-skip | guesses on the drive alone are left to the drive tier (LLAMA_MOE_LOOKAHEAD_DRIVE_SKIP) | `LLAMA_MOE_LOOKAHEAD_DRIVE_SKIP=0`, `LLAMA_MOE_ROUTE_AHEAD=1` | off (its key turns it on) | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0395 nemotron-cascade-3 | Nemotron-Labs Cascade 3's chat template and test (no engine change) | - | no engine change | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0397 grad-ops | backward cases for sigmoid, tanh, clamp, concat, pad | - | ? | - | all | tests only (no card noted) | upstream | next only |
| 0398 grad-stats | llama-grad-stats, calibration gradients (output-side Fisher numbers) | `LLAMA_GRAD_OPS=1`, `GGML_PREC_Q8`, `LLAMA_GRAD_W4A4=1`, `LLAMA_GRAD_DUMP=file`, `--grad-sample` +1 | ? | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0399 grad-outprod-q | OUT_PROD with quantized or F16 weights on CUDA and Vulkan | - | ? | - | all | not on a card yet | Lamplight | next only |
| 0400 linattn-back | gradients through linear attention (SSM conv, Mamba-2 scan, gated delta net), processor | - | ? | - | all | tests only (no card noted) | Lamplight | next only |
| 0403 flash-attn-back | backward pass of flash attention, sparse top-k masks included (GGML_OP_FLASH_ATTN_EXT_BACK) | - | ? | - | all | tests only (no card noted) | Lamplight | next only |
| 0404 flash-attn-back-cards | 0403 on CUDA and Vulkan | - | ? | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0411 idx-one-slot-steps | a big prompt step holds one slot with one KV stream (qwen4exp indexer memory) | `LLAMA_IDX_MULTI_SEQ_MAX=N` | off | - | all | card (partly; note says some is unmeasured) | Avalon | not in a commit (notes only) |
| 0416 graph-slots | the last N small graphs stay ready, so batches of changing sizes don't rebuild them (GUPPI: on for Qwen 4) | `LLAMA_GUPPI_GRAPH_SLOTS=0`, `LLAMA_GRAPH_SLOTS=N`, `LLAMA_GRAPH_SLOTS_TOKENS`, `LLAMA_GRAPH_TIMES=N`, `--spec-draft-p-min` | on | - | all | card | Lamplight | not in a commit (notes only) |
| 0420 idx-slot-pools | one indexer pool table per slot of a step (qwen4exp) | `LLAMA_IDX_SLOT_POOLS=1` | off | - | all | card | Lamplight | not in a commit (notes only) |
| 0426 prefetch-file-read | a prompt's word-table rows are read with plain file reads (LLAMA_PROMPT_PREFETCH_READ=1, off) | `LLAMA_PROMPT_PREFETCH_READ=1`, `LLAMA_PROMPT_PREFETCH=1` | off | - | all | card | Lamplight | next only |
| 0428 export-graph-ops-nextn | test-export-graph-ops takes --nextn (lab tool) | `--nextn` | no engine change | - | all | card | Lamplight | not in a commit (notes only) |
| 0429 grad-stats-save | save() sizes its pool with each tensor's padding | `GGML_MEM_ALIGN` | ? | - | all | tests only (no card noted) | Lamplight | next only |
| 0434 mv-group | off unless GGML_CUDA_MV_GROUP=1. On CUDA, while writing (rounds of 1 to 4 tokens), matrix products that read the same input (query, key... | `GGML_CUDA_MV_GROUP=1`, `GGML_CUDA_GRAPH_OPT=1` | off | - | all | card | upstream #34307, FLYX | next only |
| 0435 cache-gate-up | off unless GGML_CUDA_CACHE_GATE_UP=1. Lamplight's own. CUDA has one kernel for an expert's gate and up products with the activation, but... | `GGML_CUDA_CACHE_GATE_UP=1` | off | - | all | card | Lamplight | next only |
| 0437 gate-split | off unless GGML_CUDA_GATE_SPLIT=1. On CUDA, a fused gate + up product of short rows read both weight matrices in one loop; with the key it... | `GGML_CUDA_GATE_SPLIT=1` | off | - | all | card | upstream #33019 | next only |
| 0439 f32-few-rows | off unless GGML_CUDA_F32_FEW_ROWS=1. Float (F32) matrices of few rows and at least 1024 columns, multiplied by up to 8 columns, run on... | `GGML_CUDA_F32_FEW_ROWS=1` | off | - | all | card | upstream #34348 | next only |
| 0440 refusal-gate-threshold | the refusal dial opens only above a threshold per place, and says when it opened (off) | `--refusal-dial`, `--reasoning-effort`, `--chat-template-kwargs` | off | - | all | not on a card yet | Lamplight | next only |
| 0443 concat-one-launch | off unless GGML_CUDA_CONCAT_BATCH=1. Joining two tensors on CUDA took one launch per slice of the outer dimension; with the key all slices... | `GGML_CUDA_CONCAT_BATCH=1` | off | - | all | card | upstream #33463 | next only |
| 0444 qsa-rows | Qwen 4 attends over lists of picked cells (LLAMA_QSA_ROWS=1; GUPPI on for Qwen 4 with MTP on CUDA) | `LLAMA_GUPPI_QSA_ROWS=0`, `LLAMA_QSA_ROWS=1`, `LLAMA_KV_TIERS` | off (its key turns it on) | - | all | card | upstream #33007 | next only |
| 0448 lamplight-logo | our own logo in the README and the web UI (no engine change) | - | no engine change | - | all | ? (note says nothing) | Lamplight | next only |
| 0449 refusal-gate-latch | the refusal dial decides once from the prompt, then the whole reply has the gate or none (off) | `--refusal-dial`, `--n-predict`, `--min-gap`, `--best`, `--harmful` | off | - | all | card (partly; note says some is unmeasured) | Lamplight | not in a commit (notes only) |
| 0452 root-cleanup | llama.cpp's files in `llama.cpp/`, a clean top folder (no engine change) | - | ? | - | all | ? (note says nothing) | upstream | next only |
| 0454 replay-first-parent | moving to a newer llama.cpp goes one merged pull request at a time (no engine change) | - | no engine change | - | all | ? (note says nothing) | Lamplight | next only |
| 0457 table-read-probe | test-table-read times scattered table reads (lab tool) | - | no engine change | - | all | card | Lamplight | not in a commit (notes only) |
| 0460 kpool-keep | an edit at the end of the chat keeps the indexer's earlier pools (qwen4exp) | `LLAMA_KPOOL_KEEP=0` | off (its key turns it on) | - | all | tests only (no card noted) | upstream #32137 | next only |
| 0466 share-work | the guesser's graphs in the main brain's compute buffers | `LLAMA_SHARE_COMPUTE_BUFFERS=1`, `LLAMA_GUPPI_SHARE_WORK=1` | off | - | all | card | upstream #34202, #34863 | next only |
| 0468 aion | Aion Instruct | - | ? | - | all | not on a card yet | upstream #34205 | next only |
| 0470 minimax-m3-1 | MiniMax M3.1 | - | ? | - | all | not on a card yet | upstream #32301 | not in a commit (notes only) |
| 0471 spark-dspark | DSpark drafts for Spark 2.5 | `--spec-type` | on request (route, request field or flag) | - | all | not on a card yet | upstream #34316, #34431 | not in a commit (notes only) |
| 0473 domyn-edge | Domyn Edge 4B | - | ? | - | all | not on a card yet | upstream #32559 | not in a commit (notes only) |
| 0474 quark | Quark | - | ? | - | all | not on a card yet | upstream #34041 | not in a commit (notes only) |
| 0477 rollback-slots | chats that share a step can always take their guesses back (on) | - | on | - | all | card | upstream | next only |
| 0478 guesser-room | the plan counts the guesser's hidden rows and draft head (on) | `LLAMA_DRAFT_HEAD=full` | on | - | all | card | Lamplight | next only |
| 0481 old-paths | test tools and the stockrace kit find the code root after 0452 (no engine change) | - | no engine change | - | all | card | Lamplight | next only |
| 0490 hy4-flash | Tencent's Hy4 flash and Hy4.1 flash | `LLAMA_PROMPT_PREFETCH=1`, `LLAMA_GUPPI_PROMPT_PREFETCH=1`, `LLAMA_TABLE_COUNT`, `LLAMA_KQ_MASK_POS=1`, `--mmproj` | ? | - | all | card (partly; note says some is unmeasured) | upstream #32960, #33644 | next only |
| 0492 dfly21 | Hy4.1 flash's own guess-ahead helper (DFly 2.1) | `--spec-type`, `--spec-draft-n-max`, `--spec-draft-p-min` | off | - | all | card (partly; note says some is unmeasured) | upstream #33656 | next only |
| 0494 plain-mask-reuse | masks without cell lists no longer refuse graph reuse with several chat slots | - | ? | - | all | not on a card yet | Lamplight | next only |
| 0495 pin-live-align | 0423 moves tables that the file aligns at 32 bytes, and stands down only when one can move | `LLAMA_GUPPI_PIN_LIVE=1` | off (its key turns it on) | - | all | card | Lamplight | next only |
| 0497 pin-live-batch | pinned tables come home in one copy, as much as the room allows | `LLAMA_GUPPI_PIN_LIVE=1` | off (its key turns it on) | - | all | card | Lamplight | next only |
| 0498 pin-live-read | pinned tables come home by plain file reads, not through the map | - | ? | - | all | card | Lamplight | next only |
| 0499 crash-report | Windows crashes write their code and stack to the server log (LLAMA_CRASH_REPORT=1, off) | `LLAMA_CRASH_REPORT=1`, `LLAMA_GUPPI_STATIC_EXPS=0` | off | - | all | card | Lamplight | next only |
| 0501 pin-live-swap | tables read back go in place without waiting for more room | `LLAMA_PIN_TEST_READ_MS` | ? | - | all | card | Lamplight | next only |
| 0503 step-squeeze | the reading step halves at load when it would take over half of the expert cache | `LLAMA_GUPPI_STEP_SQUEEZE=0`, `LLAMA_MOE_CACHE_FILL_HALVE_STEP=1`, `LLAMA_GUPPI=0` | off (its key turns it on) | - | all | card | Lamplight | next only |
| 0507 archs-test-win-link | the Dory 2.0 test rows link on Windows (test only) | - | no engine change | - | all | tests only (no card noted) | Lamplight | next only |
| 0523 amx-grouped-out | DeepSeek V4's grouped output weight stays out of AMX memory | `--no-repack` | on request (route, request field or flag) | - | all | tests only (no card noted) | Lamplight | next only |
| 0531 focus-topics | the choice follows the topic | `LLAMA_MOE_FOCUS_EVERY`, `LLAMA_MOE_FOCUS_RAMP`, `LLAMA_MOE_FOCUS_LOSS`, `LLAMA_MOE_FOCUS_SAVE` | ? | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0536 fill-slow-scratch | the filled cache leaves the scratch of experts without a fast batch kernel | `LLAMA_MOE_CACHE_FILL=1`, `LLAMA_MOE_CACHE_FILL_SCRATCH=0` | off (its key turns it on) | - | all | not on a card yet | Lamplight | next only |
| 0538 hy4-profile | no engine change. New rows in the Hy4.1 flash kit. ga is g1 with 0533's key, vf is v1 without 0534 (GUPPI turns it on since 0535); the kit... | - | no engine change | - | all | tests only (no card noted) | Lamplight | next only |
| 0539 hy4-lookahead | off unless LLAMA_MOE_LOOKAHEAD=M. The look-ahead (0041, 0106) now works for Hy4.1 flash, and next to the lent reading memory (0511). Three... | `LLAMA_MOE_LOOKAHEAD=M` | off | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0548 focus-same-words | the count leaves the merged kernels merged | `GGML_VK_MOE_FUSE=1`, `GGML_CUDA_MOE_DOWN_SUM=1`, `GGML_CUDA_FUSION_OFF=topk` | ? | - | all | card | Lamplight | next only |
| 0549 eval-tap | collect values beside a normal run, without stopping it | `LLAMA_COLLECT=stop`, `LLAMA_EVAL_TAP_MIB` | off (its key turns it on) | - | all | card | Lamplight | next only |
| 0550 nemotron-l-out | `l_out` and the control vector after every Nemotron-H layer | - | ? | - | all | tests only (no card noted) | Lamplight | not in a commit (notes only) |
| 0558 rs-replay-state | a saved chat state carries only the pending rows in use (on with `LLAMA_RS_REPLAY=1`) | `LLAMA_RS_REPLAY=1` | off (its key turns it on) | - | all | card | Lamplight | next only |
| 0561 android-build | no engine change. Lamplight for an Android phone's processor, asked by the Models project (handoffs #157), so a phone app can compile its... | - | no engine change | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0562 iphone-build | no engine change. The same for the iPhone: lamplight/ci/ios-build.sh app (static libraries with Metal) and mac, the same code for a Mac,... | - | no engine change | - | all | card (partly; note says some is unmeasured) | Lamplight | not in a commit (notes only) |
| 0573 focus-reads-before | the count reads before a scale or norm that CUDA merges | - | ? | - | all | card | Lamplight | next only |
| 0608 moe-standin-score | while writing, an expert that isn't loaded is waited for only if it is worth it, else a loaded one plays it, for one chat or several (lossy, Turbo only) | `LLAMA_MOE_STANDIN=score`, `LLAMA_MOE_STANDIN_LOSS` | off (Turbo only) | - | all | npc (5070 Ti, CUDA): Mistral Nano 5 writes 36-41 against 24-26 tok/s at 0.5% | Lamplight | next only |
| 0609 expert-scores | expert importance and stand-ins worked out ahead, read from and saved to a text file | `LLAMA_MOE_SCORES`, `LLAMA_MOE_SCORES_SAVE` | off | - | all | npc (5070 Ti, CUDA) | Lamplight | next only |
| 0613 focus-credits | similar earlier work named for expert focus (Strata, Strata-HotRod, Basalt) | - | no engine change | - | all | - | Strata | next only |
| 0578 small-reads | small prompt pieces stay off the memory map | `GGML_MOE_OFFLOAD_MIN_BATCH=N`, `LLAMA_CKPT_MIN_PIECE=N`, `LLAMA_GUPPI_RAM_CACHE_GROW_GAP_MIB` | off (its key turns it on) | - | all | card | Lamplight | next only |
| 0579 card-true-free | free card memory without what other programs hold (`GGML_CARD_TRUE_FREE=1`) | `GGML_CARD_TRUE_FREE=1`, `LLAMA_GUPPI_TRUE_FREE=0`, `GGML_CUDA_WDDM_BUDGET=1`, `LLAMA_GUPPI_VK_WHOLE_SPARE_MIB` | off (its key turns it on) | - | all | card | Lamplight | next only |
| 0580 refusal-latch-lean | the latch cut adds nothing while nothing is latched, beyond the leans it decides on | `--refusal-dial`, `--fit` | off | - | all | card | Lamplight | next only |
| 0583 tokenize-threads | long texts become tokens on several threads (`LLAMA_TOKENIZE_THREADS`) | `LLAMA_TOKENIZE_THREADS=1` | on | - | all | tests only (no card noted) | Avalon | next only |
| 0586 cpu-softmax-passes | fewer passes over a softmax row on the processor | - | ? | - | all | tests only (no card noted) | upstream #26468 | next only |
| 0595 lora-chat-memory | on (a fix). A chat saved in the RAM cache now remembers which LoRAs, at which strengths, it was read with, and comes back only to a... | - | on | - | all | tests only (no card noted) | Lamplight | next only |
| 0596 lora-kept | on (a fix). With any LoRA loaded, every context change (POST /context, GUPPI's own moves) loaded the whole brain and the LoRA files again.... | `--lora-init-without-apply`, `POST /context` | on | - | all | tests only (no card noted) | Lamplight | next only |
| 0597 live-lora | off (--live-lora or LAMPLIGHT_LIVE_LORA=1). Asked by Squeak (Dec 27, for training and trying out LoRAs): load a LoRA file into the running... | `LAMPLIGHT_LIVE_LORA=1`, `--live-lora`, `--lora`, `POST /lora-adapters` | off | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0599 lora-tail | on (GGML_CUDA_LORA_TAIL=0 turns it off). CUDA: a LoRA's second product, its strength, the mask for own picks (0326) and the add onto the... | `GGML_CUDA_LORA_TAIL=0` | on | - | all | ? (note says nothing) | Lamplight | next only |
| 0601 lora-scaled-paths | on (a fix). --lora-scaled FNAME:SCALE splits at the last : only, so a Windows path (C:\dir\a.gguf:0.8) works; before, the server refused... | `--lora-scaled`, `--control-vector-scaled` | on | - | all | tests only (no card noted) | Lamplight | next only |
| 0605 nano-lookahead | off unless LLAMA_MOE_LOOKAHEAD=M. The look-ahead (0041) now works for Mistral Nano 5, which 0539 left with makes no guess. Nano routes... | `LLAMA_MOE_LOOKAHEAD=M` | off | - | all | card (partly; note says some is unmeasured) | Strata | next only |
| 0624 float-mul-f32 | products of float weights in 32 bits, for measuring (`GGML_FLOAT_MUL_F32=1`) | `GGML_FLOAT_MUL_F32=1`, `GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32` | off | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0625 input-sums-op | sums of x x^T of what a matrix reads, beside the graph (`llama_set_input_sums`, `ggml_add_gram`) | - | ? | - | all | card | Lamplight | next only |
| 0627 squeeze-card-notes | 0624 to 0626's card results in their notes | - | ? | - | all | card | Lamplight | next only |
| 0630 one-card-once | one card seen by two backends counts once (`LLAMA_GUPPI_ONE_CARD=0` off) | `LLAMA_GUPPI_ONE_CARD=0` | off (its key turns it on) | - | all | card (partly; note says some is unmeasured) | Lamplight | next only |
| 0631 by-hand-wins | the user's own flags stay (`LLAMA_GUPPI_HAND=0` off) | `LLAMA_GUPPI_HAND=0`, `LLAMA_ARG`, `LAMPLIGHT_REFUSAL_DIAL=1`, `LLAMA_GUPPI_HAND=1`, `--fit` +6 | on request (route, request field or flag) | - | all | tests only (no card noted) | Lamplight | next only |
| 0634 chat-grow | a chat memory that starts small and grows on the card (`LLAMA_KV_GROW=1`) | `LLAMA_KV_GROW=1`, `LLAMA_KV_GROW_FROM`, `LLAMA_KV_GROW_STEP`, `LLAMA_KV_GROW_CACHE_MIN_MIB`, `LLAMA_KV_GROW` | off | - | all | card | Lamplight | next only |
| 0636 share-fit | a guesser's graphs lie in the pieces the brain's working memory has (`LLAMA_SHARE_FIT=0` off) | `LLAMA_SHARE_FIT=0` | off (its key turns it on) | - | all | card | Lamplight | next only |
| 0637 grow-settle | a growth makes the expert cache once and starts afresh | - | ? | - | all | tests only (no card noted) | Lamplight | next only |
| 0641 refusal-latch-default | the refusal dial's default cut is latch (the dial stays off) | `--refusal-dial` | off | - | all | not on a card yet | Lamplight | next only |
| 0642 ported-credits | credits and licence texts for ported code | - | no engine change | - | all | ? (note says nothing) | FLYX, Avalon, Strata, exllamav3 | next only |
| 0643 window-step | a sliding window with room for borrowed reading steps (`LLAMA_KV_WINDOW_STEP=0` off) | `LLAMA_KV_WINDOW_STEP=0` | off (its key turns it on) | - | all | card (partly; note says some is unmeasured) | Lamplight | not in a commit (notes only) |
| 0645 together | several changes in one set of runs (no engine change) | - | no engine change | - | all | card | Lamplight | next only |
| 0646 together-questions | a shared run can bring its own questions (no engine change) | - | no engine change | - | all | tests only (no card noted) | Lamplight | next only |
| 0656 guppi-grow-turbo-vk | Turbo's growing chat is GUPPI's plan on Vulkan too (`LLAMA_GUPPI_GROW_TURBO=0` off) | `LLAMA_GUPPI_GROW_TURBO=0` | on with GUPPI and Turbo | - | Vulkan | card (Vulkan) | Lamplight | next only |
| 0668 watch-heat-own | the AMD heat watcher closes only its own llama-server (no engine change) | - | no engine change | - | all | tests only (no card noted) | Lamplight | next only |

## Removed patches

Taken out because a card test showed they lose. Their keys do nothing now; stop sending them.

| Patch | Keys that no longer do anything | Why |
|---|---|---|
| 0142 spec-gate-time | LLAMA_SPEC_GATE_TIME, LLAMA_SPEC_GATE_TIME_TEST_DRAFT_MS | 5090 stand-in, Dec 8 (27B, MTP n7): slower (307/165/236 vs 324/171/265 tok/s) and changed explain's and summary's words against MTP without it |
| 0194 ckpt-lean | LLAMA_CKPT_LEAN | changed words on the Dec 7 card sweep |
| 0224 spec-width | LLAMA_SPEC_WIDTH, LLAMA_SPEC_WIDTH_MAX | slower at width 15, and words differed run to run (test PC, Dec 4) |
| 0227 mtp-fused-catchup | LLAMA_MTP_FUSE | much slower: 145/81/122 to 90/61/80 tok/s (test PC, Dec 3) |
| 0229 mtp-fuse-stale | (fix for 0227) | went with 0227 |
| 0277 mtp-chain-on-card | LLAMA_MTP_CHAIN=1 | slower, and explain's words changed (test PC, Dec 3) |
| 0280 mtp-chain-lean | LLAMA_MTP_CHAIN=lean | exact but 3-4% slower than step by step (test PC, Dec 4) |
| 0282 mtp-chain-lean-head-once | (with 0280) | went with 0280 |
| 0231 cuda-graph-shape-key | - | reverted on lamplight |
| 0273 cache-disk | - | dropped, 0253 prompt-cache-disk covers it |

## In open pull requests, in no build

Built and tested on their branches, but not merged: no release and not on lamplight. Don't rely on them yet.


