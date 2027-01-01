# llama.cpp code map (b12359)

Lamplight, Bob's engine, is [llama.cpp](https://github.com/ggml-org/llama.cpp) **b12359** (llama.cpp 1.0,
commit `b1b770d90d94cad9e9ea5b993bdbc383a522fb28`, by the ggml authors, MIT licence) with our patches on top.
This page is the map of llama.cpp itself: what lives where, and which parts our patches touch.
[ENGINE-MAP.md](ENGINE-MAP.md) is the other half: each patch, its hooks, and the rebase checklist.
[CAPABILITIES.md](CAPABILITIES.md) lists what each patch adds over this llama.cpp, with its keys, default and release (0320).

Counts are from lamplight-next on Dec 7 2026: 193 patches that change llama.cpp files (0001 to 0303; reverted 0231, dropped 0273 and the eight removed by 0318 left out),
recounted with git (each patch's commits since `lamplight/BASE`).
A patch is counted once per area it changes. b12359 has about 2,100 C, C++ and CUDA files.

In Lamplight every llama.cpp path on this page is inside the `llama.cpp/` folder (0452): `src/` here is
`llama.cpp/src/` in the repo. The top folder holds only that, `lamplight/`, our workflows and the front README.
0454 changes no llama.cpp file (moving to a newer llama.cpp replays one merged PR at a time, `lamplight/tools/replay.sh`).
0452 also touches `common/CMakeLists.txt` (build info finds `.git` one folder up) and `tests/CMakeLists.txt`
(`lamplight/` is one folder up).

## The layers, top to bottom

| Layer | Where | What it does | Our patches there |
|---|---|---|---|
| Server | `tools/server/` | `llama-server`: the HTTP API Bob talks to (OpenAI-style chat, completions, slots, tasks) | 40 |
| Command line and helpers | `common/` | Flags (`arg.cpp`), chat templates and tool-call parsers (`chat*.cpp`, `parsers/`), sampling, speculative drafts, `--fit` (0338: fits around hand-set `-ot`) | 45 |
| Public API | `include/llama.h` | The C API every tool uses | 14 |
| Model runtime | `src/` | Loading a GGUF, building each step's compute graph, the chat memory (KV cache), the expert cache | 112 |
| Model families | `src/models/` | One file per architecture (177 files): how its layers are wired | 27 |
| Tensor library | `ggml/include/ggml.h`, `ggml/src/ggml.c` | ggml: tensor types, the list of operations (`GGML_OP_*`), graph building, the backward pass (`ggml_compute_backward`) | 11 |
| Scheduler | `ggml/src/ggml-backend*.cpp` | Splits a graph between the card and the processor, moves tensors | 11 |
| Processor backend | `ggml/src/ggml-cpu/` | Every operation on the processor (`ops.cpp`, `ggml-cpu.c`) | 15 |
| CUDA backend | `ggml/src/ggml-cuda/` | Every operation on NVIDIA cards (171 files: flash attention `fattn*`, its backward `fattn-back.cu` (0404), expert products, copies) | 35 |
| Vulkan backend | `ggml/src/ggml-vulkan/` | AMD, Intel and NVIDIA through Vulkan; shaders in `vulkan-shaders/` | 17 |
| Card sharing | `ggml/src/ggml-rpc/` | `ggml-rpc-server` and its wire protocol, so one computer can use another's card | 16 |
| Conversion | `convert_hf_to_gguf.py`, `conversion/`, `gguf-py/` | Hugging Face weights to GGUF; what each architecture's GGUF maps back to: [TRAINABLE-ARCH-MAP.md](TRAINABLE-ARCH-MAP.md) | 16 |
| Tests | `tests/` | `test-backend-ops`, `test-llama-archs` and others | 44 |
| Other card backends | `ggml/src/ggml-metal/`, `ggml-webgpu/`, `ggml-hexagon/`, `ggml-opencl/`, `ggml-sycl/`, `ggml-hip/` | Apple, WebGPU, Qualcomm, OpenCL, Intel SYCL and AMD HIP | 5 (0100, 0130, 0133, 0136, 0139) |
| Multimodal, quantize, vendored | `tools/mtmd/`, `tools/quantize/`, `vendor/cpp-httplib/` | Picture and video reader (0352: Muse Glimmer 1.5 tower and video), `llama-quantize`, the web library | 2, 2, 1 |

Not touched by us: `ggml-cann`, `ggml-musa` and the other backends not in the table (Metal, WebGPU, Hexagon,
OpenCL, SYCL and HIP get only small changes from 0100, 0130, 0133, 0136 and 0139), `tools/` apart from the server, `mtmd`, `quantize` and `rpc`, `examples/`, `docs/`, `ci/`.
The web UI (`tools/ui`) only by 0298 (no data out) and 0448 (our logo), and since 0298 the release builds it from our source instead of upstream's
prebuilt copy (see "Where the engine can reach the network").

## The files that matter most

Lines are at b12359. "Patches" is how many of ours change the file.

| File | Lines | Patches | What it is |
|---|---:|---:|---|
| `src/llama-moe-cache.cpp` / `.h` | 916 | 43 / 18 | The expert copy cache: which experts sit on the card, what's fetched from RAM or the drive (0366: or planned and filled by the card inside the graph, 0375: striped banks and lending; 0376: the drive tier's RAM cache fits the RAM free after the load (0384: keeps 8 GB free, 0390: 4 GB again; 0386: `ram_cache_resize` gives pieces back and takes them again; 0393: `rp_tick` gives pieces back by itself mid-step under `LLAMA_MOE_RAM_CACHE_FREE_MIB` (0394: its report line once per give-back); 0389: look-ahead and route-ahead leave guesses on the drive alone to the drive tier); 0382: `drive_copy` reads the scheduler's layer copies from the drive tier; 0370: `bw_before_graph` waits for queued copies before a borrowed step; 0339: `LLAMA_MOE_CACHE_GROUP_MAX_MIB` splits groups so Vulkan can lend under 4 GiB; 0346: after that split every run lends; 0348: on Vulkan every group lends, groups that can't be laid out slot by slot left out; 0343: `LLAMA_MOE_TOUCH_RAM` reads the experts in RAM into memory after load) |
| `src/llama-context.cpp` / `.h` | 5,185 | 59 / 16 | One running context: decode, the chat memory, setters for live controls (mask, dials, trace, GUPPI's reading step `llama_set_step_use`, 0287; 0344: `llama_prefetch_prompt` reads a prompt's word-table rows ahead; 0345: `sched_reserve` settles fused ops before measuring for the MoE cache) | (0379: a RAM report line after a step that moved free RAM, `LLAMA_LOAD_MEM_REPORT=1`; 0382: `sched_copy_experts` reads experts not in RAM through the drive tier; 0393: the MoE cache drains the second stream before a mid-step RAM give-back)
| `src/llama-context-grad.cpp` | ours | 0398 | Calibration gradients: `llama_grad_init` / `llama_grad_stats` (forward + backward, squared gradient sums per weight output row) for `tools/grad-stats` (`llama-grad-stats`) |
| `src/llama-graph.cpp` / `.h` | 4,639 | 32 / 20 | Builds each step's graph: `build_moe_ffn` (expert pick and sum), `build_ffn`, `build_attn_mha` |
| `tools/server/server-context.cpp` | 7,322 | 34 | Slots, tasks and routes of `llama-server` (GUPPI's live part, 0287: `guppi_tick`, `guppi_move` carries working slots across a context change; 0344: calls `llama_prefetch_prompt` when a prompt starts, 0367: not with a picture reader loaded) |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | 6,964 | 25 | The CUDA backend's front door: picks a kernel per operation, fusions (0399: OUT_PROD takes quantized src0, `out-prod.cu` `ggml_cuda_out_prod_q`; 0407: `MUL_MAT_ID_BACK`) |
| `src/llama-model.cpp` / `.h` | 4,190 | 24 / 17 | Loads weights and places them (card, RAM, drive); with 0299, while the file still downloads |
| `src/llama-kv-cache.cpp` / `.h` | 3,130 | 16 / 10 | The chat memory (KV cache): cells, types, shifting |
| `common/arg.cpp` | 4,843 | 12 | Every command-line flag |
| `src/llama-cparams.h` | small | 13 | Context settings |
| `tools/server/server-task.h` | small | 14 | Server task types |
| `ggml/src/ggml-rpc/ggml-rpc.cpp` | 3,432 | 13 | Card sharing (protocol version, commands) |
| `ggml/src/ggml-cuda/fattn*.cu*` | | 8 | 11
| `include/llama.h` | 1,737 | 16 | Public API (our new calls are added here) |
| `ggml/include/ggml.h`, `ggml/src/ggml.c` | 2,814, 8,115 | 13, 11 | ggml types and operations (`GGML_TYPE_Q3_0`, `GGML_TYPE_Q2_KV`, `GGML_OP_MOE_DOORBELL`, 0403: `GGML_OP_FLASH_ATTN_EXT_BACK` and its `ggml_compute_backward` case; 0406: `GGML_OP_MUL_MAT_ID_BACK` and the MoE cases of `ggml_compute_backward`, batched `ggml_get_rows_back`; 0400: `GGML_OP_SSM_CONV_BACK`, `GGML_OP_SSM_SCAN_BACK`, `GGML_OP_GATED_DELTA_NET_BACK` and their cases in `ggml_compute_backward`; 0397: backward cases for sigmoid, tanh, clamp, concat, pad, MUL_MAT's broadcast src0 gradient) |
| `ggml/src/ggml-cpu/ops.cpp`, `ggml-cpu.c` | 12,400 | 11, 13 | Processor flash attention (0403: and its backward pass) and the expert product (0406: its backward, `mul_mat_id_back`, and batched `get_rows_back`) |
| `ggml/src/ggml-backend.cpp` | 2,991 | 10 | The scheduler |
| `common/speculative.cpp` | | 8 | Guessing ahead (MTP, draft brains, lookups): rounds, gates, trees |
| `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | | 17 | The Vulkan backend's front door (0335: `ggml_backend_vk_buffer_from_ptr`, scratch growth log; `ggml-vulkan-buffers.cpp` host staging log; 0339: the upload ring in `set_tensor_2d_async`, `ggml_backend_vk_pinned_alloc` for 0057's pinned ring; 0354: the op timer takes an open compute context; 0355: `GGML_VK_PREALLOC_*_MIB` scratch sizes at context init; 0368: `GGML_VK_RANGE_CHECK` in `ggml_vk_tensor_subbuffer`; 0369: the same check on every binding in `ggml_vk_dispatch_pipeline` (`ggml-vulkan-common.h`); 0373: `ggml_backend_vk_host_bytes`, the upload rings' host memory for the spill watch; 0380: the pinned host memory too; 0385: `GGML_VK_MEM_TRACE` card memory outside its buffers; 0392: `ggml_backend_vk_driver_mib` reports that gap to GUPPI; 0408: `ggml_vk_mul_mat_id_back`, batched `GET_ROWS_BACK`; 0399: `ggml_vk_out_prod_q`, OUT_PROD with quantized or F16 src0 via `out_prod_q.comp`) |
| `src/models/qwen4exp.cpp`, `qwen35.cpp` | | 9, 2 | Qwen 4 and Qwen 3.5 / 3.6 graphs (dense prep, QSA, MTP head) |

## Files our patches add

These aren't in llama.cpp at all; they come only from our patches.

- `src/llama-expert-tiers.{h,cpp}`: expert tiers (card, RAM, drive); since 0286 the warm tier's pins move live (`llama_model_warm_pin`).
- `tools/server/server-guppi.{h,cpp}`: GUPPI in the engine (0287; on by default since 0324, `LLAMA_GUPPI=0` off; 0325 desktop fixes: smaller step before layers leave the card, registered RAM not a spill, RAM check before 0109; 0328: chat at the floor with experts in RAM, replan when over, page-locked RAM not a spill; the shelf: native chat with its unused part lent to the expert cache; 0335: slow writing is heat only on a warm or unread chip; plans only on the cards the brain uses (no built-in graphics next to a card); on Vulkan a whole-step warm-up (`common/common.cpp`, `LLAMA_WARMUP_FULL_STEP`) and the cache given back when the card is short of free memory while idle (`server-context.cpp`); Vulkan lending opt-in; 0339: Vulkan's pinned ring on with the experts in RAM; 0340: hand-set `-ot` that places no expert still lets GUPPI send the experts home; 0341: experts RAM can't hold stay on the card, whole layers (0381: none when RAM is short by more than half the card); 0342: MTP off when most experts live in RAM; 0371: experts in pinned RAM and the in-graph cache lookup when they fit RAM, opt-in since 0374; 0372: the load stream with the drive tier; 0353: the picture reader's card memory kept out of the plan; 0361: a dense brain that can't fit beside it sends the reader to RAM; 0373: on Vulkan the upload ring and the read-ahead thread; 0377: a pinned load streams past the file cache; 0378: pinned load on by default except on Vulkan; 0383: on Vulkan too, with a bigger cache-fill spare; 0392: that spare goes back to the expert cache once the Vulkan driver's share of the card is in (`ggml_backend_vk_driver_mib`, `guppi_tick`); 0386: the drive tier's RAM cache gives RAM back under the free line and takes it again; 0387: mapped expert pages go back under the free line, any brain; 0393: the RAM cache's own mid-step give-back set to the free line; 0421: 0109 only where the driver registers the map, else pinned): measures the brain and the cards before load and sets chat size, chat memory types, expert cache, reading step; its live part (RAM watch, game mode) is driven from `server-context.cpp` (`guppi_tick`, `guppi_move`).
- `src/llama-table-window.{h,cpp}`: reading a big word table through a window (0479: one readable mapping on Linux, no mprotect per page).
- `src/llama-table-keep.{h,cpp}` (0305): a live row mask for the word-pair table (`LLAMA_TABLE_KEEP`) and its read counts (`LLAMA_TABLE_COUNT`); hooks in `src/models/qwen4exp.cpp` (`set_input`, `build_inp_ple`).
- `src/llama-prompt-prefetch.{h,cpp}` (0344): reads the word-table rows of a whole prompt into memory in the background (`LLAMA_PROMPT_PREFETCH=1`); the same hash as `set_input` in `src/models/qwen4exp.cpp`; started by `llama_prefetch_prompt` from `tools/server/server-context.cpp`. 0426: `LLAMA_PROMPT_PREFETCH_READ=1` reads the rows' pages with plain file reads first (file and offset in `llama_model::can_prefetch_file`).
- `tools/server/server-guppi.cpp` (0476): Vulkan whole-card plans keep `LLAMA_GUPPI_VK_WHOLE_SPARE_MIB` (512) more free for the driver's share; test `lamplight/tests/guppi.py`.
- `tools/server/server-guppi.cpp` (0506): GUPPI leaves `LLAMA_KQ_MASK_POS` (0026) off for brains with a sliding window (`LLAMA_GUPPI_MASK_POS_SWA=1` sets it); test `lamplight/tests/guppi-mask-swa.sh`.
- `tests/test-llama-archs.cpp` (0507): the Dory 2.0 rows name keys with `llama_arch_kv_name`, not `LLM_KV` (not exported from the Windows `llama.dll`).
- `src/llama-context.cpp` `memory_breakdown`, `src/llama-model.{h,cpp}` `can_output_sign`, `output_sign_size` (0478): a measuring load counts the MTP guesser's hidden rows and 1-bit head.
- `src/llama-memory-recurrent.{h,cpp}` `prepare`, `src/llama-memory-hybrid{,-iswa,-idx}.cpp` `init_batch` (0477): a step is cut again with one chat per part when a chat would lose its rollback snapshots.
- `src/llama-memory-recurrent.{h,cpp}` `state_write_trim`, `state_read_trim`, `state_rows_trim` (0558): a saved chat state carries only the pending rows in use.
- `src/models/gemma4.cpp` (0469): no row pruning before the KV-shared layers when the mask is positions (0026); test `lamplight/tests/gemma4-prune-mask-pos.sh`.
- `src/models/qwen4exp.cpp`, `src/models/models.h`, `src/llama-model.{h,cpp}`, `src/llama-hparams.h`, `src/llama-arch.{h,cpp}`, `gguf-py/gguf/{constants,gguf_writer}.py`, `conversion/qwen4exp.py` (0331): qwen4exp's second hash head `ple2` (keys `qwen4exp.ple2.*`, tensors `ple2_rows`, `ple2_token_mask`, `blk.N.ple2_proj`, `blk.N.ple2_gate`); off unless the file has it.
- `src/models/qwen4exp.cpp` (`build_ple2_add`, the layer loop), `src/models/models.h`, `src/llama-hparams.h`, `src/llama-arch.{h,cpp}`, `gguf-py`, `conversion/qwen4exp.py` (0333): `qwen4exp.ple2.layers`, the second head on many layers.
- `src/models/qwen4exp.cpp`, `src/llama-model.{h,cpp}`, `src/llama-arch.{h,cpp}`, `gguf-py/gguf/constants.py`, `conversion/qwen4exp.py` (0334): optional `ple2_table` (the second head's own table; no hidden rows).
- `conversion/qwen4exp.py`, `conversion/__init__.py` (0657): Agnes 3.1's class and layer type names, written as qwen4exp.
- `src/llama-one-copy.{h,cpp}` (new), `src/llama-model-loader.{h,cpp}` `one_copy_init` and `create_tensor`, `src/llama-model.{h,cpp}`, `src/llama-adapter.cpp`, `src/llama-model-saver.cpp`, `src/llama-ext.h`, `tools/server/server-guppi.cpp` `guppi_read_brain` (0669, 0670): one copy of the layers a file repeats (Agnes).
- `src/llama-graph.{h,cpp}` `build_moe_ffn` (`llm_graph_moe_latent`), `src/models/qwen4exp.cpp` (`load_block`, `build_layer_ffn`), `src/llama-arch.{h,cpp}`, `src/llama-hparams.h`, `src/llama-model.h`, `src/llama-model-saver.cpp`, `src/llama-quant.cpp`, `gguf-py/gguf/{constants,gguf_writer}.py` (0658): latent experts behind several down/up pairs (Edge0); off unless the file has them. Its converter is `lamplight/tools/edge0-to-gguf.py` (0659).
- `src/models/inkling2.cpp`, `inkling2-loop.cpp`, `raon1.cpp`, `raon1nano.cpp`, `tools/mtmd/models/inkling2v.cpp`: brain families.
- `common/parsers/inkling.cpp`: Inkling's tool-call parser.
- `ggml/src/ggml-cuda/moe-doorbell.{cu,cuh}`: the card and the processor working out experts at the same time.
- `ggml/src/ggml-cuda/fattn-back.{cu,cuh}`, `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_back.comp` (0404): the flash attention backward pass on the cards (0403's `GGML_OP_FLASH_ATTN_EXT_BACK`).
- `ggml/src/ggml-cpu/linattn-back.{h,cpp}`, `ggml/src/ggml-cuda/linattn-back.{cu,cuh}`, `ggml/src/ggml-vulkan/vulkan-shaders/{ssm_conv_back,ssm_scan_back,gated_delta_net_back}.comp` (0400-0402): gradients through linear attention (SSM conv, Mamba-2 scan, gated delta net) for the backward pass.
- `ggml/src/ggml-cuda/wddm-budget.{cu,cuh}`: card memory planned by Windows' own budget.
- `ggml/src/ggml-cuda/mmid-back.{cu,cuh}`, `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_id_back.comp` (0406-0408): the expert product's backward for its input (`GGML_OP_MUL_MAT_ID_BACK`), for calibration's activation gradients.
- `ggml/src/ggml-moe-plan.h`, `ggml/src/ggml-cuda/moe-plan.{cu,cuh}`, `ggml/src/ggml-vulkan/vulkan-shaders/moe_plan.comp`, `moe_fill.comp` (0366; 0375: the fill copies by the host's and the bank's strides; 0533: on CUDA the fill can run on a stream of its own, `ggml_cuda_moe_async`, with waits in the compute loop of `ggml-cuda.cu`, a second pass in `mmvq.cu` and `ggml_cuda_moe_fill_hoist`; 0534: on Vulkan `ggml_vk_build_graph` places the fill's waits, on by GUPPI, 0535): the expert cache's plan and fill inside the graph, as internal ops (`ggml_internal_op_id`, `GGML_INTERNAL_OP_PARAMS` in `ggml-impl.h` / `ggml.h`, after upstream's; CPU reference in `ggml-cpu/ops.cpp`).
- `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-*q3_0*`, `*q2_kv*`: flash attention for our chat memory types.
- `ggml/src/ggml-rpc/scut.{h,cpp}`, `scut-seal.h`: SCUT, the faster card-sharing link.
- `ggml/src/ggml-cuda/flyx/` (22 files, 0232-0234, 0283): FLYX's 1-16 row round kernels, decoder and tuning tables (enwove/flyx, Apache-2.0; its `LAMPLIGHT.md` says what changed).
- `ggml/src/ggml-cuda/libtrellis/` (10 files, 0139): the NariQ trellis decoder library.
- `tools/server/flyx/` (22 files, 0272): FLYX's document readers, vendored unchanged (Apache-2.0, `flyx/LICENSE`, `flyx/NOTICE`).
- `common/imatrix-loader.{h,cpp}` (0217): importance-matrix reading for `llama-quantize --target-size`.
- `ggml/src/ggml-cuda/template-instances/` (37 new files) and `ggml/src/ggml-vulkan/vulkan-shaders/` (25 new files) in all: kernel instances and shaders for our types and rounds.
- `ggml/src/ggml-vulkan/vulkan-shaders/` (4 files): Vulkan shaders.
- `conversion/raon.py`, `raon1_nano.py`, `models/templates/KRAFTON-Raon-1-mini-preview.jinja`: KRAFTON's Raon-1.
- `lamplight/bench/standin/`, `.github/workflows/standin.yml` (0291): the cloud stand-in bench; no llama.cpp file changes (Dec 8: `q4-heads.sh`/`q4-heads.py` make old/new Qwen 4 MTP-only files on the pod with `convert_hf_to_gguf.py --mtp` and `llama-quantize`, both unchanged).
- `lamplight/ci/linux-build.sh`, `.github/workflows/lamplight.yml`, `lamplight/ci/publish.sh` (0653): NVIDIA's CUDA runtime as its own release download; no llama.cpp file changes.
- `lamplight/tools/mtp-head-id.py`, `.github/workflows/mtp-head-id.yml` (0319): which MTP head a GGUF carries; no llama.cpp file changes.
- `models/templates/nvidia-Nemotron-Labs-Cascade-3-30B-A3B.jinja` (0395): Nemotron-Labs Cascade 3's chat template (the brain runs on `nemotron_h_moe` unchanged); checked in `tests/test-chat.cpp`.
- `conversion/nemotron.py`, `src/models/nemotron-h.cpp` (0396): cut Nemotron-H MoE brains (per-layer expert counts from config or router rows; the loader checks router rows against the count array).
- `src/llama-kv-cache.cpp` (`tree_rounds`), `src/llama-memory-hybrid-idx.cpp` (`tree_pools`), `src/llama-batch.cpp`, `src/llama-graph.cpp`, `src/models/qwen4exp.cpp` (0412): guess trees on Qwen 4 (indexer pools per branch, n-grams of ancestors, the n-gram convolution's own window) and rounds that grow over several decodes.
- `src/llama-context.{h,cpp}` (`graph_slots`, `sched_last`), `ggml/src/ggml-backend.cpp` (`ggml_backend_sched_new_shared`), `ggml/src/ggml-alloc.c` (`ggml_gallocr_set_owner`) (0416): the last few small graphs stay ready, each with its own scheduler inside the big one's compute buffers.
- `common/spec-tree.h`, `common/speculative.{h,cpp}` (0413, 0415): trees of guesses from an MTP head with a calibration learned during the reply; `tools/server/server-context.cpp` `tree_rounds_settle` (0414): trees of several chats checked in one batch.
- `ggml/src/ggml-cuda/libtrellis/` `gemm_i8.cu`, `common.cuh`, `libtrellis.h`, `ggml/src/ggml-cuda/trellis.cu`, `ggml/src/ggml-vulkan/vulkan-shaders/trellis_q8_runs.comp` (new) and `ggml-vulkan.cpp` (0410): coded experts with 64-point Hadamard sides and K % 128 == 64 on CUDA's card path; Vulkan's input side fused into the int8 input. `tests/test-backend-ops.cpp` trellis expert cases; `lamplight/bench/trl64/` card kit.
- `ggml/src/ggml-gdn-fuse.h` (new), `ggml/src/ggml-cuda/{ggml-cuda.cu,ssm-conv.*,gated_delta_net.*}` (0417), `ggml/src/ggml-vulkan/vulkan-shaders/{ssm_conv_state,gdn_inputs}.comp` (new) and `ggml-vulkan.cpp` (0418, 0419): the conv state and the inputs of a delta-net layer fused into one kernel each, on by default (0419 off). `tests/test-backend-ops.cpp` `test_ssm_conv_state`, `test_gdn_prologue`.
- `src/llama-batch.cpp` / `.h` `split_equal`, `src/llama-memory-hybrid-idx.cpp` `init_batch` (0411): with one KV stream, a prompt step of more than `LLAMA_IDX_MULTI_SEQ_MAX` tokens holds one slot (qwen4exp's indexer memory).
- `src/llama-memory-hybrid-idx.cpp` / `.h` `kpool_build_state`, `set_input_kpool`, `get_n_kpool*`; `src/models/qwen4exp.cpp` `build_inp_kpool`, `build_qsa_sel`; `ggml/src/ggml.c`, `ggml-cpu/ops.cpp`, `ggml-cuda/top-k-mask.cu` `top_k_mask`; `tests/test-backend-ops.cpp` `test_top_k_mask` (0420): one indexer pool table per slot of a step.
- `tools/server/server-guppi.cpp` GUPPI plan, after the prompt prefetch (0424): turns 0420 on for qwen4exp with several slots.
- `src/models/qwen4exp.cpp` `load_arch_hparams`, `build_hc_mix`, `build_layer_attn`; `src/llama-model.cpp` arch lists; `src/models/inkling2.cpp` depth mix (0459): fixes from newer llama.cpp.
- `src/llama-memory-hybrid-idx.cpp` `kpool_layout_update` (0460): an edit at the end keeps the earlier pools.
- `ggml/src/ggml-cuda/ggml-cuda.cu` norm-scale-rotate fusion, batched products, `cumsum.cu`, `out-prod.cu` (0461): fixes from newer llama.cpp.
- `ggml/src/ggml-vulkan/ggml-vulkan-buffers.cpp`, `ggml-vulkan.cpp`, shaders `topk_radix_select.comp`, `mul_mm_cm2.comp`, `mul_mat_vec_base.glsl`, `rms_norm.comp`, `unary.comp` (0462): fixes from newer llama.cpp.
- `tools/server/server-context.cpp` `abort_all_slots`, `cache_idle_slots`; `tools/server/server-chat.cpp`; `common/parsers/qwen3-coder.cpp`; `src/llama-grammar.cpp` (0463): fixes from newer llama.cpp.
- `tools/server/server-context.cpp` POST /context `cache_ram_mib` (0278): the RAM cache of chats sized live.
- `src/llama-context.cpp` `graph_max_nodes` (0168): 16 more graph nodes a layer for brains on the default budget. `src/llama-vocab.cpp` `load` (0169, off): GLM turn-end tokens.
- `src/llama-context.cpp` `decode`, `ggml/src/ggml-alloc.c`, `ggml/src/ggml-backend.cpp` (0464): fixes from newer llama.cpp.
- `src/llama-context.cpp` `set_embeddings_layer_inp_attn`, `src/models/qwen4exp.cpp` layer loop, `common/speculative.cpp`, `conversion/qwen.py` (0465): DFlash drafts that read the attention input.
- `tools/server/server-guppi.cpp` GUPPI plan, before the borrowed-reading block (0425): Qwen 4 on CUDA reads with its own step (`LLAMA_MOE_CACHE_BORROW=0`); since 0422 Mistral 5 Nano and since 0509 Hy4.1 flash too (`LLAMA_GUPPI_CUDA_OWN_STEP_ARCHS`).
- `src/llama-model.cpp` loader host-buffer branch, `include/llama.h` `llama_pin_experts_live`, `src/llama-context.cpp`, `src/llama-moe-cache.cpp` (0109 runs let go), GUPPI tick (0423): pinned and registered experts give RAM back under GUPPI's free line; 0495 fixes the alignment check. 0497: take-back in one copy; 0498: by file reads. 0622: the word table in its own buffer, moved onto the file's map after the load (`LLAMA_EMBD_MAP=1`); 0623: `tools/server/server-guppi.cpp` sets it when RAM is tight, only with `LLAMA_GUPPI_EMBD_MAP=1` (off: writes 6-10% slower on npc).
- `ggml/src/ggml-cuda/ggml-cuda.cu` CUDA host buffer type: a warning when pinned memory is refused; `tools/server/server-guppi.cpp` pinned-memory cap in the plan (0496).
- `common/common.cpp` `common_init`: Windows crash report (0499). `src/llama-moe-cache.cpp` drive ring and RAM cache count refused pinned memory as plain (0500). `tools/server/server-guppi.cpp` puts read-back pinned tables in place at once (0501). RAM cache classes reserved before their lists are made (0502). `src/llama-context.cpp` `sched_reserve` halves a reading step that would take over half of the expert cache (0503). `ggml/src/ggml-cuda/top-k.cu`: one- and two-row top-k off CUB DeviceTopK, so ties are the same run to run (0504).
- `ggml/src/ggml-alloc.c`, `ggml/src/ggml-backend.cpp`, `src/llama-context.cpp` a guesser in the main brain's compute buffers, `tools/server/server-guppi.cpp` its count (0466) and where it is on (0475).
- `ggml/src/ggml-vulkan/vulkan-shaders/gated_delta_net_cm2_v2.comp` newer delta-net shader for RTX cards, `GGML_VK_GDN_CM2_V2` (0467).
- `src/llama-graph.{h,cpp}` `moe_router_inp` and the guess block of `build_moe_ffn`, `src/models/hy-v4-flash.cpp` `build_latent_moe`, `src/llama-moe-cache.cpp` `la_next`, `la_ok`, `sl_begin`, `sl_end`, `sl_lose` (0539): the look-ahead for Hy4.1 flash and next to the lent reading memory.
- `src/models/nemochonk.cpp` `build_guess_inp`, the guess block of `build_moe_ffn` (0605): the look-ahead for Mistral Nano 5. GUPPI turns it on on CUDA (`tools/server/server-guppi.cpp`, 0606).
- `src/llama-graph.{h,cpp}` `can_reuse_attn_mask`: masks that never have cell lists keep their graph with several chat slots (0494).
- `src/llama-moe-cache.cpp` `sl_*`, `src/llama-context.cpp` `moe_scratch_*`, `ggml/src/ggml-alloc.c` `ggml_gallocr_get_chunk`: the working memory only big reading steps use holds experts while writing (0511; 0515 keeps less for small batches). `tools/server/server-guppi.cpp` `lend_archs` turns it on (0513, 0514, 0516).
- `ggml/src/ggml-backend.cpp` `ggml_backend_buffer_new_alias`: a second handle on a buffer with another usage (0512).
- `ggml/src/ggml-vulkan/ggml-vulkan-buffers.cpp` `ggml_vk_host_malloc`: pinned host memory refused when it would be the card's own memory (0517); `tools/server/server-guppi.cpp` `guppi_pin_cap_mib` counts the pinning cap on Vulkan too (0518). `ggml/src/ggml-vulkan/ggml-vulkan.cpp` `get_fa_tuning_params`: lab key keeping flash attention off coopmat2 (0519); `ggml_backend_vk_device_made` + `tools/server/server-guppi.cpp` (after `llama_host_ram_mib`): GUPPI turns coopmat2 off with a 1024 MiB spare on Vulkan when RAM is short of the experts (0520).
- `ggml/src/ggml-backend.cpp` `ggml_backend_sched_require_backend` (0522); `src/llama-arch.cpp` + `src/llama-model-loader.cpp` `attn_output_a` kept out of AMX memory (0523); `src/llama-kv-cache.cpp` `kv_can_store` (0524); `tools/server/server-guppi.cpp` `host_over` (0524), `guppi_all_files` (0525), a guesser's experts to RAM (0526) or the guesser left out (0537), no processor share of the misses beside the drive tier (0547); `src/llama-context.cpp` `moe_slow_scratch` (0536, in step with `ggml-cuda/mmq.cu` `ggml_cuda_should_use_mmq`); test `lamplight/tests/dsv41-guppi.py`.
- `ggml/src/ggml-cuda/{common.cuh,mmf.cu,mmvf.cu,solve_tri.cu,ggml-cuda.cu}` `ggml_cuda_float_mul_f32`, `ggml/src/ggml-vulkan/ggml-vulkan.cpp` `ggml_vk_float_mul_f32` and `f32_map`: products of float weights in 32 bits, for measuring (0624).
- `ggml/src/ggml.c` `ggml_add_gram` (kernels in `ggml-cpu/ops.cpp`, `ggml-cuda/add-gram.cu`, `add_gram.comp`), `src/llama-graph.cpp` `place_input_sums`, `src/llama-context.cpp` `set_input_sums`: sums of x x^T of what chosen matrices read, beside the graph (0625). `tools/input-sums/` (new tool `llama-input-sums`): writes them for a text (0626).
- `src/llama-memory.h` `grow_*`, `src/llama-kv-cache.cpp` `grow_to`, `src/llama-context.cpp` `grow_from`, `grow_room`, `grow_to`, `src/llama-moe-cache.cpp` `use_take`, `use_put`, `tools/server/server-context.cpp` `chat_room_tell`: a chat memory that starts small and grows on the card (0634). `tools/server/server-guppi.cpp` `n_grow`: GUPPI plans it (0635), by itself on CUDA (0638) and Vulkan (0640). `ggml/src/ggml-alloc.c` `caps`: a guesser's graphs are placed in the pieces of the brain's working memory (0636). Since 0614 also beside the drive tier and the RAM cache (`ram_take`, `ram_put`) and with Turbo (`turbo_home`; 0656: Vulkan too).
- `ggml/src/ggml-cuda/{common.cuh,fattn-common.cuh,fattn.cu,ggml-cuda.cu,mmvq.cu}` `ggml_cuda_exact_*`, with `src/llama-context.cpp`, `src/llama-model-loader.cpp` and `common/speculative.cpp` `spec_exact_rows_cap`: checks of up to 16 rows with plain decoding's bits on NVIDIA (0552). `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vecq*` `EXACT_SUMS`: the same for Vulkan's 8-bit activations (0553). `mul_mat_vecq_iq23.comp`: 8-bit activations for IQ2 and IQ3 weights (0554, `GGML_VK_ROUNDS_Q8`). `tools/server/server-guppi.cpp` turns these keys on for dense brains with a DFlash guesser (0555). It also shrinks the guesser's own memory (0567); `src/llama-graph.cpp` `rows_early` copies the rows kept for it as soon as they exist (0568). `ggml-vulkan.cpp` `ggml_vk_keep_home` tells the driver what to keep on the card (0569). Tests: `tests/test-round-rows.cpp`, `lamplight/tests/round-graph.cpp`.
- `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vecq_iq23_group.glsl`, `mul_mat_vecq_funcs.glsl`, `mul_mat_vec_moe*.comp/.glsl`: 8-bit activations for IQ4_NL, for experts (0581) and for the merged expert kernels (0582). `gated_delta_net.comp` `ONE_SUM`: one reduction a token (0585). `ggml/src/ggml-cpu/ops.cpp` softmax: fewer passes (0586, upstream).
- `ggml/src/ggml-backend.cpp` `ggml_sched_tap`, `ggml/src/ggml-impl.h` `ggml_graph_tap`, hooks in the node loops of `ggml-cuda.cu`, `ggml-vulkan.cpp` and `ggml-cpu.c`: the eval callback without stops (0549), used by `llama-imatrix`, `llama-act-dump` and `llama-cvector-generator` through `common/common.cpp` `common_collect_tap`.
- `src/models/nemochonk.cpp`, `src/models/dory2.cpp`: control vectors and the refusal dial (0615); `src/llama-adapter.h` `graph_place_*`, `src/llama-graph.cpp` `cvec_at`, `llama_adapter_cvec_has_place`: which places a graph has, so the server can refuse where there are none (0616); `tools/cvector-generator`: stops on lists of different lengths (0617).
- `src/models/nemotron-h.cpp`: `l_out` and the control vector after every layer (0550).
- `src/llama-graph.cpp` `build_trace_*`, `src/llama-context.cpp` `set_keep_trace`, `ggml/src/ggml.c` `ggml_graph_place_aside` and `ggml_sum_sqr_runs` (kernels in `ggml-cuda/sumrows.cu`, `sum_sqr_runs.comp`, `ggml-cpu/ops.cpp`), `ggml/src/ggml-backend.cpp` `ggml_backend_sched_split_graph`: the server trace's mass, neurons and heads worked out on the card in nodes that the backends don't see when they order the graph (0551).
- `ggml/src/ggml-backend.cpp` `ggml_backend_dev_true_free`: free card memory held to what the whole card has left (0579); `tools/server/server-guppi.cpp` turns it on for experts on CUDA and for dense brains on Vulkan (0650, 0652).
- `tools/server/server-guppi.cpp` GUPPI plan, the layout sort before the fit (0654, on by default since 0655; `LLAMA_GUPPI_VK_Q8_CHAT=0` off): Dory 2 (or the arches in `LLAMA_GUPPI_VK_Q8_CHAT_ARCHS`) whole on one Vulkan card tries the q8_0 chat before f16.
- `ggml/src/ggml-vulkan/ggml-vulkan-buffers.cpp` `ggml_vk_create_buffer_device`: times each big new card buffer and asks again when it sits in the PC's RAM (0572; GUPPI sets it for brains with experts, 0591, and dense ones with a DFlash guesser, 0592); `ggml/src/ggml-alloc.c` logs when working memory is made again.
- `src/llama-moe-focus.{h,cpp}`: measures which experts carry the answers, keeps those on the card and in RAM and stops streaming the least important (0527), with a lab trace (0529) and a choice that follows the topic (0531), paused in the warm-up (0540, `common/common.cpp`), counted without splitting a merged kernel (0548, 0573); hooks in `src/llama-graph.cpp` `build_moe_ffn`, `src/llama-context.cpp` `process_ubatch`, `src/llama-moe-cache.cpp` `focus_place`. `tools/server/server-guppi.cpp` turns it on with Turbo (0528, by itself on CUDA since 0532 and on Vulkan since 0541); its plan check goes on until the chat fits (0530).
- `src/llama-moe-standin.{h,cpp}`: while writing, plays an expert that isn't loaded with one that is where little is lost, and reads and writes files of expert scores (0608, 0609); hooks in `src/llama-graph.cpp` `build_moe_ffn`, `src/llama-moe-cache.cpp` `copy` and `bg_*`. `tools/server/server-guppi.cpp` turns it on with `LLAMA_GUPPI_STANDIN=1` (0610, 0612).
- `tools/server/server-context.cpp` `ckpt_fork_pos`: a context checkpoint where a prompt parts from the last one (0570).
- `tools/server/server-context.cpp` `live_lora_load`, `live_lora_unload`, `lora_memory_stale`; `server-task.{h,cpp}` `server_prompt::lora`; `server-common.cpp` `lora_memory_key`; `common/common.cpp` `g_kept_lora`, `lora_load`, `lora_free`: LoRAs loaded, freed and switched on a running server (0595-0597).
- `ggml/src/ggml-cuda/ggml-cuda.cu` `ggml_cuda_get_lora_id_path`, `ggml_cuda_try_fuse_lora_tail`, `lora-b.{cu,cuh}` (new), `mmvf.{cu,cuh}`; `ggml/src/ggml-vulkan/ggml-vulkan.cpp` `ggml_vk_lora_tail_*`, `vulkan-shaders/mul_mat_vec_base.glsl` `lora_tail()`: a LoRA's products on the card without stops, and its last steps in one kernel (0598-0600). `tests/test-backend-ops.cpp` `test_lora_delta`. `common/arg.cpp` `--lora-scaled` with Windows paths (0601). `src/llama-adapter.cpp` `llama_lora_expert_card_buft`: a LoRA's part on experts in RAM on the card (0602); `tools/server/server-guppi.cpp` turns it on (0603).
- `src/llama-moe-cache.cpp` `dt_*`: with the drive tier, map pages of experts and the word table go back before the RAM cache is cut (0574).
- `ggml-cuda.cu`, `ggml-vulkan.cpp` `*_device_offload_op`: expert products have their own smallest batch; `server-context.cpp` `ckpt_min_piece`: no cut for a tiny prompt piece (0578).
- `src/llama-vocab.cpp` `tokenize_threads`: long texts on several threads (0583). `common/speculative.cpp` `n_rest`, `window()` and `server-context.cpp`: a DFlash guesser with a window skips the start of a prompt (0584; `server-guppi.cpp` turns it on, 0588, and 8-bit activations on Vulkan, 0587).
- `common/common.h` `by_hand`, `common/arg.cpp`, `common/preset.cpp`: which options the user set (0631). `tools/server/server-guppi.{h,cpp}` `guppi_mtp_beside`, `guppi_mtp_check` (0629), `guppi_same_card` (0630), `hand()` (0631), `guppi_guess` (0632, hooks in `server-context.cpp`); `server-context.cpp` prompt reuse (0633).
- `src/llama-context.cpp` before `create_memory`: a sliding window with room for borrowed reading steps (0643). `tools/server/server-context.cpp` `expert_trace_end`: why a trace is missing (0644). `server_expert_trace::cb_eval`: only the node itself, not what is made from it (0647). `tools/server/server-guppi.cpp` `guppi_layer_cards`: the loader's rule for which card a layer goes to, repeated (0648).
- Phones: no llama.cpp file is changed; `lamplight/ci/android-build.sh` and `lamplight/ci/ios-build.sh` hold the settings, `ggml/src/CMakeLists.txt` (`android_armv*`) the processor variants (0561, 0562).
- `src/llama-moe-focus.{h,cpp}`: measures which experts carry the answers, keeps those on the card and in RAM and stops streaming the least important (0527), with a lab trace (0529) and a choice that follows the topic (0531), paused in the warm-up (0540, `common/common.cpp`), counted without splitting a merged kernel (0548); hooks in `src/llama-graph.cpp` `build_moe_ffn`, `src/llama-context.cpp` `process_ubatch`, `src/llama-moe-cache.cpp` `focus_place`. `tools/server/server-guppi.cpp` turns it on with Turbo (0528, by itself on CUDA since 0532 and on Vulkan since 0541); its plan check goes on until the chat fits (0530).
- `src/models/aion.cpp`, `src/models/qwen3.cpp` Aion Instruct (0468).
- `src/models/dory2.cpp` Dory 2.0, `src/models/delta-net-base.cpp` and `ggml/src/{ggml-cpu/ops.cpp,ggml-cuda/gated_delta_net.cu,ggml-vulkan/vulkan-shaders/gated_delta_net.comp}` its 64 x 32 delta-net state (0487); `tools/imatrix/imatrix.cpp` its loop matrices (0488).
- `src/models/hy-v4-flash.cpp` Hy4 flash and Hy4.1 flash, its word table's read-ahead in `src/llama-prompt-prefetch.cpp`, its pictures in `tools/mtmd/models/hy-v4.cpp`, where squeezed per-head matrices may live in `src/llama-model-loader.cpp` (0490).
- `tools/server/server-task.cpp` `server_prompt_cache::keep_line`: saved chats keep GUPPI's free RAM (0576).
- `common/ngram-suffix.{h,cpp}` + `common/speculative.cpp` `common_speculative_impl_ngram_suffix`: the repeat guesser, from all text read or written since the start (0556); `tools/server/server-guppi.cpp` puts it beside MTP (0557, 0559) and counts its RAM (0575).
- `src/models/dfly.cpp`, `src/llama-dfly.h` Hy4.1 flash's guesser DFly 2.1, run by `src/llama-context.cpp` `dfly_draft` on the picks `dfly_capture` keeps, `common/speculative.cpp` `draft-dfly` (0492).
- `src/models/quark.cpp` Quark, its memory in `src/llama-model.cpp` (0474).
- `src/models/domyn-edge.cpp` Domyn Edge 4B (0473).
- `src/models/minicpm5-moe.cpp` MiniCPM5 MoE (0472).
- `src/models/dflash.cpp`, `src/models/spark2-5.cpp` DSpark drafts for Spark 2.5, exact gelu (0471).
- `src/models/minimax-m3.cpp` MiniMax M3.1, sparse layers listed in the file (0470).
- `tools/server/server-guppi.cpp` GUPPI plan, before `n_seq` and at `chat_floor` (0427): several chats of a brain with experts share one chat memory (`p.kv_unified`) with the one-chat floor; with `LLAMA_GUPPI_SLOT_UNIFIED=0` one 64K floor shared by the slots (at least 8192 each).
- `ggml/src/ggml-cuda/{ggml-cuda.cu,dsv4-hc.*}`, `ggml/src/ggml-vulkan/ggml-vulkan.cpp` / `ggml-vulkan-types.h` (0430): sigmoid and scale fused into `DSV4_HC_POST` when the input scale is shared; `tests/test-backend-ops.cpp` `test_dsv4_hc_post`.
- `ggml/src/ggml-vulkan/vulkan-shaders/top_k_mask.comp` (new), `ggml-vulkan.cpp` `ggml_vk_top_k_mask` (0431): the kernel behind `build_qsa_sel` on Vulkan.
- `ggml/src/ggml-vulkan/{ggml-vulkan.cpp,ggml-vulkan-common.h,ggml-vulkan-types.h}` `vk_cached_graph`, `ggml_vk_graph_*` (0432): recorded commands kept and submitted again for a graph that repeats; `tests/test-backend-tensor.cpp`.
- `ggml/src/ggml-vulkan/vulkan-shaders/{mul_mat_vec_moe.comp,mul_mat_vec_moe_dot.glsl}` (new), `ggml-vulkan.cpp` `ggml_vk_moe_*` (0433): the fused expert kernels; GUPPI turns them on for Qwen 4 with MTP on Vulkan in `tools/server/server-guppi.cpp`.
- `ggml/src/ggml-cuda/mmvq.{cu,cuh}` `mul_mat_vec_q_group_*` (0434), `mul_mat_vec_q_moe_sum` (0436); `ggml-cuda.cu` `ggml_cuda_fusion_reorder_mul_mat_vec_q`, `ggml_cuda_put_expert_views_first` (0435), `ggml_cuda_try_fuse_moe_down_sum`: fewer launches per layer, off by default.
- `ggml/src/ggml-cuda/{mmvq,mmid,mmvf,concat}.cu` (0437, 0438, 0439, 0443) and `ggml/src/ggml-vulkan/vulkan-shaders/{get_rows,get_rows_quant,topk_moe}.comp` (0441, 0442): small upstream kernel ports, each behind its own key.
- `src/models/qwen4exp.cpp` `qsa_top_k_rows`, `build_attn_qsa`; `ggml/src/ggml-cpu/ops.cpp` and `ggml/src/ggml-cuda/top-k-mask.cu` `top_k_rows` (0444): Qwen 4's attention over lists of picked cells; GUPPI turns it on for Qwen 4 with MTP on CUDA in `tools/server/server-guppi.cpp`.
- `ggml/src/ggml-vulkan/ggml-vulkan.cpp` `ggml_vk_flash_attn` and `vulkan-shaders/flash_attn*` (0445): keys and values read through a list of rows, off by default.
- `ggml/src/ggml-vulkan/vulkan-shaders/top_k_rows.comp` (new), `ggml-vulkan.cpp` `ggml_vk_top_k_rows` (0446): the lists of picked cells made on the card.
- `ggml/src/ggml-cuda/fattn-common.cuh` `launch_fattn`, `fattn.cu`; `ggml/src/ggml-vulkan/ggml-vulkan.cpp` `dequant_cache` (0447): sparse attention over a quantized chat memory, off by default.
- `tests/test-table-read.cpp`, `tests/CMakeLists.txt` (0457): lab probe timing scattered reads of a GGUF table (map, map + prefetch hint, buffered, unbuffered); no engine change.
- `ggml/src/ggml-vulkan/vulkan-shaders/topk_nary_search.comp`, `ggml-vulkan.cpp` (nary top-k pipelines, device open), `ggml-vulkan-types.h`; `tests/test-backend-ops.cpp` `test_top_k_relu` (0450): Vulkan top-k counts its search ranges with subgroup ballots, off by default.
- `common/arg.cpp` `--nextn` (0428): also for `test-export-graph-ops`, so MTP-in-file brains export their graph ops.
- `src/models/qwen4exp.cpp` `qsa_tiers_way`, `build_qsa_sel` (gather), `build_attn_qsa`, `build_layer_attn`, `src/models/models.h`; `src/llama-graph.{h,cpp}` `build_attn_inp_kv_impl` (tier slots in mode 1); `src/llama-kv-cache.cpp` ring skip and `set_input_tier_fill`; `src/llama-memory-hybrid-idx.cpp` `LLAMA_KV_IDX_TYPE` (0543): Progressive Memory on Qwen 4's QSA and MTP block; kit `lamplight/bench/kv-tiers-qsa/`.
- `src/llama-grow.{h,cpp}`, `tools/grow-get/` (0299): loading a brain while it downloads, and the downloader that feeds it
  (`lamplight/handoffs/grow-load.md`). The loader (`src/llama-model-loader.cpp`) and the expert cache wait for each byte range.
- `lamplight/bench/together/` (0645, 0646): the shared test runner; no llama.cpp file changes (it reads `timings` from `tools/server/`).
- `lamplight/bench/amd/`, `.github/workflows/amd-bench-vulkan.yml` (0542, 0668 watch-heat closes only its own server): AMD bench kit; no llama.cpp file changes (it exercises `ggml/src/ggml-vulkan/` and `ggml/src/ggml-hip/`).
- `lamplight/bench/cascade3/` (0409): the Cascade 3 stand-in kit; no llama.cpp file changes.
- `lamplight/bench/stockrace/` (0391): Lamplight against stock llama.cpp on the main brain, a stand-in kit; no llama.cpp file changes.
- `lamplight/bench/standin/tool-limits.py` (0297): tool-result and reply limits (row `tl-35b`); no llama.cpp file changes. `tool-limits-desktop.ps1`: the same on the owner's desktop as one job-queue job.
- `lamplight/bench/standin/dispatch.mjs` (0453): a chosen-card pod with its own cap lives cap / (real price + disk); test `lamplight/tests/standin-life.mjs`. No llama.cpp file changes.
- `lamplight/bench/standin/dispatch.mjs` (0455): a request's own cards go card first, each on both clouds (`tries` in `rent`); test `lamplight/tests/standin-life.mjs`. No llama.cpp file changes.
- `lamplight/bench/standin/dispatch.mjs` (0456): own-cap card requests get one pod only, no retry pod (`onePod`); test `lamplight/tests/standin-life.mjs`. No llama.cpp file changes.
- `lamplight/tests/{act-experts,moe-lora-share,replay-long,qwen4-prep}.py`, `lamplight/bench/stockrace/pod-bench.sh` (0481): find llama.cpp's files in `llama.cpp/` after 0452. No llama.cpp file changes.
- `lamplight/bench/standin/start.sh` (0480): each pod logs its host (CPU, cores, RAM limits, PCIe link, copy speed) into host.txt and host-pcie.csv. No llama.cpp file changes.
- `src/models/dflash.cpp` `dflash_head_is_split`, `dflash_on_host`, `dflash_gather_scores`; `src/llama-model.cpp` `llama_meta_device_get_split_state`; `ggml/src/ggml-backend-meta.cpp` `handle_per_row` (0482): guessers that search the word scores, with split mode tensor.
- `src/llama-context.cpp` `supports_embd_row`, `src/models/dflash.cpp` `build_inp_target_features`, `common/speculative.cpp` `common_base_params_to_speculative` (0483): a guesser on one card or the processor beside a split target.
- `ggml/src/ggml-backend-meta.cpp` `is_one_row_on_one_card` (0484): split mode tensor with one key/value head.
- `ggml/src/ggml-backend-meta.cpp` `ggml_backend_meta_ctx_card_sizes`, `src/llama-memory.cpp` `add_breakdown`, `src/llama-context.cpp` `memory_breakdown`, `common/fit.cpp` `common_memory_breakdown_rows`, `tools/server/server-guppi.cpp` (0486): split mode tensor counted and planned card by card, DFlash guessers measured beside their brain.
- `lamplight/bench/dflash-split/` (0482): the two-card kit; no llama.cpp file changes.
- `lamplight/bench/standin/dispatch.mjs` (0485): `Standin-Card: a5000x2` rents a pod with several cards, priced for all of them; tests `lamplight/tests/standin-cards.mjs`, `standin-life.mjs`. No llama.cpp file changes.
- `lamplight/bench/standin/dispatch.mjs` (0458): CPU pods ask for 80 GB disk (RunPod's limit); test `lamplight/tests/standin-life.mjs`. No llama.cpp file changes.
- `tools/server/server-http.cpp` (0303): `LAMPLIGHT_HEALTH_LOADING` lets `/health` answer 204 while the model loads (the `middleware_server_state` check in `init_listener`).
- `tools/act-dump/act-dump.cpp` (0315; 0327 `--act-tensors` per-expert files, `--act-step`; 0332 qwen4exp `l_last` hc mean, `--act-at in` = `layer_inp`) and the `ffn_moe_in` name in `build_moe_ffn` (0327).
- `src/llama-adapter.{h,cpp}` (0326): `llama_adapter_lora::moe_heal`, read from `adapter.lora.moe_heal`; `src/llama-graph.{h,cpp}` `llm_graph_lora_moe` and `build_lora_mm_id`'s new `lm` argument; `src/llama-moe-cache.{h,cpp}` `get_own_mask`, `get_standin_heal`, `llama_moe_lora_share_on`, `llama_moe_standin_heal_mode`, `llama_moe_lora_is_heal`: LoRAs next to the processor share, and heal adapters for expert stand-ins.
- `src/models/ergo.cpp`, `conversion/ergo.py` (0312): Amazon Ergo, and cut Ergo with a different expert count per layer (`llama_hparams::n_expert_arr`, `n_expert_layer()`, `n_expert_varies()` in `src/llama-hparams.{h,cpp}`; the per-layer checks in `llama_model_base::load_hparams`; the refusals in `llama-context.cpp`, `llama-adapter.cpp`, `llama-expert-tiers.cpp`).
- `src/models/nemochonk.cpp`, `conversion/nemochonk.py` (0349): Mistral 5 Nano / Flash, ported from upstream #35028/#35052/#35206 (hooks: `build_attn` mask argument, `build_relu_clamp`, `hparams.ssm_householder_count` in the recurrent memory and `delta-net-base.cpp` replay, `create_memory` hybrid-idx list). 0351: `build_route_ahead` (early picks into the expert cache's route-ahead map). 0364: `src/llama-context.cpp` turns 0026's `kq_mask_pos` off for this arch (its indexer reads the mask table). 0618: `build_gdp` passes its 3 updates per word to `delta-net-base.cpp` `build_recurrent_attn`, which keeps word-end snapshots for the MTP rollback.
- `tools/server/server-context.cpp`, `server-task.h`, `server-context.h`, `server.cpp`, `common/arg.cpp`, `common/common.h` (0315):
  the live control vector (`--live-control-vector`, `GET/POST /control-vector`), lab only, off. The engine side is
  upstream's own `llama_set_adapter_cvec` (`src/llama-adapter.cpp`, `llama_adapter_cvec::apply`), unchanged.
- `tools/act-dump/` (0315, new tool `llama-act-dump`, listed in `tools/CMakeLists.txt`): the hidden state after every
  layer for a prompt list, read through the scheduler's eval callback (`l_out-<il>` tensors). Lab only.
- `src/llama-adapter.{h,cpp}`, `src/llama-context.{h,cpp}`, `include/llama.h`, `src/models/qwen35.cpp`, `qwen35moe.cpp`,
  `qwen4exp.cpp`, `tools/server/server-context.cpp`, `common/arg.cpp`, `common/common.h`, `tests/CMakeLists.txt` (0329):
  Bob's live refusal dial (`--refusal-dial`, `POST /context {"refusal"}`, `/props refusal_dial`), off. A gated projection
  added to upstream's control-vector adapter (`llama_adapter_cvec::gate_set/gate_apply`, `llama_set_adapter_cvec_gate`);
  Qwen 4's graph now calls `build_cvec`; `--control-vector-scaled` splits at the last `:`.
- `src/models/inkling2.cpp`, `tools/server/server-context.cpp` (0330): Inkling 2 calls `build_cvec` (layers and word
  lookup); the refusal dial's `mtp` place only when an MTP layer runs.
- `src/llama-adapter.{h,cpp}`, `src/llama-graph.{h,cpp}`, `src/llama-context.{h,cpp}`, `include/llama.h`,
  `tools/server/server-context.cpp`, `tools/server/server-common.{h,cpp}` (0440): the refusal gate's threshold per place and
  whole cut, its lean kept as a graph output and counted per sequence and position after each ubatch, `thresholds`/`cut`
  keys and `timings.refusal_gate`.
- `src/llama-adapter.{h,cpp}`, `src/llama-graph.{h,cpp}`, `src/llama-context.{h,cpp}`, `include/llama.h`,
  `tools/server/server-context.cpp`, `tools/server/server-task.{h,cpp}` (0449): the refusal gate's latch cut, a per-token
  mask from the latched sequences; the server re-reads a prompt that trips, keeps cache, checkpoints and saved slots in one
  mode, and logs `latched`/`trip`.
- `src/llama-adapter.{h,cpp}`, `src/llama-graph.{h,cpp}` (0580): the latch cut's graph follows whether none, some or all
  of the ubatch's tokens are latched (nothing added while none is, beyond the deciding places' leans).
- `licenses/` (0642): notices of ported code without a folder of its own; `LICENSE-strata-hotrod` is ours to keep.
- `tools/server/server-context.cpp` (0641): the refusal dial's default cut is latch; the echo's `cut_in_use`.
- `tools/cvector-generator/cvector-generator.cpp` (0336): reads Qwen 4's `l_last-<il>` (hc mean), as act-dump (0332); (0347) keeps each layer by the number in its name, puts a prompt read in several steps
  together, and names a short layer instead of asserting.
- `lamplight/TRAINABLE-ARCH-MAP.md`, `lamplight/trainable-arch/`, `lamplight/tests/trainable-roundtrip.py`: how every
  architecture's GGUF maps back to trainable HF weights, measured on tiny models (0294; its commit's subject says 0293). No llama.cpp file changes.
- `tools/ui/src/lib/components/app/content/MarkdownContent/plugins/rehype/block-remote-media.ts`: web pictures become links (0298).
- `lamplight/ci/build-ui.sh`: builds the web UI from our source for releases (0298).
- `tools/ui/src/lib/assets/brand/`, `tools/ui/scripts/brand-favicons.ts`, `tools/ui/pwa-assets*.config.ts`, `tools/ui/src/lib/components/app/misc/Logo.svelte` (0448): the Lamplight logo in the web UI; the README's pictures are in `lamplight/brand/` (0451).
- `lamplight/ci/brainengine-json.sh` (0337): writes `bob-brainengine.json` beside llama-server in every download and desktop engine folder (Bob reads the build from it). No llama.cpp file changes.
- `.github/workflows/lamplight.yml` `detect` / `linux` Pack (0359): Linux CUDA built with the oldest official Ubuntu CUDA build (12.8 at b12359), pack fails on another `libcudart` major; `brainengine-json.sh` adds `"cuda"`. No llama.cpp file changes.
- `.github/workflows/mirror-next.yml`, `lamplight/handoffs/one-main-branch.md` (0357): `lamplight` is the one main branch; `lamplight-next` mirrors it for old readers. No llama.cpp file changes.
- `lamplight/AGENTS.md`, `CONTEXT.md` in each `lamplight/` working folder, `lamplight/_archive/`, `lamplight/ci/check-paths.sh` (0323): the routing guide, folder contracts, archive and the named-paths check. Root `CLAUDE.md` is one line pointing at `lamplight/AGENTS.md`; root `AGENTS.md` stays llama.cpp's. No llama.cpp file changes.

## Where the engine can reach the network

Kept by 0298 (no data out): each of these runs only when the owner asks for it. Re-check this list on every rebase.

| What | Where | When it goes out |
|---|---|---|
| Model downloads (`-hf`, `-mu`, `-dr`, the server's model load and Discover) | `common/download.cpp`, `common/hf-cache.cpp` | Only for files not on disk yet; `LAMPLIGHT_NET_REFRESH=1` also checks for newer copies. User-Agent `Lamplight`. |
| Media at a web address (`image_url`, audio) | `tools/server/server-common.cpp` `handle_media` | Never, unless `LAMPLIGHT_REMOTE_MEDIA=1` |
| MCP servers, MCP CORS proxy | `tools/server/server-mcp.cpp`, `server-cors-proxy.h`; flags `--mcp-servers-config`, `--ui-mcp-proxy` | Off unless set; UI-side MCP servers only when added by hand |
| Peer-to-peer tunnel | `tools/server/server-connect.cpp` (`--connect`, needs `llama-connect`, which `LLAMA_CONNECT` (off) fetches at build time) | Off; not in our releases |
| Streaming load downloader (`llama-grow-get <url> <file>`, 0299) | `tools/grow-get/grow-get.cpp` | Only when the owner runs it: HTTP range requests to the one address given (plus redirects), nothing else. The token (`HF_TOKEN` or `--token-env NAME`) goes to the first host only. User-Agent `Lamplight`. The engine side (`src/llama-grow.cpp`) only reads and writes two local side files. |
| Card sharing | `ggml/src/ggml-rpc/` | Only to the addresses given with `--rpc` |
| Web UI: Hugging Face Hub details, Discover Models | `tools/ui/src/lib/services/huggingface.service.ts`, `models-discover.constants.ts` (llama.app catalog) | Two UI settings, both off by default |
| Web UI: pictures, favicons, HEIC decoder | `MarkdownContent/`, `utils/search-results.ts`, `utils/heic-to-jpeg.ts` | Never by itself (0298) |
| Build time only | `.github/workflows/lamplight.yml`, `scripts/ui-assets.cmake` (HF bucket, off in our builds), `tools/connect/CMakeLists.txt` | GitHub's runners, not the owner's machine |

Checked Dec 8 (0321) for patches merged after 0298: 0303 (`/health` answers while loading, inbound only), 0312 (Ergo, no network), 0315 (`GET/POST /control-vector` on the server's own port, inbound only; `llama-act-dump` reads local files), 0294 and 0320 (lab scripts, not shipped), 0291 (the stand-in bench talks to RunPod from the owner's laptop and GitHub, never from a shipped build). No new outbound path. Open pull requests add theirs when they merge: 0299 grow-load (PR 69) downloads a model the owner asked for and needs a row here. `lamplight/ci/check-no-data-out.sh` (0321) fails any build or push that lacks 0298.

## How a reply flows through it

1. `tools/server/` takes the request, puts it in a slot, and turns the chat into a prompt (`common/chat.cpp`).
2. `src/llama-context.cpp` decodes it in batches. For each step, `src/llama-graph.cpp` (with the family's file in
   `src/models/`) builds the graph: attention reads and writes the chat memory (`src/llama-kv-cache.cpp`); a mixture-of-
   experts layer picks its experts in `build_moe_ffn`, where our mask, dials and trace hook in.
3. `ggml/src/ggml-backend.cpp` splits the graph between the card and the processor; `ggml-cuda/` or `ggml-cpu/` run it.
   The expert copy cache (`src/llama-moe-cache.cpp`) decides which experts are on the card for that step.
4. `common/sampling.cpp` picks the next token; `common/` parsers turn tool calls back into JSON for Bob.
   Qwen's tool calls (Qwen 4, 3.5, Coder) are read in `common/parsers/qwen3-coder.cpp`; 0296 lets long code with
   `</parameter>` lines through and keeps text off the format as content (`test-chat`, `test_qwen4_long_code_tool_calls`).

## Where we get it from

Every build of Lamplight starts from b12359's source, and Bob lays Lamplight over llama.cpp's official b12359 zips
(the CUDA or Vulkan build and its CUDA runtime). Both came only from github.com/ggml-org/llama.cpp. We keep our own
saved copy too, so nothing stops if that repo is ever gone:

- **Our saved copy:** the pre-release `llama.cpp-b12359` on Lamplight's GitHub (moved from Bob's on Dec 1 2026),
  made by `.github/workflows/llama-copy.yml` (run by hand). It holds the whole git history up to b12359 as one bundle
  (`git clone llama.cpp-b12359.bundle` gives the same repo and commit as ggml-org's), the source alone as a tar.gz,
  every file of ggml-org's b12359 release (byte for byte, checked against GitHub's sha256), the MIT licence and
  `SHA256SUMS`. It's never marked latest. Lamplight's own repo already holds llama.cpp's history up to `lamplight/BASE`.
- **Rental pods** (Bob's `model-lab/forge/pod/llama-tools.sh`) try our copy first; the pods that build the engine
  (`aifeui.sh`, `bits-pilot.sh`) clone Lamplight at the release Bob pins.
- **The Android app** (Bob's `android/tools/fetch-llama.*`) uses ggml-org, and our bundle if ggml-org doesn't answer
  (its pinned commit is in b12359's history).
- **Bob on your computer** asks ggml-org for the tested llama.cpp release first, and our saved copy only if ggml-org
  doesn't answer (Bob's `src/engines.js`, `findRelease`, `LLAMA_COPY_REPO`). The files and checksums are the same.
- **Every Bob release** carries `Bob-<version>-llama.cpp-b12359-source.tar.gz` (Bob's
  `installer/make-llama-source.sh`): llama.cpp b12359 unchanged with this map inside, and `lamplight/` with the
  patches (from `lamplight/tools/export-patches.sh`), ENGINE-MAP.md, PATCHES.md and Lamplight's source at the release Bob
  pins, so anyone can read or check exactly what we changed.

Still from ggml-org only: `lamplight/tools/try-newer.sh` (it looks for newer llama.cpp builds, which only ggml-org has), the
Lab's model converter (Bob's `src/lab-teach.js`, pinned to b12032), and the CUDA pod image `ghcr.io/ggml-org/llama.cpp`
(Bob's `src/rental.js`). To save another tag, run the workflow with that tag.

## Moving to a newer llama.cpp

Follow the checklist in ENGINE-MAP.md (`lamplight/tools/try-newer.sh` and the weekly **Lamplight newer** check do the
rebase). Then update `lamplight/BASE`, run **Save our llama.cpp copy** for the new tag, and update the counts on this
page. Bob follows with `bob.bundledLlamaTag` and `bob.bundledLlamaSha` in his `package.json`, and the new release in
`bob.brainEngine`.
