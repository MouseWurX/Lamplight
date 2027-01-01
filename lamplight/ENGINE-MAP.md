# Lamplight map

This is the guide to what Lamplight changes in llama.cpp, where each change hooks in, and what to re-check when moving to a newer llama.cpp. [PATCHES.md](PATCHES.md) says what each patch is for; [AGENTS.md](AGENTS.md) says where everything else is. This page is the "where and how" for whoever does the rebase.

Lamplight is llama.cpp **b12359** (`BASE`) plus the patches below. Which release has which patch: [CAPABILITIES.md](CAPABILITIES.md) (release column; `lamplight` is the one main branch, releases are tags on it). The old release history (Lamplight 4 to 43) is in `_archive/engine-map-intro-2026-12-13.md`. Only 0004, 0005, 0006, 0008, 0011 and 0014 touch ggml, and only its card-sharing backend (`ggml/src/ggml-rpc`). Those first fourteen change no CUDA, Vulkan or Metal code. Later patches do, so a llama.cpp update that changes the card backends needs the ones below re-checked. **0026 was the first**: it changes ggml-base (`ggml.c`, `ggml.h`), the processor's flash attention (`ggml-cpu/ops.cpp`) and the CUDA flash attention (`ggml-cuda/fattn*.cu*`), so a Lamplight with it ships its own ggml-base, ggml-cpu and ggml-cuda files, and a llama.cpp update that touches CUDA flash attention needs it re-checked. 0017 also touches ggml-base, in a small way: one tensor flag in `ggml.h` and one condition in the scheduler (`ggml-backend.cpp`). **0038** adds a ggml type (`GGML_TYPE_Q3_0`): ggml-base, the CPU backend and the CUDA backend all change, so like 0026 it ships its own ggml files. **0046** adds another (`GGML_TYPE_Q2_KV`) the same way. **0039** (Progressive Memory) changes the CPU backend's and CUDA's copy op a little (a quantized tensor copied straight to f16), so it ships its own ggml files too. **0040** changes the CPU backend's expert product (`ggml-cpu.c`). **0042** adds a ggml step (`GGML_OP_MOE_DOORBELL`): ggml-base, the CPU backend, the CUDA backend (a new file, `moe-doorbell.cu`) and one line of the card-sharing backend (its wire list) change, so it ships its own ggml files. 0020 was the first patch in the CPU backend (`ggml/src/ggml-cpu`): one call after the expert grouping in each of the two mixture-of-experts products, plus its helper.

[llama-cpp-map.md](llama-cpp-map.md) maps llama.cpp itself and counts the files each patch changes.

## Rebase checklist, most fragile first

1. **The graph's expert and FFN builders** (`src/llama-graph.cpp`: `build_moe_ffn`, `build_ffn`, `build_attn_mha`). 0001 and 0003 put their mask and dials right where the experts are picked and their outputs summed. Upstream changes these often (new expert-routing modes, fused kernels, new archs). If a hunk moved, check that the mask still comes **before** the top-k pick (`ffn_moe_logits_masked`), and that the dials still multiply the expert weights and outputs (`ffn_moe_weights_dialed`, `ffn_moe_out_dialed`, `ffn_out_dialed`). A wrong placement still builds, but gives wrong answers.
2. **The server** (`tools/server/server-context.cpp`, `server-task.*`, `server.cpp`, `server-schema.cpp`). About 580 of our lines live in files upstream rewrites often (routes, task types, slot state, result JSON). Check that `/expert-mask` and `/dials` are still registered in `init_routes()` / `server_register_routes`, that the new task types are handled in the task switch, and that `expert_trace` still comes back in all three result shapes (plain, OpenAI chat, OpenAI chat stream).
3. **Layer counting with MTP layers.** Since b12282, `n_layer` = all layers minus the next-token (MTP) layers. The mask and dials take one row per layer that runs. Bob sends `engineLayers` rows (from `src/lab-gguf.js`); the Riker 41/40 bug was this. If upstream changes how `n_layer_nextn` counts, re-check `llama_model_n_layer` against Bob's `brainFacts().engineLayers`.
4. **The card-sharing protocol version** (`ggml-rpc.cpp`, `RPC_PROTO_*`). b12359 (llama.cpp 1.0) is version 10, b12282 was 9 and b12032 was 8; from Lamplight 8, patch 0014 keeps protocol 9 numbering on the wire so builds 7 and up share (engine/README.md). Lamplight 6 and older can't share with 7 and up. If the version changed, say so in the release note. Also check that 0004's `RPC_CMD_SET_TENSOR_HASH` path and `serialize_set_tensor` still match upstream's message layout.
5. **SCUT and RDMA sharing the HELLO caps field** (`ggml/src/ggml-rpc/transport.cpp`: `get_caps` / `update_caps`). 0005 claims one caps bit. If upstream adds caps (RDMA or anything new), make sure our bit doesn't collide, and that a peer without SCUT still connects on the plain link.

Then run `lamplight/tools/try-newer.sh <tag>`. Every patch must go on, and the Linux build must pass. Then do the PC test: the Lab's Peek (trace), switching experts off (mask), the fNRI dials, and Bigger Bobs with and without SCUT.

## The patches

### 0001-expert-mask: switch experts off without reloading
- **Upstream files:** `include/llama.h`, `src/llama-adapter.{h,cpp}`, `src/llama-context.{h,cpp}`, `src/llama-graph.{h,cpp}`, `src/llama-model.cpp`, `tools/server/server-context.{h,cpp}`, `server-task.h`, `server.cpp`.
- **Hooks:**
  - A new adapter `llama_adapter_emask`, next to the control vector (`llama_adapter_cvec`), holds one keep-row per layer.
  - `llm_graph_context::build_moe_ffn` adds -inf to the router logits of switched-off experts **before** the top-k pick, so they're never chosen (`ffn_moe_logits_masked`).
  - `llama_context` holds the mask and rebuilds the graph params when it changes.
- **New API:** `llama_model_n_expert()`, `llama_model_n_expert_used()`, `llama_set_expert_mask(ctx, keep, len)`.
- **Server:** `GET /expert-mask` and `POST /expert-mask` with `{"keep": null | [ids] | [[ids per layer]]}`. It runs as a server task, so it waits for running slots.
- **Bob callers:** `src/lab.js` (Cut, Try it without), `src/lab-watch.js` (fNRI).
- **Re-check on rebase:** checklist items 1, 2 and 3. Also check that `llama_set_adapter_cvec` still sits where 0001 and 0003 add their setters next to it.
- **Tests:** `test/run-lab-test.js` and `test/run-lab-watch-test.js` check what Bob sends. The PC checks against a real engine: switch some experts off in the Lab and the answer changes, with no reload in the log.

### 0002-expert-trace: report which experts (or neurons) fired
- **Upstream files:** `include/llama.h`, `src/llama-context.{h,cpp}`, `tools/server/server-context.cpp` (most of it), `server-schema.cpp`, `server-task.{h,cpp}`.
- **Hooks:**
  - `llama_set_eval_callback()` sets or clears the graph eval callback on a live context. It waits for pending work first.
  - The server's slot gets a trace collector, `server_expert_trace`. It reads the `ffn_moe_topk` tensor per layer for MoE brains, or groups of FFN neurons for dense ones (`"kind": "neurons"`).
  - Results are added to the final completion JSON.
- **New API:** `llama_set_eval_callback(ctx, cb, user_data)`.
- **Server:** request fields `expert_trace: true` and `expert_trace_heads`. The reply's `expert_trace` holds `kind`, `n_layer`, `n_expert`, `n_expert_used`, `n_ff`, `n_prompt`, `rows` and `last` (the final token written, which no step read). It is in all three result shapes.
- **Bob callers:** `src/lab-peek.js` (Peek inside), `src/lab-watch.js` (fNRI), `src/llamacpp.js`.
- **Re-check on rebase:** checklist item 2. Also check the tensor name `ffn_moe_topk` (if upstream renames it, the trace comes back empty, not broken). With a trace on, the graph runs step by step and is slower; that is expected.
- **Tests:** `test/run-lab-watch-test.js` (the trace shape Bob reads). PC: Peek inside on Riker shows its 40 layers lighting up.

### 0003-dials: turn a part up or down without reloading
- **Upstream files:** the same set as 0001, plus `build_ffn` and `build_attn_mha` in `src/llama-graph.cpp`.
- **Hooks:**
  - A dials adapter next to the expert mask.
  - The graph multiplies:
    - one expert's weight and output (`ffn_moe_weights_dialed`, `ffn_moe_out_dialed`);
    - a dense FFN's output (`ffn_out_dialed`);
    - one attention head;
    - a whole attention or FFN block.
  - 1 = as built, 0 = silent.
- **New API:** `llama_set_dials(ctx, dials, n)` with `llama_dial` {kind, layer, index, scale} and `llama_dial_kind`.
- **Server:** `GET /dials`, and `POST /dials` with `{"dials": [{"kind": "expert" | "head" | "attn" | "ffn", "layer", "index", "scale": 0..8}]}`. `{"dials": null}` or `[]` puts everything back to 1.
- **Bob callers:** `src/lab-watch.js` (fNRI's dials).
- **Re-check on rebase:** checklist items 1 and 3. If `build_attn_mha`'s head layout changes (head-major vs token-major), the head dial scales the wrong slice and doesn't fail loudly.
- **Tests:** `test/run-lab-watch-test.js`. PC: turning an expert's dial to 0 matches switching it off with the mask.

### 0004-rpc-wifi: card sharing re-sends almost nothing
- **Upstream files:** `ggml/src/ggml-rpc/ggml-rpc.cpp`, `tools/rpc/rpc-server.cpp`.
- **Hooks:**
  - `serialize_set_tensor` / the set-tensor path offers a weight's hash first (`RPC_CMD_SET_TENSOR_HASH`) above a lower size threshold (`GGML_RPC_HASH_MIN`). A lender with `-c` (cache) that already has the weight skips the copy.
  - `ggml-rpc-server --seed FILE.gguf` fills the lender's cache from a brain file on that machine, then exits, so even the first load sends little.
- **Server flags and environment:** `rpc-server --seed`, `GGML_RPC_HASH_MIN`.
- **Bob callers:** `src/share-card.js` (starts `ggml-rpc-server -c` behind the passcode gate), `src/llama-tools.js`.
- **Re-check on rebase:** checklist item 4. If upstream changes the cache file layout, a lender's old cache is ignored (slower, not wrong).
- **Tests:** `test/run-share-brains-test.js` and `test/run-llama-tools-test.js` (how Bob starts the lender). There's no automatic check of the resend path against a real build yet; the PC check is a second load over Bob-Net in seconds, not minutes.

### 0005-scut: Bob's own fast link over Wi-Fi (experimental)
- **Upstream files:** `ggml/src/ggml-rpc/CMakeLists.txt` (adds `scut.cpp`), new `ggml/src/ggml-rpc/scut.{h,cpp}`, `ggml/src/ggml-rpc/transport.cpp`.
- **Hooks:**
  - `transport.cpp`'s `get_caps` / `update_caps` offer SCUT in the RPC HELLO.
  - `send_data` and the receive path switch to SCUT's paced framing when both ends agreed.
  - `socket_t::accept()` hands off to it.
  - `scut.h` explains the framing.
- **Environment:** `GGML_RPC_SCUT=1` on both ends (off by default). Also `GGML_RPC_SCUT_MBPS`, `GGML_RPC_SCUT_AWAKE`, `GGML_RPC_SCUT_PUBLIC_PORT`, and the test-only `GGML_RPC_SCUT_TEST_DROP` / `GGML_RPC_SCUT_TEST_UDP_PORT`. `GGML_RPC_DEBUG` adds logging.
- **Bob callers:** `src/share-card.js` (`scutEnv`), `src/share-brains.js`, `src/llamacpp.js`, `src/brain.js`, `src/firewall.js`.
- **Re-check on rebase:** checklist item 5. A peer without SCUT must still connect on the plain link, and answers must stay identical with SCUT on or off.
- **Tests:** `test/run-llama-tools-test.js` (env and workflow wiring). The PC/Go real test is Bigger Bobs over Wi-Fi with SCUT on and off: same answer, faster with it on.

### 0006-scut-seal: every SCUT packet signed and scrambled
- **Upstream files:** new `ggml/src/ggml-rpc/scut-seal.h` (header-only ChaCha20-Poly1305 from RFC 8439, plus HChaCha20; no OpenSSL), `ggml/src/ggml-rpc/scut.cpp`, `ggml/src/ggml-rpc/scut.h`. Sits on top of 0005, so it only touches SCUT's own files.
- **Hooks:**
  - The SCUT offer gets version 2 with the `OF_SEAL` flag. Engines without 0006 only take version 1, so they never switch to a link they can't read and stay on the plain link.
  - Each direction gets its own key, made with HChaCha20 from Bob's key and both offers.
  - Every datagram is the readable 20-byte header, an 8-byte counter (the nonce), the scrambled body and a 16-byte tag. The receive path checks the seal (`unseal`) before anything in the datagram is used; forged, damaged, wrong-key and replayed packets are dropped.
- **Environment:** `GGML_RPC_SCUT_KEY` (64 hex digits, the lending side, or one key for all), `GGML_RPC_SCUT_KEYS="host:port=hex,host=hex"` (the borrowing side, one per lender; `=off` means no SCUT with that one). Also `GGML_RPC_SCUT_FEC`.
- **Bob callers:** `src/scut-seal.js` (link keys, kept locked with `src/secret-box.js`), `src/bob-net-pair.js` (a key made at pairing), `src/share-card.js` and `src/share-brains.js` (pass the keys), `src/tools.js` (the key file is on the never-touch list).
- **Re-check on rebase:** 0005 must go on first. A sealed Bob and an unsealed one must fall back to the plain link, never a link one side can't read. Same answers sealed or not.
- **Tests:** `test/run-scut-seal-test.js` (keys, pairing, locked key file). The PC test is Bigger Bobs over Wi-Fi with SCUT on, sealed (the default) and unsealed.

### 0007-expert-trace-stream: the trace while the reply is written

- `tools/server/server-task.h`: `expert_trace_stream` in the request params; `expert_trace_part` (json, null unless asked) on a streamed partial result.
- `tools/server/server-schema.cpp`: the `expert_trace_stream` field.
- `tools/server/server-context.cpp`: `server_expert_trace` remembers how far the pieces sent so far reach (`sent_tag`, `sent_out`, `sent_rows`, reset in `clear()`). `send_partial_response()` fills `expert_trace_part` from the new `expert_trace_part(slot)`, which builds the rows since the last piece the same way `expert_trace_end()` builds all of them, and waits for the next piece when a layer is behind. Running counts (`seen_tag`, `seen_out`, `seen_prompt`) keep each piece's cost the same at any context length, and a piece carries at most `part_max_rows` (64) rows: a long prompt arrives as one piece, so only its end is sent and `from` says where it starts (the full trace at the end is unchanged). Only on top of 0002.
- `tools/server/server-task.cpp`: the piece goes into the plain and the chat-stream JSON of a partial result.

### 0008-scut-live: the link log, and SCUT that retunes itself
- **Upstream files:** `ggml/src/ggml-rpc/ggml-rpc.cpp`, `transport.{h,cpp}`, and SCUT's own `scut.{h,cpp}`.
- **Hooks:**
  - `rpc_dispatcher::work()` times every command, writes the `[link]` lines every `GGML_RPC_STATS` seconds, and wakes from its queue wait (`message_queue::pop_for`) to write the last one when commands stop.
  - `rpc_serve_client()` does the same on the lending side (a guard object, so the last lines are written however the loop ends); `send_msg` and `rpc_server::sync_all_backends` add up sending and card time.
  - `socket_t` gains `bytes_sent`, `bytes_received`, `link_name` and `link_note`; `impl::get_caps` / `update_caps` keep the reason SCUT isn't in use (`scut_why()`).
  - `scut.cpp`: counters and `note()`; receive reports (`T_RXR`, offer flag `OF_TUNE`), `on_report()` (the tuning), `flush()` sends a repair per `fec_k` packets, `judge()` only slows for lateness when the line was being filled.
- **Environment:** `GGML_RPC_STATS` (seconds, default 10, 0 = off), `GGML_RPC_SCUT_TUNE` (default 1).
- **Bob callers:** `src/link-log.js` (keeps the lines in `bob-net-link.log` and the logbook), `src/share-card.js` (`linkEnv`, the lender's output), `src/llamacpp.js` (the borrower's output), `src/server.js` (`/api/share-brains/link-log`), `public/share-brains.js` (Watch the link live, Link log).
- **Re-check on rebase:** 0005 and 0006 first. If upstream changes `rpc_dispatcher::work()` or the `rpc_serve_client` loop, the timing hooks move with them; the probe uses `RPC_CMD_GET_ALIGNMENT` for device 0, which must stay a command the server answers without touching the card.
- **Tests:** `test/run-link-log-test.js`. SCUT alone can be built without llama.cpp (scut.cpp, scut.h, scut-seal.h and a four-line stand-in for log.h) and run through a pretend Wi-Fi; do that after any change to the tuning. The PC test is Bigger Bobs over Wi-Fi with the Link log open on both Bobs.

### 0009-expert-mass: how much each expert really wrote (REAP)
- **Upstream files:** `tools/server/server-context.cpp`, `tools/server/server-task.h`, `tools/server/server-schema.cpp`. Server only; no ggml or card backend change. Sits on top of 0002's expert trace.
- **Hooks:**
  - New request field `expert_trace_mass` (with `expert_trace`). The trace's eval callback also reads each layer's `ffn_moe_weighted-<layer>` node (w · f(x)) and adds up the L2 norm of every picked expert's row.
  - Every expert trace now carries `experts` and `layers` (picks per expert per layer); with mass on, `mass` laid out the same. That is the Forge's counts file shape, so `pod/keep.py` reads it as it is.
  - A brain that weighs the experts' input instead of their output (llama4) gets `"mass": null` and `mass_why`.
- **Bob callers:** none in the app yet. The Forge's `pod/reap.py` and `pod/keep.py` (`--by counts`, `mass` or `reap`) use the same numbers on a rented card; this lets a home scan make them too.
- **Re-check on rebase:** the node name `ffn_moe_weighted` in `llama-graph.cpp` (`build_moe_ffn`), and that w there is the weight after the brain's own renormalising. Requests that don't ask must be unchanged.
- **Tests:** none automatic (see below). The PC check is one `expert_trace_mass` request on Riker: `mass` has one list per layer, and every expert with picks has mass above 0.

### 0010-expert-trace-once: the trace read once per word

- **Upstream files:** `include/llama.h`, `src/llama-context.{h,cpp}`, `src/llama-cparams.h`, `src/llama-graph.{h,cpp}`, `tools/server/server-context.cpp`.
- **Hooks:**
  - `llama_cparams::keep_expert_ids`, set by `llama_set_keep_expert_ids()` (marks the scheduler for a new memory layout, `sched_need_reserve`); `llm_graph_params::allow_reuse` compares it, so the graph is rebuilt when it changes.
  - `llm_graph_context::build_moe_ffn()`: with it on, `ggml_set_output()` on the node `ffn_moe_topk` views, so no later layer is given its memory.
  - `llama_get_tensors()`: queues every copy with `ggml_backend_tensor_get_async()` on the tensor's own backend, then one `ggml_backend_synchronize()` per backend used.
  - `server_expert_trace::cb_eval()`: while asked, it remembers every `ffn_moe_topk-<layer>` it passes (`pending`) and only asks to stop at the last layer with experts (`last_moe_il`, learned on each request's first step); there it reads all of them with `llama_get_tensors()`. `expert_trace_begin()` turns `keep` on for expert traces only; the end of a trace turns it off.
- **Bob callers:** none new; the same `expert_trace` requests (`src/llamacpp.js`) get it.
- **Only on top of 0002, 0007 and 0009** (with `expert_trace_mass` the trace keeps the old way, since the mass reads every layer's outputs anyway).

### 0011-rpc-read-ahead: one trip a word instead of several
- **Upstream files:** `ggml/src/ggml-rpc/ggml-rpc.cpp` only (the client half).
- **Hooks:**
  - `rpc_dispatcher::graph_compute()` calls `ahead_learn()` before it sends a graph (the reads since the last graph are what follows that graph) and `ahead_ask()` after (one message carrying every read foreseen for this graph).
  - `rpc_dispatcher::get_tensor()` is what `ggml_backend_rpc_buffer_get_tensor` and `ggml_backend_rpc_get_tensor_async` now call: it takes the answer from what was asked ahead when there is one, and sends the read as before when there isn't.
  - `rpc_dispatcher::work()`: a message with `ahead` items sends every `GET_TENSOR` request first, then reads the answers in order.
  - `send()` / `send_async()` call `ahead_forget()` for anything that isn't a read or a graph.
- **Environment:** `GGML_RPC_AHEAD` (default 1, 0 = off).
- **Bob callers:** none; `src/link-log.js` keeps the `[link]   read ahead: ...` line like any other.
- **Re-check on rebase:** it leans on graphs keeping their `uid` from one word to the next (that is what makes upstream send `GRAPH_RECOMPUTE`), and on the card server answering commands in the order they arrive. If upstream changes either, or adds its own batching of reads, drop this patch rather than port it.
- **Tests:** `engine/tests/rpc-ahead.cpp` (build it against the engine's libraries; run it against `ggml-rpc-server` with `GGML_RPC_AHEAD` 0 and 1, straight and through a slow link). `test/run-link-log-test.js` checks the patch is listed.

### 0012-load-progress: how far a brain has loaded
- **Upstream files:** `tools/server/server.cpp` only.
- **Hooks:** `server_run_instance()`: when the server is not run by a router, `ctx_server.set_state_callback()` prints `load_progress: <stage> <percent>` for each loading sample (upstream throttles them to one per 200 ms). Under a router, upstream's own callback is kept.
- **Bob callers:** `loadDots()` in `src/llamacpp.js` reads the lines while a brain loads; `src/brain.js` broadcasts `load-progress` and `src/server.js` sends `cube-load` to the cube.
- **Re-check on rebase:** that `set_state_callback` and the `value` / `current` fields of the loading payload are still there.
### 0013-experts-per-word: more or fewer experts per word, live
- **Upstream files:** `include/llama.h`, `src/llama-cparams.h`, `src/llama-context.{h,cpp}`, `src/llama-graph.{h,cpp}`, `src/llama-model.cpp`, `tools/server/server-context.{h,cpp}`, `server-task.h`, `server.cpp`.
- **Hooks:**
  - `llama_cparams` carries a pointer to the context's live counts (`expert_used`, `expert_used_n`) and `expert_used_gen`, which `llm_graph_params::allow_reuse` compares, so a graph is never reused across a change.
  - `llm_graph_context::build_moe_ffn` swaps `n_expert_used` for the live count of that layer before the top-k pick, and the sum of the experts' outputs (`n_expert_used_il`) uses the same count. Not when `selected_experts_in` is given (llama.cpp 1.0 removed warmup, and with it the old "not during warmup" check), and only when `n_expert` is the brain's own.
  - `llama_context::set_expert_used` checks the counts (1 to `n_expert`, at most `LLAMA_MAX_EXPERTS`, no more than the expert mask keeps, no more than the brain's own with a MoE cache), then calls `sched_reserve()` at once inside a try; on failure it puts the old counts back and reserves again. `set_expert_mask` now remembers how many each layer keeps and refuses a mask narrower than a live count. `graph_max_nodes` adds two nodes per extra expert per layer.
  - The server's expert trace keeps `k_of` per layer instead of one `n_used` for all, in the collector (`ffn_moe_topk`), the mass (`ffn_moe_weighted`), the full trace and the streamed parts. Neuron and head traces set `k_of` to their own fixed count.
- **New API:** `llama_set_expert_used(ctx, used, n)` (0 done, -1 bad counts, -2 the mask keeps fewer, -3 not enough memory, -4 no experts or a shared router, -5 more than own with a MoE cache), `llama_get_expert_used(ctx, il)`, `llama_model_n_expert_used_layer(model, il)`.
- **Server:** `GET /experts-per-word`, `POST /experts-per-word` with `{"used": null | N | [N or null per layer]}`. A server task, so it waits its turn; refused while a slot is busy; clears the prompt caches.
- **Bob callers:** `src/experts-per-word.js` (cleaning, sending, the speed guess), `src/llamacpp.js` (`sendPerWord`: the per-brain count from Settings, Speed, before the brain's next answer), `src/lab-peek-jobs.js` (Peek inside: one question at a chosen count, then back).
- **Re-check on rebase:** checklist item 1: the swap must stay before `ggml_argsort_top_k` and match the views summed after it. If upstream starts passing per-layer counts from every model (it already reads `hparams.n_expert_used(il)` when summing), keep ours winning. If upstream changes how warmup sizes the graph, re-check that the worst case is still reserved after a change. Also check `router_layer` (shared routers) is still the only way a layer gets its picks from another.
- **Tests:** `engine/tests/experts-per-word.py <checkout>` builds a tiny brain and checks live against `--override-kv`, per layer through the trace, and the refusals. `test/run-experts-per-word-test.js` checks what Bob sends and when.

### 0014-rpc-any-version: card sharing across Lamplight builds
- **Upstream files:** `ggml/src/ggml-rpc/ggml-rpc.cpp`.
- **Hooks:** `bob_wire_ops[]` is protocol 9's list of steps (llama.cpp b12282) written as this build's `GGML_OP_*` names, with -1 where llama.cpp dropped one (1.0 dropped ADD1, DIAG_MASK_INF, DIAG_MASK_ZERO). `serialize_tensor` sends the wire number, `deserialize_tensor` turns it back and refuses a number this build has no step for (instead of running the wrong math). HELLO says 9.0.0 both ways (`BOB_WIRE_*`), and the client checks that, not `RPC_PROTO_*`. A `static_assert` fails the build while any step has no wire number.
- **Why:** upstream renumbers the steps and raises `RPC_PROTO_MAJOR_VERSION`, so mismatched builds refuse each other. Nothing else in the messages changed between protocol 9 and 10. Lamplight 7 needs no change; 6 and older (protocol 8) still can't share.
- **Re-check on rebase:** if the build stops at the `static_assert`, llama.cpp added a step: add it at the END of `bob_wire_ops`. A dropped step becomes -1 in place. If `rpc_tensor` or any message struct changes, or an op's `op_params` layout changes, the wire is really different: then raise `BOB_WIRE_MAJOR` and say so in the release note.
- **Tests:** `engine/tests/rpc-any-version.sh <old bin> <new bin> <gguf>` runs a brain with every layer on a lent card in all four pairings (old/new lender, old/new borrower) and checks the text matches a local run word for word. Nov 15 2026: all four matched on a tiny llama brain (CPU builds, Linux).

### 0015-prompt-odds: score the prompt itself
- **Env key:** `LLAMA_ARG_PROMPT_ODDS_MAX` is the environment spelling of `--prompt-odds-max`.
- **Turned on by:** `--prompt-odds-max N` on the server (default 0: requests asking for it are refused), then `"prompt_odds": K` (top K, 0 to 128) and optionally `"prompt_odds_from": i` on a request.
- **Upstream files:** `common/arg.cpp`, `common/common.h`; `tools/server/server-context.cpp`, `server-schema.cpp`, `server-task.{h,cpp}`.
- **What it does:** for every prompt token from `prompt_odds_from` on, the final result carries the log-probability the brain gave that token after reading the ones before it, and the K tokens it would have picked there (`prompt_odds`: from, n, k, ids, own, top_ids, top). Teacher-forced scoring for distillation and perplexity. It keeps room for N more outputs (N x vocabulary x 4 bytes on the card and in memory), so it costs memory only when the server is started with it.
- **Note:** it was in Lamplight 9's build but missing from this folder until Nov 17; the copy here is byte-identical to the one Lamplight 9 and 10 were built with.

#### 0015 in more detail (the Nov 16 write-up from Bob's engine branch)
- **Upstream files:** `tools/server/server-context.cpp`, `server-task.{h,cpp}`, `server-schema.cpp`, `common/common.h`, `common/arg.cpp`. Nothing in libllama or ggml.
- **Hooks:**
  - `common_params::prompt_odds_max` and `--prompt-odds-max N`: `load_model` adds N (at most `n_batch`) to `n_outputs_max`, which llama.cpp 1.0 otherwise sets to one output per slot (plus speculative drafts); more outputs than that in a batch hit `GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max)`. 0 (the default) refuses `prompt_odds`.
  - `task_params` gets `prompt_odds` (K) and `prompt_odds_from`; the schema caps K at 128. `server_slot::podds` holds the rows.
  - `launch_slot_with_task` refuses a prompt with a media placeholder (`LLAMA_TOKEN_NULL`: a token's position must be its place in the prompt) and a model with no memory or non-causal attention, turns backend sampling off for the request (the logits must reach the host), and `prompt_odds_begin` sizes the rows.
  - The prompt cache: inside the `cache_prompt` branch, `n_past` is cut to `prompt_odds_from - 1`, so the token whose output gives the first odds is always read.
  - The prompt loop (`update_slots`, and `add_prompt_mixed`) marks every place it needs as an output (`prompt_odds_wants`) and stops when the batch has used its N places (`podds_in_batch`, reset with `batch.clear()`), so a long prompt is read over several batches. `add_prompt_mixed` is untouched: models it serves (no memory, or non-causal) are refused at launch.
  - `post_decode`, before the `i_batch` check: `prompt_odds_read` takes every output of the slot in the sub-batch (`batch.view`, `pos[0]` + 1 = the token it scores), and works out log-softmax, the own token and the top K (a K-sized heap over the raw logits, then one pass for the sum) on up to 16 threads.
  - `send_final_response`: `prompt_odds_end` puts the JSON in `res->prompt_odds`; `server-task.cpp` adds it to the plain and the OpenAI chat results.
- **Server:** start with `--prompt-odds-max N`; then `"prompt_odds": K`, `"prompt_odds_from": N` on a completion request. Answer: `prompt_odds` = `{from, n, k, ids, own, top_ids, top, missing}`.
- **Bob callers:** `model-lab/forge/pod/teacher.py --engine URL` (teacher odds for a heal from a GGUF teacher). Nothing in the app sends it yet.
- **Re-check on rebase:** upstream changes the prompt loop often (checkpoints, decisions, MTP). Check that the output flag still goes on every prompt token added for the slot, that `post_decode` still sees the rendered sub-batch as `batch.view` with view-relative logit indices, and that the cache trim still sits after `get_common_prefix`. If upstream ever adds its own prompt logprobs (an `echo` that works, or vLLM-style `prompt_logprobs`), compare and consider dropping this patch.
- **Tests:** `lamplight/tests/prompt-odds.py <checkout>` builds a tiny brain and checks the odds against the engine's own `n_probs` when it writes each next token by itself, with a small `n_ubatch` (several batches), with the cache trimmed (`prompt_odds_from`), five places a batch next to a busy slot, and the refusals (no flag, K over 128). Nov 16 2026: all pass on a Linux CPU build of b12359 with 0001 to 0015; `experts-per-word.py` still passes with 0015 on.

### 0016-moe-cache-ranking: the expert cache filled at load
- **Environment keys (both off unless set):** `LLAMA_MOE_CACHE_RANKING=<path of a ranking file>` (a FILE PATH, not a number or a random seed) and `LLAMA_MOE_CACHE_LOG_EVERY=<N cache updates>`.
- **Upstream files:** `src/llama-moe-cache.cpp` only.
- **Hooks:** at the end of `llama_moe_cache::impl`'s constructor, after the banks and slot maps are allocated (never with `no_alloc`): `model_fingerprint()` (FNV-1a over each layer's expert tensors: index, type, `ne`, and 64 bytes at the start of the first expert and the end of the last, read with `ggml_backend_tensor_get`) is printed, then `fill_from_ranking()` reads the file. Everything is checked before a slot is touched: the header `bob-moe-ranking 2 <fingerprint> <stamp>`, the fingerprint against this brain, every line in range for this brain (layer < `n_layer`, expert < `n_expert`, count > 0), and the file read to its end. Any failure logs `!!! MoE cache ranking NOT USED: <why> (<path>). The cache fills the stock way instead.` and returns. Then per group it sorts by count, and for slot 0, 1, 2... sets `slot_map[il][e]`, `key_of`, `crf` (the top class), `last_use`, moves the slot to that class's LRU list, counts it in `n_filled`, and copies the expert's bytes from the host tensor into each bank with `ggml_backend_tensor_set`. `GGML_ASSERT`s stop the engine if a ranked layer has no slot map or a slot is already taken (internal faults, not bad files). In the cache update after the stats are counted, `log_stats()` runs every `LLAMA_MOE_CACHE_LOG_EVERY` updates.
- **Why:** upstream's cache is reactive: it fills on first use, and with the default `--moe-cache-cpu-share 0` it copies every miss to the card, which thrashed on 1.5.193 (writing 2.5 to 3 times slower; 1.5.198 took it out). Ranked, with the CPU share at 1, the cache holds a fixed set while writing. A ranking from the wrong weights would quietly install a bad placement, worse than none, so it is refused out loud instead.
- **What "fixed" means (read from `plan()`, not yet measured):** with the share at 1, a miss goes to the processor when one of the `n_zero` spare slots (up to `n_expert_used`) is free for every token that picked it. Writing one token at a time always finds one, so nothing is evicted. Batches of 2 to 32 tokens can run out and then copy a miss in, evicting the least-used slot. Batches bigger than 32 don't use the slot map at all, so **prompt reading never gains from a ranking**. The PC check (method addendum 2) turns this into a measurement: writing only, share 1, the `ubatch <= 8` uploaded MiB must stay 0 after the load; with Turbo, small and not zero.
- **Re-check on rebase:** the names `moe_cache_lru`, `slot_map`, `key_of`, `crf`, `last_use`, `move`, `class_of`, `n_filled`, `make_key`, `banks`, `experts`, `stats_small`, `log_stats`, `llama_moe_cache_layer_experts`; that `plan()` still leaves misses to the processor with share 1 and full slots; the `n_class`/`crf` meaning (the top class is `n_class - 1`); and the large-batch bypass (`max_batch`).
- **Tests:** none can run without a graphics card (the cache refuses to start without one). The CPU build compiles. The PC test reads `MoE cache brain fingerprint`, `ranked fill: N experts (... MiB)`, any `NOT USED` warning, and the `hits/misses/uploaded` lines.

### 0017-moe-cache-split-guard: the expert cache's lookup always starts a new split
- **Always on** (a fix): it only changes graphs that used to stop the engine.
- **Upstream files:** `ggml/include/ggml.h` (`GGML_TENSOR_FLAG_SPLIT = 32`), `ggml/src/ggml-backend.cpp` (the split loop in `ggml_backend_sched_split_graph`), `src/llama-moe-cache.cpp` (the slot map gets the flag).
- **Why:** the cache's copy hook reads the selected experts before its split runs, so they must come from an earlier split (the guard `GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup")`). Upstream starts a new split at a weight in another backend's memory only when the split already has an input (`split->n_inputs > 0`). With the chat memory split (0036) the processor's attention adds small splits, and on the PC (BE19, Qwen 3.6 35B, 128K, split at 32,768) a card split reached layer 15's lookup with no input yet and the engine stopped at the first written word. Now a flagged weight starts a new split even with no inputs, as long as the split already has nodes.
- **Re-check on rebase:** the `need_new_split` loop and its `n_inputs > 0` condition; that `GGML_TENSOR_FLAG_SPLIT` (32) is still free.
- **Tests:** the stand-in card never builds the layout that crashed, so no test here can see the old fault; `moe-cpu-read.py`, `moe-learn.py`, `sched-overlap.py` and `kv-split.py` all pass with it. The PC check is the BE19 kv-split rows on the next build, plus a split dump (`GGML_SCHED_DEBUG=2`) from BE19 to confirm the cause.

### 0018-expert-trace-every: the live trace every N words
- **Upstream files:** `tools/server/server-task.h` (`expert_trace_every` in the task params), `server-schema.cpp` (the request field), `server-context.cpp` (`expert_trace_part`).
- **Hooks:** at the top of `expert_trace_part()`, after the asked-for checks and before `llama_synchronize`: with N > 1, no piece (and no wait) unless it's the first written word or `n_gen % N == 0`. N is clamped to 1 to `part_max_rows` (64) so a piece never drops rows.
- **Why:** each piece waits for the card (`llama_synchronize`) once a word. The 12 November test showed the trace's cost was in waiting, not sending.
- **Re-check on rebase:** `expert_trace_part`, `part_max_rows`, `slot.stats.n_gen`.
- **Tests:** `engine/tests/trace-every.py <checkout>`: pieces at N = 1 and N = 4, same rows, same full trace.

### 0019-expert-prefetch: the next layer's experts copied ahead
- **Environment key (off unless set):** `LLAMA_PREFETCH_EXPERTS=1`.
- **Upstream files:** `src/llama-context.cpp` and `src/llama-context.h` only.
- **Hooks:** `llama_context::sched_copy_experts`, the copy callback llama gives the scheduler for weights in RAM. After the MoE cache's own check: on first call, `llama_expert_prefetch::init()` maps each RAM expert tensor to the same kind (gate, up, down, gate_up) in the next layer in RAM, opens a second backend on the same device (`ggml_backend_dev_init`) and allocates one staging buffer per kind plus two events. `serve()`: if `src` was copied ahead, the card's stream waits for the `ready` event, copies staging to `dst` on its own stream (`ggml_backend_tensor_copy_async(backend, backend, ...)`), and records `consumed`. At the end of the callback, `ahead()`: when at least half of `src`'s experts were used, the second stream waits for the slot's last `consumed`, then `ggml_backend_tensor_set_async` copies the next tensor whole into staging and records `ready`.
- **Why:** prompt reading with experts in RAM is bound by those copies, which the card's stream does in line with the work. The stock scheduler's prefetch only moves results the other way.
- **Safety:** the staging buffers are ours, not the scheduler's, so no allocator lifetimes change. A staging buffer is never written before the card has moved its last contents out. Any failure to set up (no second stream, no events, no room) logs `!!! expert prefetch NOT USED` and leaves the stock path.
- **Re-check on rebase:** `sched_copy_experts` and `copy_experts_info`, the MoE cache check at its top, `ggml_backend_dev_init`, `ggml_backend_tensor_copy_async`, event support on CUDA and Vulkan.
- **Tests:** none can run without a graphics card. With it on, a CPU build and the trace test still pass (nothing in RAM is offloaded there). The PC test compares reading speed with it on and off and reads its closing line.

### 0020-expert-tiers: warm experts pinned in RAM, cold experts read whole
- **Environment keys (all off unless set):** `LLAMA_EXPERT_READ_WHOLE=1` (cold tier; only "1" turns it on), `LLAMA_EXPERT_READ_WINDOW=N` (default 64), `LLAMA_EXPERT_READ_LOG_EVERY=N`; `LLAMA_EXPERT_WARM_MIB=N` (warm tier) with `LLAMA_EXPERT_WARM_RANKING=<path of a ranking file>`, or `LLAMA_MOE_CACHE_RANKING` when that is unset.
- **Upstream files:** `ggml/src/ggml-cpu/ggml-cpu.c`, `ggml-cpu-impl.h`, `repack.cpp`; `src/llama-context.cpp`, `src/llama-mmap.{h,cpp}`, `src/CMakeLists.txt`; new `src/llama-expert-tiers.{h,cpp}`.
- **Hooks:** cold: in `ggml_compute_forward_mul_mat_id` (ggml-cpu.c) and `forward_mul_mat_id` (repack.cpp), on thread 0 right after the rows are grouped by expert (`matrix_row_counts` filled), `ggml_cpu_expert_read_whole(src0, matrix_row_counts, n_as)`. It keeps, per expert tensor (keyed by `src0->data`, in a fixed table of 4096 under `ggml_critical_section_start`), the product number when each expert was last used, and for a picked expert unused for `window` products asks for its whole slice (`src0->data + e*nb[2]`, `nb[2]` bytes, page-aligned) with `PrefetchVirtualMemory` (looked up at run time, Windows 8+) or `madvise(MADV_WILLNEED)`. Warm: in `llama_context`'s constructor right after the MoE cache is made (never with `no_alloc`), `llama_expert_tiers_pin_warm(model)`, once per brain. It computes the same fingerprint as 0016, reads and checks the ranking the same way, sorts busiest first (ties by layer, then expert), and for each ranked expert whose tensors sit in a host buffer (`ggml_backend_buffer_is_host`) locks its slices with one `llama_mlock` each until the MiB are used up or the system refuses (`llama_mlock::failed()`, added). The locks live until the engine stops.
- **Why:** a brain bigger than RAM is mapped, and the operating system drops and re-reads parts of it page by page as the processor touches them. Pinning keeps the busy RAM experts from being dropped; asking for a whole cold expert turns many small faults into a few large reads.
- **Safety:** neither tier changes a number: the products read the same bytes, only when they come into memory changes (the test checks words and odds are identical). A refused ranking pins nothing and says so (`!!! warm experts NOT PINNED`). Pinning more than the system allows stops early with llama_mlock's own warning. With the hot-experts cache on, the top-ranked experts are both on the card and pinned in RAM; the RAM copy is still read for prompt reading (big batches skip the cache).
- **Re-check on rebase:** the grouping loops and `matrix_row_counts` in both mul_mat_id paths; `llama_mlock`'s `failed_already`; that `tiers_fingerprint` still matches 0016's `model_fingerprint`, and `ffn_gate_up_exps`/`ffn_gate_exps`/`ffn_up_exps`/`ffn_down_exps` on `llama_layer`.
- **Tests:** `engine/tests/expert-tiers.py` (tiny made-up brain, CPU build): same words and odds with each tier on and both; the cold tier asks and skips; the warm tier pins the exact number that fit; refusals. It can't show a speed-up, because the tiny brain fits in RAM; that is the PC test on a brain bigger than RAM.

### 0021-expert-trace-kept: the trace read from kept copies, no callback
- **Turned on by:** `llama_set_keep_expert_ids(ctx, true)` (0010's call, same name); the server does it for a plain expert trace and then sets no eval callback. Since 0551 the other traces are kept too, the copies are listed in `build_trace_picks`, and the cache's sink is gone.
- **Upstream files:** `include/llama.h`, `src/llama-context.{h,cpp}`, `src/llama-cparams.h`, `src/llama-graph.{h,cpp}`, `src/llama-moe-cache.{h,cpp}`, `tools/server/server-context.cpp`.
- **Hooks:** `build_moe_ffn` no longer calls `ggml_set_output` (0010's line is replaced). Right after `build_moe_cache_slots` (after the router's fused ops), when `cparams.expert_ids_keep` has a tensor for the layer and the layer gets no cache slots, `ggml_cpy(picks, view of it)` is added and expanded, and `{il, k, n_tokens}` goes in `llm_graph_result::ids_kept` (cleared in `reset`). `llama_context::ids_keep_ensure` makes the tensors (per device one `[k_max, n_slots, n_ubatch]` tensor, with each layer that has `ffn_gate_inp` a `[k, n_ubatch]` view of its slot, on the default buffer type of that router's device, k = the live 0013 count or the brain's own; plus a pinned stage for `n_batch` tokens from the device's host buffer type) and remakes them when the count grows or `n_ubatch` changes, bumping `cparams.expert_ids_keep_gen` (compared for graph reuse) and asking for a new reserve. In `decode`: ensure and `ids_keep_room(n_tokens_all)` before `sched_reserve`, and `ids_keep_read(res)` after each `process_ubatch`, which queues one `ggml_backend_tensor_get_async` per device of the first n tokens' block into the stage. `ids_keep_drain` (from `llama_get_kept_expert_ids`) waits once and sorts the queued blocks into per-layer host vectors in the order computed. A layer that does get cache slots has no copy: `llama_moe_cache::copy` passes the ids it has just read and waited for to `set_ids_sink`'s function (the slot map's call only, so once per layer and micro-batch), and `ids_keep_sink` queues them in the same list, so the order computed is kept. Server: after each decode with the trace on, `llama_get_kept_expert_ids` per layer fills `cols`, `n_cols` and `k_of` exactly as the callback did, then `llama_clear_kept_expert_ids`.
- **Why:** the eval callback splits the graph at the picks, inside the router's fused kernel, so on the card the router runs unfused and the words change; `ggml_set_output` on the sorted list also blocks the fusion. A copy placed after the fused ops keeps the graph's shape, and the copy out happens where the logits copy already does.
- **Safety:** the copy only reads the picks. Order is the order computed, as before; a batch with more than one request is still marked bad. A count that changes inside one read, or no room, marks that layer bad (the trace says so) instead of writing anywhere. If the tensors can't be made, the log says so and the trace comes back marked bad.
- **Re-check on rebase:** the order of nodes in `build_moe_ffn` (the copy must come after the weights' last node, or the CUDA top-k fusion pattern breaks); `ggml_cuda_topk_moe_fusion`'s patterns; the per-ubatch output copies in `decode`; `llm_graph_result::reset`.
- **Tests:** `engine/tests/trace-kept.py` (tiny made-up brain, CPU build, 16 checks); `experts-per-word.py` and `expert-tiers.py` still pass. On the card: the cube check rows (trace off vs on, words and speed) on the PC.


### 0022-lend-cache-to-reading: the cache lent to long reads, back for writing
- **Turned on by:** `LLAMA_MOE_CACHE_LEND=N` with the MoE cache on (`--moe-cache-mib`), N over 32 and under `n_ubatch`. Off unless set; a value out of range is refused with a `NOT USED` warning.
- **Upstream files:** `src/llama-context.cpp`, `src/llama-cparams.h`, `src/llama-moe-cache.{h,cpp}`.
- **Hooks:** the constructor reads the knob right after the MoE cache is made (in the `no_alloc` measuring pass too, so `--fit` sees the smaller step with the cache). `sched_reserve` lays the working memory out for `min(n_ubatch, N)` tokens while the cache is in place (`cparams.moe_cache_lent` false), for `n_ubatch` while lent. In `decode`, before `sched_reserve`: a batch of more than N tokens while not lent, or of 32 or fewer while lent, synchronizes, resets the graph results, frees the scheduler (its compute buffers go first), then `llama_moe_cache::lend()` (frees each device's bank buffer) or `restore()` (clears the tensors' data and buffer, allocates the banks again with `llama_memory_bufs::alloc_buf`, clears them, uploads every filled slot's expert from its host tensor, consecutive slots together, and waits), and reserves again. While lent, `get_slot_map` returns nullptr (no graph gets slots), `copy_experts` copies nothing (big batches upload from RAM), and `copy` asserts it isn't called.
- **Why:** batches over 32 tokens skip the cache (`max_batch`), so its memory is idle during a long read, and the bigger step that memory allows reads faster (the PC: step 6144 with 3.5 GB vs 4096 with 4 GB).
- **Safety:** the LRU state is untouched while lent, so the same experts come back to the same slots: the cache's contents and the words are as if it was never lent. A failed layout after a switch returns -2 from `decode` with the reason in the log. Unproven: the CUDA memory pool grows with the step and never shrinks, so if the bigger step's pool doesn't fit next to the cache, the cache's allocation on the way back fails and that decode returns -2 (the cache stays lent, and the next short write tries again).
- **Re-check on rebase:** `sched_reserve`'s worst-case `n_tokens`; `sched_new`'s reuse check (a null scheduler must make a new one); `max_batch` in the cache; that `ggml_backend_alloc_ctx_tensors_from_buft` still allocates tensors whose data is null and inits their views.
- **Tests:** none on the processor: the MoE cache needs a card. Here: it builds, and `trace-kept.py`, `expert-tiers.py` and `experts-per-word.py` still pass with it off. On the PC (Lamplight 13, `results/lend-cache-be13`, 12 loads): no failures; words equal to step 6144's at 32K; lent in 78-99 ms, back in 274-286 ms; writing 92.8 vs 88.4 at step 6144 with 3.5 GB.


### 0023-lend-refill-behind: the lent cache refilled behind the writing
- **Turned on by:** `LLAMA_MOE_CACHE_LEND_BEHIND=K` (1 to 4096) together with 0022's `LLAMA_MOE_CACHE_LEND`. Off unless set; out of range is refused with a `NOT USED` warning.
- **Upstream files:** `src/llama-context.cpp`, `src/llama-cparams.h`, `src/llama-moe-cache.{h,cpp}`.
- **Hooks:** 0022's `restore()` is split into `alloc_banks()` and `upload_slots(backend_of)`. `restore_behind()` makes one extra backend per cache device on first use (`ggml_backend_dev_init` of the same device: its own stream), allocates the banks, sets `filling`, and starts a `std::thread` that queues every filled slot's upload on those backends, waits on them and sets `fill_done`. While `filling`, `get_slot_map` returns nullptr, `copy_experts` copies nothing and `copy` asserts it isn't called, exactly as while lent. `finish_fill()` joins the thread and clears `filling`; `lend()` calls it first. In `decode`, before 0022's switch: while filling, a batch over N, or the decode once `moe_cache_fill_seen` (tokens decoded since the refill started, counting the first) has reached K, synchronizes, calls `finish_fill()` and resets the graph results, so the next graph is built with slots; otherwise the batch's tokens are added to the count. In 0022's switch, the take-back calls `restore_behind()` when K is set (falling back to `restore()`).
- **Why:** on the PC the take-back cost 274 to 286 ms before the first word, which made the lent setup finish a 300-word answer about 0.25 s after step 6144 alone.
- **Safety:** no graph reads the banks while they are being written: they get no slots and no copies until the thread has been joined. The LRU isn't touched while filling (`copy` doesn't run), so the thread reads `key_of` alone. The switch is at a fixed token count, so the words are the same from run to run for the same K, not dependent on the upload's speed; they differ from 0022's (the first K tokens are computed without the cache, like a no-cache run). The destructor joins the thread and frees the extra backends.
- **Re-check on rebase:** that `ggml_backend_dev_init` still gives a CUDA backend its own stream and that `ggml_backend_tensor_set_async` on it accepts the cache's buffer type; the graph-reuse reset in `decode`.
- **Tests:** none on the processor (the MoE cache needs a card). Here: builds; `trace-kept.py`, `expert-tiers.py`, `experts-per-word.py` still pass with it off. On the PC (Lamplight 14, 18 loads): clean, uploads 272-366 ms, no waits, words stable per K; slower than 0022 (K words at about 37 words a second in the cache's layout), first word unchanged. Off; not recommended.


### 0024-cache-read-layout: whole layers in the cache for long reads
- **Turned on by:** `LLAMA_MOE_CACHE_READ_LAYERS=N` (over 32) with the MoE cache on; ignored when `LLAMA_MOE_CACHE_LEND` is set. Off unless set.
- **Upstream files:** `src/llama-context.cpp`, `src/llama-cparams.h`, `src/llama-moe-cache.{h,cpp}`.
- **Hooks:** `begin_read_layout()` waits for the devices, saves each group's `key_of` and each cached layer's slot map, then per group gives layers, in order, slots `base .. base + n_expert - 1` while they fit (`resident`), writes the identity into their slot maps and uploads their expert tensors whole (one copy per tensor per layer), and sets `reading`. While reading: `get_slot_map` returns the slot map for resident layers at any batch size (none for a CPU part), nothing for the others; `copy_experts` copies nothing; `copy` for a resident layer only uploads the fixed map (reading the ids for the 0021 sink if one is set), with no plan and no stats. `end_read_layout()` puts `key_of` and the slot maps back and uploads every filled slot again (0023's `upload_slots`). In `decode`, before 0023's and 0022's switches: a batch over N while not reading, or of 32 or fewer while reading, synchronizes, resets the graph results and switches.
- **Why:** on the PC, with no cache the 6144 step read a 32K prompt at 4715 tokens a second, with the cache lent (0022) at about 3860: the cache's 4 GB is where `--fit` would otherwise keep whole layers. This puts whole layers there for the read without changing the load-time layout.
- **Safety:** the LRU isn't touched while reading (`copy` doesn't plan), and the saved placement is put back exactly, so writing starts with the cache it had. The graphs made in one layout are dropped at each switch. Unproven: the scheduler's split at the lookup for big batches (the same rule as small ones: `copy` aborts if the picks are in the lookup's split).
- **Re-check on rebase:** `get_slot_map`'s small-batch rule; `build_moe_cache_slots` (no batch-size limit of its own); `copy`'s lookup checks.
- **Tests:** none on the processor. Here: builds; the three engine tests still pass with it off. On the card: X4096 vs R1 (`-b 8192 -ub 4096`, 4 GB copy cache, N 4096) vs S6k0, on start (must not switch) and 32K: reading, first word, writing, the logged fill times, words.

### 0025-kq-mask-from-positions: the attention mask made on the card
- **Turned on by:** `LLAMA_KQ_MASK_BUILD=1`. Off unless set; ignored (with a warning) for ALiBi brains.
- **Upstream files:** `src/llama-graph.{h,cpp}`, `src/llama-kv-cache.{h,cpp}`, `src/llama-context.cpp`, `src/llama-cparams.h`.
- **Hooks:** `build_attn_inp_attn_mask` (the one builder for the KV-cache masks: plain, iswa base and sliding window, hybrid) builds the stock table, then, when `kq_mask_can_build` says yes for this ubatch, `build_attn_inp_attn_mask_made` turns it into a made tensor: inputs `kv_pos` (F32 per cell per stream, 1e9 for a hidden cell), `q_pos` (F32 per query row) and `q_rows` (I64 0..n-1); per block of rows `repeat`, `sub`, `scale_bias` + `step` (causal), for standard SWA `scale_bias` + `step` + `mul`, then `log`, then `set_rows` into the table (f32 to f16 there). `can_reuse_attn_mask` refuses a graph whose made/table choice differs from the new ubatch's. `llama_kv_cache::set_input_attn_mask` fills the three inputs (same hide rules as `set_input_attn_mask_impl`: padding, empty, other chat) and skips the table. `place_kq_mask` puts the table and every op on the card that runs all layers (`cparams.kq_mask_backend`, found at load); otherwise the scheduler places them. `graph_max_nodes` gets 1,920 more (3 masks x 64 blocks x 10).
- **Readers of the mask, checked one by one (b12359):** flash attention on CUDA, Vulkan, Metal and CPU, and its `fused_kv_rows` variant (`flash_attn_ext_rows` with `attn_mask.rows`): read the same table. The plain path (`soft_max_ext`, flash attention off): same table in f32. CUDA's tile skip (`flash_attn_mask_to_KV_max`, which looks for minus infinity): same values, so the same tiles are skipped. Not touched, they keep the stock processor-filled table: the no-cache mask (`llm_graph_input_attn_no_cache`, embeddings), cross-attention, the DSA/MLA/lid masks of DeepSeek-style brains, the hybrid-index pool masks. The cube's traces, the expert mask (0001), dials, copy cache and read layout don't read it.
- **Rules it copies, and where it falls back:** a cell is visible when it is in the word's chat, not empty or padding, not later than the word, and (standard SWA) `p1 - p0 < n_swa`. Falls back to the stock table, per ubatch: non-causal attention, 2-D (M-RoPE vision) positions, chunked or symmetric SWA, a word in two chats, a stream with more than one chat. Positions are whole numbers far below 2^24, so f32 holds them exactly; `step(x)` is `x > 0`, `log(1) = 0`, `log(0) = -inf` on every backend.
- **Why:** at 128K and 256K the pinned `CUDA_Host compute` buffer grows by the table (1 to 4 GB of RAM the PC uses for experts), the table is copied to the card every reading step (2 GB a step at 256K, step 4096), and the processor fills it first. Calibrate's context-sizes run (Addendum 40) found this was the 128K/256K "spill".
- **What it doesn't save:** the table on the card. Saving that too needs flash attention to work out the boundary from positions inside its kernels (every CUDA variant, the tile skip, the CPU fallback): our own ggml-cuda build, which the Lamplight overlay doesn't ship today.
- **Safety:** every row of the table is written before attention reads it (the blocks cover all rows, and `set_rows` chains them, so attention depends on the last one). Blocks are at most 64 MiB of f32 unless that needs more than 64 blocks.
- **Re-check on rebase:** the hide rules in `set_input_attn_mask_impl` (any new rule needs a fallback in `kq_mask_can_build` or a new op); `build_attn_inp_attn_mask`'s shapes; callers of `build_attn_inp_attn_mask` (new ones need `place_kq_mask`).
- **Tests:** `engine/tests/mask-made.py` (processor): a tiny MoE brain and a tiny Gemma 2 shaped brain with a 6-word window; flash on/off x one cache/one per chat x 1/3 chats x step 512/7; each run reads prompts, writes 24 words side by side, makes a hole and reads into it, shifts every chat back 5, copies a chat and writes in it; the odds of the made mask and the stock table must be equal bit for bit, and the made mask must be used. 32 of 32 pass. On the card: the same words as Lamplight 14 at 32K, 128K and 256K, the `CUDA_Host compute` size, reading and writing speed.

### 0026-kq-mask-positions-no-table: flash attention reads positions, no mask table
- **Turned on by:** `LLAMA_KQ_MASK_POS=1`, with flash attention on. Off unless set. Dropped at load (with a warning) for ALiBi brains, or unless every layer is on one CUDA card or every layer on the processor.
- **Upstream files:** `ggml/include/ggml.h`, `ggml/src/ggml.c`, `ggml/src/ggml-cpu/ops.cpp`, `ggml/src/ggml-cuda/{fattn-common.cuh,fattn.cu,fattn-tile.cuh,fattn-vec.cuh,fattn-mma-f16.cuh}`, `src/llama-graph.cpp`, `src/llama-kv-cache.cpp`, `src/llama-context.cpp`, `src/llama-cparams.h`.
- **The new mask:** `ggml_flash_attn_ext_pos_mask_init(m, n_kv, n_q, n_swa)` on an I32 tensor `[n_q + n_kv, 1, 1, n_stream]`: per stream the query rows' positions, then the columns' positions (`INT32_MAX` for a column nobody may see); op params 0-2 hold n_kv, n_q, n_swa. `ggml_flash_attn_ext(_rows)` takes it in place of the F16 mask (checks: n_q = q rows, n_kv = K rows or kv_rows columns, no ALiBi). Visible: `p0 <= p1 && (n_swa == 0 || p1 - p0 < n_swa)` gives 0, else -inf.
- **CPU:** the one-chunk path (also used by the split-KV path) and the tiled path compute the value where they read the table.
- **CUDA:** host code sees the table the positions stand for (`ggml_cuda_fattn_mask`: an F16 tensor of the table's shape and strides), so every choice made from the mask (kernel, GQA packing, tile skip, stream-K, alignment) is the same as with the table. The kernels get the positions with `nb31 < 0` (`n_swa = -nb31 - 1`) and find the columns after the `ne01.z` query positions: vec (per value), tile (per value), mma (`flash_attn_ext_f16_load_mask` fills the same shared-memory tile, 0 past the edge like the out-of-bounds load). The tile-skip scan has its own kernel (`flash_attn_pos_to_KV_max`), same tiles and same answer for every real query row; where the table scan read past the last row (a last tile wider than the rows left) it wraps around like the attention kernels, so at most it skips more all-hidden tiles, which add exactly nothing. The sparse path (compact mask) is never used with it.
- **llama:** `build_attn_inp_attn_mask` makes the I32 tensor instead of 0025's made table when the knob is on and flash attention is on; the table tensor is left out of the graph. `kq_mask_shape` / `kq_mask_n_kv` give the table shape from the op params where llama used the mask's `ne` (graph reuse, K/V padding). `llama_kv_cache::set_input_attn_mask` fills it with 0025's hide rules. `build_attn_mha` refuses it without flash attention.
- **Not changed, so never used there:** Vulkan, Metal, SYCL, HIP builds' other kernels (they'd see an I32 mask they don't know; the engine only turns it on for CUDA or the processor), the plain softmax path, the no-cache, cross-attention and DeepSeek-style masks.
- **Why:** the table also sits on the card (about 2 GB at 256K, step 4096; 4 GB at step 8192), where Calibrate's step sweep showed it pushing layers off the card (8192 at 256K: 30 of 41 layers on the card).
- **Re-check on rebase:** every read of the mask in `fattn*.cu*` (a new kernel or load path needs the `nb31 < 0` branch); the mask checks in `ggml_flash_attn_ext_impl`; the CPU paths; and 0025's points.
- **Tests:** `engine/tests/mask-made.py` (both knobs; 24 no-table combinations, flash on, bit-identical odds). `engine/tests/mask-pos-check.cpp` (ggml only, every device it finds, 13 shapes, positions vs table, 0 numbers may differ; mutation-checked). Here: CPU passes; CUDA compiles for sm_120. On the card: `mask-pos-check` first, then the same words vs Lamplight 16 and the memory and speed rows.

### 0027-moe-cache-refuses-nkvo: no expert cache with the KV cache in RAM
- **Upstream files:** `src/llama-context.cpp`.
- **Hook:** before the MoE cache is made, `!cparams.offload_kqv` sets `moe_cache_size` to 0 with a `NOT USED` warning (also in the --fit measuring pass, so the fit sees no cache).
- **Why:** with `-nkvo` the expert picks and the cache's lookup land in one split and `llama-moe-cache.cpp` aborts (`the experts of layer N are selected in the same split as their MoE cache lookup`), seen on the PC on 6 of 6 loads. Making the cache work with `-nkvo` would need the lookup moved to its own split; not done.
- **Re-check on rebase:** where the cache is made.

### 0028-kq-mask-mrope-text: 0025 and 0026 work on Qwen 3.5 / 3.6
- **Upstream files:** `src/llama-graph.cpp`, `src/llama-kv-cache.cpp`, `src/llama-kv-cache.h`, `src/llama-kv-cells.h`.
- **Hook:** `kq_mask_can_build` no longer turns the made mask off for every batch with 2-D positions. For an M-RoPE brain it allows it when every word of the batch has the plain text place `[p, p]` and the cache holds no cell with another place (`llama_kv_cells::has_ext_2d`, set by `ext_set`/`set` when a cell's `(x, y)` isn't `(pos, pos)` and by any position shift, cleared when the cells are empty again).
- **Why:** Qwen 3.5 / 3.6 use M-RoPE, so `ubatch.is_pos_2d()` is true even for plain text, and with Lamplight 16 on the PC `LLAMA_KQ_MASK_BUILD=1` said "attention mask made from positions, on CUDA0" but every batch fell back to the table (same nodes and input tensors in the reserve, same 2176 MiB CUDA_Host compute buffer at 256K). The stock table's only extra 2-D rule hides a cell at the same position as a word when its picture place is further along; with only `[p, p]` places that never happens, so the mask from positions is exact. After a picture the table is used until the chat's cells are gone.
- **Re-check on rebase:** every place a cell's ext or position is written in `llama-kv-cells.h` (a new one needs `ext_2d_check` or `used_erase`); the 2-D rule in `set_input_attn_mask_impl`.
- **Tests:** `engine/tests/mask-made.py` now has a third tiny brain shaped like Qwen 3.6 (`qwen35moe`: M-RoPE, recurrent layers, shared expert). All 24 of its combinations give bit-identical odds with the made mask used; before 0028 every one of them failed with "no graph made the mask". It also reads a 2x2 picture and checks no made mask is used after it (mutation-checked: with the cache check removed the test fails).

### 0029-split-timing: where a word's time goes
- **Environment key (off unless set):** `GGML_SCHED_TIMING=N` prints a summary every N graphs of each kind (writing one token, short batches of 2 to 32, reading 33 or more).
- **Upstream files:** `ggml/src/ggml-backend.cpp`, `ggml/include/ggml-backend.h` (new `ggml_backend_sched_set_timing_kind`), `src/llama-context.cpp` (one call before `graph_compute`). It changes ggml-base, which Lamplight ships since 18.
- **Hook:** `ggml_backend_sched_compute_splits` waits for each piece's input copies, its weight copies and its compute, and adds them up per side (card or processor). Where two pieces in a row run on different sides, the shorter one is added to the "overlap ceiling": the most that running the processor and the card at the same time (the Strata-style split, step 5 of `bob-wip/engine-speed/strata-tricks-scope.md`) could save.
- **Why:** to measure the turns before building the overlap.
- **Safety:** off by default. When on it waits for every piece, so it runs a little slower, but the words don't change (checked: the same text with it on and off).
- **Line:** `split timing, writing (1 token): N graphs, per graph X ms: card A ms, processor B ms, copies in C ms, weights copied D ms; P pieces, T card/processor turns; overlap ceiling E ms (F%)` (a warning, so it shows at the default log level).
- **Re-check on rebase:** the loop in `ggml_backend_sched_compute_splits`, and the `graph_compute` call in `llama_context::decode`.
- **Tests:** here, with the stand-in card (RPC on this machine) and `--n-cpu-moe 2`: the lines print and the text is the same with it on and off. Real numbers need the PC test.

### 0030-table-window: big lookup tables read unbuffered, in a window of their own
- **Environment keys (off unless set):** `LLAMA_TABLE_DIRECT=1` (only "1" turns it on); `LLAMA_TABLE_DIRECT_MIB=N` (the window's size, default 512; a fraction is fine).
- **Upstream files:** `src/llama-model.cpp` (after the tensors are loaded), `src/llama-impl.cpp` (`llama_prefetch_rows`), `src/llama-model-loader.{h,cpp}` (the path of each file), `src/CMakeLists.txt`; new `src/llama-table-window.{h,cpp}`.
- **Hook:** for every tensor upstream reads on demand and prefetches (`can_prefetch`: Qwen3.8-Flash-Next's n-gram table, DeepSeek V4.1's Engram, Gemma 4's per-layer embeddings), the tensor's data is pointed at a reserved, empty stretch of memory as big as the table. Before every gather, the brain's own code already calls `llama_prefetch_rows` with the rows it needs. With a window, that call reads just those 4 KiB pages through `llama_file` with unbuffered I/O (`O_DIRECT` on Linux and Android, `FILE_FLAG_NO_BUFFERING` on Windows; Mac falls back to buffered reads and says so). When the window is full, the pages used least recently are given back.
- **Why:** these tables are 28 to 54 GB. Read through the memory map, their pages fill the system's file cache and push the brain's experts out of RAM. Unbuffered, they take at most the window. The idea is Strata's (`--ple-io direct`, github Jackwwg83/Strata-DS, MIT); the code is ours.
- **Safety:** (0479: on Linux a page given back is no longer made unreadable; see 0479) a page that is given back is made unreadable, so a gather that reads a row nobody asked for stops the engine instead of reading zeros. Every brain that has such a table asks for its rows first. Any failure to set up (no file path, no address space, no buffer) logs `!!! table window NOT USED` and keeps the memory map. A failed read stops the engine with the error.
- **Re-check on rebase:** `can_prefetch`, `llama_prefetch_rows` and its callers in `qwen4exp.cpp`, `deepseek41.cpp` and `gemma4.cpp` (every gather must be preceded by a prefetch of the same rows); `llama_file`'s direct I/O.
- **Tests:** `engine/tests/table-window.py`, with a tiny Flash-Next shaped brain from llama.cpp's own `test-llama-archs`. The same words as the memory map with a big window, a tiny one that keeps giving pages back, the brain read whole (`--load-mode none`) and a small step; off when the key is 0. Windows: compiled by the engine build, unproven in our lab, as we have yet to test.

### 0031-moe-cache-learn: the hot-experts cache learns while writing
- **Environment keys (off unless set):** `LLAMA_MOE_CACHE_LEARN=N` (words per layer between promotions; 0 or unset is off); `LLAMA_MOE_CACHE_LEARN_MARGIN=M` (how much busier a missed expert must be than the one it replaces, default 2, at least 1). Needs `--moe-cache-cpu-share` above 0; otherwise it logs `!!! LLAMA_MOE_CACHE_LEARN NOT USED` and the cache stays fixed.
- **Upstream files:** `src/llama-moe-cache.cpp` (`plan()` and `copy()`).
- **Hook:** when the cache is full and the processor is doing the misses, every N words per layer the busiest missed expert (by the cache's own decayed use count) may take the slot of the least-used cached one, if it is at least M times busier. It is copied in through the same fill path as a normal miss; the old one just stops being looked up (its weights are still in RAM). At most one expert per layer every N words, so it can't thrash the way upstream's copy-on-miss did (1.5.193).
- **Why:** the cache was ranked once and then fixed while writing, so a chat that drifts to other experts kept paying for misses. Strata's cache "adapts to the conversation while you chat"; the idea is theirs (github Jackwwg83/Strata-DS, MIT), the code is ours.
- **Log:** `learned while writing: N experts came in` beside the hit rate.
- **Re-check on rebase:** `moe_cache_lru::plan`, `victim`, `decayed_crf` and the `cpu_share` miss path.
- **Tests:** `engine/tests/moe-learn.py` on the stand-in card (`ggml-rpc-server`): the same words with learning off, `LEARN=4` and an eager `LEARN=1` with margin 1; experts come in (9 and 63 on the tiny brain), hits go up (61.5% to 64.0%); `NOT USED` with the share at 0. On a real card the processor's experts can differ in the last bits, as with the share itself. Windows: compiled by the engine build, unproven in our lab, as we have yet to test.

### 0032-moe-cache-cpu-read: prompts read through the cache, misses on the processor
- **Environment key (off unless set):** `LLAMA_MOE_CACHE_CPU_READ=N` (33 to 16384 tokens). Anything else logs `!!! LLAMA_MOE_CACHE_CPU_READ=... NOT USED`.
- **Upstream files:** `src/llama-moe-cache.cpp` (`get_slot_map`, `get_cpu_map`, `copy()`, the zero slots), `src/llama-graph.cpp` (`build_moe_ffn`).
- **Hook:** a reading batch of 33 to N tokens on a cached layer now goes through the cache's slot map with a CPU part, as a written word with `--moe-cache-cpu-share` does: the card reads the cached experts where they are, and the processor computes every miss from RAM. Nothing is copied to the card for that layer, and the cache's experts don't change (the misses never come in). The CPU part's expert products are pinned to the processor, so a card that would take big batches over (CUDA does from 32 tokens) doesn't copy the experts for them. The zero slots go up to 64 so many misses can meet in one token-heavy batch; a miss that still finds none is copied in the stock way. Works with any `--moe-cache-cpu-share`, 0 included.
- **Why:** stock, a prompt over 32 tokens copies every expert it uses to the card for each step (cached ones card to card, the rest over PCIe). For a short or medium prompt each expert serves few words, so copying it costs more than letting the processor read it from RAM where it is. Strata measured 19 to 35% faster prompts under 1,024 tokens doing the same (github Jackwwg83/Strata-DS, MIT; their numbers, other hardware); the code is ours.
- **Costs:** 64 zero slots of card memory per group (64 experts' worth taken from `--moe-cache-mib`). On a real card the processor's sums can differ from the card's in the last bits, as with the CPU share. For long reads the card is likely faster: the Calibrate grid should find the N where it stops paying.
- **Log:** `prompts read with misses on the CPU: hits, misses (on the CPU), uploaded` beside the other cache lines.
- **Fixed Nov 19 (after BE19):** BE19 pinned only the last expert product (down) of the CPU part to the processor; on a real card gate and up were still offloaded with ids of -1 for experts not on the processor, and the engine stopped (`GGML_ASSERT(id >= 0 && id < n_expert)` in the expert copy) at every prompt of 33 to N tokens. All three are pinned now. With `LLAMA_MOE_CACHE_LOG_EVERY` set, each built layer logs `N expert products of the CPU part pinned to the processor`, and the test needs 3 (the BE19 code gives 1).
- **Re-check on rebase:** `build_moe_cache_slots`, the CPU part in `build_moe_ffn`, the scheduler's offload rule (`1.off`).
- **Tests:** `engine/tests/moe-cpu-read.py` on the stand-in card: with share 0 and 1, the prompt goes through the cache, every miss on the processor, 0 MiB uploaded, the same words as with it off; a value of 16 says NOT USED. The stand-in card never takes batches over, so the pin is only proven on CUDA by the run on the PC: unproven in our lab, as we have yet to test.

### 0033-sched-overlap-log: does the processor already work while the card does?
- **Environment key (off unless set):** `GGML_SCHED_OVERLAP_LOG=N` (print every N graphs of each kind). With `GGML_SCHED_TIMING` on it logs `!!! GGML_SCHED_OVERLAP_LOG NOT USED`, because the timing log waits for every piece.
- **Upstream files:** `ggml/src/ggml-backend.cpp` (`ggml_backend_sched_compute_splits`, `ggml_backend_sched_new`).
- **What we found first:** upstream already has the overlap Strata gets from its "doorbell". When the processor computes part of a layer's experts (`--moe-cache-cpu-share`), the card's piece with the cached experts is queued without waiting, the processor's inputs are fetched ahead on the card's queue with an event (`ggml_backend_sched_prefetch_inputs`), and the processor starts as soon as those arrive, while the card still works. On the stand-in card 4 of every 5 processor pieces start this way. So the scheduler rewrite or new CUDA op we scoped isn't needed to get the overlap.
- **Hook:** host-side clocks only, no extra waits: how long processor pieces compute, how long they wait for the card's results, how many were fetched ahead, and how long the card piece after a processor piece waits before it can start.
- **How to read it on the PC:** processor waiting large means the overlap isn't happening (find which input isn't fetched ahead). Card waiting large with processor computing about the same means the processor is the slow side, so a smaller share or 0032's limit is the lever. Both small means the turns cost little, and Strata's remaining edge is elsewhere: fewer pieces per word, and CUDA graphs over a whole word (Strata captures one; ours are cut at every processor piece).
- **Log:** `overlap, writing (1 token): N graphs, per graph X ms queued: P processor pieces (A with inputs fetched while the card worked), processor computing ..., processor waiting for the card ..., card waiting after the processor ...`.
- **Tests:** `engine/tests/sched-overlap.py` on the stand-in card: the same words on and off, pieces counted, some fetched ahead, NOT USED with the timing log. Windows and CUDA: unproven in our lab, as we have yet to test.

### 0034-spec-gate: drafts only while they pay
- **Environment key (off unless set):** `LLAMA_SPEC_GATE=rate` (between 0 and 1, for example 0.4). Anything else logs `!!! LLAMA_SPEC_GATE=... NOT USED`.
- **Upstream files:** `tools/server/server-context.cpp` (the slot, `get_n_draft_max`, the draft check).
- **Hook:** after each new draft is checked, the share of its words that were kept goes into a running average per slot. After 4 drafts, if the average is under the rate, the slot writes 8 words without drafting, then tries one draft. If that one is still under, the next pause is 16 words, then 32, up to 256. Once drafts pay again, the pause goes back to 8. Each reply starts fresh. It works for every drafter: n-gram lookup, MTP and a draft brain.
- **Why:** a draft that is thrown away still costs a reading step of several words. Prompt lookup pays on code edits and on replies that repeat earlier text, and costs on everything else. Strata turns its lookup on only where measured acceptance pays (github Jackwwg83/Strata-DS, MIT; their numbers: code edits 6 to 11% faster). The code is ours.
- **Log:** `drafts paused for N words: X% of drafted words kept, under R% (pause K)`.
- **Found on the way:** on the tiny Flash-Next shaped brain, upstream's n-gram drafting by itself changes the words at temperature 0 (its batch of several words computes slightly differently from one word at a time). The gate doesn't add to that; with it on, these replies match writing without drafts.
- **Re-check on rebase:** the draft loop in `server-context.cpp` (where `get_n_draft_max` is called, and the check after `accepted`).
- **Tests:** `lamplight/tests/spec-gate.py` (llama-server on the tiny brain). Since 0560 it uses two kinds of text: drawn at temperature 1 (4 of about 640 drafted words kept), where the gate must pause, with growing pauses and few drafts left (33 to 40 on seeds 1, 4, 5 and 6), the same words twice and as without drafts; and greedy text that loops, where drafts pay and the gate must not pause. NOT USED for 2. Until 0560 it leaned on the greedy text of seed 4 being mostly thrown away; that brain now loops (288 of 315 kept), so two checks failed though the gate worked. How much it saves on a real brain: unproven in our lab, as we have yet to test.

### 0035-context-change: a new context size without loading the brain again
- **Switch:** a request, not a key: `POST /context` with `{"n_ctx": N}` and/or `{"moe_cache_mib": M}`. Nothing changes until something asks, so it is off by default. Servers without the patch answer 404, and Bob falls back to a restart.
- **Upstream files:** `common/common.{h,cpp}` (`common_init_result`: `keep_model_for_next`, the placement check), `tools/server/server-context.{h,cpp}`, `server-task.h`, `server.cpp` (the route and its task).
- **Hook:** the request waits until no slot is busy. Then the server frees its context the way it does when it goes to sleep, but hands the loaded brain over instead of freeing it, and loads again with the new size. If the brain's placement is the same as before (same files, layers on the card, devices, overrides, load mode), the brain is used as it is and only the context is made again: the KV cache, the hot-experts cache at its new size, the slots, the drafter. If `--fit` puts layers elsewhere for the new size, the brain is loaded again. That's still faster than a restart: the file is in RAM already, and Bob's server, port and settings stay. If the new size fails, the old one is made again and the request returns an error.
- **What it costs:** the chats' KV caches are emptied. Bob saves and restores slots around it to keep them.
- **Not yet:** moving single layers off the card without loading the brain again. The weights of all layers on a card share one buffer, so one layer can't be freed on its own. That needs one buffer per layer at load time, and a move that points a layer's weights back at the mapped file. About 1 to 2 weeks; scoped, not built. Until then, a bigger context that doesn't fit is handled in this order: Bob first shrinks the hot-experts cache in the same request (no reload); only if that isn't enough does `--fit` move layers, with the brain loaded again.
- **Log:** `brain kept loaded: only the context is made again` or `brain loaded again: its placement changed`, then `context A -> B tokens in X s`.
- **Re-check on rebase:** `common_init_result`'s constructor and its impl's member order, the server's `destroy()` and `load_model()` (the same path as waking from sleep).
- **Tests:** `engine/tests/ctx-change.py` (llama-server on the tiny brain): 1024 -> 4096 -> 1024. A long prompt refused at 1024 then gives the words of a server started at 4096, the same words after shrinking, the brain kept both times (about 0.02 s each here), an empty request refused. Also checked by hand on the stand-in card with the hot-experts cache resized (3 -> 6 MiB, same words, 0.28 s). Windows and CUDA: unproven in our lab, as we have yet to test.

### 0036-kv-split: the chat memory split between the card and RAM
- **Environment key (off unless set):** `LLAMA_KV_SPLIT=N` (rounded up to a multiple of 256). It works with one chat at a time and flash attention on. It logs `!!! LLAMA_KV_SPLIT=... NOT USED: why` for: flash attention off, more than one chat (`-np` above 1), `-nkvo`, MLA brains, caches that share cells, indexer caches, sliding-window caches, a context no bigger than N, and no layer on a card.
- **Upstream files:** `src/llama-kv-cache.{h,cpp}` (the split cache), `src/llama-graph.{h,cpp}` (the attention input and `build_attn`).
- **Hook:** each card layer's K and V live whole in RAM (the card's pinned RAM when it has some), plus a copy of the first N cells on the card. Every word is written to both; a word after cell N goes to one spare cell at the end of the card's copy, so the copy never needs more than N + 1 cells. Attention then reads one of three ways:
  1. The chat fits in N: the card's copy only, as without the split.
  2. A prompt past N: the RAM copy, which the scheduler uploads to the card for that layer, and the card attends.
  3. Writing one word past N: the card attends to cells before N, the processor to the rest, and the two are merged. Each part first works out its log-sum-exp; that becomes the other part's sink, so each part's answer comes out already weighted by its share, and their sum is the exact attention. It costs one extra pass over K on each side.
  Attention rotation for quantized K and V, and K/V scales, are applied before the cache and after the attention, so they work as before. A layer stored some other way (a model's own attention code) is marked and reads RAM from then on. A saved chat that is loaded again refreshes the card's copy. Context shift is off while split (it would move the RAM copy only).
- **Why:** past N, the card holds only N cells of chat memory per layer, so a long context costs RAM instead of card memory, and the card's room goes to layers or the expert cache. Strata keeps 32K cells on the card and the rest in RAM, uploaded per layer while a prompt is read (github Jackwwg83/Strata-DS, MIT; their numbers: prompts 4 to 5% faster at 32K and 64K, no gain while writing). The merge while writing is ours, and so is the code.
- **What to expect:** unproven in our lab, as we have yet to test on a real card. Qwen 3.6's chat memory at 256K is about 2.7 GB at q8_0 and 1.4 GB at q4_0, so on the PC it may only pay where the card is full. Writing past N runs part of each attention layer on the processor, which may be slower; the run plan measures it.
- **Log:** `KV split: the first N of M cells of each card layer on the card, all of them in RAM`, then once each: `a batch past cell N reads the RAM copy on the card` and `writing past cell N: the card attends to its copy and the processor to the rest, merged`.
- **Re-check on rebase:** the KV cache constructor's per-layer buffers, `cpy_k`/`cpy_v`, `state_read_sinfo`, `build_attn_inp_kv_impl`, `build_attn` for `llm_graph_input_attn_kv`, and both `set_input`/`can_reuse` of the plain and hybrid attention inputs.
- **Tests:** `engine/tests/kv-split.py` (a tiny brain on a stand-in card, N = 256, context 2,048): the same words as the split turned off at f16, q8_0 and q4_0, a prompt past N, writing that crosses N, a chat that never leaves the card copy; Qwen 3.5 / 3.6's own kind of brain (recurrent layers between attention ones, scaled K and V) at f16 and q8_0; llama-server with a saved chat erased, written over and restored; NOT USED for flash attention off, two chats, `-nkvo` and a context no bigger than N. 28 of 28 pass. Turning the merge 3% wrong fails 5 checks, and leaving out the refresh fails the restore check, so the checks can see a fault. On the stand-in the card and the processor compute alike; on a real card expect close odds, not always the same words. CUDA and Windows: unproven in our lab, as we have yet to test.

### 0037-context-change-more: the rest of the context's settings, changed without loading the brain again
- **Switch:** more fields in 0035's `POST /context`: `n_batch`, `n_ubatch` (the reading step), `cache_type_k` and `cache_type_v` (`f16`, `q8_0`, `q4_0` and the rest), `moe_cache_cpu_share` (0 to 1), and `engine_keys`, an object of Lamplight keys to set (a string or number) or remove (`null`). Only keys read when a context is made are taken: `LLAMA_KV_SPLIT`, `LLAMA_MOE_CACHE_LEND`, `_LEND_BEHIND`, `_READ_LAYERS`, `_CPU_READ`, `_LEARN`, `_LEARN_MARGIN`, `LLAMA_KQ_MASK_BUILD`, `LLAMA_KQ_MASK_POS` and `LLAMA_SPEC_GATE`. Any other key, a cache type that doesn't exist, a step under 1 or a share outside 0 to 1 is refused (400) with nothing changed. Off by default, like 0035: nothing changes until something asks.
- **Upstream files:** `tools/server/server-context.cpp` only (the context task, the route, `load_model`).
- **Hook:** the fields go into the settings the context is made again from, and the keys are set in the server's environment just before. If the new context fails, the old settings and keys come back. The answer also says the step, the chat memory types, the share and the keys now set. As in 0035, a change that makes `--fit` move layers loads the brain again, and the chats' caches are emptied.
- **Why:** the reading step and the chat memory type are the biggest speed levers, and until now they needed a restart. With this, Bob can set each step of a job up for what it does (a big step to read a long file, then back to the chat pick) with the brain kept loaded. The owner's idea ("one dialed setting may not be the right choice").
- **Numbering:** The owner wanted the free number 0017 filled. Patches apply in file order, and this one changes code from 0034 and 0035, so it can't go before them. 0017 stays free for a patch that changes nothing from 0018 on.
- **Re-check on rebase:** 0035's context task, `load_model()` (where the draft gate's key is read).
- **Tests:** `engine/tests/ctx-change-more.py` (llama-server, a tiny brain on the stand-in card): a new step, q8_0 chat memory and the chat memory split each give the words of a server started with them; a key removed brings the first words back; the share is taken; five refusals leave everything as it was; the brain kept loaded each time (about 0.2 s per change here). 18 of 18 pass, and 0035's own test still passes. Windows and CUDA: unproven in our lab, as we have yet to test.

### 0038-kv-q3: a 3-bit chat memory type (q3_0)
- **Switch (off unless asked for):** `-ctk q3_0 -ctv q3_0`, or `-ctk q4_0 -ctv q3_0` (3-bit V only). Also through 0037's `POST /context` (`cache_type_k`, `cache_type_v`). Nothing uses it unless one of those names it.
- **The type:** blocks of 32 values, one f16 scale and 32 three-bit codes (two low bits in 8 bytes, the high bit in 4): 14 bytes, against q4_0's 18, so the chat memory is 22% smaller (K q4_0 + V q3_0: 11%). Symmetric like q4_0: codes -4 to 3, scale = the largest value / -4. Upstream's rotation of quantized K and V (`attn_rot`) applies to it as to q4_0.
- **Upstream files:** ggml-base (`ggml.h` enum 44 and the count, `ggml-common.h` block, `ggml-quants.{c,h}` reference quantize and dequantize, `ggml.c` traits), the CPU backend (`ggml-cpu.c` traits, `quants.{c,h}` the row quantizer and a plain C dot product with q8_0, `ops.cpp` every place q2_0 is listed), CUDA (`common.cuh`, `dequantize.cuh`, `convert.cu`, `cpy-utils.cuh`, `set-rows.cu`, `getrows.cu`, `ggml-cuda.cu`, `fattn-common.cuh`, `fattn.cu`, `fattn-vec.cuh`, 17 new `template-instances/fattn-vec-instance-*q3_0*.cu` from `generate_cu_files.py`), `ggml/cmake/common.cmake` and `ggml/CMakeLists.txt` (the default flash attention pairs gain `q3_0-q3_0` and `q4_0-q3_0`), `common/arg.cpp` (`kv_cache_types`), `tests/test-quantize-fns.cpp` (3-bit error limits).
- **Card backends:** CUDA has the writing (set_rows), the reading (dequantize to f16 for long prompts) and the flash attention vec kernel. Vulkan and Metal have no q3_0 kernels; the scheduler should then run that attention on the processor, which would be slow (unproven in our lab, as we have yet to test). Bob offers it only when the engine's `--help` lists q3_0, and Help says it's for CUDA cards and processor-only Bobs. The chat memory split (0036) and Progressive Memory (0039) work with it. Their score pass over a q3_0 K goes through cuBLAS on CUDA (dequantized to f16 first, as for long prompts), since there is no q3_0 vector kernel yet; that is slower per word than q4_0's and is a later speed-up.
- **Why:** the owner asked for every speed lever, including a 3-bit chat memory (Nov 18, scoped Nov 19, `bob-wip/engine-speed/kv-3bit-scope.md`). On Qwen 3.6 35B it saves about 0.17 GB at 128K and 0.34 GB at 256K against q4_0; brains with more attention layers save 3 to 6 times that. It is a room lever, not a speed lever by itself.
- **What to expect:** made-up data showed about 4 times q4_0's error after rotation. Unproven in our lab, as we have yet to test on a real brain. The bar: perplexity within 3% of q4_0 (3 to 5% needs a real-jobs check), needle 25/25 at 128K and 256K.
- **Re-check on rebase:** that upstream hasn't taken type number 44, every switch over q2_0 / q4_0 in `ops.cpp` and the CUDA files (a new upstream op that lists the KV types needs q3_0 too), `generate_cu_files.py`'s type list, and the default `GGML_CUDA_FA_QUANTS`.
- **Tests:** `engine/tests/kv-q3.py` (a tiny brain, head size 64, on the processor and the stand-in card): test-quantize-fns' q3_0 lines; q4_0, q3_0 and q4_0+q3_0 give the same words on the card and the processor; the chat memory is 14/18 and 16/18 of q4_0; the chat memory split engages with the same words; drift grows q8_0 < q4_0 < q3_0. 13 of 13 pass, and a planted fault in the dequantizer fails 2 checks. The CUDA files build for sm_120 here (pip nvcc); no real card has run them. Windows, CUDA on a card and Android: unproven in our lab, as we have yet to test.

### 0039-kv-tiers: Progressive Memory (the newest words kept sharper)
- **Environment key (off unless set):** `LLAMA_KV_TIERS="q8_0:8192,q4_0:65536"`: up to 4 steps of `type:window`, sharpest first, windows growing. The main cache keeps every word at its own type (`-ctk`/`-ctv`, e.g. q3_0); each step keeps the newest `window` words again at its type. `LLAMA_KV_TIERS_SLACK` (default 8192, rounded up to 256) is extra room in each ring for a batch. It logs `!!! LLAMA_KV_TIERS=... NOT USED: why` for: flash attention off, more than one chat (`-np` above 1), MLA brains, caches that share cells, indexer caches, sliding-window caches, the chat memory split (0036) set too, the position-made mask (0025 / 0026 keys) set, steps out of order or a bad type, and a window as big as the context.
- **Upstream files:** `src/llama-kv-cache.{h,cpp}` (the rings, their position tags and masks), `src/llama-graph.{h,cpp}` (the attention input and `build_attn`), `src/llama-context.cpp` (graph room; the fused mask-rows path is off while tiers are set), `ggml-cpu/ops.cpp` and `ggml-cuda/{cpy.cu,ggml-cuda.cu}` (copying a quantized tensor straight to f16).
- **Hook:** each step is a ring of window + slack cells per layer; position p goes to slot p mod ring, and the cache remembers which position sits in each slot. Every word is written to the main cache and to every ring from the same full-precision K and V, so nothing is rounded twice. Attention reads each old word from the sharpest copy that still has it:
  1. Writing one word: the main cache (with the words a ring holds cut from its mask) and each ring attend on their own, each with a sink far below every score so an empty part gives 0. Each part's log-sum-exp comes from the same scores; the softmax of those is each part's share, and the weighted sum is exact attention over the mixed copies. 0039 worked each log-sum-exp out from a second pass over the part's K, which made writing slow in long chats; since 0045 each part's flash attention hands it back, so the main cache is read once a word (see 0045).
  2. Reading a batch no bigger than the slack: the main cache is read as f16 and each ring's copies of the newest words are laid over it (widest step first, so the sharpest wins), then one plain attention.
  3. A batch bigger than the slack: the rings are written but the main cache is read; writing is sharp again after it.
  Rotation of quantized K and V and K/V scales are applied before the cache and after the attention, as before. The rings forget on a cleared chat, erased or shifted words, and a loaded chat (a restored chat reads the main cache until new words arrive).
- **Why:** the owner's idea (Nov 19): "should context compress from q4 to q3 as it stretches out", then 2 or 3 steps like 8 to 4 to 3, for every brain; named Progressive Memory. Words near the end of a chat get most of the attention, so keeping them sharp should hold most of the quality of the sharp type at close to the room of the small one. The idea of keeping recent words at higher precision is not new: KIVI and SKVQ keep a recent window in full precision, and PM-KVQ (arXiv 2505.18610) and KVmix lower precision step by step for older words. Ours keeps every word in the small type as well (so no word is ever re-rounded), and the exact merge while writing is ours, and so is the code.
- **What to expect:** room: the main cache at its type plus each ring (window + slack) at its type. With q3_0 underneath and `q8_0:8192,q4_0:65536` on Qwen 3.6 35B at 256K, that is about 1.65 GB (1.1 GB main, 0.17 GB for the q8_0 ring, 0.39 GB for the q4_0 ring), against 1.4 GB for plain q4_0 and 1.1 GB for plain q3_0, with the newest 8K words at q8_0 and the newest 64K at q4_0 or better. Speed: mode 1 did one more K pass per step while writing, and mode 2 makes an f16 copy of each layer's K and V per batch. The PC (Nov 20) found writing 3 to 4.5 times slower than plain q3_0 from 32K to 256K, with reading and the first word within 3%; 0045 takes the extra pass away. Drift should sit between the steps' type and the main type, nearer the sharp one for most jobs; the run plan measures it.
- **Log:** `Progressive Memory: every word at K/V, again at T for the newest W ...`, then once each: `reading: the newest words' sharp copies laid over the cache`, `writing: each word attends to the sharpest copy of every word, merged`, and `a batch bigger than LLAMA_KV_TIERS_SLACK reads the main cache only`.
- **Re-check on rebase:** the KV cache constructor and `apply_ubatch`, `prepare`, `seq_rm`/`seq_add`/`seq_div`, `state_read`, `build_attn_inp_kv_impl`, `build_attn` for `llm_graph_input_attn_kv`, both `set_input`/`can_reuse` of the plain and hybrid attention inputs, and `graph_max_nodes`.
- **Tests:** `engine/tests/kv-tiers.py` (a tiny brain, head size 64, on the processor and the stand-in card): an f16 step holding the whole chat gives f16's words over a q3_0 cache, on both; a q8_0 step over a q8_0 cache gives the plain words (the merge is exact); three steps (f16, q8_0, then q3_0) answer with the same words on both; a batch bigger than the slack; four NOT USED reasons; drift q8_0 < q3_0 with a q8_0 step < plain q3_0. 15 of 15 pass. The exact checks turn rotation off: rotated numbers rounded to f16 differ by a hair, and the random brain has near-ties a hair flips. The CUDA files build for sm_120 here (pip nvcc); no real card has run them. Windows, CUDA on a card and Android: unproven in our lab, as we have yet to test.
- **Qwen 4 (qwen4exp QSA and its MTP block):** read the rings their own way, see 0543.

### 0040-moe-cpu-round: the expert cache's processor part rounds like the card
- **On by default** (a reliability fix: it changes no setting, only how close the processor's numbers are to the card's). `LLAMA_MOE_CACHE_CPU_ROUND=0` turns it off, for comparing. It logs `the expert cache's processor part rounds like the card (blocks of 32): on` once.
- **Upstream files:** `ggml/src/ggml-cpu/ggml-cpu.c` (a second path for `GGML_OP_MUL_MAT_ID`), `src/llama-graph.cpp` (`build_moe_ffn`, where 0032 pins the CPU part).
- **Hook:** 0032 pins the expert cache's CPU part (gate, up and down) to the processor; it now also marks those three products (`op_params[0] = 1`). A marked product over k-quant weights (Q2_K to Q6_K, any type whose processor input is q8_K) rounds its input to q8_0, blocks of 32 values with one scale each, as a CUDA card rounds to q8_1 for the same weights, instead of q8_K's blocks of 256. Each weight row is turned into floats once and dotted with every word routed to that expert. Types whose input is already q8_0 (Q4_0, Q8_0 and the like) take the usual path. Repacked experts run in the repack code and keep their rounding; that logs `!!! rounding like the card NOT USED for repacked experts`.
- **Why:** BE20's fast prompt start (0032) failed its drift gate on the PC: 97.8 to 98.0% same top word against 99% (KLD 0.00196 passed). On a card, the experts it has are rounded in blocks of 32 and the misses the processor computes were rounded in blocks of 256, so a prompt read through the cache mixed two roundings. Made-up numbers: the 256 rounding's error is 1.3 to 2.6 times the 32 one's, and it is most of the gap between the two. The owner's ask (Nov 19): "the processor should round and add like the card". The adding was already the same (the two parts are summed slot by slot, each zero where the other has the expert).
- **What to expect:** the processor's misses now come out as the card would have made them, up to the order of the sums (the last bits). Speed: the processor part does float dot products instead of 8-bit ones, so it may be slower; how much, and whether 0032 still pays, is unproven in our lab, as we have yet to test. The run plan reruns 0032's drift gate and speed with it on and off.
- **Re-check on rebase:** `ggml_compute_forward_mul_mat_id`'s work buffer layout (the marked path lays its q8_0 rows where the q8_K rows go, never bigger), and 0032's pin walk.
- **Tests:** `engine/tests/moe-round-check.cpp` (ggml only, the processor): for Q4_K, Q5_K, Q6_K, Q3_K and Q2_K, a marked product matches a reference worked out in double with the input rounded to q8_0 (within 2e-6), an unmarked one doesn't (blocks of 256), four threads give the same numbers as one, the marked one is closer to the exact product (error 0.0116 against 0.0293 on heavy-tailed input), a slot with no expert gives zeros; Q4_0 is unchanged by the mark. The reference's input is rounded by the loaded CPU part itself (a copy step), since the processor's fast rounding can differ from ggml's plain one in the last bit: the Windows build on a test PC failed the 5 match checks at about 5e-5 with the plain rounding as reference. 26 of 26 pass. `moe-cpu-read.py` still passes (12 of 12). Built for Windows and on a real card: unproven in our lab, as we have yet to test.

### 0041-moe-lookahead: the expert cache uploads the next layer's guessed experts ahead
- **Off by default.** `LLAMA_MOE_LOOKAHEAD=M` (1 to 64) with the hot-experts cache and `--moe-cache-cpu-share 0` (with a share above 0 it logs `!!! LLAMA_MOE_LOOKAHEAD NOT USED`, since misses go to the processor). Logs `the MoE cache looks ahead while writing` once and `looked ahead: N experts uploaded ahead (MiB), K of them used` with the cache totals. `LLAMA_MOE_LOOKAHEAD_INLINE=1` and `LLAMA_MOE_LOOKAHEAD_SCRAMBLE=1` are for tests.
- **Upstream files:** `src/llama-graph.cpp` (`build_moe_ffn`, after the router), `src/llama-moe-cache.cpp/.h`, `common/arg.cpp` (help line).
- **Hook:** for writing batches (up to 32 tokens), layer L's graph adds `argsort_top_k(mul_mat(ffn_gate_inp[L+1], cur), n_used + M)` and copies it into a small device tensor the cache owns for layer L+1. In layer L's copy callback the cache reads that guess with the picks (same sync), plans and uploads L's misses as before, then picks up to M guessed misses of L+1 (best rank first), takes cold slots for them (never a slot layer L reads), updates the slot map and hands the uploads to a worker thread that queues them on a second stream of the card (`ggml_backend_dev_init`) and records an event. Layer L+1's copy callback waits on that event on the compute stream before its own uploads. Anything else that reads the banks (big-batch card-to-card copies, lend, read layout) drains the uploads first. If the card can't give a second stream it logs NOT USED.
- **Why:** BE19/BE21 where-time at 2x4, share 0: 10.1-10.35 ms a word, of which 3.3-3.5 ms is expert copies on the compute stream, with the card waiting. Strata-HotRod (MIT) guesses ahead the same way and reports 77-79% of the needed experts with the plain router one layer ahead.
- **What to expect:** if most misses are guessed and the copies overlap with compute, the copy share of a word shrinks; a bad guess costs PCIe bandwidth only. How much it saves on the PC is unproven in our lab, as we have yet to test. The stand-in brain's routers are random, so its guesses are poor there (23% used at M = 4) and say nothing about a real brain.
- **Re-check on rebase:** `build_moe_ffn` router block, the copy callback's sync, `moe_cache_lru::victim`.
- **Tests:** `engine/tests/moe-lookahead.py` (stand-in card over ggml-rpc): same words with look-ahead inline, on the second stream and with a scrambled guess; experts go up ahead and some are used; hits 324 -> 390 of 514 at M = 4; the scrambled guess is used less; NOT USED with share 1. 9 of 9 pass. moe-learn, moe-cpu-read, trace-kept and experts-per-word still pass. All 41 patches apply on b12359. CUDA build and a real card: unproven in our lab, as we have yet to test.

### 0042-moe-doorbell: the card's experts and the processor's misses at the same time, joined once a layer
- **Off by default.** `LLAMA_MOE_DOORBELL=1` with the hot-experts cache and `--moe-cache-cpu-share` above 0, on one NVIDIA card (Volta or newer, CUDA; HIP and MUSA build it as unsupported). Elsewhere it logs `!!! LLAMA_MOE_DOORBELL NOT USED` (share 0, more than one card, more than 64 experts a word, or a card that can't ring it) and the old path runs unchanged. Logs `the MoE cache rings a doorbell while writing` once and `doorbell: N rings, M with processor work, K misses brought in a word later (...)` with the cache totals. `LLAMA_MOE_DOORBELL_TIMEOUT_MS` (default 10000) is how long the card waits for the processor; `LLAMA_MOE_DOORBELL_CPU_RING=1` (the processor's own ring, on any card) and `LLAMA_MOE_DOORBELL_STALL=1` (the processor never answers) are for tests.
- **Upstream files:** `ggml/include/ggml.h`, `ggml/src/ggml.c` (the step `GGML_OP_MOE_DOORBELL`, its two forms `ggml_moe_doorbell_ring` and `ggml_moe_doorbell_join`, and the shared memory layout `struct ggml_moe_doorbell`), `ggml/src/ggml-cpu/ops.cpp/.h`, `ggml-cpu.c` (the processor's version), `ggml/src/ggml-cuda/moe-doorbell.cu/.cuh` (new) and `ggml-cuda.cu` (dispatch, supports_op, two proc addresses for the mapped memory), `ggml/src/ggml-rpc/ggml-rpc.cpp` and `ggml/include/ggml-rpc.h` (the step is on the wire list but never sent: the client says it can't run it and the server refuses it), `src/llama-moe-cache.cpp/.h` (`db_*`), `src/llama-graph.cpp` (`build_moe_ffn`), `src/llama-context.cpp` (`process_ubatch`), `common/arg.cpp` (help line).
- **Hook:** once every cache group is full (until then the old path uploads as before), a written batch of 1 to 8 tokens builds each cached layer as: **ring** (on the card: slot = mirror[pick] if cached, else zero slot k for the k-th pick; it also copies the picks and the expert input into mapped pinned memory and adds one to `seq`), the cached experts through those slots, then **join** (one thread waits for `done == seq`, with a time limit, then each pick's row adds the processor's result where the pick was a miss, + 0 elsewhere, as the old `add` did). No copy callback and no CPU split: the layer is card work only, so the host queues the whole word ahead. The mirror is a device copy of each layer's slot map, changed only between words. The processor's part is a small graph per layer and batch size, made once from the same `build_experts` as the old CPU part (by swapping `ctx0`), its inputs and result in the shared memory, its products marked like 0040; a thread of the cache spins on `seq` while a word is written, computes it on its own processor backend and threads, runs the cache's bookkeeping (plan, LRU, 0031's learning, the trace) and sets `done`. What the bookkeeping decides to bring in is kept in `db_pending` and goes up in `doorbell_between_words`, called before every batch, which also waits for the card (so the thread has answered every ring), makes the mirrors again when the slot maps changed, wakes the thread and drops the graphs when the doorbell goes on or off. The kept picks for the expert trace come from the graph's own copy (no lookup split to move). The card side uses kernels, not events (an event recorded while a CUDA graph is captured is dropped), with system-wide fences and volatile or uncached reads. On a timeout the join kernel flags it in the shared memory; a watchdog thread stops the program with the message within 5 ms, and the kernel traps after 5 s if nothing did.
- **Why:** with share 1 each cached layer stopped the card twice: in the copy callback (the picks read back and the plan made while the card had nothing queued) and before the add (the host computed the processor's part, then queued the rest). Strata (MIT) found the overlap, and that `cudaEventRecord` inside graph capture is dropped. Design: `doorbell-overlap-design.md`, plan A.
- **What to expect:** words: with the share at 1, a full cache and learning off, the same products in the same order, so the same words as share 1 without it. With learning on (or a share below 1) an expert that comes in does so a word later, so the words can differ from today's and need the drift gate. Speed: the stops per cached layer go, and the processor's work overlaps the card's; how much that saves on the PC is unproven in our lab, as we have yet to test. Memory: one block of pinned memory, about 0.6 MiB for a brain 2048 wide with 8 experts a word (it grows with width times experts a word), and a small graph per layer and batch size on the host.
- **Re-check on rebase:** `build_moe_ffn` (the CPU part's pin walk and the `add` the join replaces, `build_experts`), `llama_context::process_ubatch`, `moe_cache_lru::plan`, ggml's op enum and name tables, ggml-cuda's dispatch and `supports_op`, the rpc wire list.
- **Tests:** `engine/tests/moe-doorbell.py` (stand-in card over ggml-rpc, the processor's own ring): with learning off, the same words, the same hits and misses and a byte-identical trace of the picks as share 1 without it; it rings and the processor answers; `=0` is the same as unset; on the stand-in without the test ring it says NOT USED and runs the old path; learning on brings experts in a word later; share 0.5 and share 0; a processor that never answers stops after 300 ms with the message; llama-server rings too and keeps the same expert trace as without the cache. 16 of 16 pass, and with a third argument (the bin folder of the build before 0042) off gives that build's words too (17 of 17); by hand, its log is the same but for the times. moe-learn, moe-cpu-read, moe-lookahead, sched-overlap, trace-kept and experts-per-word still pass. All 42 patches apply on b12359. The CUDA files build for sm_120 here (pip nvcc); no card has run them, so the card's ring, the mapped memory, CUDA graphs with the waiting kernel and the speed are unproven in our lab, as we have yet to test. Found on the way: the expert trace gives nothing with the old path and a share above 0 (the copy callback skips the kept picks when there is a CPU part); with the doorbell it works.

### 0043-moe-standins: an expert already on the card plays a missed one while writing (lossy, Turbo only)
- **0326:** heal adapters (`LLAMA_MOE_STANDIN_HEAL`) add only where a stand-in plays: see 0326 below.
- **Off by default, and lossy.** The words change, so only Bob's Turbo mode is meant to set it. `LLAMA_MOE_STANDIN=rank|near|drop` with the hot-experts cache (any `--moe-cache-cpu-share`); `LLAMA_MOE_STANDIN_MAX=K` (default 2, clamped to 1 .. experts-a-word minus 1). Any other value logs `!!! LLAMA_MOE_STANDIN=... NOT USED` and runs as off. On, it logs `!!! MoE stand-ins ON` once, `stand-ins, words A-B: N, X a word, most M in a word, most P in a layer for a word` every 64 words (-lv 4), `stand-ins: word W layer L: n (miss->stand-in ...)` per layer (-lv 5), and `stood in (way, at most K a layer a word): ...` with the cache totals. Stand-ins are not counted as hits there.
- **The ways.** `rank` is Strata-HotRod's (MIT): the cached expert of the layer the router scored best for this word, not already picked. `near`: the cached expert whose router column (`ffn_gate_inp`) is most like the missed one's by cosine; the 64 closest of each expert are worked out once at load, in a few threads. `drop`: no stand-in, the miss counts for nothing (the slot of the expert `rank` would pick is computed with factor 0, so nothing is copied for it).
- **Upstream files:** `src/llama-graph.cpp` (`build_moe_ffn`: two small blocks, before and after `build_moe_cache_slots`), `src/llama-moe-cache.cpp/.h` (new functions `sp_*`, `get_standin_scores`, `get_standin_scale`; three small hooks in the copy callback). Nothing else, so it stays clear of 0042.
- **Hook:** in a one-word graph (softmax or sigmoid router, no expert groups, not Llama 4 or GroveMoE, picks made here), the router scores before the gating are copied to a small device tensor of the cache, and after the slot lookup the picks' weights are multiplied by `get_rows(factor, slots)`, a per-layer F32 factor read by slot (1 unless a stand-in played; read through the slots, so it always comes after the callback that sets it). In the copy callback, with the picks, the cache reads those scores (same sync); before the plan it chooses up to K stand-ins (misses, lightest first, never the top pick, each stand-in on the card and not picked) and puts them in the ids, so the plan sees hits and copies nothing for them; after the plan it sends the card a slot map with the stand-in's slot under the missed expert (its own slot map is unchanged: the miss is still not on the card) and sets the factors: stand-in weight / missed weight, times the word's total over the new total; the factors of the last stand-in go back to 1 first. With every expert cached nothing stands in and the factors stay 1, so the words are the same as off.
- **Why:** on the PC a third of each written word is copying missed experts (BE19/BE21 where-time). Look-ahead (0041) tries to hide the copies; stand-ins skip some of them at a cost in answers. HotRod gates each stand-in by router weight x logit gap against a budget it learns and re-checks; this patch has only the plain cap K, so it is cruder.
- **What to expect:** fewer copies a word, at most K a layer; the answers drift. On the stand-in brain (random weights, 16 experts, 4 a word, 4 layers), K = 2 over ~441 scored tokens: top-1 same as off 57% (rank), 51% (near), 49% (drop), mean KL 1.5 / 1.9 / 2.1. Those numbers say nothing about a real brain. Speed and drift on the PC (RTX 5070 Ti 16 GB, Qwen3.6 35B MoE): unproven in our lab, as we have yet to test.
- **Re-check on rebase:** `build_moe_ffn` router and weights blocks, the copy callback (ids read, plan, slot map send), `moe_cache_lru::plan`.
- **Tests:** `engine/tests/moe-standins.py` (stand-in card over ggml-rpc): off gives the very same words as the build before 0043 (third argument: its bin folder), as `off` and as a bad value; with every expert cached, each way gives the same words as off and no stand-in; each way at K = 1 and 2 runs, logs per word and layer and never more than K in a layer for a word; the -lv 4 count every 64 words; each way also runs with share 1; llama-perplexity `--kl-divergence` (one-word batches) off vs off is the floor (100%, KL 0), then each way at K = 1 and 2. 40 of 40 pass. moe-lookahead, moe-learn and moe-cpu-read still pass. `--help` names its keys under `--moe-cache-mib`, beside 0041's. CUDA build and a real card: unproven in our lab, as we have yet to test.

### 0044-kv-q3-fast-reads: 3-bit chat memory read faster in flash attention (CUDA)
- **Always on with q3_0 chat memory (0038); the same numbers.** Only how the codes are unpacked changes: the 2-bit low parts and 1-bit high parts of four values are spread into four bytes with a few masks and shifts (`q3_0_spread_lo`, `q3_0_spread_hi`), instead of one value at a time with variable shifts, in the K dot (`vec_dot_fattn_vec_KQ_q3_0`) and the V unpack (`dequantize_V_q3_0`, then one `__vsub4`).
- **Why:** the PC's speed test (Nov 20) found q3_0/q3_0 writing 5% slower than q4_0 at 32K and 18% at 128K and 256K, with reading and the first word unchanged: the per-value unpacking in the attention kernel while writing long chats.
- **Upstream files:** `ggml/src/ggml-cuda/fattn-common.cuh` only.
- **Re-check on rebase:** the vec kernel's K dot and V dequantize signatures; that V is still asked for `ne` values starting at a multiple of `ne` (2 or 4).
- **Tests:** `engine/tests/kv-q3-fast.py`: the new unpacking gives the same codes as 0038's for every low/high input (K) and every aligned start in 20,000 random blocks (V); the instance files compile for sm_120a. Speed only on a card (unproven in our lab, as we have yet to test).

### 0045-kv-tiers-fast-writing: Progressive Memory writes without a second pass over the main cache
- **Only with Progressive Memory (`LLAMA_KV_TIERS`, 0039), which stays off unless set; the same numbers up to float rounding.** Nothing else changes: without the key, and for batches (0039's modes 2 and 3), the graph is the same as before. `LLAMA_KV_TIERS_EXPLICIT=1` is for tests: it takes 0039's way for every part. `--help` says so under `-ctv`, next to 0039's line on `LLAMA_KV_TIERS` (`common/arg.cpp`). It logs once `writing: each part's share comes from its own flash attention (the main cache read once a word)`, or `writing: some parts' shares come from one more pass over their K (...)` when a part fell back. The cache size line now ends with each ring's room: `llama_kv_cache: size = ... V (q3_0): N MiB, sharp rings (q8_0): M MiB`.
- **Why:** the PC's speed test (Nov 20, RTX 5070 Ti 16 GB, Qwen 3.6 35B, CUDA, flash attention on), writing t/s, plain q3_0 against Progressive 3-step / q3_0 + `q8_0:8192`: 32K 87.3 against 30.8 / 37.8; 128K 47.3 against 11.1 / 14.1; 256K 29.7 against 6.5 / 7.5, with reading and the first word within 3%. 0039's one-word merge worked each part's log-sum-exp out from the part's scores: a plain matrix product of the whole quantized main cache with the question every word (on CUDA that is the main cache dequantized and multiplied, every layer), then max, exp, sum and log. That cost grows with the chat.
- **The choice:** of the ways looked at, a flash attention that also hands back the log-sum-exp is the one that is exact and costs nothing: the kernels keep each row's max and sum anyway (the CPU code per row and per chunk, the CUDA vector kernel per block, for its combine). Using one part's log-sum-exp as the other's sink (as 0036 does) gives the main part already weighted, but the rings' weights still need the main cache's sum, so one pass over it would remain.
- **Hook:** a new ggml call `ggml_flash_attn_ext_with_lse` (op param 5 = 1) makes the result one slice longer in dim 3; `ggml_flash_attn_ext_get_out` is the usual result and `ggml_flash_attn_ext_get_lse` the `[n_head, n_batch]` log-sum-exps (natural log, sink included, in the units of scale x KQ + mask). The CPU backend writes it in all three of its paths (one row at a time, tiled batches, KV split in chunks; the tiled path now also moves its max when the sink is bigger, which only the log-sum-exp reads). CUDA writes it only through the vector kernel (1 or 2 query rows, head size 64/128/256, K/V a multiple of 256 long): with one block per row the kernel writes its `[max, sum]` when given somewhere to, and a small kernel (`flash_attn_write_lse`) folds the blocks' pairs into the log-sum-exp after the combine. `ggml_backend_dev_supports_op` refuses the op on every back end but the processor, CUDA and card sharing (Metal, Vulkan, SYCL, ROCm, MUSA and the rest would leave the slice unwritten), and card sharing says yes only for the shapes a CUDA card on the far side can do. In `build_attn` (mode 1) each part is asked with a stand-in node in a scratch context whether its back end can do it; a part that can't (or every part with `LLAMA_KV_TIERS_EXPLICIT=1`) takes 0039's pass, so a merge can mix the two ways and stays exact.
- **Upstream files:** `common/arg.cpp` (one help line), `ggml/include/ggml.h`, `ggml/src/ggml.c` (the new call and views), `ggml/src/ggml-backend.cpp` (the refusal), `ggml/src/ggml-cpu/ops.cpp` (and one line in `ggml-cpu/spacemit/ime.cpp`, whose own kernel leaves it to the common code), `ggml/src/ggml-cuda/fattn.cu`, `fattn-common.cuh`, `fattn-vec.cuh`, `ggml/src/ggml-rpc/ggml-rpc.cpp`, `src/llama-graph.{h,cpp}` (`build_attn_mha` takes an optional `lse` out, `build_attn`'s mode 1), `src/llama-kv-cache.cpp` (the size line).
- **What to expect:** the one-word step reads the main cache once, as plain q3_0 does, plus each ring once, so writing should come close to plain q3_0's speed plus the rings' small share (a ring of 8K + 8K slack against a main cache of 128K or 256K). On the processor with a brain shaped like Qwen 3.6 35B's attention (32 heads of 128 over 4 K/V heads, 4 threads), one word over a q3_0 main cache and a q8_0 ring of 8K: main cache of 16K / 32K / 64K, ms a word (main + ring): plain q3_0 36.7 / 105.0 / 243.9, 0039 74.2 / 167.5 / 383.1, 0045 41.2 / 112.0 / 257.4 (Nov 20; 0045 sits 4 to 14 ms over plain where 0039 sat 37 to 139 ms over, and the gap moves a few ms run to run). `llama-bench` on a smaller wide brain (q4_0 main, `q8_0:2048`, 4 threads), writing t/s at 2K / 8K / 16K: plain 149.8 / 42.7 / 20.4, before 0045 42.6 / 23.6 / 14.1, with 0045 111.2 / 31.6 / 22.0. How close it comes on the PC is unproven in our lab, as we have yet to test on a real card.
- **Re-check on rebase:** `ggml_flash_attn_ext_impl`'s result shape and op params (5 is ours; 4 is upstream's `n_kv_max`), every CPU flash attention path's final write, the CUDA vector kernel's `dst_meta` write and `launch_fattn`'s parallel-blocks choice, `ggml_cuda_get_best_fattn_kernel`, the back-end registry names in the refusal, 0039's mode-1 block in `build_attn`.
- **Tests:** `engine/tests/kv-tiers-fast.py` (a tiny brain on the processor and the stand-in card, the build before 0045 as third argument) with `engine/tests/fa-lse-check.cpp` (ggml, the processor): all 30 checks pass (Nov 20): the log-sum-exp matches a plain softmax in every CPU path; the same greedy words as 0039's merge on the processor, the stand-in card and the 3-step setting; one-word logits match 0039's merge and the build before 0045 (mean KLD 0.0, same top word 100%) for q3_0 + `q8_0:256`, q3_0 + `f16:64,q8_0:256` and q4_0 + `q8_0:512`; `LLAMA_KV_TIERS_EXPLICIT=1` falls back and says so; without the key, and for batches (modes 2 and 3), the saved logits are byte for byte those of the build before 0045. The CUDA files (`fattn.cu`, and the vector instances f16-f16, q3_0-q3_0, q4_0-q3_0, q4_0-q4_0, q8_0-q8_0) compile for sm_120a with CUDA 13, but the CUDA log-sum-exp has not run on a real card.

### 0046-kv-q2: a 2-bit chat memory type (q2_kv)
- **Switch (off unless asked for):** `-ctk q2_kv -ctv q2_kv`, or one side only (`-ctk q4_0 -ctv q2_kv`). Also through 0037's `POST /context` (`cache_type_k`, `cache_type_v`). Nothing uses it unless one of those names it. The target setting is "Progressive 8+2": `-ctk q2_kv -ctv q2_kv` with `LLAMA_KV_TIERS=q8_0:8192`, so the newest 8K words are kept again at q8_0 (0039, 0045).
- **The name:** upstream already has a `q2_0` (type 42), a brain-file type with blocks of 64 and levels -1, 0, 1, 2. It can't be changed without breaking brain files, so the chat memory's own 2-bit type is `q2_kv` (type 45). `-ctk q2_0` is still refused, as before.
- **The type:** blocks of 32 values, one f16 scale d and 32 two-bit codes (four a byte): 10 bytes, against q4_0's 18 and q3_0's 14, so the chat memory is 44% smaller than q4_0 (K q4_0 + V q2_kv: 22%). Four levels centred on zero: code c is (2c - 3) times d/2, that is -1.5, -0.5, 0.5 and 1.5 times d, and each value rounded to the nearest level (against d as stored, in f16). There is no zero level. The writer tries d = the largest size in the block / 1.5, 1.7, 1.9 and 2.2 (`GGML_Q2_KV_DIVISORS` in `ggml-common.h`) and keeps the one with the least squared error over the block, the first on a tie: 1.5 puts the largest value on the outer level, the others clip it to fit the rest better. On Gaussian (rotated-like) blocks every block took a smaller d than / 1.5 in the check, and the error fell from 0.45 of the signal to 0.34. A block with one big outlier among small values also clips it: least squares favours the 31 small values, so the outlier comes back at 0.68 of its size (on all 2,000 such made-up blocks); keeping it whole would take a different measure than squared error (unproven whether keys need that; the PC's perplexity and needle tests would show it). Upstream's rotation of quantized K and V (`attn_rot`) applies to it as to q4_0.
- **CUDA reading:** the flash attention vector kernel spreads a byte's four codes into four bytes with 0044's masks and shifts (`q3_0_spread_lo`), doubles them and takes 3 from each byte (`__vsub4`), so the K dot is one `dp4a` against the q8_1 Q times d/2, and V is the same four bytes times d/2. The numbers are the processor's: the dequantizer (copies, long prompts, Progressive Memory's f16 copies) gives (2c - 3) x (d/2) bit for bit, a half V is that rounded to f16 once, and the card's writing (set_rows) tries the same scales and rounds every step on its own (`__fdiv_rn`, `__frcp_rn`, `__fmul_rn`, `__fadd_rn`, `__fsub_rn`; the CUDA files are built with fast math and fused multiply-adds), as the processor's writer does (each product through a `volatile`, so no compiler fuses it), so the card and the processor pick the same d and codes. Values small enough to be flushed to zero by fast math (below 1e-38) are the one place they could differ.
- **Upstream files:** as 0038: ggml-base (`ggml.h` enum 45 and the count, `ggml-common.h` block, `ggml-quants.{c,h}` reference quantize and dequantize, `ggml.c` traits), the CPU backend (`ggml-cpu.c` traits, `quants.{c,h}` the row quantizer and a plain C dot product with q8_0, `ops.cpp` every place q3_0 is listed), CUDA (`common.cuh`, `dequantize.cuh`, `convert.cu`, `cpy-utils.cuh`, `set-rows.cu`, `getrows.cu`, `ggml-cuda.cu`, `mmvq.cu` (no q2_kv vector product: cuBLAS takes it, as for q3_0), `fattn-common.cuh`, `fattn.cu`, `fattn-vec.cuh`, 19 new `template-instances/fattn-vec-instance-*q2_kv*.cu` from `generate_cu_files.py`), `ggml/cmake/common.cmake` and `ggml/CMakeLists.txt` (the default flash attention pairs gain `q2_kv-q2_kv` and `q4_0-q2_kv`; other pairs with q2_kv, such as q8_0-q2_kv or q3_0-q2_kv, are built with `GGML_CUDA_FA_QUANTS=all` or by naming them, and otherwise fall back to f16 with a warning, as for q3_0), `common/arg.cpp` (`kv_cache_types`), `tests/test-quantize-fns.cpp` (q2_kv's error limits). The card-sharing backend needs nothing: types go over the wire by number, so an older far side refuses a q2_kv tensor, as with q3_0. `llama-bench` keeps its own short list of cache types and takes no q2_kv (nor q3_0).
- **Card backends:** CUDA has the writing, the reading and the flash attention vector kernel. Vulkan and Metal have no q2_kv kernels; as for q3_0, that attention would fall to the processor (unproven in our lab, as we have yet to test).
- **Why:** the owner asked for a 2-bit chat memory under Progressive Memory: the old words at 2.5 bits a value, the newest 8K at q8_0. On Qwen 3.6 35B at 256K that is about 0.78 GB of main cache against 1.1 GB for q3_0 and 1.4 GB for q4_0, plus 0.17 GB for the q8_0 ring.
- **What to expect:** rougher than q3_0 on its own. On normal (rotated-like) made-up data the round trip error is 0.34 of the signal (q3_0 0.17, q4_0 0.09; with d fixed at the largest / 1.5 it was 0.45); in a one-word flash attention over 1,024 random K/V of head size 128, the result is off by 0.47 of its size (0.68 with the fixed scale), against 0.24 for q3_0 and 0.12 for q4_0. The tiny random brain of the tests (which blows every rounding up) gives mean KLD against f16 (same top word): q8_0 0.03 (95%), q4_0 1.25 (51%), q3_0 2.41 (36%), q2_kv 4.62 (18%), q2_kv + `q8_0:256` 4.27 (21%), q2_kv + `q8_0:512` 2.92 (33%) (Nov 20; with the fixed scale q2_kv was 6.72, 6.34 and 4.96). Only a real brain can say whether the sharp ring makes up for it; the bar is 0038's: perplexity and needle at 128K and 256K, checked on the PC.
- **Re-check on rebase:** that upstream hasn't taken type number 45 or the name q2_kv, every switch over q3_0 in `ops.cpp` and the CUDA files, `generate_cu_files.py`'s type list, the default `GGML_CUDA_FA_QUANTS`, and that V is still asked for `ne` values starting at a multiple of `ne` (2 or 4).
- **Tests:** `engine/tests/kv-q2.py` (a tiny brain, head size 64, on the processor and the stand-in card) with `engine/tests/kv-q2-check.cpp` (ggml, the processor): all pass (Nov 20), 25 checks in kv-q2.py, one of them the 41 of kv-q2-check: the card's unpacking gives the reference's values for all 256 bytes (K dot, V unpack at every aligned start, the dequantizer's pairs); the dequantized values are (2c - 3) x (d/2) bit for bit and a half V is those rounded once; every value goes to the nearest level; the card's writer, emulated step by step, gives the processor's bytes for all 20,000 blocks, its codes are the nearest levels for every candidate scale, and the kept scale has the least squared error of the four; Gaussian blocks take a smaller scale (error 0.34, under 0.36), and a block with one outlier is nearer overall than with / 1.5 and keeps the outlier's sign and at least 0.67 of its size; the dot product with q8_0 is the dot of the dequantized rows; flash attention over q2_kv (and mixed with f16, q8_0, q4_0, q3_0, K or V side) is within 2e-2 of attention in double over the stored values, with and without 0045's log-sum-exp; test-quantize-fns' q2_kv lines (error 0.0047 under 0.0075, dot 0.068 under 0.10); `-ctk q2_0` still refused; q2_kv/q2_kv, q4_0/q2_kv, q8_0/q2_kv and q2_kv/q4_0 give the same words on the stand-in card as on the processor, and the log names the types; the chat memory is 10/18 of q4_0 (K q4_0 + V q2_kv 14/18); q2_kv + `q8_0:256` is used (each part from its own flash attention), the size line says q2_kv and the ring's MiB, and the words match the stand-in card and 0039's merge; the chat memory split engages with the same words; drift grows q8_0 < q4_0 < q3_0 < q2_kv and the ring brings it down. Earlier tests still pass: kv-q3.py 13 of 13, kv-q3-fast.py 3 of 3, kv-tiers-fast.py 30 of 30 with fa-lse-check (plain q3_0, f16 and Progressive Memory logits byte for byte as before 0045). The CUDA files (`convert.cu`, `getrows.cu`, `set-rows.cu`, `mmvq.cu`, `cpy.cu`, `fattn.cu`, `ggml-cuda.cu`, and the vector instances q2_kv-q2_kv, f16-q2_kv, q2_kv-f16, q8_0-q2_kv, q2_kv-q8_0, q4_0-q2_kv, q2_kv-q4_0, q3_0-q2_kv, q2_kv-q3_0, bf16-q2_kv, q2_kv-f8_e4m3) compile without warnings for sm_120a and sm_86 (`ggml-cuda.cu` sm_120a only) with CUDA 13; `set-rows.cu` and `cpy.cu` again after the scale search. Windows, CUDA on a card and Android: unproven in our lab, as we have yet to test. CUDA build and a real card: unproven in our lab, as we have yet to test.

## What's not covered yet

No patch is tested automatically against a real engine build. A Lamplight build that compiles but put a hunk in the wrong place would only show up in the PC test. Proposed for a later Lamplight build: a short engine test in `brain-engine.yml` (ready-for-review PRs and main only, never drafts). It would load a tiny MoE GGUF and check five things:
1. Mask: an expert switched off is never picked.
2. Trace: rows equal `n_layer`.
3. Dials: an expert's dial at 0 matches the mask.
4. RPC: HELLO works between two local processes.
5. SCUT off: plain link, same tokens.

### 0047-context-free-memory: a context change names each card's free memory

- **What it does:** after POST /context makes the new context (0035, 0037), the engine logs one line per card, "context change: <card> has N MiB free of M MiB, MoE cache C MiB", and the answer gains `moe_cache_mib` and `devices` (name, free_mib, total_mib). Asked for by the cache-trading switch tests (a smaller expert copy cache while reading at a big step, a bigger one while writing at a small step), which need to see how much room each switch left.
- **Changes:** `tools/server/server-context.cpp` only; nothing changes unless POST /context is called.
- **Tests:** `engine/tests/ctx-change-more.py` checks the two new fields and the log line on the stand-in card. 20 of 20 pass. Windows and CUDA: unproven in our lab, as we have yet to test.

## Memory paths on the card (map for the borrowing rebuild)

Written Nov 22 before the borrowing work (scope: rebuild Avalon's ideas inside Lamplight, credit Avalon, MIT). Line numbers are b12359 with patches 0001 to 0047 applied; they drift, the names don't.

**Who owns card memory, in the order it's made**
1. **Weights** (`llama-model.cpp`, load). With experts in RAM (`--n-cpu-moe` / `-ot exps=CPU`), only the rest of the brain sits on the card.
2. **Chat memory (KV)** (`llama-kv-cache.cpp`, constructor): one buffer per card, sized for the whole context up front. 0036 can put part of it in RAM, 0039/0045 add the ring.
3. **The expert cache** (`llama-moe-cache.cpp`, `impl::impl`, ~line 640 to 760): per group of same-shaped layers, one **bank** per expert tensor (gate, up, down, or gate_up and down), each a 3D tensor of `n_slots + n_zero + 1` slots. All banks of a card come from **one** buffer (`d.buf`, `llama_memory_bufs::alloc_buf`), in creation order: group 0's banks, then that group's small per-layer tensors (look-ahead guesses, doorbell maps, stand-in scales), then the next group. `n_slots` comes from the size in bytes (`--moe-cache-size`, Bob sends 4 GB today). 0022's `lend()` frees `d.buf` and `restore()` makes it again (~line 2300); that free and malloc, plus the reserve below, is the switch time we're removing.
4. **Working memory (compute buffer)** (`llama_context::sched_reserve`, `llama-context.cpp` ~898): `sched_new` makes a scheduler whose allocator (`ggml_gallocr`, `ggml-alloc.c`) has one buffer per backend. `graph_reserve` builds the worst-case reading graph (`n_ubatch` tokens), then the one-word graph, then the reading graph again; the allocator's buffer is sized to the biggest. 0022 reserves for `min(n_ubatch, lend_ub)` while the cache is in place and reserves again (a new scheduler) at each lend and restore.
5. **CUDA's own pool** (`ggml-cuda.cu`, `ggml_cuda_pool_leg` / `ggml_cuda_pool_vmm`): scratch the kernels take outside the allocator (quantized copies of the input, cuBLAS work). It grows with the step and is never counted by the allocator. On Windows it's the legacy pool (plain `cudaMalloc`). Avalon's crash at a step of 32768 was out of this kind of unplanned room; ours has to be measured, not guessed.

**How a long read gets its experts** (op offload): for a step above 32 tokens the slot maps aren't used (`max_batch`), so each layer's expert weights are copied into the working memory before its expert product. The scheduler asks `llama_context::sched_copy_experts` (~3967), which reads the step's picks, then for each run of picked experts copies the ones the cache holds card-to-card (`llama_moe_cache::copy_experts`) and uploads the rest from RAM. So during a long read the cache only saves uploads (its share of the experts); the step size decides how many times every layer's experts cross PCIe (a 64K prompt at 4096 crosses 16 times, at 16384 four times). That's the whole reason a bigger step reads faster, and why its extra working memory is worth more than cache slots while reading.

**How the allocator places a graph** (`ggml-alloc.c`): every new graph is planned from scratch (`ggml_dyn_tallocr_reset`, then `ggml_gallocr_reserve_n`), from offset 0 up, best-fit. A graph's tensors only ever use the first *its own peak* bytes of the buffer, and the buffer only grows (`new_chunk_size > cur_chunk_size`), never shrinks. The buffer is asked from the buffer type (`ggml_backend_buft_alloc_buffer`) and may be split in up to 16 chunks (`GGML_VBUFFER_MAX_CHUNKS`) if the type has a max size.

**CUDA buffer facts the plan leans on**: a buffer type is "CUDA" if its `get_name` is CUDA's (`ggml_backend_buft_is_cuda`), a buffer if its `free_buffer` is CUDA's; the buffer context is just `{device, dev_ptr}` and frees `dev_ptr` on delete (~945). There's no way yet to make a CUDA buffer over memory someone else owns. The one-word expert product (`mmvq.cu` ~1542) asserts its weights are allocated in one piece, so a bank can't be striped across the card.

**What this means for step 1 (borrowed reading)**
- One card region holds both: the working memory's base is the start of the region, the cache's banks start right after the **own** part (the peak of every graph that runs while writing, measured, not guessed). A reading graph at a bigger step runs over the own part *and* the head of the cache's first bank: those slots are lent while it runs.
- Lent slots are the head slots of the first bank, so for each lent slot index every bank's copy of that slot is out (a slot is only usable whole). Before the first big step, hot experts sitting in those slots move card-to-card into the coldest free slots (fast, on the card), so what's lost is the cold end, as Avalon does. The lent slots are marked empty in the LRU and the slot maps; `copy_experts` skips them.
- Nothing is freed or allocated at a switch, and the scheduler isn't remade: it is reserved once at the biggest step, and the allocator re-plans per graph (cheap, on the processor).
- The step for a read is picked from a table measured at start (`ggml_backend_sched_reserve_size` for 512, 1024, 2048, 4096, 8192, 16384): the biggest whose peak fits the own part plus what the cache may lend. CUDA's pool growth is measured the same way and kept out of the lent room.
- After the read, the lent slots fill again from the normal misses while writing (0031), or behind on a second stream (0023's thread), waiting on an event after the last big graph so nothing writes into memory a graph still reads.
- New in CUDA: `ggml_backend_cuda_buffer_from_ptr(device, ptr, size)`, a CUDA buffer over memory it doesn't own (its free does nothing). New in the cache: a buffer type that copies CUDA's and hands the scheduler that buffer. Both behind `LLAMA_MOE_CACHE_BORROW=1`; without it, nothing changes.
- First bank only is a limit: if a step needs more than the first bank, the step is smaller. With a 4 GB cache the first bank is ~1.3 GB (gate, up, down) or ~2 GB (gate_up, down); step 3 gives the cache all spare memory, which makes that bank bigger.

### 0048-moe-cache-borrow: reading steps borrow the expert cache's coldest slots
- **Switch (off unless asked for):** `LLAMA_MOE_CACHE_BORROW=1`. `-ub` stays the own step (its working memory is owned); bigger steps up to `LLAMA_MOE_CACHE_BORROW_UB` (default 16384, at most `-b` and the context) are measured at start and the biggest that fits in the own part plus the cache's first bank becomes the reading step (`n_ubatch`). `LLAMA_MOE_CACHE_BORROW_SPARE_MIB` (default 512) is kept free on the card for CUDA's own scratch, which grows with the step outside the scheduler. Refused (NOT USED, plain reading at `-ub`) with more than one card, `--moe-cache-cpu-share` above 0, look-ahead, the doorbell, stand-ins, `LLAMA_MOE_CACHE_LEND` and `LLAMA_MOE_CACHE_READ_LAYERS` (it replaces the last two). Credit: the idea is Avalon's (freriadoc/Avalon, MIT); the code is ours.
- **How:** see "Memory paths on the card" above. The cache makes one buffer per card (the region): the working memory's own part in front, the banks behind (`bw_setup`, again only if the own part grows). The scheduler gets the card's buffer type with its buffers made by `bw_alloc` (`ggml_backend_buft_new_alloc_from`), always a buffer over the region's start (`ggml_backend_cuda_buffer_from_ptr`, or `ggml_backend_rpc_buffer_from_ptr` for the stand-in card), so a bigger graph's working memory runs on into the first bank. After each graph is allocated, `process_ubatch` asks the scheduler how much of that buffer the graph's plan uses (`ggml_backend_sched_get_plan_size`, from `ggml_gallocr_get_plan_size`) and the cache empties the slots it covers (`bw_before_graph`: the hottest move card to card into the coldest slots further on, the rest are dropped), lending at once what the reading step needs at its biggest, so experts move once a read. Empty slots fill again from misses while writing.
- **Upstream files:** `ggml/include/ggml-alloc.h`, `ggml/src/ggml-alloc.c` (plan size), `ggml/include/ggml-backend.h`, `ggml/src/ggml-backend.cpp` (plan size per backend, a buffer type with another allocator), `ggml/src/ggml-cuda/ggml-cuda.cu` (a buffer over another buffer's memory, its free does nothing; by proc address), `ggml/src/ggml-rpc/ggml-rpc.cpp` (the same for tests), `src/llama-cparams.h`, `src/llama-context.cpp` (the step table in `sched_reserve`, the hook in `process_ubatch`), `src/llama-moe-cache.{h,cpp}`.
- **Re-check on rebase:** that `ggml_dyn_tallocr` still plans each graph from offset 0 after a reset and that the buffer only grows; that a graph that is reused keeps its plan; `ggml_backend_buffer_is_cuda` (free_buffer compare) and the CUDA buffer context; the order of the cache's device tensors (the first bank first); `sched_reserve`'s order (scheduler made, memory context, then the reserves).
- **Tests:** `engine/tests/moe-borrow.py` (a wide tiny brain on the stand-in card): 10 of 10 pass (Nov 22): it turns on, measures 64 (own) to 1024 and reads at 512, the region holds the working memory and the cache, the second long read empties the lent slots and says so (moved and dropped), both answers come back, the words are those of a plain run at -ub 512 (and of -ub 64), NOT USED next to the CPU share and next to LLAMA_MOE_CACHE_LEND (words as the lend run). moe-learn.py and moe-cpu-read.py still pass. `ggml-cuda.cu` compiles for sm_120 with CUDA 13. A real card, Windows, speed and Gate 1 (the 64K job no slower than fixed 4096, no switch time): unproven in our lab, as we have yet to test.

### 0049-moe-cache-tail-shelf: evicted experts kept in the chat memory's unused tail
- **Switch (off unless asked for):** `LLAMA_MOE_CACHE_TAIL=1`. The chat memory past `LLAMA_MOE_CACHE_TAIL_KEEP` cells (default 8192) is lent to the expert cache; the chat takes it back `LLAMA_MOE_CACHE_TAIL_STEP` cells (default 8192) at a time. Refused (NOT USED) with more than one card, look-ahead, stand-ins (a processor share and the doorbell are fine since 0058), `LLAMA_MOE_CACHE_LEND`, `LLAMA_MOE_CACHE_READ_LAYERS`, more than one chat (`-np` above 1), shared or reused cache layers, sliding-window and indexer caches, MLA brains, `LLAMA_KV_SPLIT` and `LLAMA_KV_TIERS`. Works together with 0048. Credit: the idea of lending the KV tail is Avalon's (freriadoc/Avalon, MIT); the code is ours.
- **How:** the banks can't grow into the KV tail (each bank has one stride, and hybrid brains like Qwen3.6 35B keep chat memory in only some layers), so the tail is a second shelf. When a plan evicts an expert, its matrices are copied card to card into a free shelf entry (or over the oldest one); a miss the shelf holds comes back card to card and the entry is freed, so only the rest go up from RAM (`tl_exchange` in `copy`). Large batches copy shelf experts too (`copy_experts`). Entries are made from the far end of each K and V tensor (V only with flash attention). The chat memory's `find_slot` only searches cells below `tail_lim`; when it finds no room, `prepare` (and a state read) raises the limit a step, and the cache forgets the entries there and zeroes the cells, so attention padding never reads expert bytes. The K-shift only turns cells below the limit. A cleared chat memory (`clear(true)`) empties the shelf and lends the tail again.
- **Upstream files:** `src/llama-kv-cache.{h,cpp}` (find_slot, prepare, clear, the K-shift graph, state read), `src/llama-context.cpp` (finds the chat memory: plain, hybrid or iSWA base), `src/llama-moe-cache.{h,cpp}`.
- **Re-check on rebase:** every place that reads or writes K/V rows past `used_max_p1` (find_slot, get_n_kv padding to 256, the K-shift, state read/write, `clear`, stream copies); that cells are still searched only through `find_slot`; that copies on one card stay ordered on its stream.
- **Tests:** `engine/tests/moe-tail.py` (a wide tiny brain, 32K context, on the stand-in card): 9 of 9 pass (Nov 22). It turns on (80 experts fit), the chat takes cells back 11 times while reading and writing, experts go onto the shelf and come back (3,589 put on, 2,728 back), both answers come back, and the words are those of a plain run; with 0048 too the words are those of a plain run at its step; NOT USED with -np 2 and next to the CPU share. moe-borrow.py still passes. A real card, Windows and speed (Gate 2: at 128K and 256K with a short chat, writing faster than Gate 1): unproven in our lab, as we have yet to test.

### 0050-moe-drive-tier-hot-set: cold experts read straight from the drive, and the hot set saved for the next start
- **Switches (off unless asked for):**
  - `LLAMA_MOE_DRIVE=1`, the drive tier. A miss whose pages are not in RAM is read from the brain's file with unbuffered reads, `LLAMA_MOE_DRIVE_THREADS` at once (default 4), into a staging ring of `LLAMA_MOE_DRIVE_MIB` (default 512; pinned when the card has pinned host memory), and uploaded from there. Misses whose pages are in RAM go up from the memory map as before. Needs the memory map: refused with `--load-mode none`. `LLAMA_MOE_DRIVE_ALL=1` (tests) reads every miss from the drive.
  - `LLAMA_MOE_CACHE_SAVE=<path>`, the saved hot set. The cache writes a ranking file (`bob-moe-ranking 2`, stamped with the brain's fingerprint) holding each expert's CRF decayed to now. It writes every `LLAMA_MOE_CACHE_SAVE_EVERY` cache updates (default 4096) and when the cache closes, through `<path>.tmp`. Given as `LLAMA_MOE_CACHE_RANKING` at the next start, the cache begins with last session's busiest experts (0016's ranked fill).
- **Why:** some brains are bigger than RAM: Qwen3.8-Flash-Next at Q4_K_XL is 111 GB, and the test PC has 32 GB. There, a miss read through the memory map faults in one page at a time while the card waits. Big unbuffered reads, several at once, go at the drive's speed, and they don't push warm experts out of the system's file cache. The disk tier idea is Strata's and colibrì's; the code is ours.
- **How:** `llama_model::expert_file_of` holds the file path and offset of each `_exps` tensor. It is filled at load only when asked for and the brain is mapped. In `copy()`, each run of misses is checked on its first and last page: `mincore` on Linux and Mac, `QueryWorkingSetEx` on Windows. Runs not in RAM become jobs. Worker threads read them unbuffered, each with its own `llama_file` per brain file, and the jobs are uploaded in order. When the ring is full, it waits for the card's uploads and starts over.
- **Upstream files:** `src/llama-model.{h,cpp}`, `src/llama-moe-cache.cpp`.
- **Re-check on rebase:**
  - `llama_file`'s direct I/O and `read_raw`
  - that mapped expert tensors keep a buffer named `CPU_Mapped`
  - the ranking file format (0016)
- **Tests:** `engine/tests/moe-drive.py`, the wide tiny brain on the stand-in card. 9 of 9 pass (Nov 22):
  - it turns on and reads misses from the drive (5,097 runs), with the words of a plain run
  - a 1 MiB ring waits 1,283 times and gives the same words
  - without `_ALL`, the misses are found in RAM and go up from the map
  - NOT USED with `--load-mode none`
  - the hot set is saved, stamped with the brain, and the next start fills from it with the same words
  - moe-tail.py and moe-learn.py still pass
  - Unproven in our lab, as we have yet to test: Windows (the `QueryWorkingSetEx` check and unbuffered reads), a real card, Flash-Next, and the speed against plain mmap.

### 0051-moe-borrow-every-bank: borrowed reading lends from every bank, not just the first
- **Why:** Gate 1 on the test PC (BE29, Nov 22) never read past `-ub 4096`. Step 8192 needed 1,726 MiB borrowed, but 0048 could lend only the first bank's slots, 1,126 MiB of a 4 GB cache.
- **How:** with `LLAMA_MOE_CACHE_BORROW=1`, `bw_setup` lays the first group's banks out slot by slot: slot s of the gate, up and down banks sit side by side, and each bank's stride is one such slot. The banks' views follow it. Lending k slots then takes k whole experts from every bank alike, and the whole group can be lent. Runs of slots are copied one slot at a time on a striped bank: in `copy`, `copy_experts`, `upload_slots`, the ranked fill, and 0049's shelf, which uses the matrix size, not the stride. The CUDA expert products read the expert stride (`nb[2]`). Falls back to 0048's first-bank layout, with a warning, if a matrix isn't a multiple of 256 bytes or the banks aren't side by side. `LLAMA_MOE_CACHE_BORROW_FIRST_BANK=1` (tests) keeps 0048's layout.
- **Upstream files:** `src/llama-moe-cache.cpp`.
- **Re-check on rebase:** that the CUDA MUL_MAT_ID paths (mmvq, mmq, mmf, the fused gate/up and the sorted fallback) all take `src0->nb[2]` as the expert stride and don't require contiguous experts in weight buffers.
- **Tests:** moe-borrow.py 9 of 9 (Nov 22): the stand-in card now lends 23.25 MiB (all 31 slots) instead of one bank's share, and reads at step 1024 instead of 512, with the same words as a plain run at that step. moe-tail.py (with borrowing too) and moe-drive.py still pass. A real card, and Gate 1 again: unproven in our lab, as we have yet to test.

### 0052-moe-borrow-whole-blocks: the striped slot is a whole number of blocks of every bank's type
- **Why:** BE31 on the test PC wrote "3333…" on every borrow row (fixed rows normal). The CUDA expert products (mmvq, mmq, mmf) take the expert stride in blocks of the bank's own type (`s02 = nb[2]/type_size`). 0051's slot is the sum of the matrix sizes; with Q4_K gates (144-byte blocks) and Q6_K or Q8_0 downs it isn't a whole number of either, so the stride was rounded down and every expert but the first was read from the wrong place. The processor and the stand-in card take the stride in bytes, which is why the tests passed.
- **How:** `bw_slot_bytes()` pads the slot up to the least common multiple of 256 and every bank's block size, and `bw_setup` makes room for that padding after the group's last bank. If padding would waste more than an eighth of a slot, the first bank alone is lent (0048's layout) with a warning. `bw_stripe` asserts the stride is whole blocks for every bank. The region line says "padded to whole blocks" when it pads.
- **Upstream files:** `src/llama-moe-cache.cpp`.
- **Re-check on rebase:** any new CUDA expert product that divides `nb[2]` by the type size.
- **Tests:** moe-borrow.py 11 of 11 (Nov 22): a new brain with Q4_K gates and Q8_0 downs lends every bank, padded, with the same words as a plain run at that step. moe-tail.py and moe-drive.py pass. On the test PC's card: unproven in our lab, as we have yet to test.

### 0053-moe-drive-standins: stand-ins only for experts on the drive alone
- **Why:** Flash-Next Q4_K_XL on the test PC (BE29, 4 GB cache, 73 GB of experts on the host) hit 52-54% while writing and uploaded about 1.2 TB a job. A miss whose pages have left RAM makes the card wait on the drive. The idea: use the next best expert that's already in RAM instead of reading from the drive.
- **How:** `LLAMA_MOE_STANDIN=drive` is a new way for 0043's stand-ins. While writing (one-word batches), a missed pick is stood in for only if `sd_in_ram` (0050's `dr_resident` on each matrix's first and last page) says it is not in RAM. The stand-in is the best-scored unpicked expert that is on the card or in RAM; one in RAM is copied up by the plan as usual. The top pick is never stood in for; up to `n_expert_used - 1` a layer a word (`LLAMA_MOE_STANDIN_MAX` caps it). The missed expert is queued (at most 512, no repeats) for one background thread that `madvise(WILLNEED)`s and touches its pages, so the system reads it into RAM for later words. Misses in RAM are copied as before, and long reads never stand in. Unlike the other ways it works next to borrowed reading (0048), which only lends before long reads. The log line counts misses on the drive alone, stand-ins (and how many came from RAM), and background reads done. `LLAMA_MOE_STANDIN_TEST_NO_RAM=1` (tests) treats every expert as not in RAM.
- **Upstream files:** `src/llama-moe-cache.cpp`.
- **Re-check on rebase:** 0043's stand-in hooks in `llama-graph.cpp`.
- **Tests:** moe-drive-standin.py 10 of 10 (Nov 22): with the brain in RAM nothing is stood in and the words match a plain run. With nothing in RAM, 935 of 938 drive-only misses were stood in, never the top pick, 938 background reads were done, and borrowing still turns on. moe-standins.py and moe-borrow.py still pass. The words change when it stands in. Speed and quality on the test PC: unproven in our lab, as we have yet to test.

### 0054-moe-ram-floor: keep some RAM free for the system while a brain bigger than RAM streams
- **Why:** the test PC locked up at 3:37 PM on Nov 22 during a BE30 Flash-Next Q4_K_XL run with the drive tier on. Free RAM had a median of 281 MB and dipped to 76 MB, with drive reads up to 3.4 GB/s. The memory-mapped 111 GB brain had starved Windows.
- **How:** whenever the drive tier (0050) or drive stand-ins (0053) are on, `rf_tick` checks free RAM at most every 100 ms in the cache's copy callback, after the card was waited for. It reads `GlobalMemoryStatusEx` on Windows, `MemAvailable` on Linux, and free + inactive + purgeable pages on a Mac. Under `LLAMA_MOE_RAM_FLOOR_MIB` (default 512; 0 turns it off with a warning), it gives back the pages of experts it copied up from the map, oldest first, a quarter more than the shortfall. On Windows that's `VirtualUnlock` (out of the working set), elsewhere `MADV_DONTNEED`. On Windows, if that wasn't enough, it trims the whole working set (`SetProcessWorkingSetSizeEx(-1, -1)`). 0053's background reads stop until RAM is back over the floor. Misses no longer in RAM then go through the drive tier's unbuffered reads, which skip the file cache. A line is logged when the floor engages (at most every 10 s while it stays under), when RAM is back, and in the totals (times engaged, MiB given back, working set trims, lowest free). `LLAMA_MOE_RAM_FLOOR_TEST_AVAIL_MIB` (tests) pretends free RAM is that much.
- **Upstream files:** `src/llama-moe-cache.cpp`.
- **Re-check on rebase:** that llama.cpp still maps the brain read-only and shared (`llama_mmap`), so pages given back are read again from the file.
- **Tests:** moe-drive-standin.py 18 of 18 (Nov 22): the floor is on with either switch and off without them. At a pretended 100 MiB free it engaged and gave back 966 MiB of expert pages with the same words as a plain run. With the drive tier under a 2,048 MiB floor the words also matched, and 0 turns it off. moe-drive.py passes. Whether 512 MiB keeps Windows responsive on the test PC: unproven in our lab, as we have yet to test.

### 0055-moe-cpu-round-fast: 0040's round-like-the-card product in whole numbers
- **Why:** the processor-sharing regression (BE21 to BE26). 0040's kernel (`ggml_compute_forward_mul_mat_id_card_round`, on by default with a processor share above 0) turned every weight row into floats and ran a plain float loop. One expert product for one word was 6-35 times slower than the stock q4_K/q6_K x q8_K kernel. A share of 0 never runs it.
- **How:** whole-number dots per block of 32 for q4_K and q6_K, the way the card's q4_K x q8_1 and q6_K x q8_1 work. It works in one pass with an AVX2 path that reads the packed weights directly, and uses VNNI where the processor build has it (the Zen 4/5 builds). v3 (Nov 22) adds one-pass AVX2/VNNI paths for q2_K, q3_K and q5_K and speeds up q6_K: in the cloud, q2/q4/q5/q6_K are about 1:1 with stock or faster, and q3_K about 1.25x. Other processors (ARM and Android included) keep a slower whole-number fallback. v4 (Nov 22) makes q3_K 1:1 (a store-to-load stall fixed, q4/q5_K too) and adds one-pass AVX2 paths for iq1_s, iq1_m, iq2_xxs, iq2_xs, iq2_s, iq3_xxs, iq3_s and iq4_xs: the k-quants, iq2_xxs/xs and iq4_xs are 1:1 with stock or faster, iq1_s about 1.4x and iq1_m about 1.8x. v5 (Nov 22) brings iq3_xxs, iq3_s and iq2_s to 1:1 or faster (they spilled 8 live vectors to the stack; they now add up as they go), so everything is 1:1 with stock or faster except iq1_s and iq1_m. BE33 shipped v2 (q4_K and q6_K only), BE34 v3; v5 is from BE35.
- **Upstream files:** `ggml/src/ggml-cpu/ggml-cpu.c`, `ggml/src/ggml-cpu/quants.h`, `ggml/src/ggml-cpu/arch/x86/quants.c` (the iq kernels sit next to their grids).
- **Re-check on rebase:** the k-quant and iq block layouts and grids.
- **Tests:** in the cloud (Nov 22, the 0040 bisect thread): one word on 4 threads, q4_K 0.142 ms against stock's 0.159, and q6_K 0.172-0.217 against 0.158-0.176. moe-round-check.cpp passes on all 13 types (the 8 iq types added in v4, quantized with an all-ones importance list) here too (0040's accuracy is kept), and moe-cpu-read.py and moe-learn.py pass on top of 0001-0054. On the test PC (share 1 + learn 16, code): 0040 on 23-24 words/s, off 82-88. With this patch: unproven in our lab, as we have yet to test.

### 0056-moe-borrow-rewarm: dropped experts put back before writing, and a 1 GiB spare on NVIDIA
- **Why:** after a long read, the experts borrowed reading (0048) dropped came back one miss at a time over the next words. And the scratch spare kept free when picking the borrowed step was 512 MiB everywhere. Avalon keeps at least 1024 MiB on NVIDIA because CUDA's own pool grows outside the scheduler (it ran out of memory at 400 on a 4090). Both ideas come from reading Avalon's source (another thread, Nov 22).
- **How:** `bw_before_graph` lists the keys it drops. On the first small batch (writing) after a long read, `bw_rewarm` puts them back, hottest first, into the slots left empty, in one go, and waits for the card. The log line says how many and how long. `LLAMA_MOE_CACHE_REWARM=0` turns it off. The step's spare is 1024 MiB on CUDA cards and 512 elsewhere; `LLAMA_MOE_CACHE_BORROW_SPARE_MIB` still sets it.
- **Upstream files:** `src/llama-moe-cache.cpp`, `src/llama-context.cpp`.
- **Re-check on rebase:** nothing outside the Lamplight code.
- **Tests:** moe-borrow.py 13 of 13 (Nov 22): 6 and 15 dropped experts put back in 2-4 ms, with the same words with rewarm on and off. moe-tail.py and moe-drive-standin.py pass. On the test PC: unproven in our lab, as we have yet to test.

### 0057-moe-pinned-upload: long reads' uploads from RAM through a pinned ring
- **Test-only key:** `LLAMA_MOE_PINNED_UPLOAD_TEST` (used by `tests/moe-pinned-upload.py`).
- **Why:** on a long read, the experts the cache doesn't hold are uploaded from the brain's memory map, which is plain (pageable) memory. CUDA then stages each copy through its own small pinned buffer and returns only once the bytes are staged, so the upload runs well under PCIe speed and page faults land on the card's stream. Avalon avoids this on Linux by registering the brain's memory, which Windows refuses for a read-only file map (Avalon #47). Step 1 of the BE34 streaming design (another thread, Nov 22).
- **How:** `LLAMA_MOE_PINNED_UPLOAD=1` (off unless set). The copy callback's uploads (`sched_copy_experts`) go through two slots of pinned memory (`LLAMA_MOE_PINNED_UPLOAD_MIB`, default 64 each, made with `cudaMallocHost` even when `GGML_CUDA_NO_PINNED` is set). Copy threads (`LLAMA_MOE_PINNED_UPLOAD_THREADS`, default 4, the calling thread is one) fill a slot from the map while the card takes the other; an event per slot says when it is free again. Copies under 256 KiB go direct as before. The same bytes reach the same place, so the words don't change. A line per long read gives the MiB, pieces, copy time and time waiting for a slot. Without pinned memory it says `!!! pinned upload NOT USED` and runs as before.
- **Upstream files:** `src/llama-context.cpp`, `src/llama-context.h`, `ggml/src/ggml-cuda/ggml-cuda.cu` (two proc-address functions for pinned memory), `ggml/src/ggml-rpc/ggml-rpc.cpp` (a test-only `offload_op`, on only with `GGML_RPC_TEST_OFFLOAD=1`, so the stand-in card takes big expert products from RAM as a real card does).
- **Re-check on rebase:** the copy callback in `llama-context.cpp` and the CUDA backend's proc-address list.
- **Tests:** moe-pinned-upload.py 8 of 8 (Nov 22, cloud, stand-in card, plain memory in test mode): 574 MiB in 702 pieces, a 1 MiB ring 960 pieces, the same words as a plain run with and without the cache and next to borrowed reading. moe-borrow.py still passes. Speed on a real card: unproven in our lab, as we have yet to test. Next: Addendum 95's split timing, then step 2 (load the next layer while this one works).

### 0058-moe-borrow-next-to-doorbell: borrowed reading and the shelf next to a processor share, the doorbell and the learning cache
- **Why:** borrowed reading (0048) and the shelf (0049) refused any processor share, so a brain too big for the card could have Avalon's way of reading or the doorbell (0042) and the learning cache (0031) for writing, not both. For Flash-Next on a 16 GB card, about half the experts miss while writing, which is what the doorbell is for.
- **How:** both refusals are lifted for a processor share, the doorbell and the learning cache (and 0032's processor reading). Borrowing: the zero slots sit after the cached slots and a read lends at most the cached slots, so they stay zero. After borrowing moves or drops experts, and after rewarm (0056) puts them back, the doorbell's mirrors are made again before the next word; until the cache is full again the doorbell waits and the old path fills it, as 0042 already does at load. The shelf: misses left to the processor never come in, so they never touch it; the ones that come in go through it as before, and with the doorbell, between words: the expert a slot really holds goes onto the shelf before the slot is filled, and a fill the shelf holds comes from it on the card. Look-ahead (0041) and stand-ins other than 0053's drive mode are still refused.
- **Lossless:** yes. The same bytes reach the same slots. At share 1 with learning off, the words are a plain run's; below share 1 the doorbell's own drift (0042) is unchanged.
- **Upstream files:** `src/llama-moe-cache.cpp`.
- **Re-check on rebase:** nothing outside the Lamplight code.
- **Tests:** moe-borrow-doorbell.py 12 of 12 (Nov 22, cloud, stand-in card, the processor's own ring): at share 1 the same words as a plain run at the borrowed step, with and without the doorbell; at share 0.5 the same words without the doorbell, and with it, it rings and answers (below share 1 the doorbell's words follow what the cache holds, so its drift gate applies); with the learning cache too, it rings and answers; look-ahead still refused. moe-tail.py 10 of 10: at share 0.5 the shelf is used with a plain run's words; with the doorbell, 3,589 experts onto the shelf and 2,728 back from it between words, with the words of the doorbell without the shelf. moe-borrow.py (its share check now expects borrowing on) and moe-doorbell.py pass. On a real card: unproven in our lab, as we have yet to test.

### 0059-moe-stream-ahead: a long read sends a layer's other expert weights ahead on a second stream
- **Why:** on a long read, each expert weight in RAM (gate, up, down) waited for its own upload before it computed, so the card's copies and its work took turns. The three weights of a layer share the same picks, so once the first one's picks are read, the others' missing experts are known exactly. Step 2 of the BE34 streaming design; idea from Avalon (freriadoc/Avalon, MIT), code ours.
- **How:** `LLAMA_MOE_STREAM_AHEAD=1` (off unless set). After the first expert weight of a layer is handled in the copy callback, the picked experts of the layer's other weights that the cache (or the shelf) doesn't hold go up on a second stream of the card into a landing zone (`LLAMA_MOE_STREAM_AHEAD_MIB`, default 256 MiB of card memory; experts that don't fit go up as before). With pinned memory and events (a real card) a thread queues those copies through its own pinned ring (0057's), so the processor's copying overlaps the card's work. When the scheduler asks for the next weight, the card's stream waits for the landing zone on an event (never a processor flag) and copies the experts card to card. The landing zone is used again from the next layer's picks on (the card's stream is idle then). A line per long read gives the experts sent ahead and used, the layers, how often the zone was full, and the wait. Refused next to 0019 (which it replaces). `llama_moe_cache::holds` says whether the cache would find an expert.
- **Lossless:** yes. The same bytes reach the same place.
- **Memory:** the landing zone is extra card memory, not counted by the fit: take it off `--moe-cache-mib` (or the fit target). Two more 64 MiB pinned slots in RAM for its ring.
- **Upstream files:** `src/llama-context.cpp`, `src/llama-context.h`, `src/llama-moe-cache.cpp`, `src/llama-moe-cache.h`.
- **Re-check on rebase:** the copy callback (`sched_copy_experts`), `llama_layer`'s expert weight names.
- **Tests:** moe-stream-ahead.py 9 of 9 (Nov 22, cloud, stand-in card, its steps queued in line): 1,530 experts sent ahead and all used over 36 layers, the same words as a plain run, without the cache, next to the pinned ring, with a 1 MiB zone (full 72 times), next to borrowed reading; NOT USED next to 0019. moe-pinned-upload.py still passes. The thread that queues the copies and the overlap itself need a real card: unproven in our lab, as we have yet to test.

### 0060-moe-ram-cache: Bob's own RAM cache for experts
- **Why:** the biggest gap to Avalon on Flash-Next (the Avalon study, Nov 22): Avalon keeps an owned block of RAM (about 23 GB on 32 GB) for experts, hottest first, least recently used out, with drive reads landing in it. Lamplight leaned on the system's file cache: the drive tier (0050) reads past it and forgets each expert once uploaded, and the map's pages come and go as Windows likes, so the test PC thrashed at 1.3-1.75 words/s.
- **How:** `LLAMA_MOE_RAM_CACHE_MIB=N` (off unless set; refused, NOT USED, without `LLAMA_MOE_DRIVE=1`). The block is made in pieces of `LLAMA_MOE_RAM_CACHE_CHUNK_MIB` (default 256) from the card's host buffer type (pinned), and in plain memory when the system refuses more pinned memory or `LLAMA_MOE_RAM_CACHE_PLAIN=1`. Entries hold one expert of one matrix and are grouped by size (gate, up and down may be different types); each size gets its share by how much of the brain's experts it makes up. In `copy`'s upload loop each miss goes through `rc_take`: a RAM hit goes up from its entry; a miss whose pages are in RAM is copied in from the map; any other is read by the drive tier's workers straight into an entry (`dr_upload` reads such jobs first, then the ring's). An entry uploaded in the current copy call is never replaced in it (the next call starts after the card is done, `rc_gen`); when every entry is in use the miss passes by to the ring as before. A start-fill thread reads the ranking's (`LLAMA_MOE_CACHE_RANKING`, or the saved hot set) busiest experts the card doesn't hold into empty entries only; `LLAMA_MOE_RAM_CACHE_PREFILL=0` turns it off. The totals line says hits, drive reads into it, map copies, pass-bys and start-fill entries. The same bytes go up, so the words don't change.
- **For other uploaders:** `llama_moe_cache::ram_lookup(w, e)` gives the RAM cache's copy of an expert (or nullptr), marked as used, valid until the next copy call (so 0059's staging can upload from it). Main thread only.
- **Not yet through it:** the large-batch path (`copy_experts`), look-ahead (0041), the doorbell's fills (0042), rewarm (0056) and 0057/0059's long-read uploads still read the map. Stand-ins on the drive (0053) don't count a RAM-cache entry as in RAM yet.
- **Upstream files:** `src/llama-moe-cache.cpp`.
- **Re-check on rebase:** nothing outside the Lamplight code.
- **Tests:** moe-ram-cache.py 9 of 9 (Nov 22, cloud, stand-in card, so plain memory): 381 drive reads into it then 4,740 RAM hits with a plain run's words; a 1 MiB block passes misses by with the same words; plain memory in 1 MiB pieces, evicting, same words; map copies without _ALL; a start fill of 255 matrices from the saved hot set, same words; NOT USED without the drive tier. moe-drive.py and moe-drive-standin.py still pass. On the test PC: unproven in our lab, as we have yet to test.

### 0061-moe-cache-fill-card: the copy cache grows into the free card memory
- **Why:** the Avalon study (Nov 22): on Flash-Next the test PC used a 4 GB copy cache (Bob's hotCacheMB caps it at min(4 GB, a quarter of the card)) with about 3 GB of the 16 GB card unused. Avalon fills the card.
- **How:** `LLAMA_MOE_CACHE_FILL=1` (off unless set). In `llama_context`, right before the MoE cache is made (after the weights and the chat memory, before the working buffers), the free memory of each card (`ggml_backend_dev_memory`) less `LLAMA_MOE_CACHE_FILL_SPARE_MIB` (default 512 per card, the card margin our tests settled on, for the working buffers made next and the card's own pool) is summed, and the cache takes it when it is more than `--moe-cache-mib`. Never with `no_alloc`, so `--fit`'s measuring pass sees the size asked for and places the layers as before; the cache then takes what the fit left. The log says the size it took, or that it kept the size asked for. The same experts compute the same way, so the words don't change.
- **Upstream files:** `src/llama-context.cpp`.
- **Re-check on rebase:** that the MoE cache is still made after the chat memory and before `sched_reserve`.
- **Tests:** moe-cache-fill.py 4 of 4 (Nov 22, cloud, stand-in card): the cache grows with a spare of 0, with a plain run's words, and a spare bigger than the card keeps the size. On the test PC (spills, out of memory with -ub 8192, the right spare): unproven in our lab, as we have yet to test.

### 0062-moe-ram-floor-alone: the RAM floor on its own
- **Why:** 0054's RAM floor only turned on next to the drive tier or drive stand-ins, but a brain bigger than RAM read through the map alone can starve the system just the same.
- **How:** `rf_init` also turns the floor on when `LLAMA_MOE_RAM_FLOOR_MIB` is set above 0. Unset, nothing changes.
- **Upstream files:** `src/llama-moe-cache.cpp`.
- **Re-check on rebase:** nothing outside the Lamplight code.
- **Tests:** moe-drive-standin.py (19 checks, Nov 22, cloud): asked for on its own, it turns on and engages with free RAM pretended at 500 MiB, with a plain run's words. On the test PC: unproven in our lab, as we have yet to test.

### 0063-moe-borrow-last-row: nothing is filled into lent slots while a read runs
- **Why:** a wrong-words bug in borrowed reading (0048) with rewarm (0056), found Nov 23 while building 0065. A read's last step works out only its last token in the last layer (one row), so the MoE cache took that layer as a small batch: rewarm, and the misses of that one row, were written into the slots the read had lent, while that same graph's working memory still lived there. On the stand-in card at -ub 16 (own part 0.77 MiB, reading step 1,024) the first word's odds were another brain's (top word at -0.23 instead of -0.85); plain runs at steps 16, 512 and 1,024 agree to 4 decimals, so it is not rounding. With a bigger own part the writes happened to land on dead space, which is why moe-borrow.py (own step 64) never saw it. Affects Lamplight 33 to 35 with `LLAMA_MOE_CACHE_BORROW=1`; rewarm off (`LLAMA_MOE_CACHE_REWARM=0`) avoids the rewarm half only.
- **How:** no switch (a fix, lossless). Before each graph, `bw_before_graph` notes its working memory (`bw_cur_peak`) and the slots it runs over (`lru.lent_below`); `victim()` skips those slots, and rewarm waits while the graph's working memory is past the owned part. The next writing graph (inside the owned part) fills them as before.
- **Upstream files:** `src/llama-moe-cache.cpp`.
- **Re-check on rebase:** that the last layer still works out only the output rows, and that `build_moe_ffn` still asks the cache per op (`selected_experts->ne[1]`).
- **Tests:** moe-borrow-last-row.py 3 of 3 (Nov 23, cloud, stand-in card): borrowed reading at -ub 16 gives the first word's odds and the words of a plain run at its reading step, with rewarm on and off, and rewarm still runs before writing. The same run before the fix gave the wrong odds (-0.23 for the top word). On a real card: unproven in our lab, as we have yet to test.

### 0064-moe-step-fit-equal-parts: the reading step fitted to a line, and reads cut into equal parts
- **Why:** borrowed reading (0048) tried steps by doubling (1024, 2048, 4096...), so a card with room for 6,000 read at 4,096. And a read was cut into full steps and a small rest: BE29's 128K read ended in an 11-token piece, which went another way through the cache (the 18% finding). Avalon fits a line and cuts each prompt into equal parts. Ideas from Avalon (freriadoc/Avalon, MIT), code ours.
- **How:** two switches, both off unless set. `LLAMA_MOE_STEP_FIT=1` (with borrowed reading): the working memory measured at the steps tried is fitted to a line (need = a + b x tokens); the biggest step on a 256-token grid the line says fits what the cache lends is measured for real, a grid step lower each time it doesn't fit (up to 8 times); the card's scratch spare then steps it down a grid step at a time instead of halving. Avalon keeps a margin of 256 MiB + 10% on its guess; here the guess is measured, so it has none. `LLAMA_EQUAL_PARTS=1`: a batch longer than the step is cut into k = ceil(n / step) parts of ceil(n / k) tokens, rounded up to 256 and never more than the step (so the working memory measured for the step holds). Logs `fitted step: need = ...` once and `equal parts: N tokens in K parts of up to P (step S)` per batch.
- **Words:** a different step reads with different sums, so both change the words against today's step, as any step change does (the 18% finding). Against a plain run at the step they pick, the words are the same (the test checks both). So: same words at the same step, not the same words as today; Calibrate compares at the same text sha.
- **Upstream files:** `src/llama-context.cpp`.
- **Re-check on rebase:** `sched_reserve`'s borrowed-step search and `decode`'s `init_batch` call.
- **Tests:** moe-step-fit.py 6 of 6 (Nov 23, cloud, stand-in card): the fitted step 1,536 where doubling picked 1,024, with a plain step-1,536 run's words; equal parts cut 1,536 tokens at step 1,024 into 2 of 768, with a plain step-768 run's words; both off unless set. On a real card: unproven in our lab, as we have yet to test.

### 0065-moe-borrow-write: borrowed writing buffers
- **Why:** with borrowed reading (0048) the card still owned the working memory of the own step (`-ub`) all the time, though writing needs far less. Avalon borrows its compute buffers from the expert cache and owns only what decoding needs. Idea from Avalon (freriadoc/Avalon, MIT), code ours.
- **How:** `LLAMA_MOE_CACHE_BORROW_WRITE=1` (off unless set, with `LLAMA_MOE_CACHE_BORROW=1`). `sched_reserve` measures writing (a graph of up to 16 tokens, so drafts fit; `=N` sets N) and the card owns only that; the own step borrows the cache's coldest slots like any bigger step. A read no bigger than the own step lends only what its graph needs (`borrow_set_small`), so a tool's answer of a few hundred tokens doesn't empty a whole reading step's slots; bigger reads lend the reading step at once, as before. If the cache can't lend the own step, it says `!!! borrowed writing NOT USED` and the card owns it as before. Logs `borrowed writing: writing (up to N tokens) owns X MiB, the own step S borrows its Y MiB: Z MiB of the card freed for the cache`.
- **Words:** the same steps and graphs, so the same words as borrowed reading alone (lossless; the test checks it).
- **Where the freed memory goes:** it stays free on the card. `LLAMA_MOE_CACHE_FILL=1` (0061) or a bigger `--moe-cache-mib` turns it into cache; with the fill, the owned part must fit in its spare, which is easier now that it is only writing's.
- **Upstream files:** `src/llama-context.cpp` (`sched_reserve`), `src/llama-moe-cache.{h,cpp}`.
- **Re-check on rebase:** as 0048.
- **Tests:** moe-borrow-write.py 4 of 4 (Nov 23, cloud, stand-in card): own part 4.01 MiB to 0.77 MiB (3.24 MiB freed), the words of borrowed reading alone over a short read, two long reads and writing, the short read lent 3 slots where the long ones lent 21, off unless set. Needs 0063 (without it the small own part shows the last-row bug). On a real card: unproven in our lab, as we have yet to test.

### 0066-moe-borrow-only-when-step-grows: borrowing only when the reading step really grows
- **Why:** Calibrate on the test PC (BE32, 35B, Nov 22): on the 64K job borrowing stayed at step 4096 (no room for a bigger one) and read at 1,179 tokens/s against 1,996 without it, with the same words; at 128K the step couldn't grow either (640 MiB needed, 583 free). With no bigger step, borrowing only costs: the first group's banks are striped (0051), so a read's copies from the cache go one expert at a time instead of in runs, and slots can still be lent and refilled.
- **How:** in `sched_reserve`, after the steps are measured and the card's scratch check, when the step picked is the own step and the card owns all of the own step's working memory (no borrowed writing, 0065), `borrow_off()` puts the cache back as without borrowing (the region freed, `bw_unstripe`, `alloc_banks`, the same experts back in the same slots), the card's own buffer type comes back, and the scheduler is made fresh at the own step. `LLAMA_MOE_CACHE_BORROW_ALWAYS=1` keeps borrowing on anyway. The existing NOT USED fallback reused the scheduler it had just made with the borrowing buffer type (`sched_new` reuses one with the same settings), so it failed to allocate; both now reset it first.
- **Upstream files:** `src/llama-context.cpp`, `src/llama-moe-cache.{h,cpp}`.
- **Re-check on rebase:** `sched_new`'s reuse test.
- **Tests:** moe-borrow.py (Nov 22, cloud, stand-in card): with `LLAMA_MOE_CACHE_BORROW_UB` at `-ub`, it turns itself off and gives a plain run's words; the borrowing checks still pass, as do moe-borrow-write.py, moe-borrow-doorbell.py and moe-stream-ahead.py. Whether the 64K read is back to about 2,000 tokens/s on the test PC: unproven in our lab, as we have yet to test.
- **Not in it:** reading the cached experts in place during long reads: that is 0069.

### 0067-moe-stream-next: the next layer streamed ahead, and copies from the RAM cache
- **Why:** the Avalon study's biggest gap (Nov 22): on a long read Avalon streams only the misses, on a second stream, behind the work of the layer before. Stream ahead (0059) only sent a layer's other weights after its first one started, so each layer's first weight still went up with the card's stream waiting; and the long-read uploads and 0059's staging still read the brain file's map even when the RAM cache (0060) held the expert. Split with the speed thread: this is the streaming half; reading cached experts in place is 0068. Idea from Avalon (freriadoc/Avalon, MIT), code ours.
- **How:** `LLAMA_MOE_STREAM_NEXT=1` (off unless set, with `LLAMA_MOE_STREAM_AHEAD=1`; NOT USED with a warning when no two layers in a row keep expert weights in RAM or there's no room). When a layer of a long read picks at least `LLAMA_MOE_STREAM_NEXT_PCT` percent of its experts (default 50), the next layer's first expert weight goes up on the second stream into its own zone of `LLAMA_MOE_STREAM_NEXT_MIB` (default 256) while this layer computes: every expert of it the copy cache doesn't hold, until the zone is full. When that layer starts, what was sent is copied card to card from the zone (after an event on a real card); the rest goes up as before. The second stream waits for the card's stream to have read the zone before filling it again. With no switch: any expert the RAM cache (0060) holds comes from its copy, both in 0059/0067's staging and in the long-read uploads (`ram_lookup`); copies on the second stream are done before the MoE cache's next `copy()` call may replace them (`llama_moe_cache::copies`).
- **Words:** the same bytes reach the same place, so the same words (lossless); a wrong guess only sends an expert up early for nothing.
- **Upstream files:** `src/llama-context.cpp` (`llama_stream_ahead`, `sched_copy_experts`), `src/llama-moe-cache.{h,cpp}` (`copies`).
- **Re-check on rebase:** as 0059.
- **Tests:** moe-stream-next.py 9 of 9 (Nov 23, cloud, stand-in card, steps in line): 864 experts sent ahead for 33 layers and 532 used, with a plain run's words; with the RAM cache (drive tier, every expert through it) 1,108 experts came from it, with a plain run's words; the RAM cache alone, same words; a 1 MiB next zone fills, same words; off unless set. moe-stream-ahead.py, moe-ram-cache.py, moe-pinned-upload.py, moe-borrow.py, moe-borrow-last-row.py, moe-borrow-write.py and moe-cache-fill.py still pass. The thread that queues on a real card, and the speed: unproven in our lab, as we have yet to test.
### 0068-cuda-wddm-budget: on Windows, plan card memory by WDDM's budget
- **Why:** on Windows, `cudaMemGetInfo` doesn't count what WDDM has promised other programs (a game, the desktop), and going over doesn't fail: WDDM quietly moves memory to shared system memory over PCIe and the brain gets very slow. Avalon's Windows path reads WDDM's figures for the same reason (see `avalon-how-it-shares-card-memory.md`, Windows rules). Idea from Avalon (freriadoc/Avalon, MIT), code ours.
- **How:** `GGML_CUDA_WDDM_BUDGET=1` (Windows with CUDA only; off unless set). Both of the CUDA backend's free-memory answers (`ggml_backend_cuda_get_device_memory` and the device's `get_memory`, which `-fit`, 0047 and 0061 read) are capped at (budget - current usage) from DXGI's `QueryVideoMemoryInfo` for the adapter whose LUID matches the card's (`cudaDeviceProp::luid`). `dxgi.dll` is loaded at run time, so nothing new is linked; the DXGI code sits in its own file (`wddm-budget.cu`) so the Windows headers stay out of `ggml-cuda.cu`. One log line per card gives the budget, this program's use, what fits and CUDA's own figure. A card in TCC mode or any DXGI failure logs NOT USED and keeps CUDA's figure. On Linux, HIP and MUSA it compiles to nothing.
- **Lossless:** yes. It only changes how much memory a fit plans with.
- **Upstream files:** `ggml/src/ggml-cuda/ggml-cuda.cu`, new `ggml/src/ggml-cuda/wddm-budget.cu` and `.cuh`.
- **Re-check on rebase:** the two free-memory functions in `ggml-cuda.cu`.
- **Tests:** Nov 22, cloud: the CUDA backend builds on Linux with it (where it is empty), and the DXGI file builds and links for Windows with MinGW with no extra library. Its numbers on a real Windows card: unproven in our lab, as we have yet to test.

### 0069-moe-read-in-place: long reads use the cached experts where they sit
- **Why:** a batch of more than 32 tokens bypassed the cache. The scheduler copied every used expert of a layer into a working copy of the weight before each step: the cached ones card to card, the rest from RAM. So the step's working memory held a copy of an expert weight, and every step copied the hits again. Avalon reads cached experts in place (see `avalon-how-it-shares-card-memory.md`, item 1). Idea from Avalon (freriadoc/Avalon, MIT), code ours.
- **How:** on unless `LLAMA_MOE_CACHE_READ_IN_PLACE=0`. `get_slot_map` gives long reads without a CPU part the slot map, so they read the banks through `mul_mat_id` like writing does. At the first layer of a long read, `ip_begin` takes a zone out of each group's coldest slots, as big as the most misses any layer of the group can have (so every layer always fits; the LRU doesn't change during a read). In each layer's copy callback, `ip_copy` reads the picks, maps hits to their slots and misses to zone slots in expert order, uploads the misses there through `upload_fills` (the old upload loop, now shared: RAM cache, drive tier and RAM floor as before) and sends that map. The first other lookup after the read calls `ip_end`, which puts the experts the zone took out back into it, hottest first, before the first written word. Off, with a NOT USED line, next to `LLAMA_MOE_CACHE_LEND`, `LLAMA_MOE_CACHE_READ_LAYERS`, `LLAMA_MOE_STREAM_AHEAD` and `LLAMA_MOE_STREAM_NEXT` (they work on the layer copies), and while borrowed reading (0048) is on. A group with fewer slots than a layer has experts reads the stock way. One log line at the end gives reads, experts read in place, uploads, the biggest zone and the experts put back.
- **Lossless:** yes. The same experts are multiplied, read from other places on the card.
- **Memory:** the step's working memory no longer holds a copy of an expert weight (on the stand-in, 22.0 to 18.0 MiB at `-ub 512` and 80.1 to 72.1 MiB at `-ub 2048`, about one weight of one layer). During a long read the zone takes up to one layer's experts of the coldest cache slots; they come back before writing. With 0061 the freed working memory goes to the cache.
- **Upstream files:** `src/llama-moe-cache.cpp`.
- **Re-check on rebase:** `build_moe_cache_slots` (the lookup is still made for big batches), CUDA's `mul_mat_id` with many slots on big batches.
- **Tests:** moe-read-in-place.py 12 of 12 (Nov 22, cloud, stand-in card): on by default, the same words as =0 and as without the cache over two long prompts with writing between, with the RAM cache and drive tier, at `-ub 2048`; working memory smaller; NOT USED next to stream ahead; a cache smaller than a layer reads as before. The other engine tests pass with it on by default. The CUDA backend builds with it. Speed on the test PC: unproven in our lab, as we have yet to test.

### 0070-moe-stream-ahead-check: stream ahead's checks, and its zones taken from the copy cache
- **Why:** on the test PC (BE35, Nov 23) stream ahead (0059) seemed to change the words. It ran at `--moe-cache-mib 3840` to leave room for its 256 MiB landing zone, and the reference ran at 4096. The fit then put one more layer on the card (27 instead of 28 overflowing), which changed the words. A plain run at 3840 had 0059's words, so 0059 is lossless, and it read 21-22% faster. To keep that from coming back, and to check the card side directly:
- **How:** in the real load (not the fit's measuring pass) the zones of stream ahead (`LLAMA_MOE_STREAM_AHEAD_MIB`, plus `LLAMA_MOE_STREAM_NEXT_MIB` with 0067) come out of the copy cache, which keeps at least half of itself or 256 MiB. So the same `--moe-cache-mib` places the same layers with stream ahead on or off. It logs `stream ahead: its zones take N MiB out of the copy cache (now M MiB)`. The checks, all off unless set: `LLAMA_MOE_STREAM_AHEAD_VERIFY=1` reads every expert served from a zone back from the card and compares it with RAM (slow; logs `verify: N experts read back from the card, K landed wrong`). `LLAMA_MOE_STREAM_AHEAD_TEST_THREAD=1` runs the queueing thread's path without pinned memory (the stand-in card), and `LLAMA_MOE_STREAM_AHEAD_TEST_LAG_US=N` delays each of its copies.
- **Words:** no change. The checks only read, and the cache size change is what keeps the fit's placement the same.
- **Upstream files:** `src/llama-context.cpp`.
- **Re-check on rebase:** as 0059; and that the MoE cache is still made after 0061's fill.
- **Tests:** moe-stream-ahead-check.py 7 of 7 (Nov 23, cloud, stand-in card, 3 rounds of two long reads): in line, threaded, threaded with the ring and late copies, and with 0067, every served expert read back right (up to 5,919), with a plain run's words; the zones come out of the cache; off unless stream ahead is on. moe-stream-ahead, moe-stream-next, moe-ram-cache and moe-borrow still pass. On the test PC: unproven in our lab, as we have yet to test.

### 0071-moe-read-ahead: read ahead inside the in-place long read
- **Why:** 0069 reads the cached experts in place, but each layer still waits for its own misses to go up before it can start. Stream ahead (0059, 0067) hid that wait behind the layer before, but it works on the layer copies 0069 replaced, so the two could not run together. Avalon streams the next layer while one computes; this does it inside 0069's zone.
- **How:** off unless `LLAMA_MOE_CACHE_READ_AHEAD=1`, and only with in-place reads on. `ip_begin` takes two halves of the zone per group, each as big as a layer's most misses, when the group has the slots (at most half the group); the group's layers take them in turn. A long read's layer picks nearly every expert, so the next layer's misses are known before its router runs: every expert the cache doesn't hold. At the end of a layer's lookup, the next layer's misses are sent into its half on a second stream of the card (`ggml_backend_dev_init` on the same device), from the RAM cache (0060) when it holds them, else from RAM, in expert order. On CUDA a thread queues those copies so the processor's copying overlaps the card's work; on the stand-in card they run in line (`LLAMA_MOE_CACHE_READ_AHEAD_THREAD=1` forces the thread). The next layer's lookup waits for them, maps its picks to where they landed, and uploads only what wasn't sent (its first layer, or a group that had no room for two halves). `ip_end` waits before putting the zone's experts back. NOT USED, with a line, without in-place reads or next to the drive tier (it would read the brain file around the drive tier). One log line at the end: layers and experts sent ahead, MiB, parts from the RAM cache, experts used, groups with one zone, and time waited.
- **Words:** no change. The same bytes sit in the slots the layer reads; only which slots differs.
- **Memory:** the zone is up to twice 0069's during a long read, from the coldest cache slots, and comes back before writing. It sends every uncached expert of the next layer, including ones the router then doesn't pick (on the stand-in, 1,602 sent and 1,036 used; a 35B's 256-expert layers at a 4096-token step pick nearly all of them).
- **Upstream files:** `src/llama-moe-cache.cpp`.
- **Re-check on rebase:** as 0069; and that a second backend on the same CUDA device still gets its own stream.
- **Tests:** moe-read-ahead.py 11 of 11 (Nov 23, cloud, stand-in card, 3 rounds of two long reads with writing between): in line, threaded, at 72 and 88 MiB caches and at `-ub 2048`, experts sent ahead and used (up to 1,036) with the words of no cache; a cache too small for two halves reads with one zone, the same words; off unless set; NOT USED without in-place reads and next to the drive tier. moe-read-in-place.py still passes. Speed on the test PC: unproven in our lab, as we have yet to test.

### 0072-moe-cache-fill-leaves-work-room: a filled cache leaves room for the working memory
- **Why:** 0061 sizes the filled cache before the working memory (the compute buffers) exists, keeping only a 512 MiB spare. A big reading step's buffer is larger than that. On the test PC (BE36, 35B, 32K job, Windows) the filled cache came to 5,503 MiB and the card spilled 1,030 MB into shared memory. Prompt reading fell from 2,829 to 1,223 t/s, and the first word came at 10.1 s instead of 4.4 s, even though writing was 5% faster.
- **How:** only when 0061 grew the cache, in the real load. The first `sched_reserve` measures the working memory of the biggest step and of writing on each card (`graph_reserve` with sizes, nothing allocated), reads each card's free memory with the cache already in, and adds up how far short of working memory plus the spare each card is. If any card is short, the cache is made again that much smaller (never under `--moe-cache-mib`) and the scheduler is made new. One log line either way. With borrowed reading or the shelf, the working memory comes from the cache, so it doesn't check. `LLAMA_MOE_CACHE_FILL_TEST_FREE_MIB` overrides the free figure for the engine test only, because the stand-in card's free memory doesn't move.
- **Words:** no change; only the cache size changes.
- **Upstream files:** `src/llama-context.{h,cpp}`.
- **Re-check on rebase:** `sched_reserve`'s order (measure before the real reserve), and `graph_reserve`'s sizes path.
- **Tests:** moe-cache-fill.py 7 of 7 (Nov 23, cloud, stand-in card). The filled cache measures 2 MiB of working memory and fits. With the card's free memory set to 0, it shrinks from 16,088 to 16,070 MiB (by the 18 MiB of working memory at `-ub 512`) and gives the plain run's words. On the test PC: unproven in our lab, as we have yet to test.

### 0073-cuda-doorbell-fuses-like-share1: the doorbell's experts fuse like share 1's
- **Why:** the doorbell (0042) wrote different words from share 1 from about word 64 (Calibrate, BE36). The two give the same words with `GGML_CUDA_DISABLE_FUSION=1` on both (Nov 23), so the difference comes from CUDA's kernel fusion, not a race or the processor's part. With fusion off, the doorbell is still 16% faster (93.8 vs 80.9 t/s).
- **How:** CUDA fuses a layer's routed experts and its shared expert into one kernel (`ggml_cuda_match_shared_expert`, used by both `graph_optimize` and `graph_compute`) only when both are in the same split. Without the doorbell, the processor's part splits the graph between them, so they never fuse. With the doorbell, the layer is one split, so they did, and the fused kernel adds up in a different order. Now an expert product whose ids come from the doorbell's ring (`GGML_OP_MOE_DOORBELL`, through views) doesn't take that fusion, so it uses the same kernels as share 1. `GGML_CUDA_DOORBELL_SHARED_FUSION=1` fuses them anyway. For finding the next such case: `GGML_CUDA_FUSION_OFF=<list>` turns off single fusion families (`shared`, `glu`, `topk`, `reduce`; `glu` also stops `shared`).
- **Words:** the doorbell should now match share 1. That's the hypothesis; it's unproven in our lab, as we have yet to test on the test PC. If it still differs, the next step is the bisect with `GGML_CUDA_FUSION_OFF`.
- **Upstream files:** `ggml/src/ggml-cuda/ggml-cuda.cu`.
- **Re-check on rebase:** the fusion matchers' names and that `graph_optimize` and `try_fuse` still share them.
- **Tests:** CUDA build (Nov 23, cloud, compiles; no card here). On the test PC: unproven in our lab, as we have yet to test.

### 0074-moe-borrow-all-groups: borrowed reading lends from every group of the cache
- **Why:** 0051 lends every bank of the cache's first group only. A brain whose layers have different expert layouts (Flash-Next's mixed quantizations) has several groups, so most of its cache could not be lent and the reading step stopped growing early. Avalon lays every group into one slab of bands and lends up to 95% of it (see `avalon-how-it-shares-card-memory.md`, item 5).
- **How:** off unless `LLAMA_MOE_CACHE_BORROW_ALL_GROUPS=1`, with `LLAMA_MOE_CACHE_BORROW=1`. `bw_setup` places the groups of the card one after another behind the working memory, biggest first and the group of the last cached layer last, each laid out slot by slot (0051, padded as 0052), and the cache's other card tensors (doorbell mirrors and such) after them all. A read lends from the front: the first group's slots go first, then the next's, each emptied as before (hot experts move card to card into that group's colder slots, the rest are dropped and come back by rewarm, now per group). A lent range that runs past a group's slots also covers its zero slots (the processor share's, 0042/0032), so the next graph that leaves them alone first sets them to zero again (one log line each time). The last group's zero slots are never lent, so a read's last row (0063) still finds them. NOT USED, with a line, next to `LLAMA_MOE_CACHE_CPU_READ` with a share (its prompts look up the zero slots while a read lends), with `LLAMA_MOE_CACHE_BORROW_FIRST_BANK`, or when a group can't be laid out slot by slot; a one-group brain lends as before. `LLAMA_MOE_CACHE_BORROW_ALL_GROUPS_TEST_NO_ZERO=1` skips the zeroing, for the test only.
- **Words:** no change. The same experts are multiplied; only which slots a read borrows differs.
- **Memory:** up to all of the cache can be lent to a read (on the stand-in, 4.48 to 7.92 MiB with two groups), so the fitted step can grow further. Rewarm puts the dropped experts back before writing.
- **Upstream files:** `src/llama-moe-cache.cpp`.
- **Re-check on rebase:** as 0051 and 0052.
- **Tests:** moe-borrow-all-groups.py 14 of 14 (Nov 23, cloud, stand-in card, a brain with Q8_0 downs in two layers and Q4_K in two, so two groups): it lends 7.92 MiB instead of 4.48 and reads at step 512 instead of 256, empties and rewarms slots in both groups, with the words of a plain run at that step and of the first group alone; with a share of 0.5, reads run past the first group, its zero slots are set to zero again, and the words are those of reading inside the first group (left unzeroed, the words change, so the check can see it); off unless set; a one-group brain lends as before; NOT USED next to `LLAMA_MOE_CACHE_CPU_READ`. moe-borrow, moe-borrow-doorbell, moe-borrow-write, moe-borrow-last-row and moe-step-fit still pass. On Flash-Next on the test PC: unproven in our lab, as we have yet to test.

++ b/app/engine/README.md

### 0075-moe-read-ahead-default-on: read ahead on by default
- **Why:** the test PC (BE38, 35B, 4x4, Nov 23) gave the same words with 0071's read ahead, and long reads went from 3,473 to 4,294 t/s at 32K (+24%) and from 3,212 to 4,342 at 64K (+35%). The first word came at 7.7 s instead of 9.5 s, and 14.2 s instead of 19.2 s. The owner's rule is that lossless tricks go on by default once verified.
- **How:** `LLAMA_MOE_CACHE_READ_AHEAD` is now on unless `=0`. When it's unset and can't run (no in-place reads, or the drive tier), it steps aside without the NOT USED line, which still shows when it's asked for. (0074 is the Avalon thread's.)
- **Words:** no change (0071).
- **Upstream files:** `src/llama-moe-cache.cpp`.
- **Tests:** moe-read-ahead.py 13 of 13 (Nov 23, cloud, stand-in card), with new checks for on by default, `=0` off, and quiet when unset. moe-read-in-place.py, moe-cache-fill.py and moe-stream-ahead-check.py still pass.

### 0076-moe-tail-in-place: in-place long reads take misses from the shelf
- **Why:** before 0069, a long read copied each layer's experts and took the ones on the shelf (0049, the chat memory's unused tail) card to card. 0069 reads the cache in place and uploads its misses through `upload_fills`, which only knows the RAM cache and RAM, so with the shelf on every long-read miss crossed the bus again, even the ones already on the card. Avalon lends its unused chat memory the same way (see `avalon-how-it-shares-card-memory.md`).
- **How:** no new switch; it works whenever the shelf (`LLAMA_MOE_CACHE_TAIL=1`) and in-place reads are on. In `ip_copy`, a miss the shelf holds is copied from its entry into the zone slot on the card (`tl_to_slot`); the entry stays, since the zone gives its slots back after the read. Only the rest go up. Read ahead (0071) leaves shelf experts to the lookup, so they aren't sent over the bus twice. The shelf's closing log line counts them ("N by in-place long reads").
- **Words:** no change. The same bytes land in the same slots, from the card instead of RAM.
- **Upstream files:** `src/llama-moe-cache.cpp`.
- **Re-check on rebase:** as 0049 and 0069.
- **Tests:** moe-tail-in-place.py 6 of 6 (Nov 23, cloud, stand-in card, moe-tail.py's brain with a cache just big enough for in-place reads): 3,400 misses came from the shelf instead of RAM, with the words of a plain run, also with read ahead; with a CPU share (whose long reads take the old path) and with in-place reads off, the words of a plain run. moe-tail.py, moe-read-in-place.py, moe-read-ahead.py and moe-borrow-all-groups.py still pass on 0001-0076. On the test PC: unproven in our lab, as we have yet to test.

### 0078-cuda-doorbell-no-reduce-fusion: the doorbell's join skips the weighted-sum fusion
- **Why:** 0073 (no routed + shared fusion for the doorbell) didn't close the word drift. On the test PC (BE39, 35B, 32K, share 1, Nov 23) the doorbell and share 1 still differed at turn 1 word 64. With `GGML_CUDA_FUSION_OFF=reduce` on both, or `=glu`, the words matched; with `=topk` they still differed. With reduce off, the doorbell wrote at 129.4 t/s against 104.2 for share 1, against 134.9 with every fusion on.
- **How:** `ggml_cuda_match_moe_weighted_reduction` (used by both `graph_optimize` and `graph_compute`) refuses a MUL whose expert input is the doorbell's join (`GGML_OP_MOE_DOORBELL`, through views). The weighted sum then runs as plain MUL and ADD kernels, as with fusion off. `GGML_CUDA_DOORBELL_REDUCE_FUSION=1` fuses anyway. 0073's skip stays.
- **Words:** they should now match share 1's. That's from the test PC's fusion-off run; with this build it's unproven in our lab, as we have yet to test.
- **Upstream files:** `ggml/src/ggml-cuda/ggml-cuda.cu`.
- **Tests:** CUDA build (Nov 23, cloud, compiles; no card here).

### 0085-moe-cache-fill-step: the filled cache leaves room for borrowed reading and for a bigger step to come
- **Why:** the test PC's Conductor run (BE39, 35B, 64K job, Nov 23) spilled 308 MB and read at half speed after switching from the chat step (2048) to the read step (4096). The switch took 15.5 s, against 1.4 s going back down. Two holes in 0072: with borrowed reading on it skipped the check (but the card still owns the own step's working memory), and a context made at the chat step filled the cache for the chat step, leaving no room for the read step a later switch asked for.
- **How:** 0072's check now runs before the borrow is set up, also with borrowed reading. When it makes the cache smaller it gives the new cache its borrowing buffer type again. Only the shelf (tail) still skips it. `LLAMA_MOE_CACHE_FILL_STEP=N` measures a step of N tokens if that's bigger than `-ub`, so every context, whatever its step, sizes the fill for the biggest step to come and keeps one cache size across switches. Bob's Conductor sets it to its biggest read step from Lamplight 42, the first build with 0085; before that it turns the fill off next to borrowed reading.
- **Words:** no change; only the cache size changes.
- **Upstream files:** `src/llama-context.cpp`.
- **Tests:** moe-cache-fill.py 9 of 9 (Nov 23, cloud, stand-in card). New: with borrowed reading the cache shrinks, borrowing still runs, and the words are plain's; `LLAMA_MOE_CACHE_FILL_STEP=2048` at `-ub 512` measures the bigger step, with the same words. moe-borrow, moe-borrow-write and moe-step-fit still pass. On the test PC: unproven in our lab, as we have yet to test.

### 0086-context-change-mtp-order: a context change lets go of the MTP draft first
- **Why:** on the test PC (BE39, 35B with its MTP head, 32K, Nov 23) the Conductor's first step switch with `--spec-type draft-mtp` stopped the engine with `GGML_ASSERT(backend)` in `ggml_backend_synchronize`, both rounds. 0035's `POST /context` handler called `keep_model_for_next()`, which frees the main context, and only then `destroy()`, which frees the drafts. An MTP draft keeps its rows on the card in the main context (`llama_set_embeddings_nextn_dev`) and gives them back in its destructor, so it reached into the freed context.
- **How:** the handler frees the drafts (`spec`, `spec_init`, `ctx_dft`, `model_dft`) before `keep_model_for_next()`, in the order `destroy()` (and sleeping) already used.
- **Words:** no change.
- **Upstream files:** `tools/server/server-context.cpp`.
- **Tests:** ctx-change-mtp.py 12 of 12 (Nov 23, cloud): a tiny qwen35moe with one MTP block on a stand-in card (ggml-rpc-server keeps the rows on the device, like a card), three step switches, the same words and drafts after each. On a build with `-DLLAMA_SANITIZE_ADDRESS=ON` the old order fails it (heap-use-after-free in `set_embeddings_nextn_dev` from the MTP draft's destructor, and the server stops); with 0086 AddressSanitizer reports nothing. On the test PC: unproven in our lab, as we have yet to test.

### 0087-context-change-keep-fit: a context change keeps the first fit's placement
- **Why:** on the test PC (BE43, 35B, 32K, Nov 23) every step-up through `POST /context` took about 15 s: the whole brain loaded again. The fit (`--fit`, on by default) writes the split and the expert overrides it picks into `params`, but the layer count only into the model settings it hands on. The next context fitted again with the kept brain still on the card ("projected to use 14661 MiB ... vs. 6905 MiB free"), stopped at "tensor_buft_overrides already set by user", and kept the default layer count, so 0035 saw a new placement and loaded the weights again. Step-downs were 0.75-1.1 s only because they happened to come out the same.
- **How:** when the fit succeeds (and there's no separate draft brain, whose own fitted layer count isn't kept), `common_fit_apply` writes the layer count back into `params`, keeps a context it had to shrink, and turns the fit off for the later contexts of the same server. A switch then has the same placement and 0035 reuses the kept brain. A log line says so ("fit kept for later contexts"). With `--fit off`, or `-ngl` set by hand, nothing changes.
- **Words:** no change.
- **Upstream files:** `common/common.cpp`.
- **Tests:** ctx-change-mtp.py with `CTX_FIT=1` and `LLAMA_ARG_FIT_TARGET` set to leave the stand-in card about 7 MiB (16080 on the cloud's stand-in): the fit puts one layer on the card with overrides, and three step switches each keep the brain (0.06 s), with the same words and MTP drafts, 15 of 15 (Nov 23, cloud, AddressSanitizer build). Without 0087 the same run loads the brain again on every switch (0.21 s on the tiny brain; about 15 s for the 35B), 3 failed. The plain run (`-ngl 99`) still passes 12 of 12. On the test PC: unproven in our lab, as we have yet to test.
### 0104-tool-call-parsers: upstream's tool-call parser fixes
- **Why:** the goal of no bad tool calls. Upstream llama.cpp fixed four parser problems after b12359, and one of them hits a brain Bob runs: a Gemma 4 brain that opens its thought and goes straight to a call without closing the thought had the whole call kept as thinking, so Bob saw no call at all.
- **How:** cherry-picks, unchanged: #32282 (no endless loop when a debug build prints a parser), #32232 (Gemma 4's thought ends at `<channel|>` or at `<|tool_call>`), #32497 (a template whose calls are bare `{"name": ...}` JSON gets a grammar that wakes on the call's opening; Llama 3 style, none of Bob's families) and #29307 (token-aware parsing: a marker that is one special token, like Gemma 4's `<|tool_call>`, is matched as that token and not as text; the tool grammar becomes one whole grammar that lets any text through until the call's marker, in place of a lazy grammar woken by a trigger word; `src/llama-grammar.cpp` learns token rules). Upstream's #32763 (reasoning effort `none`) is left out: it touches the same server lines as our own patches and Bob doesn't need it. The Inkling parser (#32381, #32833) is the Inkling patches' business.
- **Words:** the grammar now checks every word while tools are offered, not only after the call's marker. It lets any reply through that the old lazy grammar did (same parse, same grammar result on every test reply), so the words should not change; on the test PC: unproven in our lab, as we have yet to test, and writing speed with tools on needs a look there too.
- **Upstream files:** `common/` (chat, chat-auto-parser-generator, chat-peg-parser, json-schema-to-grammar, peg-parser, reasoning-budget, trie, parsers for gemma4, gpt-oss, harmony-xml, qwen3-coder and five others), `src/llama-grammar.cpp`, `src/llama-grammar.h`, their tests, `docs/development/parsing.md` and `grammars/README.md`. No CUDA, Vulkan or ggml code.
- **Tests:** upstream's test-chat, test-peg-parser, test-json-schema-to-grammar, test-grammar-integration, test-grammar-parser and test-llama-grammar all pass (Nov 23, cloud). tool-call-parsers.mjs 128 of 128 (Nov 23, cloud, against BE43's tree): Bob's five templates with tools (qwen3.5, qwen3-coder, gemma4-small, gemma4, gpt-oss) with Bob's real tool lists (Bob's wording, the Qwen 3.5 set and the GPT-OSS set, all tools on) give the same prompt as before with thinking on and off; 27 replies (one and two calls, code with `<` and tag-like text in values, quotes and emoji, plain answers, calls written while still thinking) parse the same as before, streamed token by token with the real Qwen 3.5 and Gemma 4 vocabularies, and the server's grammar lets each call through; Gemma 4's call before the thought is closed is now a call (before: no call). Not fixed by 0104, the same before and after: `<tool_call>` typed as plain text in a Qwen answer still cuts the answer there; Qwen3's JSON-in-tags template (qwen3.jinja) only takes JSON calls.
### 0106-moe-lookahead-deep-learned: the look-ahead 2 and 4 layers deep, and learned
- **Off by default.** Both need 0041's `LLAMA_MOE_LOOKAHEAD=M` with `--moe-cache-cpu-share 0` (it is still NOT USED with a share above 0, and still refused next to borrowed reading (0048), the shelf (0049) and stand-ins). `LLAMA_MOE_LOOKAHEAD_DEPTH=1,2,4`: up to three depths of 1 to 8 (anything else logs `!!! LLAMA_MOE_LOOKAHEAD_DEPTH=... NOT USED` and looks one layer ahead as 0041). `LLAMA_MOE_LOOKAHEAD_LEARN=1`: the learned correction, rank `LLAMA_MOE_LOOKAHEAD_RANK` (default 8, at most 32); `LLAMA_MOE_LOOKAHEAD_LEARN_MIN` (default 200 words) is for tests. Logs `the look-ahead guesses 1, 2, 4 layer(s) ahead ...` and `the look-ahead learns while writing (rank 8, X MiB on the card) ...` once, and with the cache totals one `looked ahead D layer(s): ...` line per depth and one `learned look-ahead D layer(s): N words learned from, picks guessed: plain router A%, learned B%, on the card C%; learned leads in L of M layers` line per depth.
- **Upstream files:** `src/llama-moe-cache.{h,cpp}`, `src/llama-graph.cpp` (`build_moe_ffn`, the guess block), `src/llama-context.cpp` (`graph_max_nodes`), `common/arg.cpp` (help line).
- **Hook:** layer L's graph adds, for each depth d, `argsort_top_k(mul_mat(ffn_gate_inp[L+d], cur), k)` into a guess tensor the target layer owns per depth (0041's is depth 1). With learning, the scores are `plain + mul_mat(B, mul_mat(A, cur))`, A `[n_embd, rank]` and B `[rank, n_expert]` per source layer and depth on the card (B starts at 0, so the guess starts as the plain router); for a one-word batch the graph also copies `cur` and the plain scores into small card tensors. In L's copy callback every depth's guess is read with the picks (same sync), and after L's own plan up to M guessed misses per depth go into victims that L doesn't read, all as one batch on the second stream with one event from a ring of 16 per card. With more than one depth, those slots are marked busy in the LRU (`candidate()` skips them, so no plan of an earlier layer fills or reads them) until the target layer's callback waits on its event; at most a quarter of a group's slots are busy at once. A target the pass went past without reaching (a large batch in between) is waited for on the side stream and forgotten. The learner (a thread of the cache): at the target's callback the source's copy and plain scores and the target's real picks make one sample; the thread scores the plain and the learned guess on it (how many picks are in each top-|picks|), then learns from it (a softmax over the guess's scores towards the picks, AdamW, lr 1e-3). Per source layer and depth, the learned guess goes to the card only after 200 words and while it beats the plain router by 1% over about the last 200 words (decay 0.995), as a snapshot every 32 words, uploaded in the source layer's own callback after its sync (the next word reads it); when it falls behind, B goes back to 0. The learner never blocks the callback (`try_lock`); it drops the oldest word past 1,024 waiting. Its card tensors come out of the cache's budget before the slots are counted, so the plan up front holds.
- **Fix:** `class_of` of a key with a CRF below 1 is class 0. 0041 puts guessed experts in slots without using them, so their CRF is 0 and `log2(0)` made the class negative; 0069's `ip_end` then moved the slot into list -2147483648 and the engine crashed (segfault) on the first word after an in-place long read, whenever `LLAMA_MOE_LOOKAHEAD` was set. In BE43 too, but look-ahead is off there unless set.
- **Why:** on the PC a third of each written word is copying missed experts (BE19/BE21 where-time), and one layer ahead leaves one layer's compute to hide a copy behind. Strata-HotRod (MIT, sangharshadhyeta/Strata-HotRod) guesses 1, 2 and 4 layers ahead with a correction learned live and reports 89/81/74% of the needed experts guessed on Qwen3.8 IQ3_S against the plain router's 78/64/56% (their numbers, their PC). The ideas are theirs, and so are `rnd`, the AdamW step, most of its settings and the seeding, adapted from `src/kernels/cuda/native_router.cu` (0642; `licenses/LICENSE-strata-hotrod`). Differences: one rank, not a contest of ranks 4, 8 and 16; learned on the processor from the picks, not on the card from the router's top 32; no saved file yet, so it learns again at every start.
- **Words:** only where experts sit changes, never which are used or how, so the words can't change. On a real CUDA card the new nodes read `cur`, as 0041's guess already does; the doorbell's word drift (0073/0078) came from fusions, and none of these nodes join one. Unproven on a real card until the test PC compares them.
- **With 0091 (looped brains, BE44):** the guesses target `guess_target(il, di)`: depth 1 is 0091's next layer in run order, deeper ones count in index order. A looped brain (Inkling 2 Mini) runs its layers in its own order, so on it `LLAMA_MOE_LOOKAHEAD_DEPTH` and `_LEARN` are NOT USED (a log line says so) and it keeps 0041's one layer ahead. The slot budget counts physical layers (0091) and the learned tensors (0106) together.
- **Re-check on rebase:** 0041's list; `moe_cache_lru::candidate` and `class_of`; the guess block in `build_moe_ffn`; `graph_max_nodes`.
- **Tests:** `engine/tests/moe-lookahead-deep.py` (Nov 23, cloud): a ten-layer tiny brain with routers that drift from layer to layer, a 1 MiB cache for 7.5 MiB of experts, on a stand-in card. 23 of 23: the build before 0106 gives the same words without look-ahead; one layer ahead gives the same words after an in-place long read (the build before crashed there); 1, 2 and 4 deep gives the same words inline, on a second stream, with a wrong guess and as 2, 4, 6; each depth sends experts up and some are used (hits 1,255 none, 7,353 one ahead, 8,144 1/2/4); bad depths say NOT USED; learning gives the same words inline, on a second stream, at rank 4 and with a wrong guess, learns from about 2,700 words per depth, and on the card is never worse than the plain router; NOT USED at share 0.5. On this random brain the learned guess ties the plain one (62.0/51.4/38.3% of picks at 1/2/4 deep), which says nothing about a real brain. moe-lookahead.py 9 of 9 and the older cache tests still pass. A real card, the speed and how much the learning gains: unproven in our lab, as we have yet to test.

### 0107-moe-cache-lfru: the expert caches in LFRU order
- **Off by default.** `LLAMA_MOE_CACHE_ORDER=lfru` (or `crf`, the default; anything else logs `!!! LLAMA_MOE_CACHE_ORDER=... NOT USED`). `LLAMA_MOE_CACHE_LFRU_PROTECT` (share of the slots that can be protected, default 0.8, 0 to 0.95) and `LLAMA_MOE_CACHE_LFRU_WINDOW` (how many of the oldest probation slots are compared, default 16). Logs `MoE cache order: LFRU (...)` once and `LFRU order: card N moved to protected, M back to probation; RAM cache P protected, Q back` with the cache totals.
- **Upstream files:** `src/llama-moe-cache.cpp`.
- **Hook:** the card's cache (`moe_cache_lru`): two recency lists over the slots beside the CRF classes. `move()` (every use or fill of a slot) puts a new expert at the recent end of probation and an expert used again in the protected list, and the least recent protected slot goes back to probation past the cap; `move_head()` (a slot emptied) puts it first in line. `victim()` takes the least used (decayed CRF) of the window's oldest probation slots that aren't picked by this plan, lent (0063) or going up (0106), then of the protected ones, and only then falls back to the CRF classes. Every caller of `victim()` (the plan, 0031's learning, the look-ahead) gets the new order; 0016's ranked fill and the ranking file are unchanged, and borrowing's own coldest-first order (0048) is untouched. The RAM cache (0060): per entry, uses since it came in; a second use protects it. Its victim is the least used of the window's oldest unprotected entries; protected ones passed over go back to probation while more than the cap are protected; then the old least recent entry.
- **Why:** HotRod lists LFRU from colibri (MIT) among its cache ideas, and the plan was to try it across the card and RAM tiers. Our card cache already orders by a decayed use count with recency classes (CRF), close to HotRod's own default. HotRod measured its LFRU as a loss live (hit rate 90.4/89.0% against 92.1/90.5%, Oct 19, its docs/perf-ideas.md): nearly every resident expert is used each round, so protection means little. So this is a switch for the test PC to decide, not a default.
- **Words:** at share 0 every miss goes up, so the words can't change. With a processor share, which misses the processor computes follows what the cache holds; on the stand-in card both are the processor and the words match, but on a real card they can differ in the last bits, as with the share itself and 0031.
- **Re-check on rebase:** `moe_cache_lru::move`, `move_head`, `victim`; `rc_victim`, `rc_place`, `rc_take`, `rc_lookup`.
- **Tests:** `engine/tests/moe-cache-lfru.py` (Nov 23, cloud), the ten-layer brain of 0106's test: 23 of 23. Without it, the words of the build before; with it, the same words at shares 0 and 0.5, with a small protected part and window, with nothing protected, next to the learning cache (0031), the doorbell (0042, the processor's ring), the look-ahead 1, 2 and 4 deep (0106) and the RAM cache (0060, which protects entries used twice); a bad order says NOT USED. Hits on this random brain: 1,255 in the old order and 1,675 in LFRU order at share 0 (1,312 and 1,593 at 0.5), which says nothing about a real brain. A real card, the hit rate and the speed: unproven in our lab, as we have yet to test.
### 0108-moe-lookahead-deep-cap: the deeper guesses capped

`src/llama-moe-cache.cpp` only. In `la_prefetch`, a guess 2 or more layers ahead uploads at most `la_deep_max` experts a layer (`LLAMA_MOE_LOOKAHEAD_DEEP_MAX`, default 1, 0 to `LLAMA_MOE_LOOKAHEAD`; out of range logs NOT USED), from the first `n_expert_used` of its ranked guesses only. The one-layer-ahead guess is unchanged. The test PC's BE44 row A (Nov 23): one ahead alone wrote 3-4% faster than none; adding 2 and 4 ahead sent 72 GB ahead with 23% used and wrote 17-23% slower, because the deep copies share the copy stream with the ones the next layer waits on. The learner (0106) is unchanged; its learned guess only beat the plain router at depth 4 (55.2% against 50.5%). Lossless: only placement changes. Test: `tests/moe-lookahead-deep.py`.

### 0109-moe-register-ram: the brain map's experts in RAM registered with the card
- **Test-only key:** `LLAMA_MOE_REGISTER_RAM_TEST_FREE_MIB` pretends that much RAM is free, so the check runs without the driver (`tests/moe-register-ram.py`).
- **Why:** the experts the card doesn't keep are uploaded from the brain's memory map, plain pageable memory. The driver copies each such upload through its own small pinned buffer and returns once it is staged, so the copy is neither asynchronous nor at the link's speed. 0057's ring stages long reads by hand; every other upload (the cache's fills while writing, rewarm, op offload without the cache) still went the slow way. Avalon registers the expert memory with the driver on Linux (see `avalon-how-it-shares-card-memory.md`, "Why it runs so well on Linux", item 1). Idea from Avalon (freriadoc/Avalon, MIT), code ours. Speedy's survey item 4 (Nov 23).
- **How:** `LLAMA_MOE_REGISTER_RAM=1` (off unless set). At context start, `llama_ram_register_open` takes every `_exps` tensor of the model in a `Mapped` host buffer, rounds each to whole pages, joins those that touch, and registers the runs in file order with `cudaHostRegister(Portable | ReadOnly)` through a new proc address (`ggml_backend_cuda_host_register`, not behind upstream's unused `GGML_CUDA_REGISTER_HOST`). It stops at a budget: free RAM at start (MemAvailable, GlobalMemoryStatusEx, or free + inactive + purgeable on a Mac) minus `LLAMA_MOE_REGISTER_RAM_KEEP_MIB` (default 4096), or `LLAMA_MOE_REGISTER_RAM_MIB`; the last run may be cut to fit. One registry per brain, shared by its contexts; the last context to go waits for the cards and unregisters. `llama_ram_registered(p, n)` says whether a range is wholly registered: 0057's ring (and stream ahead's) sends those straight up with `ggml_backend_tensor_set_async` and counts them (`N MiB went straight up from RAM registered with the card`). Every other upload from the map needs no change: CUDA copies registered memory asynchronously by itself. One log line gives the MiB registered of the total, the runs and the time (registering reads the pages in).
- **Refused (NOT USED, uploads as before):** next to the drive tier (0050), whose RAM floor (0054) gives pages back; with `--load-mode none` (the experts already sit in the card's pinned host buffer); a card without the proc (the stand-in, Vulkan, Metal); free RAM unknown without a set budget; no room in the budget; the driver refusing the first run (Windows refuses read-only file maps, Avalon #47). If the driver refuses a later run, what was registered stays and the log says so.
- **Lossless:** yes. The map never changes, and the same bytes reach the same places. Copies from registered memory can still be running when the call returns, which is safe because the map stays until the model goes, after every context.
- **Memory:** registered pages stay in RAM until the context closes, so the budget keeps 4 GiB free by default. On Linux that takes them out of the page cache's reach; with a brain smaller than RAM, the pages were going to be read anyway.
- **Upstream files:** `src/llama-moe-cache.cpp/.h` (the registry), `src/llama-context.cpp/.h` (open and close, the ring's bypass), `ggml/src/ggml-cuda/ggml-cuda.cu` (two proc addresses).
- **Re-check on rebase:** the CUDA backend's proc-address list, `llama_model::tensors_by_name`, the `Mapped` name of the map's buffers, 0057's `upload`.
- **Tests:** moe-register-ram.py 11 of 11 (Nov 23, cloud, stand-in card, `LLAMA_MOE_REGISTER_RAM_TEST=1` for the bookkeeping and pretended free RAM): all 12 expert tensors (96 MiB) registered under a big budget, the same words as a plain run; next to the pinned ring, 574 MiB went straight up and nothing through the ring, the same words; a 20 MiB budget registers 20 MiB, the rest through the ring, the same words; 4,112 MiB free registers 16; 3,000 MiB free, the drive tier and `--load-mode none` say NOT USED with plain words; without the MoE cache the same. The CUDA file builds for sm_120a here (CUDA 13.5 from pip). On a real card (registration, its time, the speed): unproven in our lab, as we have yet to test. Windows is expected to refuse the file map. Nov 23, rented Linux RTX A4000 (Qwen3.6 35B UD-Q4_K_XL, experts in RAM, 6 GB cache, -ub 4096, a 30K read, 3 rounds): all 18,760 MiB registered in 2.5 s; writing 50.6 to 54.3 t/s (+7%), reading +1 to 2%, uploads queued in line 5.0% to 0.1% of the read, the same words in every round (`be44/0109-linux-results.md`). Bob turns it on by default on Linux when experts stay in RAM (`registerRamEnv`, `src/engine-tuning.js`); Windows and Mac stay off until the test PC's test.

### 0110-moe-read-stop-meter: how long a long read stops the card at each layer
- **Why:** Speedy's survey item 5 (Nov 23): Avalon has the card wait on a processor flag inside a graph. Our doorbell (0042) already does that while writing (its join kernel waits on `done == seq`, with Bob's 1.5 s Windows guard). For long reads, the in-place copy call (0069) still makes the host wait for the card to read the picks, so the card sits with nothing queued while the host plans, queues the uploads and the scheduler queues the layer. A card-waits-on-a-flag path for reading (a ring kernel writing the picks to mapped memory, `cuStreamWaitValue32` on a flag a copy stream writes after the misses go up, a host timeout that releases the flag for Windows) would remove those stops, but it is a new graph path. This patch measures the stops first, so the big one is built only if they matter.
- **How:** no switch. `ip_copy` notes the time once the card has been waited for (and 0071's read ahead), times `upload_fills` apart, and counts the rest up to its return as the stop. The span is from a read's first cached layer to its last. The in-place totals get one more line: `long reads' stops: N layer stops, the card waited for the host X ms (Y us a stop, Z% of S ms read), uploads queued in line U ms (V%)`. The scheduler's own queueing after the call isn't in it, so the true stop is a little longer.
- **What it showed here:** on the stand-in card (moe-read-in-place.py), 8 to 29 us a stop, 0.0 to 0.1% of the read, with uploads queued in line 4 to 11% (from plain memory the driver stages them while the host waits; 0109's registered memory makes them asynchronous). If a real card shows the same, item 5's flag wait is not worth its risk; 0109 and read ahead (0071) are where the time is. On a real card: unproven in our lab, as we have yet to test.
- **Lossless:** yes. Host clocks only, no waits added.
- **Upstream files:** `src/llama-moe-cache.cpp`.
- **Re-check on rebase:** nothing outside the Lamplight code.
- **Tests:** moe-read-in-place.py 14 of 14 (Nov 23, cloud): the meter counts a stop for each cached layer of each read, inside the read's time. moe-read-ahead and moe-register-ram pass with it.
### 0102-vulkan-upstream-speed: four upstream Vulkan speed-ups
- **Keys (upstream's, came with these picks):** `GGML_VK_FORCE_FA_FLIP` (use the flipped flash attention path everywhere), `GGML_VK_DISABLE_NARROW_MUL_MAT`, `GGML_VK_DISABLE_COOPMAT_MAINTENANCE1`; build check `GGML_VULKAN_COOPMAT_MAINTENANCE1_GLSLC_SUPPORT` (CMake).
- **Why:** the the handheld (AMD Radeon 780M, RDNA3, built-in graphics) is Bob's Vulkan machine. Upstream sped up Vulkan in the ten days after b12359; these four are the ones that touch Bob's brains there. No rebase: cherry-picked onto b12359 with our patches, in upstream order.
- **What:** d8f30a5 #31323 (prompt flash attention for RDNA3/RDNA4: less shared memory, and a "flipped" coopmat1 path where each subgroup owns 16 query rows, used only for f16/bf16 chat memory and never on AMD's own Windows driver, so not on the Go; `GGML_VK_DISABLE_FA_FLIP=1` turns it off), d20426b #31990 (matrix products for narrow N, as in short reads and writing), 16f80bd #30207 (GATED_DELTA_NET in chunks with coopmat shaders, Qwen 3.5 / 3.6's recurrent layers; on coopmat1 cards only when the driver offers bf16 coopmat and per-element ops, so whether the Go's 780M gets it is unproven in our lab, as we have yet to test; `GGML_VK_DISABLE_GDN_CHUNKED=1` turns it off), c0b97be #31149 (RMS_NORM_MUL_ROPE loop control). Applied cleanly, no hand edits. Left out: 573aa89 #28528 (stream-k MUL_MAT): upstream turns it on only for coopmat2, which is NVIDIA's, so on the Go it would be 2,400 lines that never run; the other four apply without it.
- **Words:** upstream checks each against the processor with test-backend-ops (tolerances, not bit-identical: the same as any change of the card's math order). Same-words check on the Go against today's engine: unproven in our lab, as we have yet to test.
- **Upstream files:** `ggml/src/ggml-vulkan/` only (ggml-vulkan.cpp, its headers and shaders) and `tests/test-backend-ops.cpp`. No other backend and no llama code, so the Windows zip's files don't change; only our own ggml-vulkan.dll (`vulkan_release`) does.
- **Re-check on rebase:** drop it (all five are upstream).

### 0103-vulkan-amd-windows-fa-fixes: two upstream fixes for AMD's Windows driver
- **Why:** 0102's flip shader and the coopmat1 flash attention array trip a bug in AMD's Windows Vulkan driver; the Go runs exactly that.
- **What:** 8f647f1 #32415 (flip shader off on AMD Windows), 362ac92 #32466 (coopmat1 array unrolled). Applied cleanly.
- **Upstream files:** `ggml/src/ggml-vulkan/ggml-vulkan.cpp`, `vulkan-shaders/flash_attn_cm1.comp`.
- **Re-check on rebase:** drop it (upstream).

### 0080-raon1-mini: KRAFTON Raon-1 mini
- **Why:** the owner asked for full Raon support (Nov 22). Upstream llama.cpp has none (checked to b12641); Krafton's fork (krafton-ai/llama.cpp, MIT, branch raon-1-mini-preview) does.
- **How:** Krafton's 17 mini commits moved from b11729 onto this series: the `raon1` brain (`src/models/raon1.cpp`: delta-attention (RDA) and gated MLA layers, NoPE, 4-stream mHC with ggml's `dsv4_hc_pre/post`, 128 experts top-6 plus a shared one through `build_moe_ffn`, so the expert cache works as for any MoE), SiTU in dense feed-forwards, the `raon` tokenizer (NFC first), the chat template, quantization floors, layer inputs `n_streams x n_embd` wide for DFlash drafts, and the converter (`conversion/raon.py`). Left out: Krafton's CUDA-graph key per ubatch shape (changes every brain) and its DFlash2 sampling (upstream has `--spec-draft-sampling`).
- **Raon-only:** two of Krafton's changes reach every brain upstream-style. Here they're gated on the arch: hybrid memories refuse a context shift only for Raon (`llama_memory_hybrid{,_iswa}::shift_ok`), and the strided-input probe for MLA `attn_k_b`/`attn_v_b` is used only for Raon (`llama_model_loader::create_tensor`). Wider layer inputs default to `n_embd`, and the DFlash F32 path is taken only for features wider than taps x draft width, so other brains build the same graphs.
- **Words:** the same tiny brain (Krafton's tool, seed 7) gives perplexity 129.3247 on Krafton's engine and on this one (Nov 23, cloud, CPU). Seven other tiny brains (Qwen 3.5 MoE and dense, Qwen 4 exp (Flash-Next), DeepSeek 2, Kimi Linear, Llama dense and MoE, Qwen 3 MoE) give the same perplexity with and without 0080-0082.
- **Upstream files:** `src/models/raon1.cpp` (new), `src/llama-arch.{h,cpp}`, `src/llama-model.{h,cpp}`, `src/llama-graph.{h,cpp}`, `src/llama-hparams.{h,cpp}`, `src/llama-context.cpp`, `src/llama-memory-hybrid*.{h,cpp}`, `src/llama-model-loader.cpp`, `src/llama-quant.cpp`, `src/llama-vocab.{h,cpp}`, `src/unicode.cpp`, `src/models/dflash.cpp`, `common/speculative.cpp`, `include/llama.h`, `gguf-py`, `conversion/`. No ggml file changes, so no card backend changes.
- **Re-check on rebase:** `graph_max_nodes` (Raon's budget), `build_layer_inp_dev`, `create_memory`'s hybrid filters, the tokenizer's pre-type number (`LLAMA_VOCAB_PRE_TYPE_RAON`).
- **Tests:** raon-words.py 10 of 10 (Nov 23, cloud, stand-in card): test-llama-archs for both, both answer on the stand-in card, the mini through the expert cache with the plain run's words, both refuse a context shift, LFM2 (an ordinary hybrid) still allows it. The 9 expert-cache tests (borrow, last-row, borrow-write, step-fit, borrow-doorbell, tail, ram-cache, cache-fill, stream-ahead) pass with 0001-0065 and 0080-0082 applied. On a real card and a real brain: unproven in our lab, as we have yet to test.

### 0081-raon1-nano: KRAFTON Raon-1 nano
- **Why:** as 0080, for the small brain (the handheld and phones).
- **How:** the fork's nano model and converter commits (`src/models/raon1nano.cpp`, `conversion/raon1_nano.py`), the F32 accumulator on Raon's FFN down projection (Krafton saw inf on CUDA), and a graph budget from the tensor count. Krafton's ~170 other nano commits (CUDA, Vulkan and OpenCL fusions, the `MLA_EXPAND_KV` prefill op) are left out: they change ggml or other brains, and the op is optional.
- **Words:** the same tiny nano brain gives perplexity 130.8344 on Krafton's nano branch and on this one (Nov 23, cloud, CPU).
- **Re-check on rebase:** as 0080.
- **Tests:** raon-words.py.

### 0082-raon1-nano-mtp: the nano's draft head
- **Why:** Krafton ships `_MTP` nano files with a next-token draft head.
- **How:** the fork's MTP commit: the nano's nextn layer as a draft, and `common/speculative.cpp` skips position 0 for `raon1nano` drafts only.
- **Words:** unproven in our lab, as we have yet to test a real MTP file.
- **Upstream files:** `src/models/raon1nano.cpp`, `src/models/models.h`, `src/llama-model.cpp`, `common/speculative.cpp`, `conversion/raon1_nano.py`, `gguf-py`.

### 0090-inkling2: Thinking Machines' Inkling 2 and Inkling 2 Mini
- **Why:** the owner asked (Nov 23) whether Inkling 2 Mini runs on their PC. b12359 (Nov 13) has no Inkling: the brain stops at "unknown architecture".
- **How:** upstream commits cherry-picked in order onto b12359 and 0001-0082: #32217 (Inkling 2: text, vision, a mask per attention head for its relative-position bias, short convolutions), #32294, #32366, #32381 (chat parser), #32429 (attention mask fixes), #32657 (gate-up scales), #32694 (Inkling 2 Mini: `inkling2_loop`, layers `loop.start` to `loop.end` run `loop.count` times on shared weights; the extra passes are cache slots after the physical layers, each with its own KV and conv state), #32704 (the slots shared after the scale pass, or passes 2 and 3 lose their NVFP4 scales), #32799 (tokenizer), #32807 (a host expert weight used by several nodes is copied whole: the NaN and garbage with experts in RAM, upstream #32710). Plus a graph budget of 32 nodes a tensor for `inkling2_loop`, like `inkling2`. Two conflicts: 0026's position mask in the CUDA flash attention (a per-head mask takes the table path, the position path keeps one mask for all heads) and the arch lists.
- **Left out:** #32669 (weights' `.scale` applied automatically for every brain; would change other brains' graphs; Inkling's output already sums in F32), #32833 (newer tool-call parser; needs upstream's token-aware parsing #29307), DSpark (#32218, #32773: open upstream; #32773's Inkling parts are 0092).
- **Files:** the Mainline layout (unsloth/Inkling-2-Mini-GGUF `Mainline_Support/*.gguf_file`, renamed to `.gguf`). The root files are Unsloth's own layout.
- **Card backends:** CUDA flash attention changed (`fattn-common.cuh`, `fattn-vec.cuh`, `fattn-tile.cuh`, `fattn-mma-f16.cuh`, `fattn.cu`: a mask stride per head). Vulkan and Metal are not in the patch: stock Vulkan flash attention already reads a mask per head (`nem2`, `multi_head_mask`). The official Vulkan DLL can't sit beside our ggml, so a test build gets our own ggml-vulkan.dll from the workflow's `vulkan_release` job; Inkling on Vulkan and Metal: unproven in our lab, as we have yet to test it.
- **Upstream files:** `src/models/inkling2.cpp`, `src/models/inkling2-loop.cpp` (new), `src/models/models.h`, `src/llama-arch.{h,cpp}`, `src/llama-model.{h,cpp}`, `src/llama-graph.{h,cpp}`, `src/llama-hparams.{h,cpp}`, `src/llama-kv-cache.{h,cpp}`, `src/llama-context.cpp`, `src/llama-vocab.cpp`, `src/llama-quant.cpp`, `src/llama-model-saver.cpp`, `src/llama-grammar.cpp`, `common/chat.cpp`, `common/parsers/`, `common/jinja/`, `tools/mtmd/`, `ggml/src/ggml-cuda/fattn*`, `tests/test-llama-archs.cpp`.
- **Re-check on rebase:** drop this patch once the base has these commits (upstream b12600 or so); keep 0091.
- **Tests:** test-llama-archs `-a inkling2_loop` (processor), moe-loops.py (Nov 23, cloud, stand-in card). On a real Inkling: unproven in our lab, as we have yet to test; `tests/inkling-real.sh` is the check for a rented card.

### 0091-moe-cache-loops: the MoE cache on looped brains
- **Why:** a looped brain's later passes use the same expert tensors as the first. The cache keyed experts by layer index, so each pass took its own slots and uploaded the same experts again (and counted the host experts three times).
- **How:** `phys_of` (the first layer with the same `ffn_down_exps`) and the LRU's `phys`: keys, clocks and the selection check use the physical layer. A pass's slot map is its own tensor, a view of the physical layer's map, so the scheduler still copies it at that pass's lookup (#32807's lesson) and the copy callback still finds its layer. Look-ahead, read ahead and the graph's next-layer guess follow `llama_model::layer_run_order()` (new, virtual; Inkling 2 Mini lists the prelude, each pass and the coda). The read layout places a physical layer once and restores it once. Layers on another card than their physical layer keep their own keys.
- **Words:** no change (same words and odds as without the cache in 6 cache setups).
- **Upstream files:** `src/llama-moe-cache.{h,cpp}`, `src/llama-graph.cpp`, `src/llama-model.h`, `src/models/inkling2-loop.cpp`, `src/models/models.h`, `tests/test-llama-archs.cpp` (`TLA_FF`, `TLA_LAYERS`, `TLA_EXPERTS`, `TLA_USED` for a bigger tiny Inkling).
- **Re-check on rebase:** every `make_key`, `clock[` and `slot_map[` in `llama-moe-cache.cpp` takes a layer through `P()`; a new place that walks layers by `il + 1` should use `next_layer`.
- **Tests:** moe-loops.py 11 of 11 (Nov 23, cloud, stand-in card, 8-layer loop with 3 passes): before 0091 a 3 MiB cache hit 0% and uploaded 156 MiB, after it 92% and 12 MiB. moe-read-in-place, moe-lookahead, moe-cache-fill, moe-learn, moe-cpu-read and moe-borrow still pass on 0001-0091. On a real card: unproven in our lab, as we have yet to test.

### 0092-inkling2-dspark: DSpark guess-ahead for Inkling 2 only
- **Why:** the owner asked (Nov 23) for Inkling's DSpark (Basalt gets 613 words a second on a 5090 with it, 97.6% of guesses kept), but only for Inkling, so MTP for every other brain stays as it is. Upstream has two open versions on its newer guess-ahead code (#32016, not in b12359); Unsloth's drafter file (`dflash` arch, 54 tensors, `dspark_hidden_out`, a 4x4 feature fusion) is #32773's layout, not #32218's.
- **How:** #32773's Inkling parts moved onto b12359's single DFlash graph and drafter. A draft with `dspark_hidden_out` sets `hparams.dspark_context_rank`; only then: its own tensors (`dspark_fuse`, `dspark_norm`, per-layer `dflare_norm`, `attn_k_ctx`, `attn_v_ctx`, `attn_k_ctx_norm`, no `fc`), the injection mixes the target's taps per layer (softmax of `dspark_fuse`) and returns the committed context in `h_nextn`, the block is the target's normed anchor embedding plus `mask_embd` with one mask row for the block, and the head (a gated rnn over the previous word, the block's hidden row and the context, plus the target's lm head and soft cap) runs either in the block's graph (`inkling2_build_block`: argmax with the host's tie rule, or a draw from exact integer prefix sums with its odds) or as the encoder graph one word at a time (`graph_inkling2_head`). The context returns these through new sampled-token and odds outputs (`output_reserve(.., sampled_ids, sampled_probs)`; the buffers are laid out the same for every other brain, only in another order). `common/speculative.cpp`: an Inkling 2 target (`general.architecture` `inkling2` or `inkling2_loop`) with `--spec-type draft-dspark` gets `common_speculative_impl_inkling2_dspark`, which keeps the committed context of the last block + 1 positions, decodes one block of 8 and reads `--spec-draft-n-max` guesses (3 by Unsloth's advice, at most 7), card-side when `--spec-draft-backend-sampling` is on and no `--spec-draft-p-min`, else on the host; `LLAMA_SPEC_ADAPT=rate` pauses drafting when fewer are kept (as upstream). The targets mark each layer's input (`t_layer_inp`, the loop per visit, the final norm as layer `n_layer`) so the drafter can tap them. Also upstream's dense-q shortcut in rejection sampling (same result).
- **Words:** lossless: the target checks every guess (greedy: the words of a run without it; sampled: rejection sampling with the head's odds).
- **Upstream files:** `src/models/dflash.cpp` (upstream: `dflash.cpp` and `dspark.cpp`), `src/models/models.h`, `src/models/inkling2.cpp`, `src/models/inkling2-loop.cpp`, `src/llama-arch.{h,cpp}`, `src/llama-hparams.h`, `src/llama-model.h`, `src/llama-batch.cpp`, `src/llama-context.{h,cpp}`, `common/speculative.cpp`, `common/sampling.cpp`.
- **Re-check on rebase:** drop this patch once upstream has Inkling DSpark (check which layout won against Unsloth's file); a rebase onto #32016 moves the drafter into `init()`.
- **Tests:** inkling-dspark.py 20 of 20 (Nov 23, cloud, processor; tiny plain and looped Inkling with a tiny drafter in Unsloth's layout: the Inkling drafter is picked and drafts, card-side and host, the greedy words of a run without it, a sampled answer repeats with its seed; another brain's DSpark draft gets the old drafter). By hand: tiny DFlash, DSpark and DSpark with card-side sampling drafts on a dense brain drafted the same 540 guesses and odds before and after 0092; spec-gate, raon-words and moe-loops pass. On a real card with the real drafter: unproven in our lab, as we have yet to test; `tests/inkling-real.sh` runs it.

### 0093-inkling2-thinking-off: Bob's "thinking off" reaches Inkling
- **Why:** the test PC (Nov 23): Inkling's template ignores `enable_thinking`, so every tool step thought. The template takes `reasoning_effort` (effort_map none 0.0 ... default 0.9) and writes "Thinking effort level" into a system line.
- **How:** `common_chat_params_init_inkling` copies its inputs; when `enable_thinking` is false and the template source reads `reasoning_effort`, it sets `reasoning_effort` "none" in the template context unless the caller gave one.
- **Words:** unchanged when thinking is on or an effort is given. With thinking off, the prompt's effort line goes 0.9 -> 0.0 (checked with `/apply-template` on a mock template; an explicit "low" stays 0.2).
- **Real brain (the test PC, Q4_K_M):** right call (read_file) and answer; steps 1.5/1.4 s vs 1.9/1.6 s; still 87-146 characters of thinking. A logit ban on `<|content_thinking|>` gave a server error (500) on step 1: not used.
- **Upstream files:** `common/parsers/inkling.cpp` (added by 0090).
- **Re-check on rebase:** if upstream's Inkling handler maps `enable_thinking` itself, drop this.

### 0111-inkling2-loop-fuse: Inkling's loop in fewer steps, the same numbers
- **Why:** Speedy's survey (Nov 23): Basalt's "fused loop controllers" for Inkling 2 Mini. Each later pass over the looped core (layers 6 to 17, three passes) mixes a message from the pass before into every layer's q, k, v and expert inputs through four small controllers, and each mix re-normalizes the same earlier outputs. Lots of tiny steps a word.
- **How (graph only, no new kernels):** (1) `pass_messages` in `inkling2-loop.cpp`: the pass before's outputs are joined, normalized and transposed once a pass; each layer keeps its own score product (one product over all layers' queries rounded some scores differently on the processor, so that was dropped). (2) `control_qkv` in `inkling2.cpp`: the q, k and v controllers as one batch of 3 (`ctrl_down_qkv` [2*n_embd, rank, 3], `ctrl_gf_qkv` [rank, 2*n_embd, 3]); a SWA layer's three inputs share one norm step. (3) `control`: gain and forget from one product and one tanh (`ctrl_gf` [rank, 2*n_embd]). (4) `blocks_normed`: the norm works row by row, so `mix()` normalizes the earlier blocks once per block list (built up one block at a time, kept by the list) and only `cur` at each mix; this one also runs on the plain `inkling2`. The batched weights are tensors in a small context of their own (`ctx_fused`) pointing at the brain's own memory: made only where the parts lie side by side in one buffer, same type, no `extra` (`loop_side_by_side`). `load_arch_tensors` now makes each layer's downs, then its gain and forget pairs, so the loaded buffers are always side by side; memory-mapped on the processor the file's order decides (the log line says what was fused). New virtual `llama_model::post_load_data()` runs after the weights are loaded.
- **Switch:** `LLAMA_INKLING_FUSE` (0 off; else a sum of 1 the pass's messages, 2 q/k/v together, 4 gain and forget together, 8 shared block norms; 15 unless set). An adapter (LoRA) on the brain keeps the separate controllers.
- **Words:** the same, bit for bit, on the processor and the stand-in card (16 setups). On CUDA and Vulkan a batched product may take another kernel than three separate ones and round differently in the last bits: the the test PC check compares words with `LLAMA_INKLING_FUSE=0`.
- **Memory:** no extra weights; working memory a little lower (fewer joined copies).
- **Upstream files:** `src/models/inkling2.cpp`, `src/models/inkling2-loop.cpp`, `src/models/models.h`, `src/llama-model.{h,cpp}`.
- **Re-check on rebase:** when upstream Inkling changes `mix()`, `control()` or the loop graph, redo the four parts against it; if upstream adds its own fused controllers, drop this.
- **Tests:** inkling-loop-fuse.py all pass (Nov 23, cloud: blocks of 1 and 2, mapped and read in, steps of 8, 4 threads, stand-in card, MoE cache, half on the card, plain inkling2; 9-15% fewer graph nodes); moe-loops.py all pass; tiny llama, gemma3, gpt-oss, qwen3moe, qwen35moe, llama-moe perplexity identical before and after. Tiny 24-layer looped brain on the processor writes about 10-20% faster (noisy). On a real Inkling on a card: unproven in our lab, as we have yet to test.
### 0120-spec-mode-biased-accept: keep a rejected guess the brain likes as much (Turbo only)
- **Why:** llamAmpere (github.com/JakeATX/llamAmpere, MIT, read at v0.7.4) turns on "mb-MTP" by default with its MTP and DSpark drafters: more guesses are kept, so each check writes more tokens. The developer reports 0.009 KL per token from exact at draft depth 6 on Swift 1.5 27B (their number, not ours). It changes words, so for Bob it is a Turbo switch (`turboKeepGuesses`), off unless switched on.
- **How:** stock b12359 already checks a sampling drafter's guesses by rejection (`common_sampler_sample_and_accept_n_rejection`: keep d with chance min(1, p(d)/q(d)), else draw a replacement y from max(0, p - q)). With `LLAMA_SPEC_MB=1`, after y is drawn, d is kept anyway when p(d) > 0 and p(d) >= p(y), and checking goes on to the next guess, as for an accepted one. llamAmpere's rule (`common_sampler_verify_pq_impl`) with its kappa and alpha left at 1; their code is not copied. Never when d or y ends generation; never while a grammar shapes the output: new `llama_sampler_grammar_awaiting_trigger()` (llama.h, llama-sampler.cpp) says when a lazy grammar is still waiting for its trigger (a live grammar, an llguidance grammar or a JSON-schema answer is never touched). The greedy drafter (Bob's default) is checked by sample-and-match, which this doesn't change: the key needs `--spec-draft-sampling probabilistic`, or the server logs `!!! LLAMA_SPEC_MB=1 NOT USED`. At temperature 0 the rejection path isn't used, so nothing changes. Copy guesses (n-gram) have no odds and are always checked exactly. 0034's gate counts a rescued guess as kept (it did pay).
- **Drift meter:** `LLAMA_SPEC_MB_KL=N` (only with `LLAMA_SPEC_MB=1`) works out, for the first N drafted positions of the run, the law mb draws from (llamAmpere's `common_sampler_pq_mode_distribution`) and KL(p || that law); per reply the log says the mean and how many positions had a token made impossible (infinite KL), and the timings carry `mb_kl_n`, `mb_kl_inf`, `mb_kl_sum`. It draws no random numbers, so it changes no words. Skipped on candidate lists over 4,096 (quadratic).
- **Counts:** the reply's timings get `draft_n_rescued` (kept past the exact rule) when the key is on, and the log line `mode-biased accept (LLAMA_SPEC_MB): N of the M accepted were kept past the exact rule`.
- **Words:** off, the same as without the patch (an unused field set, and checks behind the key). On, they change.
- **Upstream files:** `common/sampling.{h,cpp}`, `include/llama.h`, `src/llama-sampler.cpp`, `tools/server/server-common.{h,cpp}`, `tools/server/server-context.cpp`.
- **Re-check on rebase:** if upstream changes the rejection function, redo the rescue after its replacement draw; if upstream exposes a lazy grammar's state, use that instead of the new call.
- **Tests:** `engine/tests/spec-mb.py` (two tiny brains from different seeds, one drafting for the other, 18 checks): off = no rescue field, same seed same words; on = rescues, a bigger share kept, different words, the same words twice, temperature 0 unchanged, no rescue under a grammar, the audit logs and changes nothing, NOT USED for 2 and for a greedy drafter. Speed, drift and answers on a real brain (Qwen3.6 35B MTP, Inkling with DSpark) are unproven in our lab, as we have yet to test.
### 0121-prompt-cache-ram-floor: the chat cache keeps the RAM floor, and a cut-short chat file is refused
- **Why:** Bob's Per-chat engine cache (on by default from Nov 24) depends on two engine behaviours. (1) Upstream's RAM cache of chats (`server_prompt_cache`, `--cache-ram`, 8 GiB unless told) grows after GUPPI has placed the brain, and it counted only its own size limit, not what the computer had left. (2) A slot file cut short (a crash in the middle of a save, a full drive) hit `GGML_ASSERT(nread <= state_size)` in `llama_context::state_seq_load_file` and stopped the whole engine. The engine test found this one.
- **How:** (1) `server_prompt_cache_keep_floor` in `tools/server/server-task.cpp`: in `alloc`, before a new entry's buffers, the oldest entries go while free RAM minus the new entry would fall under the floor; an entry that still doesn't fit is not kept. `update()` runs the same check with nothing new, so RAM taken by other apps since gives back the oldest first. Free RAM: `GlobalMemoryStatusEx` on Windows, `MemAvailable` on Linux, `host_statistics64` (free + inactive + purgeable) on Mac; unknown elsewhere, so there it is upstream's size limit only. Idea after llamAmpere's `fit_ram` (MIT); the code is our own. (2) The two asserts after the state read become an error and `return 0`; the server's restore handler already clears the slot and answers an error, so Bob reads the chat again.
- **Switch:** `LLAMA_MOE_RAM_FLOOR_MIB` (the same floor as the experts in RAM; 512 unless set, `0` turns this check off). `LLAMA_PROMPT_CACHE_TEST_AVAIL_MIB` (tests only) pretends free RAM is that much, less what the cache holds.
- **Words:** lossless: no stored value changes. A chat that isn't kept is read again, which is what happens with no cache.
- **Memory:** host RAM only; it can only lower what the cache holds.
- **Upstream files:** `tools/server/server-task.cpp`, `src/llama-context.cpp`.
- **Re-check on rebase:** if upstream's prompt cache gets a RAM guard of its own, or `state_seq_load_file` stops asserting, drop the matching part.
- **Tests:** prompt-cache.py 34 of 34 pass (Nov 24, cloud, processor). Without 0121, the floor checks fail and the cut-short file stops the engine. Bob side: test/run-chat-places-test.js.
### 0122-kv-sink: the sharp start (the chat's first tokens kept at 16-bit)
- **Environment key (off unless set):** `LLAMA_KV_SINK="f16:128"` (type:tokens, 16 to 4096). Bob sets it only with Turbo and **Turbo: sharp start** on, over a 4-bit or tighter chat memory, on an engine whose `--help` names it. It logs `!!! LLAMA_KV_SINK=... NOT USED: why` for the same reasons as 0039 (flash attention off, `-np` above 1, MLA, shared or sliding-window caches, 0036's split, the position-made mask), for a bad value, and for a sharp start as big as the context.
- **Second key, for drift runs only:** `LLAMA_ATTN_ROT_K_NROT` / `LLAMA_ATTN_ROT_V_NROT` (a power of 2 from 64 that divides the head, or 0 for the whole head's largest) set the block size of upstream's rotation of quantized K and V. Unset keeps upstream's (K the whole head, V 64). A bad value is logged NOT USED and ignored. Bob never sets them.
- **Upstream files:** `src/llama-kv-cache.{h,cpp}` (0039's tier list, its tags, idxs, masks and overlay pairs; `seq_add`; the rotation sizes), `common/arg.cpp` (the `-ctv` help names the key).
- **Hook:** the sharp start is one more 0039 tier, put first so it is the sharpest. Its ring holds token p at slot p for p below N, and two spare slots: every later token of a batch is written to the first, the batch's newest one alone to the second. Its tags only ever name the first N positions, so writing (the exact merge) and reading (the overlay) need no new graph code. When nothing sharp is kept for the start (a loaded chat), the reading overlay lays only the batch's newest token, from the second spare slot, so the overlay always has a real pair. On a moved chat the rings forget everything as before, and the sharp start keeps the tokens before both the moved range and where it lands (Bob's cut of old tool results).
- **Why:** from llamAmpere (JakeATX/llamAmpere, MIT, read at 07da93c, Nov 22 2026). Its SJ-KVaRN cache keeps a 128-token f16 "sink", a TQ6 staging tail and sealed 128-token blocks balanced before rounding, after Huawei KVarN (Apache-2.0). We took the sink, the cheap part; their docs measure no run with the sink off, so its own effect is unmeasured. Our tail is 0039's rings. The sealed balanced blocks are the 1-2 week part, scoped apart. Rotation before rounding was already upstream's, on by default. No code was copied.
- **What to expect:** room: `GGML_PAD(N + 2, 256)` cells at the sink's type per attention layer, 5 MiB for 128 at f16 on Qwen3.6-35B-A3B (10,240 values a token). Speed: writing adds one small part to 0039's merge (a 256-cell attention); reading adds one overlay of N rows. Drift: should drop a little against the same memory without it, most on brains whose first tokens draw much attention (attention sinks); the test PC measures it.
- **Log:** `Progressive Memory: every word at K/V, again at f16 for the first 128 (the sharp start, LLAMA_KV_SINK)...` and the cache size line gains `sharp start (f16): x MiB`.
- **Re-check on rebase:** everything 0039 lists, and `seq_add`.
- **Tests:** `engine/tests/kv-sink.py` (0039's tiny brain, head size 64, on the processor and the stand-in card): an f16 sharp start holding the whole chat gives f16's tokens over a q3_0 cache, on both; a q8_0 one over a q8_0 cache gives the plain tokens (the merge is exact); with an f16 ring holding the whole chat, still f16's tokens; with a q8_0 ring the same tokens on both; alone; a batch bigger than the slack; a saved then loaded chat answers; four NOT USED reasons; the rotation keys refuse a bad size and run the whole head; `--help` names the key; drift on the random brain, mean KLD against f16: q3_0 2.41, q3_0 with the sharp start 1.90, q8_0 0.030 (a made-up brain, not a quality figure). 22 of 22 pass, and 0039's `kv-tiers.py` 15 of 15. Only `src/` and `common/` change, so no card kernel is new. CUDA on a real card, Windows and Android: unproven in our lab, as we have yet to test.

### 0100-upstream-fixes: bug fixes from newer upstream llama.cpp
- **Why:** upstream fixed bugs after b12359 that reach Bob's brains (Speed thread survey, Nov 23). Cherry-picked, not a rebase, so the base stays b12359.
- **How:** upstream commits, oldest first: c56be86 (#31775), f8cc577 (#32287), 21fa9c0 (#32380), d3064fd (#32476), ad9d9e8 (#32483), 0a76757 (#31913), d4f5c26 (#32374), 39039aa (#32545), 9fbe30c (#31345), b019be0 (#32698), 278a89c (#31617, the warp-primitive refactor that b94959a needs), b94959a (#32505). Hand merges: #31775 replaces 0017's narrower check in `ggml_backend_sched_split_graph` (the flagged-weight filter is gone: any incompatible weight in a split that has nodes starts a new split, which includes the MoE cache's lookup); #32476 without its test-file hunk (it pulled in tests for brains we don't carry); #32483 next to 0030 and 0050 in `load_tensors`; #31617 raises the HIP minimum to ROCm 6.3 (Bob ships no HIP build). The `.github` changes are left out.
- **Words:** upstream code. The NaN fix changes words only once a recurrent state has gone NaN. Same perplexity as BE43 on 13 tiny made-up brains on the processor (Nov 23, cloud); test-llama-archs 153 of 153.
- **Upstream files:** `ggml/src/ggml-backend.cpp`, `ggml/src/ggml-cuda/` (common.cuh, mmid.cu, mmf.cu(h), mmq.cuh, top-k.cu, topk-moe.cu, fattn*.cu(h), quantize.cu, argmax.cu, fwht.cu, pool2d.cu, gated-delta-net-mma.cu, mma.cuh, vendors/), `ggml/src/ggml-hip/CMakeLists.txt`, `ggml/include/ggml.h`, `src/llama-graph.cpp`, `src/llama-memory{,-recurrent}.cpp`, `src/llama-kv-cache.cpp`, `src/llama-kv-cells.h`, `src/llama-mmap.cpp`, `src/llama-ext.h`, `src/llama-model{,-saver}.{h,cpp}`, `src/models/qwen4exp.cpp`, `src/models/deepseek4.cpp`, `src/llama-moe-cache.cpp` (a comment), `conversion/`, tests.
- **Re-check on rebase:** drop the whole patch once the base contains these commits (all are on upstream master by 51831d4, Nov 23).
- **Tests:** the 48 engine tests pass as on BE43 (spec-gate fails the same 2 timing checks on BE43 in the cloud). Every changed CUDA file compiles for the 5070 Ti (sm_120, CUDA 13.5) and libggml-cuda links. On a real card: unproven in our lab, as we have yet to test.

### 0101-upstream-cuda-speed: CUDA speed-ups from newer upstream llama.cpp
- **Why:** faster writing and reading on NVIDIA cards, mostly for expert brains.
- **How:** upstream commits, oldest first: e964175 (#28982), a49db73 (#32392), 054a1ba (#32407), 8777c0c (#32065, new `mmq-few.cu(h)`), 10152bc (#32239), 03ec5b4 (#32454), 2cbfc3c (#30672), 46f4da2 (#32566). All applied cleanly. Bob's own line: `GGML_CUDA_FUSION_OFF=normmul` in `ggml_cuda_can_fuse`. #30672 includes `<nvml.h>` (nvml.dll is loaded at run time), so brain-engine.yml's Windows CUDA job now also installs NVIDIA's `cuda_nvml_dev` part (headers only). The doorbell's fusion skips (0073, 0078) are untouched; the new few-row products run under the doorbell's slot ids like the old ones.
- **Words:** may differ a little on the card: #32065 (a new kernel for expert products with few rows), #32407 (another summing order in flash attention) and #30672 (accumulation precision by card). #28982 and #32392 should not change numbers; #32454 is only for NORM (not RMS_NORM) brains. Stock upstream code, so allowed by default; the the test PC same-words check says which ones change words.
- **Upstream files:** `ggml/src/ggml-cuda/` (ggml-cuda.cu, mmq.cuh, mmq-few.cu(h), mmid.cu, mmvq.cu, norm.cu(h), softmax.cu, quantize.cu(h), fattn-mma-f16.cuh, common.cuh, CMakeLists.txt), `tests/test-backend-ops.cpp`.
- **Re-check on rebase:** drop it with 0100; keep the `normmul` line in 0073's list.
- **Tests:** compiles for sm_120 with CUDA 13.5 and links. Speed and words on a real card: unproven in our lab, as we have yet to test (the test PC check booked with Calibrate).

### 0126-upstream-fixes-2: more bug fixes from newer upstream llama.cpp (to b12779)
- **Why:** a second survey of upstream after b12359 (Nov 26, b12360 to b12779, 420 builds): the fixes that reach Bob's brains, cards and server. Cherry-picked, not a rebase, so the base stays b12359. The 46 upstream changes already in 0090-0104 were skipped.
- **How:** upstream commits, oldest first: 9f26fe1 (#31478), cf9a995 (#30492), 56fd8a3 (#32093), 48ac736 (#32080), 46eb174 (#32551), 95b09b6 (#32557), 8d60873 (#32641), 4b69c79 (#32660), 4df3f29 (#32393), 679d867 (#30318), 9578bd3 (#32854), 4c92c5b (#32897), 61d456a (#32908), 22b9912 (#32965), caea914 (#33006), f8b7ed5 (#33044), ecafc67 (#32379), 301db63 (#32244), b4c0e00 (#32352). All applied cleanly over 0001-0122 (and over 0123-0125 from the open PRs). Hand merges: #32080 and #33006 without their test-file hunks (tests we don't carry).
- **What each does:** CUDA: 32-bit overflows in the float matrix products on big brains and long chats (#32965 MMVF, #33044 MMF), a 32-bit stride assert in broadcasts (#32854, Inkling past about 87K tokens), concat on tensors taller than 65,535 rows (#33006), softmax on cards with more than 256 compute units (#32897, the 5070 Ti has 70, so same numbers there), the delta-net op refused for odd strides so it falls back instead of being wrong (#32660, Qwen 3.5 / 3.6). Engine: a saved chat that can't be restored on the card returns an error instead of stopping (#30318), the grammar's integer overflow (#32551), a grammar trigger of a bad type refused instead of aborting (#31478), safer GGUF reading of bad files (#32641), no `PATH_MAX` limit on paths (#32557), Qwen3-Next's output projection scale (#32393, only for files that have one). Templates and server: JSON schemas with `true` (#32908), four missing template features (#32352), empty stop strings ignored instead of stopping at once (#32093), a connection kept working after a streamed reply (#30492), Ctrl+Break on Windows shuts the server down cleanly (#32080). Vulkan: DIAG/TRI on FP16-storage cards (#32379), NVIDIA FP32 flash attention shared memory (#32244).
- **Words:** upstream code, on by default. Lossless: numbers change only where the old code crashed, asserted or was wrong. Bob's prompts are byte-identical (tests/tool-call-parsers.mjs).
- **Upstream files:** `ggml/src/ggml-cuda/` (binbcast.cu, concat.cu, ggml-cuda.cu, mmf.cuh, mmvf.cu, softmax.cu), `ggml/src/ggml-vulkan/` (ggml-vulkan.cpp, diag.comp, tri.comp), `ggml/src/gguf.cpp`, `common/jinja/`, `common/json-schema.cpp`, `common/sampling.cpp`, `src/llama-context.cpp`, `src/llama-grammar.cpp`, `src/llama-mmap.{h,cpp}`, `src/llama-model-loader.cpp`, `src/llama-quant.cpp`, `src/models/qwen3next.cpp`, `tools/server/` (server.cpp, server-context.cpp, server-http.cpp, server-schema.cpp), `scripts/moe-cache-tune.py`, tests.
- **Re-check on rebase:** drop the whole patch once the base contains these commits (all on upstream master by b12779).
- **Tests:** see 0127.

### 0127-upstream-speed-2: lossless speed-ups from newer upstream llama.cpp (to b12779)
- **Why:** faster tool steps (the grammar and the template run on every step), and processor and FP4 speed, without changing words.
- **How:** upstream commits, oldest first: 108f73a (#29557), 4f2187e (#32023), ff6b8d1 (#32514), 660be55 (#30846), d3c257a (#32378), 6fb4283 (#32875). All applied cleanly over 0126.
- **What each does:** the grammar is left-factored, so the many alternatives of a tool-call grammar share their start and are checked once (#29557; the same strings are accepted). Template rendering allocates and looks up less (#32023; the same text). Large GET_ROWS (word tables) use every processor thread (#32514). The processor's matrix product writes its results in a better order (#30846; mostly the two-row ARM kernels, the same sums). Processor threads stop spinning while another backend finishes the graph, in builds without OpenMP (#32378). CUDA unpacks NVFP4 8 blocks per thread block, like the K-quants (#32875; FP4 brains on Blackwell).
- **Words:** upstream code, on by default. Lossless: the same sums in the same order, only the layout or the speed changes. Checked here on tiny brains (see Tests).
- **Upstream files:** `src/llama-grammar.{h,cpp}`, `common/jinja/` (runtime, string, value), `ggml/src/ggml-cpu/ggml-cpu.{c,cpp}`, `src/llama-context.cpp`, `ggml/src/ggml-cuda/convert.cu`, tests.
- **Re-check on rebase:** drop with 0126.
- **Tests (0126 + 0127):** `engine/tests/upstream-picks-2.py <new tree> <old tree>` (Nov 26, cloud, processor, against the same tree without 0126 and 0127): upstream's own unit tests that the picks touch (templates, JSON schemas, grammars, chat parsers, GGUF, saved chats on a plain and a recurrent brain, the server parts) all pass; tiny made-up brains of 8 families (qwen35moe, qwen35, qwen3next, qwen4exp, qwen3moe, qwen3, llama, gemma3) give the same perplexity, KLD 0 with the same top token everywhere, and the same greedy words on 1 and 4 threads (qwen3next's perplexity moves in the 7th digit only because #32393 now applies its ssm_out scale); llama-server with three tools offered (whole grammar on) gives the same prompt, words and calls with thinking on, off, tools required and no tools. 64 of 64. `tool-call-parsers.mjs` 128 of 128 with Bob's prompts byte-identical; `prompt-cache.py` all pass. The changed CUDA files (binbcast, concat, convert, ggml-cuda, mmf and its instances, mmvf, softmax) compile for the 5070 Ti (sm_120, CUDA 13.5); ggml-vulkan builds with its shaders. Speed and words on a real card or the the handheld: unproven in our lab, as we have yet to test.

### 0140-power-throttling-off: Windows doesn't slow the engine (after PolyStrata)
- **Environment key (off unless set):** `LLAMA_POWER_THROTTLING_OFF=1`. Nov 27: off by default and not in Turbo until a test shows a gain. Bob sets it only from Engine tuning.
- **Upstream files:** `tools/server/server.cpp` (`llama_power_throttling_off()`, called before `llama_backend_init()`).
- **Hook:** `SetProcessInformation(ProcessPowerThrottling)` with EXECUTION_SPEED (and IGNORE_TIMER_RESOLUTION where the SDK has it) in ControlMask and nothing in StateMask. Upstream's `ggml_thread_apply_priority` already does the thread-level form for ggml's processor workers, and only those.
- **Why:** PolyStrata (VecSzn/PolyStrata, MIT, read Nov 27 2026) measured its laptop writing 39 tokens/s through its server and 57-62 with the engine out of power throttling. Their engine is their own, so our gain is not theirs. No code was copied.
- **Re-check on rebase:** where `llama_server()` starts up.
- **Tests:** none can run here (Windows only). The file compiles with MinGW (`-D_WIN32_WINNT=0x0A00`), and a small program with the same call links. Linux and Mac builds are unchanged.

### 0141-page-warm: the brain file's pages read once after load (after PolyStrata)
- **Environment key (off unless set):** `LLAMA_PAGE_WARM=1`. Off by default until a test shows a gain, as 0140. `LLAMA_PAGE_WARM_TEST_AVAIL_MIB` (tests only) pretends free RAM.
- **Upstream files:** `src/llama-model.cpp` (`load_tensors`, after `load_all_data`; a holder in `llama_model::impl`, after `mappings`, so it is destroyed first), new `src/llama-page-warm.{h,cpp}`, `src/CMakeLists.txt`.
- **Hook:** tensors whose buffer is host and whose data lies inside a mapping, except lazy ones, go to a helper thread that reads one byte a 4 KiB page. It checks a stop flag every 64 MiB.
- **Why:** PolyStrata measured an expert's first use after a load costing about twice as much until its pages were mapped (their GLM: 21 ms a token against 11), and first answers 97-106 against 121-125 tokens/s on Qwen3.6 held to 8 GB. Windows' `PrefetchVirtualMemory` reads the file into the standby list but doesn't map it into the process. Linux's MAP_POPULATE does, unless lazy ranges are present.
- **Re-check on rebase:** the mapping loop in `load_tensors`, and `lazy.has()`.
- **Tests:** `engine/tests/page-warm.py` (processor and stand-in card): off by default, on with the key with the same words, more read with experts on the processor than with all on the card, NOT USED with too little free RAM, the drive tier and `--load-mode none`, and no crash when stopped right after load. 8 of 8. Speed on the test PC: unproven in our lab, as we have yet to test.

### 0150-output-bands: the output head in bands (bits by word)
- **Why:** an error in a common word's row of the output head costs far more drift than the same error in a rare word's row. NariQ (Nari Labs, Nov 2026) splits the head into 16 bands by likelihood, each its own width, and reports 12% less drift at 3.0 bits (unproven in our lab, as we have yet to test). GGUF gives one type per tensor, so the bands are separate tensors.
- **How:** `llama_model_base::create_tensor` (llama-model.cpp): when the brain's code asks for `output.weight` and the file has `output.band0.weight`, every `output.band<k>.weight` (k < 32, each {n_embd, rows}) and `output.band_pos` ({n_vocab}, F32) are created and band 0 is returned, so `model.output` is band 0 and tied-head fallbacks never fire. The bands must add up to the vocabulary and be n_embd wide, or loading stops with a message. `llm_graph_context::build_output_bands` (llama-graph.cpp): one `ggml_mul_mat` per band (the precision policy applied to each), a balanced tree of `ggml_concat` on dim 0, then `ggml_cast` of the positions to I32 and `ggml_get_rows` (one-word writing: on a reshaped column; more words: on the transposed logits, then transposed back). `build_lora_mm` calls it first (an output scale is applied after; adapters on the head are not applied to banded heads); `build_output_mm` replaces the plain `ggml_mul_mat(ctx0, model.output, cur)` in 15 brain files and the MTP head of deepseek4.
- **Words:** no change for files without bands (the same code path). With bands all of one type, the same odds and words as the plain file (each row's dot product is the same sum).
- **Upstream files:** `src/llama-model.{h,cpp}`, `src/llama-graph.{h,cpp}`, `src/models/` (bailingmoe3, deepseek2, deepseek32, deepseek4, deepseek41, dots3note, glm-dsa, glm5-next, hy-v4, kimi-k3, kimi-k31, kimi-linear, mistral-large4, xing4-0).
- **Re-check on rebase:** new brain files that call `ggml_mul_mat` on `model.output` directly need `build_output_mm` (grep for it); `create_tensor`'s signature.
- **Tests:** `engine/tests/output-bands.py <tree built with GGML_RPC=ON>` (Nov 27, cloud, processor and the RPC stand-in card, tiny made-up qwen3 with the 151,936-word qwen2 vocabulary): bands all q4_k give the same KLD, same-top and greedy words as the plain q4_k file (many words and one word at a time, processor and stand-in card), a mixed plan loads and answers, unband gives the plain drift back, wrong files are refused. On a real card: unproven in our lab, as we have yet to test.

### 0174-tool-lock: forced valid tool calls (`LLAMA_TOOL_LOCK=1`)
- **Why:** Bob's fault counts on the 35B showed two kinds of broken tool steps the engine can stop outright: a tool input that names a value its schema doesn't allow, and a tool call opened on a step that offers no tools (or says `tool_choice: "none"`), which nobody will run. Squeak approved it Nov 30 ("Do all 4", item 1).
- **Environment key (off unless set):** `LLAMA_TOOL_LOCK=1`, read once per process. No Bob setting yet; Bob's A/B kit sets it by hand.
- **How:** (1) `common/parsers/parsers.{h,cpp}` gain a raw-text rule limited to a list of strings; `qwen3-coder.cpp` uses it for an XML parameter whose schema has an `enum` or `const` of strings. (2) `oaicompat_chat_params_parse` (server-common.cpp) bans the opener tokens (`<tool_call>`, `<|tool_call>`, `<|tool_call_start|>`, `[TOOL_CALLS]`, `<|python_tag|>`, DeepSeek's and Kimi's openers) with `logit_bias` false, only when the opener is one control or user-defined token of the loaded vocab; the request's own `logit_bias` (array or object) is kept.
- **Words:** with the switch off, nothing changes (test-tool-lock 9 of 9). With it on, only the cases above change.
- **Upstream files:** `common/parsers/parsers.{h,cpp}`, `common/parsers/qwen3-coder.cpp`, `tools/server/server-common.cpp`, `tests/CMakeLists.txt`.
- **Re-check on rebase:** the Qwen XML parameter rule in `qwen3-coder.cpp`, and where `oaicompat_chat_params_parse` erases `grammar_lazy`/`grammar_triggers` (the ban goes just before it).
- **Tests:** `test-tool-lock models/templates/Qwen3.5-4B.jinja lamplight/tests/vocab-qwen35-toolcall.gguf` (llama.cpp's own Qwen 3.5 test vocab with `<tool_call>` restored at id 151657). Nov 30, cloud, on lamplight-next 3cb77a43: 9 of 9 with the switch unset, 14 of 14 with `LLAMA_TOOL_LOCK=1`; upstream `test-chat` passes both ways. Not yet run on a real brain.

### 0200-load-stream: card weights read past the mapping (`LLAMA_LOAD_STREAM=1`)
- **Why:** less RAM during and after a load. On Windows `llama_mmap::unmap_fragment` is a no-op, so every card weight read through the view at load stays mapped; with mmap off the buffered reads fill the file cache with a second copy. Ported from ik_llama.cpp #3056 (O_DIRECT for big RAM tensors) and the device-tensor streaming in the same loader.
- **How:** `src/llama-load-stream.{h,cpp}` (new): the switches, `llama_host_mem_now()` and `llama_load_mem_report(stage)`. `llama_model_loader::init_mappings` adds the ranges of tensors in non-host contexts of `ctx_map` to the ranges the mapping leaves out of its prefetch. `load_all_data`: a second `llama_file` per file opened with direct I/O (`file_paths`, 0030); in the `from_mapping` branch a tensor that is not given the mapping's memory (`tensor_set` path) is read from it instead (host: straight into `data`; else 64 MiB pieces through `ggml_backend_tensor_set` with an offset); in the no-mmap host branch, tensors >= 8 MiB. `posix_fadvise(DONTNEED)` after a buffered fallback on Linux. Stage reports in `llama-model.cpp` (`load_tensors`) and `llama_init_from_model`.
- **Words:** the same bytes; off, nothing changes. `--check-tensors` keeps the old path.
- **Upstream files:** `src/llama-model-loader.cpp`, `src/llama-model.cpp`, `src/llama-context.cpp`, `src/CMakeLists.txt`.
- **Re-check on rebase:** the `from_mapping` / host / async-upload branches of `load_all_data` and `init_mappings`' prefetch ranges (`llama_mmap` lazy ranges).
- **Tests:** `lamplight/tests/load-stream.py <tree built with GGML_RPC=ON>` (Dec 2, cloud, processor + ggml-rpc-server stand-in card): all pass.

### 0201-ram-trim: mapped weight pages given back live (POST /context `trim_ram`)
- **Why:** the conductor's memory ladder (never kill llama-server, shed memory live) needs a step that frees RAM without touching the words. Idea from PolyStrata 6aab3e6a (host RAM shrunk live, bounded pinned pool).
- **How:** `llama_model_trim_ram(model, experts_only)` (llama-model.cpp, a friend of `llama_model` for `pimpl->mappings` / `mlock_mmaps`): every host tensor whose data lies inside a mapping (`_exps` only, or all) goes to `llama_trim_pages` (llama-load-stream.cpp). Server: `SERVER_TASK_TYPE_CONTEXT` handles `trim_ram` first; alone it answers at once. Warm tier: `llama_expert_tiers_pin_warm` caps its budget at free RAM minus `LLAMA_EXPERT_WARM_HEADROOM_MIB`; `llama_expert_tiers_warm_pinned()` tells the trim to stay away on Windows.
- **New API:** `llama_model_trim_ram`, `llama_host_ram_mib`, struct `llama_ram_trim`.
- **Words:** unchanged (pages come back from the file). Speed of the first words after a trim: unproven in our lab, as we have yet to test.
- **Upstream files:** `include/llama.h`, `src/llama-model.{h,cpp}`, `src/llama-expert-tiers.{h,cpp}`, `tools/server/server-context.cpp`.
- **Tests:** `lamplight/tests/load-stream.py` (the trim and warm checks).
### 0192-qwen4-dense-prep: a dense qwen4exp block and `LLAMA_QWEN4_NORM_TOPK=0`
- **Why:** Qwen 4 is due; the leak names a 27B dense brain with qwen4exp's hyper-connections, QSA and n-gram tables. Our qwen4exp was MoE-only and divided by zero loading a file with no experts.
- **How:** `load_arch_tensors` loads `ffn_gate`/`ffn_up`/`ffn_down` (`{n_embd, n_ff}`) when `n_expert == 0`; `build_layer_ffn` runs `build_ffn` (SiLU, parallel gate) when a layer has no router. `load_arch_hparams` sets `hparams.expert_weights_norm` from `LLAMA_QWEN4_NORM_TOPK` (default on, as before) and `build_moe_ffn` reads it. gguf-py: `FFN_GATE`, `FFN_UP`, `FFN_DOWN` in qwen4exp's tensor list.
- **Words:** no change for MoE files unless `LLAMA_QWEN4_NORM_TOPK=0`.
- **Upstream files:** `src/models/qwen4exp.cpp`, `gguf-py/gguf/constants.py`.
- **Re-check on rebase:** when upstream adds a Qwen 4 arch, compare its dense block and router norm and drop ours if it matches.
- **Tests:** `lamplight/tests/qwen4-prep.py` (tiny dense brain made from the MoE one).

### 0193-reserve-at-load: graph reservations made at server start (`LLAMA_RESERVE_AT_LOAD=1`)
- **Off unless `LLAMA_RESERVE_AT_LOAD=1`.** From Avalon (freriadoc/Avalon) 525aff21.
- **What:** the compute-graph reservation a later setting asks for (backend sampler, MTP nextn outputs) is made at the end of the server's start for the brain and the draft, not inside the first request. New `llama_reserve_pending()` in `llama-ext.h`.
- **Words:** same buffers, made earlier; no change.
- **Upstream files:** `src/llama-context.cpp`, `src/llama-ext.h`, `tools/server/server-context.cpp`.
- **Re-check on rebase:** where upstream's server reserves graphs after load.
- **Tests:** see PATCHES.md. Card gain: unproven in our lab, as we have yet to test.

### 0191-ple-gate-first: the n-gram gate queued first (`LLAMA_PLE_GATE_FIRST=1`, Avalon 64d4edd3)
- **Why:** the graph walk placed the broadcast of the n-gram value before the gate that scales it, so it lived through the key and query; Avalon saw 43 MiB less compute buffer at 32K tokens.
- **How:** `build_ple` expands `gate` into the graph before the `ggml_repeat_4d` of the value when the key is set.
- **Words:** the same (node order only).
- **Upstream files:** `src/models/qwen4exp.cpp`.
- **Tests:** `lamplight/tests/qwen4-prep.py`.

### 0190-ple-conv-matmul: qwen4exp's n-gram conv as one matrix product (upstream #33380)
- **Why:** the old graph made a shifted copy, a weight column and a multiply-add per kernel tap; upstream folds the sequence into the channel axis so im2col writes the layout the batched product needs.
- **How:** `src/models/qwen4exp.cpp` `build_ple` (im2col + `ggml_mul_mat`, no `ggml_cont` after the silu), `load_arch_tensors` (`ple_conv1d` as `{kern, 1, hc_dim}` with `TENSOR_ALLOW_RESHAPE`), `src/llama-arch.cpp` (`LLM_TENSOR_PLE_CONV1D` buffer op `GGML_OP_MUL_MAT`). Lamplight's own part: a non-F32 kernel is cast to F32 before the product (`LLAMA_PLE_CONV_F32=0` skips the cast, as upstream).
- **Words:** the same as before 0190 (tiny brain, max KLD 1e-6).
- **Upstream files:** `src/models/qwen4exp.cpp`, `src/llama-arch.cpp`.
- **Re-check on rebase:** drop the upstream part when the base has #33380; keep the cast.
- **Tests:** `lamplight/tests/qwen4-prep.py <new bin> [<old bin>]` (Dec 2, cloud, processor).

### 0197-alloc-plan: the compute buffer placed offline (`GGML_ALLOC_PLAN=1`)
- **Why:** the allocator's walk (above, "How the allocator places a graph") places each tensor when it is born, best fit, without knowing what comes later, so holes open and the compute buffer ends above the most bytes ever live at once. Avalon measured qwen4exp's prompt graph at 3 075 MiB for 2 666 live (AMD card). Item 15 of the Dec 2 upstream shortlist.
- **Source:** Avalon (freriadoc/Avalon, MIT) 98bc077b, c10afc10, the ggml-alloc part of 05bd0648, c1d215a3, 25d85151 and 07b22954. `ggml/src/ggml-alloc-plan.h` is theirs as of 07b22954 (two unused helpers made `static inline`). Left out: their compute buffers borrowed from the MoE cache, the sealing of pipeline copies' chunks, the dump for their bench, and everything in those commits that needs their own AMD kernels (FP16 MoE block, hyper-connection mix, gated delta net cache, the elided and half-size tensors, the FP16 down rows). Lamplight has none of those kernels, so those savings do not exist here; the FP16 down rows would also be lossy.
- **Environment keys (off unless set):** `GGML_ALLOC_PLAN=1`. `GGML_ALLOC_PLAN_LOG=1` prints one line per allocator and plan (walk, plan, live maximum, time, kept or not).
- **How:** `ggml_gallocr_reserve_n_impl` records each block the walk makes (size, birth, death; in-place children share their parent's block), with a node's freed blocks ending after the next node's output is placed, so a fused kernel never has its output over its inputs. `ggml_gallocr_plan` then places each allocator's blocks with `ggml_alloc_plan_ex` (several orders: largest first, size weighted by life, size cubed, plus a local search) and keeps the result only when smaller than the walk's; the tensors' addresses and the chunk sizes are rewritten before `node_allocs` are filled. The last 8 plans are kept: a graph of the same topology with blocks no larger takes the smallest that fits; one with larger blocks (the next prompt batch) is placed in one pass in the kept order. Off, the walk runs exactly as before (nothing is recorded).
- **Words:** the same: only where tensors sit changes. CUDA's fusions check memory ranges (`ggml_cuda_check_fusion_memory_ranges`), so a placement that put a fused output over an input would lose the fusion, not the words.
- **Upstream files:** `ggml/src/ggml-alloc.c`, `ggml/src/ggml-alloc-plan.h` (new). Every backend: the allocator is backend-neutral (CPU, CUDA, Vulkan, Metal, RPC).
- **Re-check on rebase:** `ggml_gallocr_allocate_node`'s in-place reuse (the block follows the parent), `ggml_gallocr_free_node`, and the walk loop in `ggml_gallocr_alloc_graph_impl`.
- **Tests:** `lamplight/tests/alloc-plan-check.c` (1 000 random block sets, also under ASan + UBSan: no overlap, inside chunks, never under the live maximum, the kept order places again no worse; one-chunk sets 1.4 % above the live maximum against 14.6 % for place-on-arrival). `lamplight/tests/alloc-plan.py <tree built with GGML_RPC=ON>` (Dec 2, cloud, processor and stand-in card, tiny made-up llama dense and MoE, qwen35moe, qwen4exp, inkling2, deepseek2, gemma3, steps 512 and 2048, 2 slots, experts in RAM): all pass, same words and odds, no buffer larger; the tiny brains save 0 to 11 % (most 0), their graphs are too small to show the gain. Not yet run on a real card or a real brain.
### 0210-moe-cache-loop-tick-once: a looped layer's experts age once a word (`LLAMA_MOE_CACHE_LOOP_TICK_ONCE=1`)
- **Why:** ik_llama.cpp #3015 shares cache entries across loop visits (0091 already does) and moves the clock only on the owner's visit; 0091 moved it on every pass.
- **How:** `moe_cache_lru::plan` adds the step's tokens to `clock[P(il)]` only when `P(il) == il` with the key; one log line at load when a group has looped layers.
- **Words:** no change (the cache only moves weights).
- **Upstream files:** `src/llama-moe-cache.cpp`.
- **Tests:** `lamplight/tests/inkling-upstream-ports.py` (Dec 3, cloud, looped tiny brains, stand-in card, cache 3 MiB, CPU share 0.5): same words and odds, log line only with the key.

### 0209-inkling2-dflash2: DFlash2 drafts for Inkling 2 Mini
- **Why:** upstream #33073 lets a DFlash2 draft trained on Inkling 2 Mini convert and run.
- **How:** `conversion/qwen.py` `DFlashModel` (target detection, unpadded vocab, visit-counted target layers, `embed_norm` as `token_embd_norm`, `selector_softcap_mode`), `gguf-py` key `selector_softcap_after_correction`; `src/models/dflash.cpp` loads `token_embd_norm` (optional), norms the borrowed embeddings with it (not for 0092's DSpark block), and softcaps the selector scores after the correction when the key says so.
- **Words:** no change for any other draft. Lossless (the target checks every guess).
- **Upstream files:** `conversion/qwen.py`, `gguf-py/gguf/{constants.py,gguf_writer.py}`, `src/llama-arch.{h,cpp}`, `src/llama-hparams.h`, `src/models/dflash.cpp`.
- **Re-check on rebase:** drop when the base has #33073 (our dflash.cpp holds DFlash2 in one file; upstream's is `dflash2.cpp`).
- **Tests:** builds; no Inkling DFlash2 draft converted here yet: unproven in our lab, as we have yet to test.

### 0208-inkling2-cuda-fuse: upstream's CUDA fused chains for Inkling 2 (`GGML_CUDA_INKLING_FUSE=1`)
- **Why:** Inkling 2 Mini's graph is many small steps (short convs, depth mixes, loop controllers, clips); upstream fuses five chains into single kernels (#33060).
- **Switch (off unless set):** `GGML_CUDA_INKLING_FUSE=1`, read once in ggml-cuda and once in libllama. On, the Inkling graph uses upstream's shapes (0090's graph plus #32940, #32855, #32948) and 0111's fused controllers stand down, so the kernels match.
- **How:** `ggml/src/ggml-cuda/inkling2.{cu,cuh}` (new, upstream's), `l2_clip` in `norm.{cu,cuh}`, the matchers (`ggml_cuda_try_fuse_inkling2` and its five tries, from upstream's `fusion.cu` with #33504) placed before `ggml_cuda_try_fuse` in `ggml-cuda.cu` and called first there when the key is set. `graph::clip/mix/control` and `mixed_row` in `src/models/inkling2.cpp` give the upstream shapes; the loop graph skips 0111 with them.
- **Words:** same math; on the processor the same words as the 0090 graph and log-odds within 1e-5. The CUDA kernels: unproven in our lab, as we have yet to test.
- **Upstream files:** `ggml/src/ggml-cuda/{ggml-cuda.cu,norm.cu,norm.cuh}`, `src/models/{inkling2.cpp,inkling2-loop.cpp,models.h}`, `tests/test-backend-ops.cpp`.
- **Re-check on rebase:** when the base has upstream's `fusion.cu` (#33087), move the matchers there and drop ours; when it has #32940/#32855/#32948, the shapes become the default graph and 0111 needs a fresh look.
- **Tests:** `lamplight/tests/inkling-upstream-ports.py` (processor shapes, Dec 3: all pass); on a card, `test-backend-ops -o SHORT_CONV` etc. (upstream's cases, ported). Compiled with nvcc 13.0 for sm_120 here (device and host parse), not run.

### 0207-inkling2-graph-order: Inkling 2's graph in upstream's order (on, lossless)
- **Why:** upstream llama.cpp #33060 orders the conv steps so a backend can fuse them (0208); #33186 builds tau after the embeddings.
- **How:** `convolve()` expands the taps input first and its scaled result right after the state store; `build_layer` expands the residual adds after the convolutions; `build_inputs` builds tau after the embeddings and expands it there.
- **Words:** the same, bit for bit (tiny plain and looped brains, processor, stand-in card, MoE cache, step of 8).
- **Upstream files:** `src/models/inkling2.cpp`.
- **Re-check on rebase:** drop when the base has #33060 and #33186.
- **Tests:** `lamplight/tests/inkling-upstream-ports.py <tree built> <tree without the patch, built>` (Dec 3, cloud, processor + RPC stand-in card): all pass.

### 0185-moe-cache-picks-elsewhere: the MoE cache when the experts are picked on another card (on)
- **Why:** upstream #33133 (ik_llama.cpp #3030 is the same bug). A looped brain split by layers over cards picks a later pass's experts on another card than its layer's MoE cache; the lookup's `src[1]` is then the scheduler's copy of the 1D picks, not the `ggml_reshape_1d` from `build_moe_cache_slots`, and `copy_slots` asserted `sel->op == GGML_OP_RESHAPE` and read `sel->src[0]->ne`.
- **How:** `layer::n_used` (mutable) is set by `get_slot_map(il, n_tokens, n_expert_used, ...)`, which `build_moe_cache_slots` calls for every graph. `copy_slots` and `ip_copy` take `n_used` from it and the word count from `ggml_nelements(sel)/n_used` (`n_sel_tok`), in the 5 places that read `sel->src[0]` (long-read switch 0069, look-ahead 0041/0106, learner 0031, plan).
- **Words:** no change.
- **Upstream files:** `src/llama-moe-cache.cpp` only (Lamplight's own file; upstream's copy is much smaller).
- **Re-check on rebase:** a new reader of the lookup's `sel` shape in `llama-moe-cache.cpp` (grep `src[0]->ne`).
- **Tests:** `lamplight/tests/moe-loops-split.py` (Dec 2, cloud, processor + two RPC stand-in cards, `-sm layer -ts 1,1`, the tiny looped inkling2, also with the routers on the processor `-ot ffn_gate_inp=CPU`): every cache case matches the split's words and odds without the cache. These layouts do not reach upstream's crash in our tree (the old code passes too), so the fix itself is unproven in our lab, as we have yet to test a layout that copies the picks. `moe-loops.py`, `loop-copy-per-pass.py`, `moe-cache-fill.py`, `moe-cpu-read.py` pass.
- **Found:** with a layer split, 0091 caches a loop slot only on its physical layer's card; loop slots placed on another card get no cache (`MoE cache budget is too small for N layers`, the group has no host experts of its own). Only matters with two or more cards.

### 0186-rs-in-place: recurrent states read from the cache (on; `LLAMA_RS_IN_PLACE=0` turns it off)
- **Why:** upstream #30139. `build_rs` gathered every state of the step with `ggml_get_rows` into a copy each step, even when each state already sat in its own cell.
- **How:** upstream's change as it is, plus the off key. `llama_memory_recurrent_context::get_rs_in_place()` (every cell of the step is its own source, no zeroed or extra states, no snapshots) and `get_rs_from_cache()` (no MTP snapshots, key not 0). `build_rs` then moves the gathered states into their cells (0 rows when already in place) and hands back a view of the cache; readers run before the store. 0130's replay inputs pass `gathered = true` (always a copy). RWKV 6/7 read the shift state before storing it. `can_reuse` of every recurrent input checks `rs_in_place`.
- **Rules for new brain code:** call `build_rs` once per state tensor per graph, and expand every reader before the store into the same state (see llama-graph.h). Raon (0100s) and the Inkling loop follow them: per-slot states, disjoint stores at channel offsets.
- **Words:** no change, bit for bit (test).
- **Upstream files:** `src/llama-graph.{h,cpp}`, `src/llama-memory-recurrent.{h,cpp}`, `src/models/delta-net-base.cpp`, `src/models/rwkv6.cpp`, `src/models/rwkv7.cpp`, `tests/llama-context/cases-rs.cpp`. Upstream's WebGPU part is left out (we ship no WebGPU).
- **Re-check on rebase:** drop this patch once the base has #30139; keep the `LLAMA_RS_IN_PLACE` key if wanted.
- **Tests:** Dec 2, cloud, processor: logits hashes of 22 tiny recurrent brains from `test-llama-archs -o` (2 chats, prompt steps 4 and 64, unified and not, `LLAMA_RS_REPLAY` on and off) equal `LLAMA_RS_IN_PLACE=0`; `test-llama-context` 13-18 pass on each, none fail; `replay-long.py --cpu-only`, `ctx-change-mtp.py`, `inkling-loop-fuse.py`, `live-guard.py` pass. Not yet run: a card (CUDA, Vulkan), real brains, speed.

### 0187-cuda-fa-vec-kv-rows: the vec FA kernel reads K/V through kv_rows (`GGML_CUDA_FA_VEC_ROWS=1`)
- **Why:** upstream #32520. With `kv_rows` (unified chat memory, parallel slots) CUDA took only the MMA kernel, which converts the whole non-F16 cache to F16 every call.
- **How:** `flash_attn_ext_vec` gets a `use_kv_rows` template flag (default false): K/V rows are `rows[k]` of the sequence's list (negative = padding, row 0), no pointer stepping. `ggml_cuda_flash_attn_ext_vec_case_impl` picks it when `dst->src[5]` is set, for one column without softcap. `ggml_cuda_get_best_fattn_kernel_any` takes the vec kernel for kv_rows when the key is set, n_kv % FATTN_KQ_STRIDE == 0, K/V not both F16, neither F32, one query per slice, no softcap, and the pair's vec kernel is compiled. Upstream reached this through its indexed-bias vec kernel (#33063) and the bias API cleanup (#33178); we have neither, so only the kv_rows read is ported, on our `nb11/nb21` names.
- **Words:** off, no change. On, the vec kernel's sums (Q in q8_1 for quantized K): words can change.
- **Upstream files:** `ggml/src/ggml-cuda/fattn-vec.cuh`, `ggml/src/ggml-cuda/fattn.cu`, `tests/test-backend-ops.cpp`.
- **Tests:** compiled with clang 18 for sm_86 and sm_89 (fattn.cu, vec q8_0 and q3_0 instances: 3 more kernels each). Not yet run on a card: `GGML_CUDA_FA_VEC_ROWS=1 test-backend-ops -o FLASH_ATTN_EXT -b CUDA0`.

### 0188-cuda-f16-rows: only the listed rows converted to F16 (on)
- **Why:** upstream #33427. The MMA kernel through `kv_rows` converted the whole q8_0 cache to F16 each call.
- **How:** upstream's change as it is: `dequantize_block_q8_0_f16<need_check, has_rows>` and `ggml_get_to_fp16_rows_cuda` (q8_0 only) in `convert.cu/.cuh`; `launch_fattn` uses it for K and V when `kv_rows` is set and the layout is plain rows, else the full conversion (also when that needs fewer blocks).
- **Words:** no change (the same values for the rows read).
- **Upstream files:** `ggml/src/ggml-cuda/convert.{cu,cuh}`, `ggml/src/ggml-cuda/fattn-common.cuh`, `tests/test-backend-ops.cpp`.
- **Tests:** compiled with clang 18 (convert.cu, fattn.cu). Not yet run on a card.

### 0175-live-guard: GUPPI's live part in the engine (`LLAMA_LIVE_GUARD=1`)
- **Why:** Bob's GUPPI read nvidia-smi before replies and stepped the reading step down when the card was slowed for heat or power, and stepped back a step change that left the card under 512 MiB free (`app/src/guppi-heat.js`, `conductor.js` `stepBack`). Moving it into the engine works per decode, needs no nvidia-smi process, and leaves less to port when Bob moves to Rust. The owner approved it Dec 1. GUPPI's calibration (cool-downs, trial loads, choosing settings) stays in Bob.
- **Environment keys (off unless set):** `LLAMA_LIVE_GUARD=1`. Tuning: `LLAMA_LIVE_GUARD_CHAT_STEP` (default: the first context's `n_ubatch`), `LLAMA_LIVE_GUARD_MARGIN_MIB` (512), `LLAMA_LIVE_GUARD_SPILL_MIB` (512), `LLAMA_LIVE_GUARD_EVERY_MS` (10000), `LLAMA_LIVE_GUARD_CLEAR_MS` (60000). Tests: `LLAMA_LIVE_GUARD_TEST_THROTTLE=<file>` (hex mask), `LLAMA_LIVE_GUARD_TEST_FREE=<file>` (MiB).
- **How:** `src/llama-live-guard.{h,cpp}` (new). `llama_context::guard()` makes it at first use from the context's GPU/iGPU backends. `llama_context::decode` passes `n_ub_use` (after 0064's equal parts) through `llama_live_guard::step()`, which returns the same or a smaller step; the compute buffers were reserved for the full step, so a smaller one always fits. NVML: `nvml.dll` / `libnvidia-ml.so.1` with `dlopen`/`LoadLibrary`, cards matched by the backend's PCI bus id (`ggml_backend_dev_props.device_id`), else every NVIDIA card. Spill: DXGI `QueryVideoMemoryInfo(NON_LOCAL)` over adapters with their own memory, this process only, against the figure when the guard started. Server: `SERVER_TASK_TYPE_CONTEXT` remembers `n_ub_old`; after a successful change to a bigger step (without `card_layers`) it reads `llama_live_guard_free_mib` and, under the margin, loads the old settings again with the brain kept. `live_guard_json()` puts the state in each final result's stats (`server_slot_stats::live_guard`).
- **New API:** `llama_live_guard_get`, `llama_live_guard_free_mib`, `llama_live_guard_margin_mib`, struct `llama_live_guard_state`.
- **Words:** off, nothing changes. On, the words of a server started at the step it read at (test).
- **Upstream files:** `include/llama.h`, `src/llama-context.{h,cpp}`, `src/CMakeLists.txt` (`${CMAKE_DL_LIBS}`), `tools/server/server-context.cpp`, `tools/server/server-common.{h,cpp}`.
- **Re-check on rebase:** the `memory->init_batch(*balloc, n_ub_use, ...)` loop in `decode`, and the POST /context task (0035/0171).
- **Tests:** `lamplight/tests/live-guard.py <tree built>` (Dec 1, cloud, processor, tiny made-up 4-layer llama, mock card): all pass: off says nothing; cool card full step and stock words; power cap alone changes nothing; driver thermal and power brake hold the chat step with the words of a server started there; clears after the clear spell; 300 MiB free caps at the chat step and holds; POST /context to a bigger step at the edge is undone, with room it stays; no reading changes nothing. Dec 2, ramp: free = 3000 - step MiB, 256 -> 4096 makes 512 then 2432 (the biggest step keeping 512 MiB, not a power of two) and never 4096; with room 512 then 4096; a card with less than the first rung showed gets one correction (512, 3328 short, 2944 kept); no room for the first rung goes back to the old step; a doubling is made at once. Windows: `llama-live-guard.cpp` compiles with MinGW g++ 13 (-Wall -Wextra, no warnings). Not yet run: real NVML, a real card's free memory, Windows spill, Vulkan.

### 0212-rpc-typed-requests, 0213-rpc-one-request-context, 0214-rpc-supports-op: upstream card-sharing fixes
- **Why:** upstream's RPC hardening (#32651, #32896) and its supports-op question (#32532), ported Dec 2 from the b12932 survey (`bob-wip/upstream-b12932/shortlist.md`). Credit: Aman Gupta (#32651, #32896), Radoslav Gerganov with Kevin Hopper, ZihaoMu and Yonghye Kwon (#32532), all MIT.
- **Environment key:** `GGML_RPC_SUPPORTS_OP=1` on the borrowing side turns 0214's questions on (off unless set). 0212 and 0213 are always on; they change no message.
- **How:** 0212 replaces the per-command server code with `rpc_serve<CMD>()` and `rpc_check_region()`; `deserialize_tensor` keeps 0014's `bob_op_from_wire` and 0042's doorbell refusal in place of upstream's `op >= GGML_OP_COUNT`. 0213 adds `rpc_server::request_ctx()`. 0214: server `supports_op()` (always answers; HELLO flag `RPC_DISPATCHER_FLAGS_SUPPORTS_OP` = bit 7, clear of upstream's bits); client `serialize_supports_op()` (asked steps plus their direct sources as leaves), `rpc_supports_op_local()` (doorbell and steps without a wire number never asked), `ggml_backend_rpc_device_supports_op()` falls back to the old rules when the lender doesn't answer; `ggml_backend_dev_graph_preprocess` proc address, called in `llama_context::graph_reserve`.
- **Wire:** still protocol 9. `RPC_CMD_SUPPORTS_OP` sits after `COMM_FREE`, so `RPC_CMD_NONE`/`COUNT` move (local only). `ggml-rpc.h` keeps 10.0.0 (upstream went to 11).
- **Upstream files:** `ggml/src/ggml-rpc/ggml-rpc.cpp`, `ggml/include/ggml-backend.h`, `src/llama-context.cpp`.
- **Re-check on rebase:** drop all three once the base has #32651, #32896 and #32532, but keep the Lamplight parts: the wire-number check in `deserialize_tensor`, the HELLO flag gate and the shallow `serialize_supports_op` (upstream's `serialize_graph` aborts on a step with no wire number).
- **Tests:** Dec 2, cloud, processor lender and borrower, tiny made-up brains from `test-llama-archs -d 0.5 -s 7 -o` (llama dense and MoE, llama4 MoE, qwen35moe, gemma3): every layer on the lent card, 24 greedy words, same as alone with the key unset and set, against a new lender (asked) and a Lamplight 0175 lender (not asked); `lamplight/tests/rpc-any-version.sh` old/new all four pairings PASS on all five; upstream `test-rpc-unreachable` and `test-rpc-multi-server.sh` pass. The questions are all at load (count the same at 4 and 64 words). Not yet run on real cards or Wi-Fi.

### 0203-vulkan-upstream-fixes: three upstream Vulkan fixes (on)
- **How:** upstream commits 8d0323c85 (#33232), ba16f3f8c (#32876), 7d58ebd90 (#32957), applied over 0175. Hand merges: `test_roll` gains upstream's shape argument; the ADD_ID 70,000-token case is #33162's test line (its CUDA half is in the CUDA lane). #32957's `log1p` (needs #32655's `utils.glsl` helper) is left out, so `topk_moe.comp` keeps `log(1.0f + exp(val))`.
- **Upstream files:** `ggml/src/ggml-vulkan/{ggml-vulkan.cpp,ggml-vulkan-types.h,ggml-vulkan-push-constants.h}`, `vulkan-shaders/{add_id,roll,topk_moe}.comp`, `tests/test-backend-ops.cpp`.
- **Why it matters here:** our `build_moe_ffn` uses `ggml_scale_bias` (not a clamp) for DeepSeek-V4.1 and for brains with `expert_weights_norm_eps`, so before #32957 the Vulkan top-k MoE fusion never matched those graphs.
- **Re-check on rebase:** drop with a llama.cpp newer than Dec 2 2026 (all three are upstream). If #32655 comes in, take the `log1p` line back.

### 0204-vulkan-upstream-speed-2: three upstream Vulkan speed-ups (on)
- **How:** upstream commits 8f24c2288 (#32097), b7a59f3f5 (#32528), e5cd6e34b (#33197). Hand merges: the `soft_max_short` pipeline line in `ggml-vulkan-types.h`; #32097's test placed beside ours. Lamplight adds short-row cases for SOFT_MAX, SUM_ROWS and MEAN (upstream removed its own before merging).
- **Upstream files:** `ggml/src/ggml-vulkan/{ggml-vulkan.cpp,ggml-vulkan-types.h,ggml-vulkan-push-constants.h}`, `vulkan-shaders/{mul_mmq_cm1.comp,mul_mmq_cm1_funcs.glsl,soft_max_short.comp,sum_rows_short.comp,vulkan-shaders-gen.cpp}`.
- **Re-check on rebase:** drop with a llama.cpp newer than Dec 1 2026.

### 0205-vulkan-fa-qtok-fold: several query tokens in one flash-attention row tile (`GGML_VK_FA_QTOK_FOLD=1`)
- **How:** upstream commit 2f94007cc (#30190), hand merged: no indexed bias here, so `fa_bias_row` and the bias branches are left out and `GQA_TOK` is spec constant 16 (upstream 17, after `BiasBins`). The fold is skipped when `with_lse` (0135) is set, and its scalar re-tune passes our `force_scalar` (`with_lse`) argument. Upstream's `test_flash_attn_ext` `mask_padded` argument is added (we have no `mask_heads`, so it comes right after `q_head_padding`).
- **Key:** `GGML_VK_FA_QTOK_FOLD=1` turns it on; `GGML_VK_FA_QTOK_FOLD_DISABLE` (upstream's) still wins.
- **Upstream files:** `ggml/src/ggml-vulkan/{ggml-vulkan.cpp,ggml-vulkan-common.h,ggml-vulkan-types.h}`, `vulkan-shaders/{flash_attn.comp,flash_attn_base.glsl,flash_attn_cm1.comp,flash_attn_cm2.comp}`, `tests/test-backend-ops.cpp`.
- **Re-check on rebase:** with a llama.cpp newer than Nov 30 2026, drop it and keep only the default-off line (or turn it on if the card test shows a gain).

### 0171-context-change-live-dials: load-time settings changed live
- **Why:** GUPPI could switch the reading step, context, copy cache and KV type in place (~0.2 s), but placement, the picture reader, the guesser, flash attention and `-nkvo` were fixed at load; a placement change reloaded the whole brain (~15 s on the 35B). The owner asked for all of them live (Nov 27).
- **How:** server `context_change_more` (server-context.cpp) reads `flash_attn`, `kv_on_card`, `picture_reader`, `guesser` into the next params; `params_first` (the first load's params) is where the reader and guesser come back from. The MTP head stays loaded when the guesser is off (`load_mtp` kept), so `common_model_placement` doesn't change. `card_layers` is parsed before the old context goes, applied by `card_layers_apply` between `keep_model_for_next()` and `load_model(next)` on `common_kept_model()`, so no context is alive during a move. `llama_model::layer_place` (llama-model.cpp): host weights of `blk.<il>.` get one card buffer per layer (`live_bufs`), `ggml_backend_tensor_alloc` + `ggml_backend_tensor_set`; home = restore `buffer/data/extra` and free the card buffer; `dev_layer[il]` is switched so the new context puts that layer's KV and norm ops on the card. The MoE cache is per context and only caches layers whose experts are host weights, so moved layers drop out of it by themselves (unproven with the cache on a real card).
- **Words:** no change unless a body names the new keys. Moved layers give the odds of a server started with them on the card (stand-in card test).
- **Upstream files:** `tools/server/server-context.cpp`, `common/common.{h,cpp}`, `src/llama-model.{h,cpp}`, `include/llama.h`.
- **Re-check on rebase:** `load_model`'s mmproj block and `destroy()` (the reader must still be freed and loaded per context), `common_params_speculative` fields, `layer_dev`/`gpu_buft_list` in `llama_model::impl`, `ggml_backend_tensor_alloc` asserts.
- **Failed switch:** when the new context doesn't fit, the failed try still holds the brain; it is now kept (`keep_model_for_next`) and destroyed before the old settings load, and layers moved onto the card go home, so going back is a context change too. Before, the old settings loaded the brain a second time beside the first and the engine stopped (`failed to load the brain again after a context change`; the v2 canary on a 4090 held to 16 GB, flash attention off at step 2048 needed 4.5 GB more working memory).
- **Draft brain under the fit:** 0087 kept the fit only without a separate draft brain, so with one every switch fitted again, gave up at "overrides already set" and loaded the brain again (the v4 canary: guesser off reloaded the 35B). The fit is now kept with a draft brain too, with the draft's own fitted layer count, unless the fit gave the draft overrides of its own (those live in a copy).
- **Tests:** `lamplight/tests/live-dials.py <tree built with GGML_RPC=ON>` (Nov 27, cloud, processor + RPC stand-in card, tiny made-up 8-layer llama): 15 checks pass: layers in RAM listed, all moved with the brain kept and the odds of `-ngl 99`, home with no copy and the `-ngl 4` odds back, a bad layer moves nothing, 20 round trips, flash attention and `-nkvo` give the odds of servers started that way, guards refuse. Not yet run: a picture reader brain, an MTP or draft brain, the MoE cache, any real card.

### 0173-fold-system: system messages a template refuses, folded (`LLAMA_FOLD_SYSTEM=1|auto`)
- **Environment key (off unless set):** `LLAMA_FOLD_SYSTEM=1` folds always, `auto` only when the template refuses a later system message (checked once per template with a four-message probe), read per request.
- **Why:** Codex opens every Responses request with two developer messages; `map_developer_role_to_system` makes them system messages and Qwen 3.5's template raises "System message must be at the beginning". The harness comparison worked around it in its proxy (`fold_body`), Bob in its own foldSystem.
- **How:** `workaround::fold_system_messages` (common/chat.cpp) on `params.messages` in `common_chat_templates_apply_jinja`, right after the developer-to-system mapping: leading system messages joined with a blank line, later ones become `[System note] ...` added to the user turn before (or a new user turn). Not for templates without a system role (upstream's own workaround handles those).
- **Words:** no change unless the key is set; with `auto`, only for templates that would otherwise fail.
- **Upstream files:** `common/chat.cpp`, `tests/CMakeLists.txt` (+ `tests/test-fold-system.cpp`).
- **Re-check on rebase:** where upstream maps developer to system, and whether it learns to fold by itself.
- **Tests:** `tests/test-fold-system.cpp` 15 of 15 (Nov 30, cloud, processor build); a real llama-server with a tiny made-up brain on the Qwen 3.5 template: 500 without the key, 200 with auto, for Codex's opening on `/v1/responses` and a mid-chat system message on `/v1/chat/completions`. On a real brain: unproven in our lab, as we have yet to test.

### 0172-responses-tools: every tool a client can run, on /v1/responses (`LLAMA_RESPONSES_ALL_TOOLS=1`)
- **Environment key (off unless set):** `LLAMA_RESPONSES_ALL_TOOLS=1`, read per request. Off, the Responses route is stock (non-function tools skipped with a log line, their history items refused).
- **Why:** Codex sends its connected apps and helper agents as `namespace` tools (`{"type":"namespace","name":..,"tools":[functions]}`) and apply_patch as a `custom` tool; stock dropped them, so on Lamplight Codex lost those abilities without a word (found by the harness comparison, which had to put a flattening proxy in front).
- **How:** `server_chat_convert_responses_tools(tools, &map)` (server-chat.cpp) turns each kind into a Chat Completions function and records `name the model sees -> {kind, namespace, name}`. `server_chat_convert_responses_to_chatcmpl` converts the tools first, folds history `function_call` items that carry `namespace`, and takes `custom_tool_call` / `local_shell_call` (as calls) and their `*_output` items (as tool results); the map goes into the body under `__lamplight_resp_tools` (any client copy is erased first). `handle_completions_impl` copies it to `task_params::oaicompat_resp_tools` for Responses requests only; `send_partial_response` / `send_final_response` copy it to the results. `server_chat_resp_tool_call_item` builds every output tool item (the final list, the stream's `output_item.done` and `output_item.added`); `server_chat_resp_tool_streams_arguments` stops `function_call_arguments.delta` for custom and local_shell calls (`task_result_state::oai_resp_fc_name` remembers which call is open).
- **Words:** no change; only the tool list the model sees and the shape of the reply.
- **Upstream files:** `tools/server/server-chat.{h,cpp}`, `server-task.{h,cpp}`, `server-context.cpp`, `tests/CMakeLists.txt` (+ `tests/test-responses-tools.cpp`).
- **Re-check on rebase:** upstream's own Responses tool handling (if it learns `namespace` or `custom`, drop ours); the three output-item sites in server-task.cpp; that `oaicompat_chat_params_parse` still copies unknown body keys (the map rides that way).
- **Tests:** `tests/test-responses-tools.cpp` 38 of 38 (Nov 30, cloud, processor build): key off is stock; key on: Codex's request shape (two groups, a name clash, custom with a grammar, local_shell, web_search), every history item, every output shape. `lamplight/tests/responses-tools.py` with `responses-tools-brain.py` (tiny made-up brain on the Qwen vocabulary that always writes a call): grouped, custom and local_shell calls come back in the client's shape, plain and streamed, 6 of 6 with the key, 0 of 6 without. With Codex on a real brain: unproven in our lab, as we have yet to test.

### 0167-grammar-any-order: a tool's optional JSON fields in any order (`LLAMA_GRAMMAR_ANY_ORDER=1`)
- **Environment key (off unless set):** `LLAMA_GRAMMAR_ANY_ORDER=1`, read once per process. No Bob setting yet; Bob's A/B sets it by hand.
- **Upstream files:** `common/json-schema-to-grammar.cpp` only (`_build_object_rule`, and `<cstdlib>`).
- **Hook:** after the required fields (kept first, in their listed order), the optional ones become one rule `<name>-optional-kv` = any one optional field (and the additional-properties field `*`, when allowed), repeated with commas: `( "," space kv )*`, or `( kv ( "," space kv )* )?` when there are no required fields. Off, the old chain of `-rest` rules is built as before, so the grammar text is the same.
- **Why:** the old rule only lets optional fields come in schema order. A brain that writes a later field first can never write an earlier one, and the grammar then forces a wrong call (Bob's office_edit add_slide with `at` but no title, 6 of 6 runs on Qwen3.6 35B). Qwen3-coder's XML parser already takes optional inputs in any order (`zero_or_more(choice(optional))`); this does the same for JSON.
- **Words:** lossless. It only lets through calls the old grammar wrongly refused; a field may appear twice (the last wins in Bob's JSON reading).
- **Re-check on rebase:** `_build_object_rule`'s signature, and that `prop_kv_rule_names` still holds each field's `"key": value` rule.
- **Tests:** `lamplight/tests/grammar-any-order.sh <build>` 12 of 12 (Nov 29, cloud, processor build of lamplight-next): Bob's real office_edit `changes` schema, six calls, key off and on. Upstream's test-json-schema-to-grammar and test-grammar-integration pass with the key off. On a brain: unproven in our lab, as we have yet to test.

### 0151-loop-copy-per-pass: a looped brain's experts copied per pass, not kept for the whole loop
- **Why:** a fixed 4 GB of working memory on a small card (Nov 27). A 6 GB RTX 3060 laptop (Inkling 2 Mini Q2, every expert in RAM): with op offload the working memory was 4.1 to 7.4 GB at any step and chat memory (step 32 at 8K still 4124 MiB); with `--no-op-offload` it followed the step (32K at step 256: 1688 MiB) but read a 16K prompt at only about 41 t/s. The fixed part is op offload's weight copies. A long read (more than 32 tokens) copies each layer's weights in RAM to the card. The scheduler makes one copy per weight per card (`hv_tensor_copies`), and a looped brain's passes share their weights (`layers[il] = layers[layer_phys(il)]`, 0090), so the copy made for the first pass is the one every later pass reads, and the allocator keeps it until the last pass: the whole looped core's experts (12 layers on Inkling 2 Mini) in the working memory at once. And because later passes can pick other experts from that one copy, `sched_copy_experts` copied every expert of a looped brain, not just the picked ones (the upstream TODO, #32807, #32809).
- **Switch (off unless set):** `GGML_SCHED_WEIGHT_COPY_PER_SPLIT=1`. Bob sets it with "GUPPI fits his working memory to the card" on Lamplight 47 and newer. Not used with pipeline parallelism (more than one copy per card, says NOT USED) or without op offload.
- **How:** `ggml_backend_sched_split_graph` pass 5: a weight in host memory whose copy on this card was made for an earlier split gets a new copy for this split (`hv_copy_split`, 1 + the split that made the current copy). Each split keeps its own copies (`split->input_copies`), which the graph copy (allocated at the split's start) and `ggml_backend_sched_copy_input` use, so the allocator frees each copy after its split. `sched_copy_experts` (llama-context.cpp) no longer copies every expert for `LLM_ARCH_INKLING2_LOOP` with the switch on: each pass has its own copy and gets only its own picks.
- **Cost:** a looped layer's experts go up once per pass instead of once per step (only the picked ones; at a big step most are picked). That is the trade for the room: at Inkling's 6 GB card, a step that fits at all instead of one that spills or step 64.
- **Words:** no change (same words and odds as the processor alone in 5 setups, below).
- **Upstream files:** `ggml/src/ggml-backend.cpp`, `src/llama-context.cpp`.
- **Re-check on rebase:** pass 5's copy creation and `split->inputs` growth; every reader of a split input's copy (`tensor_copy(input, ...)` on a split input should go through `ggml_backend_sched_input_copy`); drop the llama-context part once upstream copies only each pass's experts.
- **Tests:** `lamplight/tests/loop-copy-per-pass.py` 24 of 24 (Nov 27, cloud, the stand-in card, the 8-layer tiny looped brain of moe-loops.py, layers 2 to 5 three times): the same words and odds with the switch off and on with experts in RAM, every layer in RAM, steps of 8 and 64 and with the MoE cache; the card's working memory at step 64 15.66 -> 3.66 MiB (the 12 MiB is the 4 looped layers' experts), at 512 43.01 -> 31.01 MiB, every layer in RAM 14.44 -> 3.44 MiB; a brain without a loop: the same words and the same working memory. moe-loops.py still all pass. A laptop (Nov 28, Windows, RTX 3060 Laptop 6 GB, Inkling 2 Mini UD-Q2_K_XL, 32K, Bob's flags, Lamplight 47 test build of this patch): the fit's plan with dense weights on the card and every expert in RAM, step 512: 7425 -> 3395 MiB of working memory (3381 with everything on the card), so step 256 fits (1695 MiB, 1.37 GB of the card still free while reading). An ~9.5K-token read and 300 written at step 256: switch on 125 t/s read, 14.9 t/s write, 49 layers on the card; `--no-op-offload` 42 / 14.2; stock (spills, 0 layers on the card, 96 MiB free) 111 / 5.5. The switch's words were the same as stock's. Other looped brains and cards: unproven in our lab, as we have yet to test.

### 0135-vulkan-lamplight: Lamplight's own features on Vulkan cards
- **Keys:** none of its own. It makes the CUDA features work on Vulkan under their own switches: `LLAMA_RS_REPLAY=1` (0130), `-ctk/-ctv q3_0` and `q2_kv` (0038, 0046), `LLAMA_KV_TIERS` (0039, 0045) and `LLAMA_KV_SINK` (0122).
- **Upstream files:** `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (pipelines, `ggml_vk_get_cpy_pipeline`, `ggml_vk_flash_attn`, `get_fa_tuning_params`, `supports_op`), `ggml-vulkan-common.h`, `ggml-vulkan-types.h`, and shaders: `ggml_type_ids.glsl`, `types.glsl`, `dequant_funcs.glsl`, `copy_to_quant.comp`, `copy_from_quant.comp`, `fa_types.glsl`, `flash_attn_dequant.glsl`, `flash_attn_base.glsl`, `flash_attn.comp`, `flash_attn_split_k_reduce.comp`, `vulkan-shaders-gen.cpp`. One line of `ggml/src/ggml-backend.cpp` (0045's door lets "Vulkan" through for the log-sum-exp). `tests/test-backend-ops.cpp`.
- **Hook:**
  - *q3_0 / q2_kv:* block structs and type ids 44/45 in the shaders; dequantize, dequantize4 and get_dm like q4_0's; writers in `copy_to_quant.comp` that mirror `quantize_row_q3_0_ref` and `quantize_row_q2_kv_ref` (the 2-bit one tries the four divisors with every step rounded on its own, exact division and a bit-level float-to-half rounding, because drivers may fold `float(float16_t(x))`); get_rows, cpy both ways and set_rows pipelines; flash attention reads them through `FA_DEQUANT4_Q3_0` / `FA_DEQUANT4_Q2_KV`, scalar or coopmat1 only (coopmat2 has no reader for them, so `get_fa_tuning_params` steps down).
  - *log-sum-exp:* `ggml_flash_attn_ext_has_lse(dst)` sets bit 25 of the mask word (`LSE_ENABLE_BIT`). `flash_attn.comp` writes `max(M, sink) + log(L)` after the output, at `HSV*ne1*ne2*neq3 + head + ne1*(row + ne2*seq)`; with split-k the reduce shader writes it instead (bit 1 of its sinks word). Sparse, Xe and coopmat2 paths are skipped when it is asked for (`force_scalar`).
  - *quantized to f16:* `copy_from_quant.comp` built a second time with `D_TYPE float16_t` (`pipeline_cpy_quant_f16`).
  - *Release:* `brain-engine.yml` builds `ggml-vulkan` on Windows (Vulkan SDK 1.4.357.0, upstream's at b12359) and on Linux (job `linux-vulkan`, `linux-build.sh vulkan` in Ubuntu 22.04 with LunarG's SDK, glibc 2.35 like the rest of Linux) and packs it with `lamplight/lamplight-vulkan.json`. Bob reads that file (`vulkanFeatures` in `src/engine-extras.js`) to offer q3_0/q2_kv on Vulkan, and `dropVulkanOverCuda` in `src/engines.js` removes both files when the base download is the CUDA one, and our `ggml-cuda` file when it isn't (no CUDA runtime there, so the install check would hold the update back).
- **Why:** Nov 26: every feature should work on every card. Before this, a Vulkan Bob ran stock ggml-vulkan: no 3-bit or 2-bit chat memory, no Progressive Memory or sharp start on the card, and MTP replay untested.
- **What can't move, and why:** CUDA-driver work with no Vulkan twin needed or possible: the doorbell and card borrowing (0042, 0048 family: CUDA streams and events), pinned uploads (0057) and registered RAM (0109: `cudaHostRegister`; Vulkan has its own staging buffers), WDDM budget reads (0068: Vulkan has the memory-budget extension upstream), CUDA fusion skips (0073, 0078), CUDA async inputs (0133) and the CUDA M-RoPE fusion (0128; Vulkan has upstream's RMS_NORM_MUL_ROPE). The position-made mask (0026) is CUDA and processor only; llama refuses it elsewhere and Bob never sets it.
- **What to expect:** the same stored bytes as the processor for q3_0 and q2_kv, the same tokens as the processor for the replay brain. Speed on a real card: unmeasured.
- **Re-check on rebase:** the pipeline lists in `ggml_vk_load_shaders`, the FA path picker (`get_fa_tuning_params`) and the mask word bits in `flash_attn_base.glsl` (bit 25 must stay free), the split-k reduce push constants, and the type lists in `vulkan-shaders-gen.cpp`.
- **Tests:** `test-backend-ops -b Vulkan0` on lavapipe (`GGML_VK_VISIBLE_DEVICES=0`, since it is a processor-type device): GATED_DELTA_NET 147 of 147 (80 with replay), FLASH_ATTN_EXT with the log-sum-exp 288 of 288 (split-k, grouped heads, sinks, q3_0 and q2_kv among them), q3_0/q2_kv SET_ROWS, CPY, GET_ROWS and flash attention all OK, quantized-to-f16 CPY 16 of 16. `lamplight/tests/vulkan-replay.py`: a tiny Qwen 3.5-shaped MTP brain on the processor and on Vulkan, replay off and on: the same tokens all four ways, model and recurrent state on the card, no assert. The coopmat1/coopmat2 paths and real AMD, Intel and NVIDIA cards: unproven in our lab, as we have yet to test.

### 0123-kv-body-sjkvarn: sealed blocks (SJ-KVaRN records for old words), first step
- **Environment key (off unless set):** `LLAMA_KV_BODY=4/4|3/3|3/2` (K bits/V bits; the codec also takes 4/3, 4/2, 2/2), and `LLAMA_KV_BODY_ITERS` (balancing steps, default 16). Bob never sets it yet. It needs `LLAMA_KV_TIERS` (a ring to seal from) and heads of 128, 256 or 512 with K and V the same size. Otherwise it logs `!!! LLAMA_KV_BODY=... NOT USED: why`, and 0039's own refusals apply as well.
- **Upstream files:**
  - `src/llama-kv-cache.{h,cpp}`: the setup, the record pool per layer, `body_forget` from `tiers_forget`/`tiers_forget_moved`, the decode op, the host seal, and the rotation switch (whole head for K and V when on).
  - `src/llama-graph.{h,cpp}`: one word reads in mode 2 when on; `attn_inp_body_pos`; the decode in the overlay, pinned to the processor.
  - `src/llama-context.cpp`: the seal in `process_ubatch`, before `apply`, after a sched synchronize.
  - `src/CMakeLists.txt`, the new `src/sj_kvarn.h` (vendored, MIT) and `src/sj-kvarn.c`.
  - `common/arg.cpp`: the help line.
- **Hook:**
  - The records are one more layer under 0039's overlay: main (as f16), then the records, then the rings (widest first).
  - Before each batch, the whole groups below its first word whose rows the widest ring still holds are sealed from that ring.
  - The main cache is still written, so any word the records drop is read from it.
- **Why:** llamAmpere's SJ-KVaRN cache (JakeATX, MIT). Part 1 (the sink) was 0122; this is the sealed body. The method is Huawei KVarN (Apache-2.0). The codec is used as published, and the glue is ours.
- **What to expect:**
  - Room: the records add 4.28 (4/4), 3.28 (3/3) or 2.78 (3/2) bits a value at head 256 on top of the main cache, for now.
  - Speed: each word reads the whole cache as f16 (mode 2) and decodes the records on the processor. The seal is processor-only, and slow for trellis bodies.
  - Words: they change; it's a lossy memory.
- **Re-check on rebase:** everything 0039 and 0122 list, plus `process_ubatch`'s start and upstream's rotation choice.
- **Tests:** `lamplight/tests/kv-body.py`, 14 of 14 (see above). CUDA on a real card, Windows and Android: unproven in our lab, as we have yet to test.

### 0128-0134: the bigger upstream picks (to b12779), most behind keys
- **Why:** the owner (Nov 26): bring in the bigger upstream wins too, including the ones that may change answers; different answers are fine as long as quality doesn't drop. So the word-changing ones wait behind engine keys (off unless set) until Bob's held-out real jobs pass on a card; the lossless ones are on.
- **How:** upstream commits, applied over 0126/0127: 922cff9 (#32500) = 0128; c212d25 (#32828) and 82dd970 (#28992), hand ports = 0129; d35dc4d (#31669) and 72cda4a (#32721) = 0130; 7a4117e (#31045) = 0131; 2e2f5a0 (#33032) = 0132; 62d6c8c (#30685) = 0133; 5bd90fa (#31564) = 0134. Hand merges: 0129 onto b12359's `get_available_slot` and `server_prompt_cache::load` in `server-task.cpp`, since upstream's versions sit in the new `server-slot-sched.cpp` (#32154, not taken). 0130: our `llama_clear_tensor_data` kept with upstream's row size (a row now carries the replay columns), and the snapshot rollback that upstream removed from `build_recurrent_attn` put back for when the key is off. #32721 without the d96 `ssm_scan` pipeline (#32162, not taken). Test-file hunks that need upstream tests we don't carry are left out (#32500, #31669, #32721, #30685).
- **Keys (all off unless set):**
  - `GGML_CUDA_FUSE_MROPE=1` (0128): the M-RoPE fusion and the new block sizes. Unset, `ggml_cuda_should_fuse_rms_norm_mul_rope` refuses the M-RoPE modes, and the launch uses b12359's block sizes.
  - `LLAMA_RS_REPLAY=1` (0130): sets `cparams.rs_replay` for the brains upstream picks (qwen35, qwen35moe, qwen4exp, clover-moe, the KDA brains, bailingmoe3) when guesses are kept (`n_rs_seq > 0`). The log says `rs_replay = true` and the recurrent size line says `replay`.
  - `GGML_VK_MIXED_DOT=1` (0131): honours the mixed-sign integer dot in `ggml_vk_get_device` and the GPU info line.
  - `LLAMA_YARN_KEYS=1` (0132): `llama_model_base::load_hparams` reads the four YaRN keys for every family.
  - `GGML_CUDA_ASYNC_INPUTS=1` (0133): the CUDA device's `fast_async_host_input` cap.
- **Words:** 0129 and 0134 are lossless. With every key off, the same numbers as before (see Tests). Each key on is what Bob's held-out jobs measure on a card before any becomes a Turbo switch or a default.
- **Tests:** `lamplight/tests/upstream-picks-3.py` (cloud, processor): 8 of 8 pass. With every key off, `upstream-picks-2.py` gives 64 of 64, `tool-call-parsers` 128 of 128 and the prompt-cache tests all pass. MTP guess-ahead on a tiny Qwen 3.5 MoE brain gives the same words, calls and drafts as LL46 with the replay off and on, and the delta-net memory drops from 0.54 to 0.15 MiB with `LLAMA_RS_REPLAY=1`. Patches 0001-0134 apply and build together. The changed CUDA files compile for sm_120 and the Vulkan backend builds. The card keys are not run in the cloud: they wait for the quality check on Bob's held-out jobs.
- **Upstream files:** `ggml/src/ggml-cuda/` (rope.cu(h), ggml-cuda.cu, gated_delta_net.cu(h), gated-delta-net-mma.cu(h)), `ggml/src/ggml-vulkan/` (ggml-vulkan.cpp, -types.h, -push-constants.h, -debug.cpp, gated_delta_net*.comp, mul_mmq*, fill.comp), `ggml/src/ggml-cpu/ops.cpp`, `ggml/src/ggml.c`, `ggml/include/ggml.h` (`ggml_gated_delta_net_ext`), `ggml/include/ggml-backend.h`, `ggml/src/ggml-backend.cpp`, `src/llama-memory-recurrent.{h,cpp}`, `src/llama-memory-hybrid*.{h,cpp}`, `src/llama-graph.{h,cpp}`, `src/models/delta-net-base.cpp` and the delta-net families, `src/llama-model.cpp`, `src/llama-context.cpp`, `src/llama-cparams.h`, `tools/server/server-task.{h,cpp}`, `tools/server/server-context.cpp`, `common/chat*.cpp`.
- **Re-check on rebase:** drop each part once the base has it, and keep the key gates until the held-out jobs make a key a default. On a rebase past #32154, 0129 is upstream's.

### 0128-cuda-fuse-mrope: the CUDA M-RoPE fusion for Qwen's picture-aware position step (`GGML_CUDA_FUSE_MROPE=1`)
- Upstream #32500, in `ggml/src/ggml-cuda/rope.cu(h)` and `ggml-cuda.cu`. May change words a little on the card, so off until the held-out jobs pass. Why, keys, tests: see 0128-0134 above.

### 0129-prompt-cache-fixes: the chat cache restores without a copy and picks the better saved chat (on)
- Upstream #32828 and #28992, hand ported into `tools/server/server-task.{h,cpp}` and `server-context.cpp`. Lossless. See 0128-0134 above.

### 0130-gdn-replay: delta-net MTP replay, less recurrent memory when guessing ahead (`LLAMA_RS_REPLAY=1`)
- Upstream #31669 and the Vulkan #32721, in the delta-net graph, the recurrent memory and the CUDA and Vulkan gated delta-net kernels. With the key off, the snapshot path is ours as before. See 0128-0134 above.

### 0131-vulkan-mixed-dot: the Vulkan mixed-sign integer dot (`GGML_VK_MIXED_DOT=1`)
- Upstream #31045, in `ggml/src/ggml-vulkan/`. Matters on graphics without the signed dot. See 0128-0134 above.

### 0132-yarn-keys: read the YaRN keys for every brain family (`LLAMA_YARN_KEYS=1`)
- Upstream #33032, in `src/llama-model.cpp`. Off, the per-family reads are as in b12359. See 0128-0134 above.

### 0133-cuda-async-inputs: CUDA copies its inputs without waiting (`GGML_CUDA_ASYNC_INPUTS=1`)
- Upstream #30685, the `fast_async_host_input` device cap in `ggml-backend` and `ggml-cuda.cu`. See 0128-0134 above.

### 0134-named-tool-choice: `tool_choice` can name one tool (on)
- Upstream #31564, in `common/chat*.cpp`. Lossless: a request that names no tool is unchanged. See 0128-0134 above.



### 0138-dory: NVIDIA's looped Dory brain
- **Why:** the owner asked (Nov 27) whether Dory1.0 4B could be a phone brain. Its GGUF (nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-GGUF, Q5_K_M, 3.67 GB) loads only with upstream pull request #30306, which is still open.
- **How:** the PR's own changes at 8481bd0 (`git diff e300919 8481bd0`), tests left out. Hand merges: `enum llm_tensor` and gguf-py's `MODEL_TENSOR`/`TENSOR_NAMES` (new scale tensors at the top), `llm_arch_supports_sm_tensor`, `llama_kv_cache::get_can_shift` (next to 0036's split check: Dory never shifts). b12359 has no `graph_nodes_per_tensor` hook, so `graph_max_nodes` gives Dory 32 x 4 nodes per weight (enough for 4 loops).
- **Where it hooks:** `src/models/dory.cpp` (new), `src/models/models.h`, `src/llama-arch.{h,cpp}` (arch, keys, tensors), `src/llama-model.{h,cpp}`, `src/llama-model-loader.cpp`, `src/llama-context.cpp`, `src/llama-kv-cache.cpp`, `src/llama-quant.cpp`, `src/llama-ext.h`, `common/fit.cpp`, `gguf-py`, `conversion/dory.py`.
- **Phone:** the same port, made to fit the phone engine's older pin, is `android/patches/0001-dory.patch` (that pin has no per-layer RoPE settings, so the graph picks the sliding layers' base itself).
- **Re-check on rebase:** drop this patch once upstream merges #30306; the loop layer map (`physical`, `cache_layer`) against 0016/0042/0069's per-layer keys (Dory is dense, so the MoE cache never sees it).
- **Tests:** `lamplight/tests/dory-words.py` (Nov 27, cloud processor): 6 tiny random Dory brains (1, 2, 4 loops; per_loop and last_loop) give the PR head's greedy words, 24 of 24, whole prompt and in 7-token pieces; the loop count and the sliding layers' RoPE base change the words. The real brain, a card and a phone: unproven in our lab, as we have yet to test.

### 0137-vulkan-ptq1_0: PTQ1_0 on Vulkan
- **Why:** 0136 has no Vulkan kernels, so on AMD and Intel cards (a handheld PC) a PTQ1_0 brain would stay on the processor.
- **How:** from PrismML's fork (prism f70247610, MIT), PTQ1_0 only (its PQ2_0 and pq2_0m are left out): `ptq1_0.glsl` (the trit accessor), `dequant_ptq1_0.comp`, `mul_mat_vec_ptq1_0.comp`, `mul_mat_vecq_ptq1_0.comp` (integer-dot mat-vec), the block in `types.glsl`, `dequantize`/`get_dm` in `dequant_funcs.glsl`, the tile loader in `mul_mm_funcs.glsl`. In `vulkan-shaders-gen.cpp` PTQ1_0 joins the per-type (LUT) matmul list (load width 8) and is kept out of coopmat2. In `ggml-vulkan.cpp`: `FOR_EACH_PRISM_TYPE` inside `FOR_EACH_LUT_TYPE` (not the cm2 list), its pipelines beside Q1_0's and Q2_0's, the to-f16 / mat-vec / mat-vec-id switches, and `supports_op` for MUL_MAT and GET_ROWS. Left out: the fork's Intel Xe1 integer-dot opt-in.
- **Re-check on rebase:** the LUT shader list and `lut_load_vec_a`, `mul_mm_funcs.glsl`'s `load_a_to_shmem` chain, and the integer-dot pipelines' spec constants (the PTQ1_0 mat-vec takes 4 rows and a 4th constant).
- **Tests:** `lamplight/tests/ptq1-words.py` 14 of 14 (Nov 26, cloud, software Vulkan llvmpipe, `GGML_VK_VISIBLE_DEVICES=0`): test-backend-ops MUL_MAT (mat-vec n=1..9 and the matmul at n=64) and GET_ROWS pass; the tiny brain gives the processor's 128 greedy tokens; perplexity over 4 chunks is the brain unpacked to F32 to 7 digits, and 1.1e-3 off over 20 (Q2_0 on Vulkan is 0.8e-3 off the processor: the card's matmul takes f16 inputs). The processor's PTQ1_0 path (and the fork's) is 1.4% off the F32 weights, because it rounds inputs to q8_0 first. The integer-dot shader was not built here (the cloud's glslc lacks GL_EXT_integer_dot_product). A real card and the real brain: unproven in our lab, as we have yet to test.

### 0136-ptq1_0-ternary: PTQ1_0, PrismML's ternary brain type
- **Why:** the owner asked for Ternary Bonsai 2.5 27B (prism-ml/Ternary-Bonsai-2.5-27B-GGUF, Apache-2.0) on Nov 25. Its PTQ1_0 file is the smallest (5.99 GB) and, per PrismML, the fastest on NVIDIA cards. Stock llama.cpp rejects it as an unknown type. The brain is the `qwen35` arch, and its Q2_0 file (7.67 GB) runs on b12359 as is (the Hadamard runtime came in b11556, upstream #29600).
- **How:** PrismML's upstream pull requests, as of Nov 25 2026: #29672 (a967c2a, fd6d992: type, reference codec, processor, quantize, gguf-py) and #29676 (a41dcc7, a417aef, 8f0f0ea: CUDA dequantize, get_rows, MMVQ and MMQ). Hand merges only beside 0038's q3_0 and 0046's q2_kv (keep both). Plus `ggml_vec_dot_ptq1_0_q8_0` for AVX-512 VNNI and AVX2 from PrismML's fork (prism f70247610), without its SSE path and with the `maddubs` form in place of the fork's `GGML_DPBUSD_256` (not in b12359).
- **Format:** `GGML_TYPE_PTQ1_0 = 143`, `GGML_TYPE_COUNT = 144` (the gap is empty traits, like 36 to 38). Block of 128: `qs[24]` (5 trits a byte), `qh[2]` (4 a byte), then an f16 scale; 28 bytes, 1.75 bits a weight. The element order is not positional (see `dequantize_row_ptq1_0`). File type `LLAMA_FTYPE_MOSTLY_PTQ1_0 = 143`.
- **Upstream files:** `ggml/include/ggml.h`, `ggml/src/ggml-common.h`, `ggml/src/ggml-quants.{h,c}`, `ggml/src/ggml.c`, `ggml/src/ggml-cpu/{ggml-cpu.c,quants.{h,c},ops.cpp,arch-fallback.h,arch/x86/quants.c}`, `ggml/src/ggml-cuda/{common.cuh,convert.cu,dequantize.cuh,getrows.cu,ggml-cuda.cu,mmq*.cu*,mmvq.cu,vecdotq.cuh,template-instances/}`, `ggml/src/ggml-metal/ggml-metal-device.m` and `ggml-sycl/ggml-sycl.cpp` (they say no), `include/llama.h`, `src/llama-model-loader.cpp`, `src/llama-quant.cpp`, `tools/quantize/`, `gguf-py`, `tests/`.
- **What to expect:** Vulkan comes in 0137; no Metal kernels, so on a Mac a PTQ1_0 brain's weights stay on the processor. The fork's other speed work (its own MMQ tiles, gated delta net and Hadamard fusions) is not here, so the fork is likely faster on the same card.
- **Re-check on rebase:** drop this patch once upstream merges #29672 and #29676 (check the type number stays 143); `GGML_TYPE_COUNT`; 0038 and 0046's switch cases beside it.
- **Tests:** `lamplight/tests/ptq1-words.py` 10 of 10 (Nov 26, cloud processor with AVX-512 VNNI): element map 0 mismatches over 2.56 million positions; test-quantize-fns passes; a tiny Qwen 3.5 dense brain quantized to PTQ1_0 gives the fork's 128 greedy tokens and its perplexity within 1.3e-5 (relative). The fork differs from stock b12359 by the same 1e-5 on Q2_0, where Lamplight matches stock exactly, so the gap is the fork's own graph changes, not PTQ1_0. CUDA build, a real card and the real brain: unproven in our lab, as we have yet to test.

### 0139-nariq-trellis: NariQ trellis-coded weights (TRL1-6) on every backend
- **Keys:** none for normal use: a file with `trellis.version` loads as trellis weights. Testing only: `LAMPLIGHT_TRELLIS_CPU=nari` (Nari's processor loop), `=exact` (our fused fp32 product), `=b16` (the AVX2 decoder on an AVX-512 chip); `LAMPLIGHT_TRELLIS_VK_MM_MIN` and `LAMPLIGHT_TRELLIS_CUDA_MM_MIN` (tokens from which long batches use decode-to-f16 plus a matrix multiply, default 32); `LAMPLIGHT_TRELLIS_CUDA=own` (our CUDA kernels on sm_80+ too).
- **Source:** `nari-labs/nari-llama.cpp`, branch `nariq/b12431` (MIT), diffed against upstream b12431 and moved onto b12359 + 0001-0135. Vendored `ggml/src/ggml-cuda/libtrellis/` (Apache-2.0, its LICENSE kept) and `licenses/LICENSE-exllamav3`.
- **Upstream files:** `ggml/include/ggml.h` (types TRL1-6 = 46-51, ops TRELLIS and TRELLIS_GET_ROWS after MOE_DOORBELL, the API), `ggml/src/ggml.c` (op tables, counts 102), `ggml/src/gguf.cpp` (file ids 44-49 <-> 46-51 when `trellis.version` is present; refused without it), `ggml/include/ggml-rpc.h` and `ggml-rpc.cpp` (wire numbers 103, 104), the new `ggml/src/ggml-trellis.cpp`, `ggml-cpu/trellis.cpp` and its glue, `ggml-cuda/trellis.cu`, `trellis-own.cu`, `trellis.cuh`, `ggml-cuda.cu` (op, supports_op, the libtrellis fusions), `ggml-vulkan/ggml-vulkan.cpp`, `-types.h`, `-push-constants.h` and eight `vulkan-shaders/trellis_*` files, the Metal files, `src/llama-model-loader.cpp`, `src/llama-model.cpp`, `src/models/qwen35.cpp` (banded embedding and lm_head only), `conversion/trellis.py`, `gguf-py`, `tests/test-trellis*.cpp`, `tests/test-backend-ops.cpp` (perf cases).
- **Hook:** the loader builds `ggml_trellis_mul_mat(w, x, s16, pre, post, pin, pout, desc)` wherever the brain has a coded linear (`ggml_trellis_mul_mat_id` for coded experts); `y = gather_pout(post * T_rows^T(W^ T_cols(pre * gather_pin(x))))`, with T a blockwise Sylvester Hadamard or a whole-slice Hadamard (Paley 12, 20, 68 times a power of two). The coded embedding and banded output head run as TRELLIS_GET_ROWS on the processor on every backend (as in Nari's fork).
  - *Processor:* phase 1 makes the rotated inputs (s16 folded in); phase 2 the product. AVX-512 VBMI/VBMI2/VNNI, widths 1-4: 32 values a register as 16-bit lanes picked by byte permute, funnel shift, 16-bit hash, `vpdpwssd` with int16 inputs (per-16 scale). AVX2 (and widths 5-6 or no VBMI): the stream byte-swapped, 8 consecutive positions per 16-byte load, byte shuffle plus power-of-two multiplies for the shifts, `pmaddwd`. From 8 tokens (AVX-512) or 2 (AVX2) a block of 4 tile rows is decoded once and reused. NEON: the fused fp32 path. The int16 inputs give NMSE far below 1e-6 (the tests check it); `exact` is value by value against Nari's reference.
  - *Vulkan:* `ggml_vk_trellis` runs the sides as `trellis_runs` (one run's butterflies in shared memory, with the gather/pre or post fused), `trellis_cross` (Paley) and `trellis_io`; the product as `trellis_mv` (one workgroup per 16-row tile row, 4 x 32 lanes, 8 weights a lane, 1/2/4/8 tokens) or, from 32 tokens, `trellis_scale` + `trellis_dequant` (exact integers in f16) into prealloc_x and the f16 x f32 matmul pipeline, 64 MiB of rows at a time. Scratch is prealloc_y; runs above the device's shared memory (or 8192) are refused.
  - *CUDA:* sm_80+ (NVIDIA) with libtrellis built: Nari's path, including its group and MLP-chain fusions. Otherwise `ggml_cuda_op_trellis_own`: the same kernels as Vulkan, cuBLAS (`cublasGemmEx`, f16 in, f32 out) from 32 tokens.
- **Why:** Nov 27, the owner: "We do it! Each needs to not be slow though." NariQ's 2-3 bit Qwen3.8-27B files claim near-BF16 agent scores; stock llama.cpp can't open them.
- **What to expect:** the same answers as Nari's fork within float rounding. Speed: GPUs have the arithmetic to spare, processors mostly don't (each weight costs a multiply and a few shifts there, where Q3_K needs a fraction of one), so on the processor expect 2-4x a Q3_K of the same size per token on chips without AVX-512 and about 2x with it (measured on a 4-core cloud chip, see README). Real cards: unmeasured.
- **Re-check on rebase:** type and op ids against upstream's (44/45 clash), `GGML_OP_COUNT` asserts in ggml.c and ggml-rpc.h, the Vulkan prealloc helpers and `ggml_vk_matmul` signature, `select_weight_buft`'s arguments, the libtrellis arch filter in ggml-cuda's CMakeLists.
- **Tests:** `test-trellis` (CPU and `Vulkan0` on lavapipe: TRL1-6, every side kind, gathers, 1/7/9/35 tokens, bands, hybrid), `test-trellis-metadata`; `test-trellis-model` needs a real NariQ file and has not run. CUDA compiled for sm_75/sm_86 with CUDA 13 here. First card run (RTX 4090, Nov 27): libtrellis gave -10.3191 where the fp32 reference gives -10.3261; a processor copy of libtrellis's input step (inputs times pre and s16, scaled per 128-block, rounded to f16 for its mma.sync) gives -10.3191 exactly, so that is f16 rounding by design, not a wrong decode. The test now holds f16-input products (every libtrellis product, and the long batches of our CUDA and Vulkan kernels) to normalized error 1e-6 instead of value by value; `-v` prints each case's NMSE. Run 2 (4090): libtrellis one token 20-23 us = the plain types; 512 tokens 690-790 us vs IQ3_XXS 404-436 and Q3_K 480-498 (libtrellis's GEMM is f16, the plain types take MMQ's int8). So long batches now decode exactly to q8_0 (`trl_dequant_q8`, 64 MiB of rows a slice plus MMQ's row padding) and call `ggml_cuda_mul_mat_q` on views (dispatch in ggml-cuda.cu: own path whenever `ggml_cuda_trellis_q8`), and the own GEMV is `trl_mv2` (8 warps, each tile's words in one coalesced load, shuffles, two tiles in flight). Neither measured on a card yet. Run 3 (4090): test-trellis passed in all modes (largest single-product NMSE 3.0e-5 on the MMQ path, the q8_1 input rounding), then test-backend-ops' chained MLP case at 65 tokens gave 8.4e-5 to 9.8e-5 against its 1e-5 bar (three products in a row), so the MLP and group cases now use test_mul_mat's 5e-4 like the single product. Run 4 (4090, all modes correct): libtrellis 1-16 tokens at or under the plain types (20-37 us); 64 tokens 95-127 us vs 65-90; 512 tokens 680-790 us vs 377-496. The int8 path cost ~700 us a layer even at 1 token: the decode, whose byte writes scattered over 16 rows; our f16 decode (CUDA and Vulkan) the same. Vulkan: 50-157 us at 1 token (plain 15-38), 7.6-12 ms at 512 (plain 0.6-0.9). Now: the decodes stage 8 tiles in shared memory and write each row's run in one go, the 16-bit window is one funnel shift (CUDA; branch-free shifts in GLSL), the digit sum one dp4a (sm_61+); timing-only keys LAMPLIGHT_TRELLIS_CUDA_PROFILE / LAMPLIGHT_TRELLIS_VK_PROFILE=nodecode|nomul, LAMPLIGHT_TRELLIS_VK_PREC=default. Run 5 (4090, all correct): the int8 path's decode ~200-300 us (was ~700), MMQ plus the sides the rest; it still lost to libtrellis everywhere (128 tokens 445-507 vs 192-232 us, 512 1050-1170 vs 720-865), so it is now off by default where libtrellis runs (16 tokens up elsewhere), and its decode writes 32-bit words. Vulkan's decode/multiply keys changed nothing: NVIDIA's Vulkan has no f16 x f32 multiply, so every batch had taken the GEMV (9-11 ms at 512). Long batches now take f16 x f16 (trellis_scale_f16 writes the scaled input as f16) where f16 x f32 is missing (LAMPLIGHT_TRELLIS_VK_B16=1 forces it; passes on lavapipe). Then the fused product (`trl_fused_mm`, NVIDIA sm_80+, from 64 tokens, `LAMPLIGHT_TRELLIS_CUDA_FUSED_MIN`, 0 = off): the input scaled by s16 and rounded to int8 per 32 (`trl_quant_q8`, one float scale each, as q8_1), the coded tiles decoded straight into shared memory as int8 and multiplied by `mma.sync m16n8k32 s8`; blocks of 128 rows x 128 tokens, 8 warps (4 x 2), K in chunks of 128 (8 tiles), split-K with atomicAdd when there are fewer than two blocks an SM. No decoded weight goes to memory. 4090 (Nov 27): correct (5 modes), but 128 tokens 289-344 us vs libtrellis 183-220 and 512 tokens 1043-1290 vs 680-787: every 128-token block decodes the whole weight again, so it is off by default (key unset or 0). Second form `trl_fused2_mm` (`LAMPLIGHT_TRELLIS_CUDA_FUSED_KIND`, 2 by default for K a multiple of 128, 1 = the first): blocks of 128 rows x 256 tokens, 8 warps as 4 x 2 (32 rows x 128 tokens each, 255 registers, 56 KB dynamic shared memory), the input in int8 with one scale per 128 (`trl_quant_q8_128`), each chunk's four k32 mma steps summed in int32 per token tile and scaled once, the decode stored as 16-bit pairs; split-K to about one block an SM. Compiled for sm_86 (4-16 bytes of spill). Run 8 (4090): correct (NMSE up to 6.35e-5); 512 tokens 845-1074 us vs fused1 1104-1362 and libtrellis 715-822; 128 tokens 390-497 vs libtrellis 193-231; 32 and 64 tokens identical in every mode (the fused path is not taken there; not yet explained). Stays off. Run 6 (4090, before the fused product): all modes correct; Vulkan 512 tokens 1.1-1.3 ms (was 7.8-11.2), 1.2-1.7x the plain types, 1-16 tokens still 2-4x; CUDA as run 5. Coded experts (Flash-Next): `ggml_trellis_mul_mat_id` = GGML_OP_TRELLIS with `src[7]` = ids I32 [n_used, T], w [K, N, E] (expert e = an ordinary coded slice at e K N bits/8 bytes), s16/pre/post [., E], one desc, no gathers; out [N, n_used, T]. Processor: thread 0 lists each expert's (slot, token) rows, then per used expert gather, the 2D op on views, scatter. CUDA (`ggml_cuda_op_trellis_id`): ids copied to the host and the stream synced (so `use_cuda_graph = false` for that node, as upstream's mul_mat_id fallback), rows gathered in expert order, the 2D dispatch per expert, one scatter; the group/MLP fusions skip it. Vulkan: `trellis_mv_id` (one workgroup per tile row and row, the row's expert from ids), the sides' mode bit 3 reads pre/post of the row's expert with the ids bound where the gathers go (no Paley sides); Metal: the same shape (`kernel_trellis_product_mv_id_<bits>`, e_used in the kargs). Loader: `_exps` tensors may be coded (`create_trellis_sides` makes [., E] sides), the buffer probe builds an expert op, and `llama_context` turns the MoE copy cache off for such a brain (`build_lora_mm_id` asserts no slots). `ggml_trellis_dequantize_expert` is the converters' check. Tests: `test-trellis` (experts on CPU and Vulkan: TRL1-6, plain and rht128, shared and per-slot inputs, 1/7/35/100 tokens), `test-trellis-metadata` (a one-layer MoE with coded experts gives the logits of its experts stored plain, NMSE 1e-9; a swapped expert gives 0.49), test-backend-ops `test_trellis_id` (72 cases, Vulkan on lavapipe) and Flash-Next perf cases against mul_mat_id (down experts against IQ4_NL / Q4_0 / Q5_0: 640 is not a k-quant width, which crashed run 8's CUDA q2_K case). Run 7/8 (4090): experts correct on CUDA (NMSE 4.9e-8) and Vulkan (3.3e-14). Speed, 2560 x 640, 8 of 64: Vulkan 1 token 15-28 us vs q2_K-q4_K 7-10, 16 tokens level (108-259 vs 147-193), 128 tokens 795-2000 vs 177-250, 512 tokens 3.1-7.9 ms vs 1.5-1.8; CUDA 1 token 63-70 us vs q2_K 5.6 (host sync plus a launch chain per expert), 512 tokens 1.4-2.0 ms. Run 9 pieces (all off by default): `libtrellis/src/gemm_i8.cu` (Lamplight's, Apache-2.0, from gemm.cu): `tq_gemm_i8` = gemm.cu's pf_k with the decode giving bytes s = v + 126 (dp4a of the masked digits by 0x40404040 leaves 256 s in bits 8-15; two byte_perms pack four), B in the m16n8k32 int8 order ([128-block][group][k-tile pair][lane][2 words], a token's k-tile bytes in frag_pos order), one int8 mma per k-tile pair, int32 sums, epilogue (sum - 126 S) xs then the 128-point Hadamard and post; prologue one CTA per row (pre, Hadamard, s16, xs = max/127, S = sum q); split-K partials reduced as before. `tq_gemm_i8_experts`: `sort_k` (one CTA: counts, each expert's run padded to 8 rows, tile table of (expert, first group, groups), row map), the prologue reading each pick's row and expert sides, the GEMM over the tile list (spare CTAs return), output rows through the map. ggml-cuda: `LAMPLIGHT_TRELLIS_CUDA_I8_MIN` in trellis_product, `ggml_cuda_trellis_id_card` / `ggml_cuda_op_trellis_id_card` (`LAMPLIGHT_TRELLIS_CUDA_EXPERTS=card`; sides none or rht128; CUDA graphs allowed for it). Vulkan: `trellis_q8.comp` (int8 input per 16-input tile with s16 folded in, words in decode-lane order), `trellis_sort.comp` (one workgroup; perm and runs of up to 8 picks of one expert), `trellis_mvq.comp` (BITS, NT 1/2/4/8, EXPERTS: decoded values packed as int8, `dotPacked4x8EXT`, or byte sums without the extension), `LAMPLIGHT_TRELLIS_VK_MVQ=1` below the matmul switch and for experts; `LAMPLIGHT_TRELLIS_VK_CHUNK_MB` (default 64). test-trellis holds the int8 paths to 5e-4 (`int8_bar`). Run 9 results in PATCHES.md 0139. After it: `split_count` fill (`LAMPLIGHT_TRELLIS_I8_FILL`, default 4 blocks an SM), direct experts (R <= 32 picks: prologue CTA r writes pick r at padded row 8 r and tile r, no `sort_k`), `trellis_mv2.comp` (double-buffered shared staging of 8 tiles' words, s16 and 128 inputs a chunk; `LAMPLIGHT_TRELLIS_VK_MV=2`). Round 3 (after run 10): gemm8_k sums its splits in the last split CTA of each (tile, column block) to arrive (`counters` zeroed by the prologue, atom.add.acq_rel.gpu as gemv.cu; reduce8 only with `LAMPLIGHT_TRELLIS_I8_OLD=1`), `pick_tiling`/`split_count` count one partial tile an used expert (`extra`), Vulkan mv2 only for 2+ tokens, mvq experts only above 4 tokens. Run 11: tile plan kept, fused split sums made opt-in (`LAMPLIGHT_TRELLIS_I8_FUSED_SUM=1`). Defaults (Nov 28, the owner): `trellis_i8_min()` 65, `trellis_experts_card()` on unless `LAMPLIGHT_TRELLIS_CUDA_EXPERTS=host`; both guard K <= 49152. Vulkan defaults (Nov 29, the owner): `mv` = 3 unless `LAMPLIGHT_TRELLIS_VK_MV` is set; `trellis_vk_mvq_experts()` on unless `LAMPLIGHT_TRELLIS_VK_MVQ=0`, `trellis_vk_mvq()` (dense) only at 1. Round 4: `trellis_mv3.comp` (mv.comp with hoisted word indices and one-tile prefetch of words and s16; `LAMPLIGHT_TRELLIS_VK_MV=3` one token, `=4` all short batches). Metal and Android: unproven in our lab, as we have yet to test.

### 0180-upstream-server-grammar: three upstream fixes (on, lossless)
- **Upstream:** ggml-org/llama.cpp #33373 (a14280f11), #29497 (dee778bd0), #33404 (441d04598), #31862 (57577675a), #33439 (c82b79886), #30244 (9a278b02b), picked onto b12359.
- **Upstream files:** `tools/server/server-context.{cpp,h}` (replay accept, one condition), `tools/server/server-queue.{cpp,h}` (`recv`/`recv_with_timeout` return an error result when stopped), `common/json-schema-to-grammar.cpp`, `src/llama-grammar.cpp`; for the additions `common/{arg.cpp,chat.cpp,common.h}`, `tools/server/server-{common,schema,task}.cpp` (our TTS body list has no `loudness`/`cfg_scale`, so only the alias was added there).
- **Re-check on rebase:** drop it on a tag at or after b12907 (all three are upstream there).
- **Tests:** `test-server-component`, `tools/server/tests/unit/test_basic.py` (SIGTERM during a streamed reply exits 0), `test_chat_completion.py`, `test_compat_anthropic.py`.

### 0181-upstream-jinja: six template fixes (on)
- **Upstream:** ggml-org/llama.cpp #33319 (89bfabaf8), #33370 (0f72a8695), #33336 (7dfa24104), #33419 (2efe7f1d4), #33433 (c9dbfa577), #33461 (b9073e548).
- **Upstream files:** `common/jinja/runtime.cpp`, `common/jinja/string.cpp`, `common/jinja/value.{cpp,h}`. #33336 replaced b12359's float-to-int modulo branch (the one hand merge).
- **Re-check on rebase:** drop it on a tag at or after b12892.
- **Tests:** `test-jinja`, `test-chat`.

### 0182-upstream-cuda-fixes: six CUDA fixes (on, lossless)
- **Upstream:** ggml-org/llama.cpp #33136 (2a8bf0f59), #33162 (3ab385146), #33140 (765002119), #33384 (9e213cd93), #33322 (6fd26a7ea), #33383 (aa6dbb713).
- **Upstream files:** `ggml/src/ggml-cuda/{mmq.cu,add-id.cu,getrows.cu,common.cuh,fattn-common.cuh,unary.cu,ggml-cuda.cu}`. In `supports_op`, LEAKY_RELU had fallen through to `return true` in b12359; it now says F32/F16 contiguous only.
- **Re-check on rebase:** drop it on a tag at or after b12928.
- **Tests:** `test-backend-ops -o ADD_ID,GET_ROWS,UNARY,LEAKY_RELU,FLASH_ATTN_EXT,MUL_MAT` on a CUDA card.

### 0183-upstream-kv-fixes: node budget for KV rotation, shared SWA cells reused (on, lossless)
- **Upstream:** ggml-org/llama.cpp #33382 (713fee7fb), #32309 (ce94c097b).
- **Upstream files:** `src/llama-context.cpp` (`cparams.kv_quantized`, `graph_max_nodes`), `src/llama-cparams.h`, `src/llama-kv-cache.cpp` (`find_slot`, `apply_ubatch`).
- **Re-check on rebase:** drop it on a tag at or after b12902. `kv_quantized` is set once when the context is made; 0171's POST /context makes a new context, so it stays right.
- **Tests:** `test-kv-cache`.

### 0184-upstream-tokenizer-gguf: case classes, faster splitting, GGUF zero bytes (on)
- **Upstream:** ggml-org/llama.cpp #33403 (1f1e6cb26), #33164 (a43d06ef9), #33355 (22d68b8ac), #33443 (6d0716cff).
- **Upstream files:** `src/unicode.{cpp,h}`, `src/unicode-data.cpp` (regenerated tables), `scripts/gen-unicode-data.py`, `ggml/src/gguf.cpp`, `ggml/include/gguf.h`, `gguf-py/gguf/gguf_reader.py`.
- **Words:** brains whose pre-tokenizer rule uses `\p{Lu}`/`\p{Ll}` can get different (correct) tokens; Qwen's rule does not use them.
- **Re-check on rebase:** drop it on a tag at or after b12911.
- **Tests:** `test-unicode`, `test-gguf`, `test-tokenizer-0` with `models/ggml-vocab-*.gguf`.

### 0215-mmq-few-nvfp4: few-row MMQ for NVFP4 (upstream #32610)
- **Keys:** `GGML_CUDA_MMQ_FEW_NVFP4=1` turns it on (off by default). `GGML_CUDA_MMQ_PREC=q4` also lets it use 4-bit activations (lossy, Turbo only).
- **Why:** faster writing on Blackwell cards (the 5070 Ti) for NVFP4 brains when a step holds 7-24 tokens: several slots at once (Effort workers) or long guess-ahead checks.
- **How:** upstream 94f17f6 (#32610, by anujj of NVIDIA), by hand. `mmq-few.cu`: an NVFP4 decoder for the int8 MMA kernel (E2M1 to int8 by table, UE4M3 scale per 16 values, src1 in block_nvfp4 value order) and a block-scaled FP4 MMA path (`mma_block_scaled_fp4`, m16n8k64) with a float scale per src1 column; `quantize.cu`: `quantize_mmq_few_nvfp4` and the `nvfp4_order` option of `quantize_mmq_few_q8_1`; `mmq.cu`: `ggml_cuda_mmq_get_prec_src1` and `ggml_cuda_mmq_prec_src1_supported` made public; `ggml-cuda.cu`: `ggml_cuda_should_use_mmq_few` takes the node (for its requested src1 precision). The on/off key is ours, in `ggml_cuda_mmq_few_min_ncols`.
- **Left out:** the x_scale write-back (upstream #28898 is not in our base; `x_scale_d` is always null), BF16 src1 (#32533), AMD WMMA (#32224), upstream's refactor of `quantize_mmq_nvfp4` (the existing W4A4 quantizer is byte-for-byte as before).
- **Words:** off = no change. On, default precision: W4A8 at 7-24 tokens (before: MMVQ W4A8 up to 8, MMQ W4A4 from 9 on Blackwell), so the same or closer to the full brain. Not bit-identical to MMVQ.
- **Upstream files:** `ggml/src/ggml-cuda/` (ggml-cuda.cu, mmq-few.cu(h), mmq.cu(h), quantize.cu(h)), `tests/test-backend-ops.cpp`, `docs/build.md`.
- **Re-check on rebase:** drop it once the base has #32610 (and #28898, #32533); keep the env key or flip the default only after a test shows a gain.
- **Tests:** compiles for sm_120a (CUDA 13.5, cloud, no card): mmq-few.cu, quantize.cu, mmq.cu, ggml-cuda.cu and test-backend-ops.cpp. On a card: `GGML_CUDA_MMQ_FEW_NVFP4=1 test-backend-ops -o MUL_MAT -b CUDA0` (the NVFP4 cases at 6-24 columns), then llama-bench `-p 0 -n 32` with `-np`/draft sizes of 8, 13 and 24, key on vs off. Unproven in our lab, as we have yet to test.
### 0217-quantize-target-size: llama-quantize picks types to hit a size (`--target-bpw`, `--target-size`)
- **Off unless `llama-quantize` gets `--target-bpw N` or `--target-size N`** (with `--state-file`, `--target-exclude`). Upstream #15550 (Ed Addario, MIT) and its Windows follow-ups #32902, #33014, #33105.
- **What:** chooses a type per tensor so the whole file meets a bits-per-weight or byte budget. Without the flags, files come out byte for byte as before. The engine reading files is unchanged.
- **Upstream files:** `src/llama-quant.cpp`, `src/llama-ext.h`, `include/llama.h`, `common/imatrix-loader.{h,cpp}` (new), `tools/quantize/quantize.cpp`, `tools/quantize/README.md`, `tests/test-quantize-target.cpp`, `tests/CMakeLists.txt`.
- **Re-check on rebase:** drop it once the base has #15550.
- **Tests:** `tests/test-quantize-target.cpp`, `lamplight/tests/quantize-target.py`.

### 0218-iq2-quantize-cache: faster IQ2 quantizing, same bytes
- **On (lossless: the same bytes).** Upstream #31910 (merged as 76f186df7).
- **What:** the IQ2_XXS/XS/S search reuses each group pattern's score coefficients across trial scales; the exact search still runs near ties. Only making files gets faster.
- **Upstream files:** `ggml/src/ggml-quants.c`.
- **Re-check on rebase:** drop it once the base has #31910.
- **Tests:** `lamplight/tests/iq2-quantize-cache.{cpp,sh}` (same bytes as before).

### 0219-reasoning-none: reasoning_effort "none" reaches templates that have it (`LLAMA_REASONING_NONE=1`)
- **Why:** upstream ggml-org/llama.cpp #32763 (Aldehir Rojas). Stock turned `reasoning_effort: "none"` into thinking off and dropped the effort, so GPT-OSS's template fell back to `Reasoning: medium`.
- **Environment key (off unless set):** `LLAMA_REASONING_NONE=1`, read when a template's caps are worked out.
- **How:** `caps_get` (common/jinja/caps.cpp) also tries "none" (first in the list); `oaicompat_chat_params_parse` (server-common.cpp) passes "none" to the template when the template's `reasoning_effort_levels` lists it, else erases it as before. Hand merge: b12359 has no `reasoning_effort_rejected` list, so upstream's "none is never rejected" part is not needed.
- **Words:** off, nothing changes. On, only templates that render "none" differently, and only for requests that ask for it.
- **Upstream files:** `common/jinja/caps.cpp`, `tools/server/server-common.cpp`, `tests/CMakeLists.txt` (+ `tests/test-reasoning-none.cpp`).
- **Re-check on rebase:** drop this patch when the base has #32763 (and the rejected-levels list).
- **Tests:** `tests/test-reasoning-none.cpp` 7 of 7 (Dec 2, cloud); llama-server with GPT-OSS's template: `/apply-template` gives `Reasoning: medium` off, `Reasoning: none` on; upstream test-chat passes.

### 0220-jinja-scope-chain: template scopes look up through their parents (on, lossless)
- **Why:** upstream ggml-org/llama.cpp #32396 (Xuan-Son Nguyen). Every loop pass, macro call and call block copied all variables into a new object.
- **How:** `jinja::context` (common/jinja/runtime.h) gets a `parent` pointer; a child scope starts empty and `find_val` walks the chain. `call_statement` gives `caller()` a `snapshot()` (all visible variables flattened), since it can be saved and called after its scope ends.
- **Words:** same rendered prompts.
- **Upstream files:** `common/jinja/runtime.{h,cpp}`, `tests/test-jinja.cpp`.
- **Re-check on rebase:** drop when the base has #32396. Any new code that keeps a `context` copy past its parent must use `snapshot()`.
- **Tests:** upstream test-jinja (0 failures, with the saved-caller case) and test-chat pass (Dec 2, cloud).

### 0221-bpe-faster: faster BPE tokenizing (on, lossless)
- **Why:** upstream ggml-org/llama.cpp #30962 and #32859. Each merge lookup built two temporary strings and each queued pair kept its text.
- **How:** `llama_vocab::impl::load_bpe_ranks` (one loader for both BPE vocab kinds) stores merge halves in a `std::deque<std::string>` and keys `bpe_ranks` by `string_view` pairs; `find_bpe_rank` takes `string_view`; `llm_bigram_bpe` drops `text`, and a stale pair is one whose two symbols no longer add up to its size.
- **Words:** same tokens.
- **Upstream files:** `src/llama-vocab.{h,cpp}`.
- **Re-check on rebase:** drop when the base has #32859.
- **Tests:** test-tokenizer-0 passes on every `models/ggml-vocab-*.gguf` with test files (15, Dec 2, cloud); byte-identical tokens to the tree before it on a 1 MB mixed text with 4 BPE vocabs; llama-tokenize run 3-24% faster (see PATCHES.md).

### 0222-httplib-0.69: cpp-httplib 0.66.0 -> 0.69.0
- **Why:** security and correctness fixes in the web library under llama-server (0.67.0: Windows mount-point link escape, client keep-alive desync, stale Content-Length smuggling, stream connection takeover). Upstream #32563, #33259, #33310.
- **How:** `vendor/cpp-httplib/httplib.{h,cpp}` replaced by upstream's vendored 0.69.0 files; `scripts/sync_vendor.py` pins v0.69.0.
- **Words:** no change.
- **Re-check on rebase:** take the base's copy if it is newer.
- **Tests:** llama-server with a tiny made-up brain (Dec 2, cloud, Linux): health, chat plain and streamed, apply-template, props, `lamplight/tests/responses-tools.py` 6 of 6, a `..` path gives 404. Windows and Mac builds: the workflow.

### 0223-qwen4-qsa-ratio: trunk QSA ratios kept (converter) and repaired (engine)
- **Why:** transformers 5.25+ renames Qwen4-Exp's "full_attention" layer type to "indexed_attention"; the converter wrote ratio 0 for every trunk attention layer, so a freshly converted Flash-Next / Qwen 4 file had QSA only in the MTP block and stopped at the first decode.
- **How:** `conversion/qwen4exp.py` takes both names. `src/models/qwen4exp.cpp` `load_arch_hparams`: when `indexer_kpool > 0` but no non-recurrent trunk layer has a ratio, they all get `indexer_kpool`, with a warning.
- **Words:** files with the trunk ratios set are unchanged; a broken file gives the same odds as a fixed one (stand-in, max KLD 1e-6).
- **Upstream files:** `conversion/qwen4exp.py`, `src/models/qwen4exp.cpp`.
- **Re-check on rebase:** drop the engine repair once upstream's converter is fixed and old files are gone; keep the converter fix until upstream has it.
- **Tests:** `lamplight/tests/qwen4-prep.py`.

### 0225-draft-sign-head: drafts read a 1-bit copy of the head first (`LLAMA_DRAFT_HEAD=sign`)
- **Environment keys (off unless set):** `LLAMA_DRAFT_HEAD=sign`; `LLAMA_DRAFT_HEAD_K` (words scored exactly, default 256). Anything else logs `!!! LLAMA_DRAFT_HEAD=... NOT USED`, as does a head that can't be copied (not loaded, banded 0150, NVFP4-scaled, repacked CPU weights, coded types with no to_float).
- **Why:** on the test PC each MTP draft step of the 27B cost about 2.4 ms (FLYX: about 1.3), and the head (248K words x 5120, about 1 GB at Q6_K) is roughly half of what a step reads. FLYX (github.com/enwove/flyx, Apache-2.0, backends/cuda/kernels/draft_head.cu) scores every word from the head's signs with one scale of mean |w| a group, then the best few exactly; on Qwen3.5-4B hidden states it reports the exact best word among the 256 best rough scores at 99.8% of positions (unproven in our lab, as we have yet to test). ggml's Q1_0 is that copy (signs, mean |w| per 128).
- **How:** `llama_model::make_output_sign()` (llama-model.cpp): once per model, when an MTP context is made with the key, `output` is read back in 64 MiB row chunks, turned to float and quantized to Q1_0 in a buffer of the head's own type (`output_sign`, owned by the model). `llm_graph_context::build_draft_head()` (llama-graph.cpp): `mul_mat(output_sign, h)` -> `top_k(K)` -> `get_rows(output, candidates)` -> batched `mul_mat` with h -> `scale_bias(rough, 0, -1e30)` -> `set_rows` puts the exact scores back in place. The MTP graphs (qwen35, qwen35moe, qwen4exp, deepseek2/32, glm4-moe, glm-dsa, glm5-next, hy-v3, mimo2, nemotron-h-moe, cohere2moe, step35 and the rest that called `build_lora_mm(head_w, ...)`) call it; it falls back to the plain product for a nextn head of its own, a scaled head, or a step with no output rows.
- **Words:** unchanged (drafts only; the target checks every guess). How often a guess is kept can move a little: the drafter's best word is the real head's best among the 256 rough leaders, and the draft probabilities (p-min) are over those 256.
- **Limits:** the copy (E x V / 128 x 18 bytes) is not in `--fit`'s estimate. The full-vocabulary rough product still reads ~1/7 of the head.
- **Upstream files:** `src/llama-model.{h,cpp}`, `src/llama-graph.{h,cpp}`, `src/llama-context.cpp`, `src/models/*.cpp` (MTP graphs).
- **Re-check on rebase:** new MTP graphs that call `build_lora_mm(head_w, ...)`.
- **Tests:** `tests/test-draft-head.cpp` (processor, 151,936 x 512 Q8_0 head): candidates score within 0.008 of the full head (its 8-bit activation rounding), the other words at -1e30, the best word the same on 4 of 4 rows. llama-server on the tiny qwen35moe MTP brain (`lamplight/tests/tiny-mtp-brain.py`): the copy is made (5.2 MiB) and the reply is the same as without the key. CUDA and Vulkan: stock ops, unproven in our lab, as we have yet to test.

### 0226-spec-lookup-rounds: lookups beside the model drafter (`LLAMA_SPEC_LOOKUP_REST=1`)
- **Environment key (off unless set):** `LLAMA_SPEC_LOOKUP_REST=1`. Anything else logs `!!! LLAMA_SPEC_LOOKUP_REST=... NOT USED`.
- **Why:** FLYX (github.com/enwove/flyx, Apache-2.0, core/speculation/chooser.h) runs a lookup round when the text just written appeared before (no drafter runs), at widths up to 15, and rests lookup for 32 words when a lookup round keeps fewer than 4 guesses (a chance match cost more than the drafter's round). On the test PC its lookup rounds cost 16.8 / 20.3 / 24.1 ms at 3 / 7 / 15 against 14.6 ms for a plain one; it wrote 332 words/s on one code prompt. Our chained drafters (`ngram-mod,draft-mtp`) already ask the lookup first, but a chance match keeps winning the round, and with 0224 a lookup would be cut to the model drafter's width.
- **How:** `common/speculative.{h,cpp}`: `common_speculative_draft_params::n_max_lookup` (the lookup drafters' cap this round; -1: `n_max`), set per drafter kind before each drafter in the chain runs; `lookup_rest` per sequence: set to 32 after a lookup round kept fewer than 4 guesses (0 when it kept 4 or more), down one a round and by the guesses other drafters' rounds keep; while it rests, a lookup drafter skips the sequence and the next drafter may draft. `common_speculative_last_is_lookup()`. `server-context.cpp`: with 0224 on, `n_max_lookup` = the slot's whole room; a lookup round is not timed as a model round and doesn't move the model drafter's acceptance.
- **Words:** unchanged (only which drafter guesses and how many).
- **Upstream files:** `common/speculative.{h,cpp}`, `tools/server/server-context.cpp`.
- **Re-check on rebase:** the drafter chain in `common_speculative_draft()`; `common_speculative_accept()`.
- **Tests:** llama-server on the tiny MTP brain with `ngram-mod,draft-mtp`, a repeating and a plain prompt: the same words with and without 0224 + 0225 + 0226 (0224 cut the drafts from 357 to 13 and 5, since that brain's guesses are never kept). On a real card: unproven in our lab, as we have yet to test.

### 0228-msvc-log-ifdef: the moe-cache warning builds with MSVC's default preprocessor
- **Always on (a build fix; same log text).** 0109's `LLAMA_MOE_REGISTER_RAM` refusal warning had a `#ifdef _WIN32` inside the arguments of `LLAMA_LOG_WARN(...)`. A preprocessor directive inside macro arguments is undefined behaviour; MSVC's traditional preprocessor (the default without `/Zc:preprocessor`) stops there, so a plain Windows build on the test PC failed in `src/llama-moe-cache.cpp`.
- **How:** the Windows note is picked into a `const char *` before the call and passed as `%s`.
- **Upstream files:** none (Lamplight's own file).
- **Re-check on rebase:** nothing.
### 0230-draft-sign-head-default: 0225's 1-bit draft head is on by default on a card
- **On by default where the MTP context's output head is in a card's memory** (`!ggml_backend_buffer_is_host`); `LLAMA_DRAFT_HEAD=full` keeps the full head, `=sign` forces it as before. Processor-only runs are unchanged.
- **Why:** test PC A/B (5070 Ti, 27B UD-IQ3_XXS, MTP gguf with its own Q3_K head of 248,320 words): +7% tok/s, MTP draft time a round -30%, the same drafts kept.
- **Upstream files:** `src/llama-context.cpp` (0225's block only).
- **Re-check on rebase:** with 0225.
### 0279-head-out-of-flyx: the output head stays out of CUDA's FLYX buffer type
- **On by default;** `LLAMA_DRAFT_HEAD=full` keeps the old placement. Only matters with lane 2's FLYX buffer (`GGML_CUDA_FLYX_ROUNDS=1`); without it nothing changes.
- **Why:** 0225/0230's 1-bit draft head is made from `output.weight`'s bytes and reads rows of it with GET_ROWS. A FLYX-packed head refuses GET_ROWS on the card, so the scheduler copied the whole head to the processor each draft step (4.5 tok/s on the test PC), and 0230 had to skip the 1-bit head in FLYX buffers (draft 10.0 ms a round instead of 6.2).
- **How:** `select_weight_buft` (llama-model-loader.cpp) skips a buffer type whose name has `_FLYX` for a tensor named `output.weight`. Applies to the draft model too (its head is the one 0225 copies). A `-ot`/`-otd` override still wins.
- **Result:** see PATCHES.md (test PC, lane 1 + lane 2: code 165.0 to 192.2 tok/s, same words).
- **Upstream files:** `src/llama-model-loader.cpp`.
- **Re-check on rebase:** `select_weight_buft`; lane 2's FLYX buffer type name.

### 0281-upstream-qwen4: Qwen4 35B-A3B tokenizer, template and parser (upstream #33626)
- **On.** Upstream #33626 (MIT), hand-merged with 0192 and 0276.
- **What:** the `qwen4` pre-tokenizer, the Qwen 4 chat template, its tool-call and thinking parsing, `reasoning_effort: "off"`, the 35B-A3B size label, dense blocks sized by each layer's `n_ff`.
- **Upstream files:** `src/llama-vocab.cpp`, `src/models/qwen4exp.cpp`, `common/parsers/qwen3-coder.cpp`, `tools/server/server-common.cpp`, `conversion/qwen4exp.py`, `gguf-py/gguf/constants.py`, `models/templates/Qwen4-35B-A3B.jinja` (new), `tests/test-chat.cpp`.
- **Re-check on rebase:** drop the upstream parts once the base has #33626; keep our dense-path scale tensors and QSA list.

### 0283-flyx-glu-q8: SWIGLU and the next FLYX round's 8-bit staging in one kernel (`GGML_CUDA_FLYX_GLU_Q8=1`)
- **Off unless `GGML_CUDA_FLYX_GLU_Q8=1`** (needs 0232's and 0233's keys). After FLYX's fused staging (enwove/flyx, Apache-2.0), like 0234.
- **What:** 1-16 rows, f32 rows a multiple of 32, 16-byte aligned, and only when the next node is that FLYX round: one kernel does SWIGLU and the staging, the round skips its own.
- **Words:** the same bits (SWIGLU is unary.cu's expression; staging is 0234's).
- **Upstream files:** `ggml/src/ggml-cuda/ggml-cuda.cu`, `ggml/src/ggml-cuda/flyx-norm.{cu,cuh}`.
- **Re-check on rebase:** ggml-cuda.cu's fusion checks around SWIGLU.

### 0284-upstream-qwen4-mtp: Qwen4's MTP head as the reference runs it (upstream #33778, #33702)
- **On.** Upstream #33778 and #33702 (MIT).
- **What:** the MTP hidden input's RMS norm over the whole hc*n_embd width (it ran per stream, so drafts were worse, never the words), and `eh_proj` as one matmul over all streams and tokens.
- **Upstream files:** `src/models/qwen4exp.cpp`.
- **Re-check on rebase:** drop it once the base has both.
- **Tests:** test-llama-archs qwen4exp (does not run the MTP head). Guesses kept on a card: unproven in our lab, as we have yet to test.

### 0291-standin-bench: the cloud stand-in for the owner's desktop (no engine change)
- **What:** `.github/workflows/standin.yml` + `lamplight/bench/standin/`. GitHub builds `llama-server`, `test-round-rows`, `test-backend-ops` for CUDA (sm_120, static) and Vulkan (LunarG SDK glslc) in `nvidia/cuda:12.8.1-devel-ubuntu24.04` as a free check, then queues `requests/<run>.json` on branch `standin-queue`. The owner's laptop runs `dispatch.mjs` (RunPod key only there): $10 floor, rents a card (RTX 5090, then 5080, L40S, RTX PRO 5000/6000 Blackwell; same image; the pod builds CUDA for the card's compute capability; no card free = the request waits and is retried every 10 min until 12 h old; it reloads itself from lamplight-next (new tests held until running pods end; requests that fit 16 GB left to npc-runner.mjs and npc's job queue), rolling back a copy that fails at start), pushes the status and the summary so far to `standin-results` at every step (live), then the final results, and deletes the pod. The pod runs `start.sh` / `pod-bench.sh`, which builds the same commit with the same flags.
- **Start:** a commit line `Standin: go` (or `Standin: build` for builds only), or Run workflow. Up to 3 pods at once (`MAX_PODS`).
- **Memory like the desktop:** `vram-hold.cu` keeps `STANDIN_FREE_MIB` (repo variable, default 15360) free, for CUDA and Vulkan alike, so GUPPI (0287) plans for a 16 GB card.
- **Rows:** `{cu,vk}-g-{plain,mtp}` (GUPPI on, Turbo off, prompts a b c + d ~16K tokens), `{cu,vk}-cal-{plain,mtp}` (the desktop reference flags; `calibration.json`), `rr-*`, `tbo-*`; extra rows from `Standin-Rows:`.
- **Qwen 4 MTP heads (Dec 8):** an extra row's args may name `$Q4OLD` / `$Q4NEW`. `pod-bench.sh` then starts `q4-heads.sh` beside the builds (fetching `q4-heads.*` from the commit when the dispatcher's kit list lacks them): `q4-heads.py` finds the newest "Update MTP weights" commit of `Qwen/Qwen4-35B-A3B` and the upload before the first such commit (Qwen pushed the update twice, Dec 7 and Dec 8, same bytes), streams only the shards that hold `mtp.*`, `embed_tokens`, `lm_head` or changed, hashes every tensor (main unchanged check, `q4heads-check.txt`) and writes one small HF folder per upload; `convert_hf_to_gguf.py --mtp` (0276 qwen4exp, `mtp_only`) makes MTP-only GGUFs, which qwen4exp loads as a draft (`nextn_flags`: no trunk layer = MTP-only), and a CPU `llama-quantize --tensor-type-file` gives them the shipped head's types (Q8_0 from the converter if that fails). The first row that needs a head waits for it. `KEYS=` in a row's env picks the prompts; `HOLD=off` stops the vram-hold from that row on (whole card).
- **Re-check on rebase:** the flags in `pod-bench.sh` (`--spec-type`, `-dev`, `--no-webui`), the keys `GGML_CUDA_FLYX_ROUNDS`, `GGML_CUDA_FLYX_STAGE_ONCE`, `GGML_VK_EXACT_ROUNDS`, `LLAMA_RS_REPLAY`, `LLAMA_GUPPI`, GUPPI's `POST /context {"guppi":true}`, and `test-round-rows`' `--exact`.
- **Tests:** `summarize.py` on made-up results; `dispatch.mjs` end to end against a local stand-in for RunPod and git (rent, status, results pushed, pod deleted, old request skipped) (cloud). The first real run, and how well the desktop estimate tracks the desktop: unproven in our lab, as we have yet to test.

### 0297-tool-limits: how big a tool result and how long a reply a brain handles well (no engine change)
- **Why:** the Models project's ask (Dec 7 2026): the largest tool result and reply that Qwen 4 35B-A3B handles well on a 16 GB card under GUPPI, so its lessons stay inside it.
- **What:** `lamplight/bench/standin/tool-limits.py`, row `tl-35b` in `pod-bench.sh` (start with `Standin-Runs: tl-35b`). The server starts with `LLAMA_GUPPI=1` only. Tool results of 2K to 256K tokens (agent chat with a tool call; 5 planted fact pairs at set depths; falls back to the user message if the template refuses the tool role), then replies of 1K to 16K and one forced 16K (speed and repeats by quarter). The brain file is found from the Hugging Face listing (`TL_HF`, `TL_QUANT`). `need_27b` (`tl-*` rows need no 27B). `summarize.py` adds `tl-summary.txt`.
- **Desktop:** `lamplight/bench/standin/tool-limits-desktop.ps1` runs it as one desktop job-queue job (finds the newest CUDA `llama-server.exe` and the UD-Q4_K_XL file under `TL_ROOT`, pre-reads the brain, `LLAMA_GUPPI=1` only, 75-minute limit, heartbeat, cleans up its server).
- **Engine:** nothing changes. It reads GUPPI's plan (`POST /context {"guppi":true}`), `/props` n_ctx, `/tokenize`.
- **Re-check on rebase:** the chat template's tool role for Qwen 4, `/props` `default_generation_settings.n_ctx`, the streamed `timings` fields.
- **Tests:** plumbing against a tiny made-up brain on the processor (cloud, Dec 7). The real numbers come from the pod run; until then unproven in our lab, as we have yet to test.

### 0294-trainable-arch-map: every architecture's GGUF to HF map, measured (no engine change)
- **Why:** the owner's rule (Dec 7 2026): every architecture Lamplight runs must be fully trainable in the lab, all experts included, so the lab's trainer needs each GGUF's way back to HF weights and to know which can't make the trip.
- **How:** `lamplight/tests/trainable-roundtrip.py` builds a tiny random model per converter class from transformers' own config class (`shrink`, `ARCH_CFG`, `ARCH_EXTRA` adds MTP layers transformers doesn't build), gives every element a unique value, runs our `convert_hf_to_gguf.py` in a child process (tokenizer stubbed; `--mmproj` for towers), and finds each HF value in the GGUF by its bits (`analyse`: exact bits first, then `x+1`, `-exp(x)` and the like on what is left, one ulp). A bf16 twin goes through `--outtype bf16` and is rebuilt with that map (`rebuild_check`). `check_mxfp4` proves the gpt-oss and compressed-tensors MXFP4 repacks are bit permutations. `--maps` writes `lamplight/trainable-arch/` (ARCHES.md, NAME-MAPS.md, RESULTS.tsv).
- **Engine:** nothing changes. The page reads `src/llama-arch.cpp` (`LLM_ARCH_NAMES`) and `gguf-py` (`MODEL_TENSORS`) for the list of architectures and their parts.
- **Re-check on rebase:** re-run the script when `conversion/`, `gguf-py/` or transformers change; any new `modify_tensors` transform that is not a slice, stack, concat, transpose, permutation or one of `TRANSFORMS` shows up as CHECK.
- **Tests:** the script is the test. Dec 7 2026, cloud, transformers 5.26: see TRAINABLE-ARCH-MAP.md.

### 0296-qwen-tool-long-code: Qwen tool calls carry long code whole
- **On by default** (repairs). `LLAMA_TOOL_ARG_LOOKAHEAD=0`: a string argument ends at the first `\n</parameter>\n` again. `LLAMA_TOOL_KEEP_TAIL=0`: text the tool rules can't read is dropped again.
- **Why:** the Models project's ask A3 (Dec 7): check that Qwen 4 tool calls carry long multi-line code intact (backslashes, quotes, Unicode maths, 4,000-character arguments) in the JSON and `<function=...>` forms.
- **How:** `common/parsers/qwen3-coder.cpp`, tool branch. `arg_string`: `until_one_of({"\n</parameter>\n<parameter=", "\n</parameter>\n</function>"})` then a `tool_arg_close` of `"\n</parameter>\n"` plus a `peek` of the next `<parameter=` or `</function>` (atomic, so a stream never closes the string before it knows; GBNF drops the peek). Key off: the old `through(until("\n</parameter>\n"), arg_close)`. The parser's end gains `p.gbnf(p.content(p.rest()), "")`: whatever the rules stop short of becomes content, and the grammar never sees it.
- **Words:** the grammar changes only for code holding a `\n</parameter>\n` line not followed by the next parameter or `</function>` (before, the model was forced to close the argument there). Every other output is parsed as before.
- **Limits:** code holding `\n</parameter>\n<parameter=` or `\n</parameter>\n</function>` still ends the argument (Qwen's format has no escape). A call cut by the token limit keeps unfinished JSON arguments with finish reason `length` (dropping it would break the stream's diffs, `compute_diffs` refuses fewer calls).
- **Upstream files:** `common/parsers/qwen3-coder.cpp`, `tests/test-chat.cpp`.
- **Re-check on rebase:** `qwen3-coder.cpp`'s `arg_string`/`arg_close` and its final `return`; `common_chat_peg_mapper::map`'s handling of `TOOL_ARG_CLOSE` (closes the string quote) and of several `content` nodes (joined).
- **Tests:** `test-chat` `test_qwen4_long_code_tool_calls`: run_code (language, code, tests) with Python/LaTeX, Lean and JavaScript (CRLF) payloads over 4,000 characters, thinking on and off, two calls in a turn, a JSON-valued `tests` list, a string-or-null argument that looks like JSON, the history rendered from an OpenAI JSON arguments string, a `</parameter>` line in code, the JSON form and text after a call kept. Each one streamed a codepoint at a time, matched against the grammar, and rendered back through the template. Dec 7 2026, cloud CPU: all chat tests pass (test-chat, test-chat-peg-parser, test-chat-auto-parser, test-chat-template).
- **Open:** when a real Qwen 4 file is out, one llama-server run with the Models project's `run_code` tool and a long Lean/LaTeX task, checking the arguments byte for byte (unproven in our lab, as we have yet to test). A cloud CPU run of a small Qwen 4 quant is enough. (From its finished handoff, removed in 0316.)

### 0298-no-data-out: nothing goes out unless the owner asks (on)
- **Why:** the owner's rule: nothing Lamplight ships or starts sends usage data. The engine has no telemetry, but `-hf` asked the Hub on every start, the User-Agent carried the build, the server fetched web-address media, and the web UI loaded code from a CDN and pictures from any host.
- **How:** `common/download.cpp`: `common_download_get_hf_plan` tries the HF cache first (`hf_plan_resolved`, quiet `get_hf_plan_from`), `common_download_file_single` uses a file on disk with no HEAD, `common_download_user_agent()` = `Lamplight` (also `common/hf-cache.cpp` `api_get`), `common_download_net_refresh()` reads `LAMPLIGHT_NET_REFRESH`. `tools/server/server-common.cpp` `handle_media`: web addresses refused unless `LAMPLIGHT_REMOTE_MEDIA=1`. `tools/ui`: `utils/heic-to-jpeg.ts` (browser decoder, no CDN), `MarkdownContent/plugins/rehype/block-remote-media.ts` (picture -> link), `MarkdownContent/safe-html-config.ts` (DOMPurify hook: remote src/srcset/poster and CSS `url()` dropped), `utils/search-results.ts` (`faviconForUrl` returns null). Build: `lamplight/ci/build-ui.sh`, `.github/workflows/lamplight.yml` (Windows and Linux CPU jobs), `lamplight/ci/linux-build.sh`, all with `-DLLAMA_USE_PREBUILT_UI=OFF`.
- **Words:** no change (no model code touched).
- **Keys:** `LAMPLIGHT_NET_REFRESH=1` (Hub check for a newer copy on start), `LAMPLIGHT_REMOTE_MEDIA=1` (server fetches web-address media).
- **Upstream files:** `common/download.{h,cpp}`, `common/hf-cache.cpp`, `tools/server/server-common.cpp`, `tools/ui/src/...`, `scripts/ui-assets.cmake` (read, not changed).
- **Re-check on rebase:** grep the new base for outbound calls: `common_remote_get_content`, `common_http_client`, `get_repo_files`, `User-Agent`, and in `tools/ui/src` every `fetch(`, `import(` of a URL, `https://` constant and `<img>` path; check that `scripts/ui-assets.cmake` still takes `tools/ui/dist` first; re-run `lamplight/tests/no-data-out.py` and `lamplight/ci/build-ui.sh`.
- **Tests:** `lamplight/tests/no-data-out.py` (+ `no-data-out-media.cpp`), `tools/ui/tests/unit/no-data-out.test.ts`, `tools/ui/tests/client/markdown-content-sanitize.svelte.test.ts`.

### 0300-cuda-arange-check: CUDA's support check of ARANGE reads no source (on, a fix)
- **Why:** draft-mtp crashed on Qwen 4 at load and inside `--fit on`'s memory probe (Lightsmith's report, Dec 7).
- **How:** `ggml/src/ggml-cuda/ggml-cuda.cu`, `ggml_backend_cuda_device_supports_op`: `GGML_OP_ARANGE` returns `op->type == GGML_TYPE_F32` before the PAD_REFLECT_1D / TIMESTEP_EMBEDDING / LEAKY_RELU group that 0182 gave a `src[0]` check. Who builds an arange: `src/llama-graph.cpp` (the conv rollback slots, `[TAG_RECURRENT_ROLLBACK_SPLITS]`, when `n_rs_seq` > 0 without replay), `src/models/glm5-next.cpp`, `dflash.cpp`, `minimax-m3.cpp`.
- **Test key:** `LLAMA_TEST_N_RS_SEQ=N` in `common/common.cpp` (`common_context_params_to_llama`), rollback states without drafting.
- **Re-check on rebase:** with 0182 dropped (upstream b12928+), check upstream's own `supports_op` for ARANGE.
- **Tests:** the mtp-q4 kit's jobs 03 (crash) and 04 (fixed) on a rented card (kit removed in 0316; last at commit a3bacc61f); any arange graph under `test-backend-ops -o ARANGE`.

### 0303-health-loading: the health check says "starting" while the model loads (`LAMPLIGHT_HEALTH_LOADING`)
- **Why:** RunPod's serverless load balancer (Lightsmith's A8 worker) reads 204 as initializing and any code but 200/204 as unhealthy; upstream answers 503 while loading, so a loading worker looked dead.
- **How:** `tools/server/server-http.cpp`, `server_http_context::init_listener`: `health_loading_status` reads the key once (200..299, else 0 = off); `middleware_server_state` answers a GET of `/health`, `/v1/health` or `AIP_HEALTH_ROUTE` with that code (no body for 204) while `is_ready` is false. Other routes keep 503.
- **Words:** no change (server status only).
- **Re-check on rebase:** `middleware_server_state` and the public health paths (`get_public_endpoints`).
- **Tests:** `lamplight/tests/health-loading.py <llama-server> <tiny.gguf>` (tiny brain from `responses-tools-brain.py`), 4 of 4.

### 0305-table-keep: a live row mask for the word-pair table (`LLAMA_TABLE_KEEP`, Models ask A11)
- **Why:** Models sweeps how much of Qwen 4's word-pair table (`per_layer_token_embd`, ~11.5 GB at IQ4_NL) can go before quality drops, from one file, before building any smaller table (A12 banded widths waits on this sweep).
- **Environment keys (off unless set):** `LLAMA_TABLE_KEEP=<file>` (flag `--table-keep FILE`, `common/arg.cpp`, printed in `--help`); `LLAMA_TABLE_KEEP_TILE=N` (ids are tiles of N rows, default 1); `LLAMA_TABLE_KEEP_TOP=P` (first P percent of the table's tiles from an ordered list). `LLAMA_TABLE_COUNT=<out.u32>` (A11b: one uint32 read count per row, before the mask, written at exit by `~llama_table_count`).
- **Files:** new `src/llama-table-keep.{h,cpp}` (`llama_table_list_read`: text / `.u32` / `.bits` lists, also for 0306 (PR 83); `llama_table_keep_from_env`: one bit per tile, `fill_row`, lookup counters; `llama_table_count`); `src/llama-model.{h,cpp}` (`per_layer_tok_embd_keep`, made after the table windows, qwen4exp only, else `NOT USED`); `src/models/qwen4exp.cpp` (`llm_graph_input_qwen4exp_ple::set_input`: the count's `add` first, then dropped ids become `fill_row` and get 0 in the `keep` input before the prefetch; `build_inp_ple`: `ggml_mul(emb, keep)` after the scale); `src/CMakeLists.txt`.
- **Words:** every row kept gives the same words (x * 1.0 is exact). Dropped rows read as zeros, exactly (checked against a copy of the brain with those rows zeroed in the file).
- **Safety:** a list that can't be read, a bad id or a bad TILE/TOP stops the load; ids past the table's end are ignored with a warning. With 0030's window, dropped rows are never read from the drive.
- **Re-check on rebase:** `llm_graph_input_qwen4exp_ple::set_input` (the keep step must stay before `llama_prefetch_rows`) and `build_inp_ple`.
- **Tests:** `lamplight/tests/table-keep.py <built checkout> [work]` (tiny qwen4exp brain from `test-llama-archs`, table made 40x louder so dropped rows change the words).

### 0312-ergo: Amazon Ergo, and cut Ergo with a different expert count per layer
- **Why:** Lightsmith's Forge exports Ergo cuts as GGUF and needs a Lamplight release that knows the `ergo` arch; the Models project's Wicked Ergo plan (Bob PR 474) cuts experts per layer, so each layer keeps its own count.
- **How:** upstream #33485 (merged Dec 2) as it is, plus open #33735 (per-layer `expert_count`), hand-merged onto b12359's graph helpers (extra scale arguments). `llama_hparams::n_expert_arr` holds each layer's count, `n_expert` is the largest; `src/models/ergo.cpp` sizes each layer's router, bias, experts and expert norms by `n_expert_layer(il)` and passes it to `build_moe_ffn`. `build_moe_ffn` gathers each picked expert's own output norm (`ffn_post_exp_norm [n_embd, n_expert]`) for Ergo. Converter: `conversion/ergo.py` merges the residual gates into the post norms and `*_resid_scale`, repacks MXFP4 experts, and (ours) writes per-layer counts from `num_experts_per_layer` or the stored tensors' shapes.
- **Where it hooks:** `src/models/ergo.cpp` (new), `src/models/models.h`, `src/llama-arch.{h,cpp}`, `src/llama-model.{h,cpp}` (mapping, RoPE type, `load_hparams` expert checks, `print_info`), `src/llama-hparams.{h,cpp}`, `src/llama-graph.cpp` (`build_moe_ffn` post expert norm), `src/llama-model-saver.cpp`, `src/models/inkling2-loop.cpp` (copies the new array), `gguf-py` (arch, tensors, `add_expert_count` takes a list), `conversion/{__init__,ergo}.py`, `tests/test-llama-archs.cpp`, `tests/fusion/MTL.csv`.
- **Cut brains and our expert features:** `llama_hparams::n_expert_varies()`; the MoE copy cache (`llama-context.cpp`, where it is made), `set_expert_used` (0013), `llama_adapter_emask::apply` (0001), `llama_adapter_dials::apply` (0003) and `llama_expert_tiers_pin_warm` (0020) refuse such a brain with a log line. `build_moe_ffn`'s own Lamplight hooks already skip a layer whose count is not `hparams.n_expert`. Making them per-layer is the next step if the Forge wants live masks or the drive tier on a cut Ergo.
- **Words:** other brains unchanged (all `test-llama-archs` archs pass). Ergo matches transformers (max KLD 1e-6).
- **Re-check on rebase:** drop the upstream parts once b12359 is behind #33485 and #33735; if #33735 merges in another form, keep file compatibility (`ergo.expert_count` as an array with 0 for dense layers) and our dense-layer change (it refuses scalar files as of a81f5a8).
- **Tests:** `test-llama-archs -a ergo` (on a card: stand-in rows `tla-cuda`, `tla-vk`, `TLA_ARCHS` regex, in `lamplight/bench/standin/pod-bench.sh`); `lamplight/tests/ergo-hf-match.py build/bin` (needs torch and transformers 5.27+); `lamplight/tests/trainable-roundtrip.py --out DIR ErgoForCausalLM`.

### 0314-readme-tidy: front README and the lamplight/ folder (no engine change)
- **Why:** the README still described build 44-47 and quoted speeds from before the fresh-server fix; Lamplight's own scripts and settings sat loose in `lamplight/`.
- **How:** `README.md` rewritten; `lamplight/README.md` added (folder guide). Moves: `lamplight/tools/{export-patches.sh,try-newer.sh}`, `lamplight/ci/{watch.json,lamplight-vulkan.json}`. Paths updated in `.github/workflows/{lamplight.yml,lamplight-newer.yml,llama-copy.yml}`, `lamplight/ci/{try-newer-ci.sh,watch-engines.sh}`, the scripts' own usage lines, PATCHES.md, ENGINE-MAP.md and llama-cpp-map.md.
- **Words:** no change.
- **Re-check on rebase:** nothing upstream. Scripts run from the repo root, so the moves change no behaviour; the release zip keeps `lamplight-vulkan.json` beside `ggml-vulkan`.
- **Tests:** `bash -n` on the moved scripts; workflow paths checked with `git grep`.

### 0316-tidy-removals: finished kit and handoff removed (no engine change)
- **What:** `lamplight/bench/mtp-q4/` (the Qwen 4 draft-mtp crash kit; 0300 fixed the crash, its run ended; last at a3bacc61f) and `lamplight/handoffs/qwen-tool-long-code.md` (0296 merged; its one open item is in 0296's section). The owner's ok, Dec 7.
- **Words:** no change.

### 0319-mtp-head-id: which MTP head a GGUF carries (no engine change)
- **What:** `lamplight/tools/mtp-head-id.py` parses the GGUF header itself (no gguf-py needed, split files by their first part), hashes names and bytes of the F32 tensors `blk.N.nextn.enorm.weight`, `nextn.hnorm.weight`, `attn_q_norm.weight`, `attn_k_norm.weight` for every NextN block, and looks the first 16 hex digits up in `KNOWN`. Exit 0 known, 1 unknown, 2 no MTP head. `--hf repo@rev:part1,part2` reads the same from Hugging Face with range requests.
- **Why norms:** the quantized tensors differ per quant; norms stay F32 in every quant and converter (bf16 -> f32 is exact). All 31 MTP tensors changed in Qwen's update (stand-in run, PR #100), norms included.
- **Table:** `.github/workflows/mtp-head-id.yml` (push to the tool or the workflow, or Run workflow) prints the fingerprints of Unsloth's UD-Q4_K_XL and Q8_0 before and after Dec 7 and of their `MTP/` files as notices.
- **Re-check on rebase:** the NextN tensor names in `src/llama-arch.cpp` (`LLM_TENSOR_NEXTN_ENORM`, `_HNORM`).
### 0336-cvector-qwen4: llama-cvector-generator reads Qwen 4's wide layer output
- **Why:** Models (handoffs #70) wants a refusal direction for Qwen 4 35B-A3B; the generator only read `l_out-<il>`.
- **How:** `tools/cvector-generator/cvector-generator.cpp`: `cb_eval` also asks for `l_last-<il>` (3D, rows = ne[2]);
  `callback_data::save_tensor_for_layer` keeps a 3D tensor as the mean over ne[1] (the hc streams), [n_embd, n_tokens].
- **Upstream files:** `tools/cvector-generator/cvector-generator.cpp`.
- **Re-check on rebase:** if upstream renames qwen4exp's layer output or the generator's callback.
- **Tests:** `lamplight/tests/cvector-qwen4.py`.

### 0347-cvector-layer-slots: llama-cvector-generator keeps each layer by its number
- **Why:** Models (handoffs #85): on the real Qwen 4 35B-A3B the generator asserted `diff_filtered.size() == n_layers - 1`
  on the first pair. It counted on exactly n_layer - 1 outputs of n_tokens rows, in order; a prompt read in several
  steps (ubatches) gave none, and 0336 read a one-row wide step ([n_embd, hc, 1], 2D to `ggml_n_dims`) as hc rows.
- **How:** `tools/cvector-generator/cvector-generator.cpp`: `callback_data::layer_of` reads il from `l_out-<il>` /
  `l_last-<il>`; `cb_eval` asks only for il < n_layer - 1; `save_layer(t, il, wide)` appends the step's rows to
  `pos_rows` / `neg_rows[il]` (whole-prompt read replaces, overflow starts over), `l_last` = hc-wide by name, strided
  reads for views; `complete()` checks every layer has n_tokens rows, else `main` prints which and exits 1;
  `calc_diff()` builds the diffs from the slots. `train_context` and PCA/mean are unchanged.
- **Upstream files:** `tools/cvector-generator/cvector-generator.cpp`.
- **Re-check on rebase:** upstream's `callback_data` / `cb_eval` (this replaces `save_tensor_for_layer`).
- **Tests:** `lamplight/tests/cvector-qwen4.py` (steps of 3 and 1 token rows).
  Real Qwen 4 35B-A3B on a 16 GB card, CUDA and Vulkan: passes (direction.1 .. direction.39, CUDA vs Vulkan cosine >= 0.9865).

### 0330-refusal-dial-inkling: Inkling 2 gets control vectors and the refusal dial; the dial's names are kept (off)
- **Why:** Bob's follow-up (handoffs #63): Inkling 2 had no `build_cvec`; Bob reads the `refusal` echo as the sign the dial exists.
- **How:** `src/models/inkling2.cpp`: `build_inputs` calls `build_cvec(cur, -1)` after the embedding norm and names it
  `model.input_embed`; `build_layer` calls `build_cvec(cur, il)` after the residual add, before `l_out` (the looped
  `inkling2_loop.cpp` builds every pass through `build_layer`, so its cache slots get it by slot index).
  `tools/server/server-context.cpp` `set_refusal`: the `mtp` place only when `llama_model_n_layer_nextn(model_tgt) > 0` or an
  MTP guesser context is loaded.
- **Kept names (promise to Bob):** request keys `direction`, `weights`, `strength`, `mode`, `gate`, `off`; answer `refusal`
  with `places` (`at`, `layer`, `direction`, `weight`). Rename only after a handoff to Bob, the old name working for a release.
- **Upstream files:** `src/models/inkling2.cpp`, `tools/server/server-context.cpp`.
- **Re-check on rebase:** if upstream adds `build_cvec` to inkling2, keep one call per layer.
- **Tests:** `lamplight/tests/refusal-dial.py` (inkling2 brain added).

### 0329-refusal-dial: Bob's live refusal dial, a gated projection set without a reload (off)
- **Why:** Bob's cube menu (handoffs #58, Dec 13) wants a light refusal switch; stock control vectors needed a reload per switch.
- **How, engine:** `src/llama-adapter.{h,cpp}`: `llama_adapter_cvec::gate_set` keeps per place (p = il + 1: 0 = word
  lookup, n_layer + 1 = MTP layer) a unit direction and direction * scale (`gate_init` puts each pair on that layer's
  buffer type), `gate_apply` (called at the end of `apply_to`, so from every `build_cvec`) adds, only where the place's
  scale is not 0: `mul_mat(r, x)` (F32 accumulate), `relu` when gated, `repeat` + `mul`, `sub`; a wide residual is read as
  rows of n_embd. `src/llama-context.{h,cpp}` `set_adapter_cvec_gate` (sets `sched_need_reserve`, so reused graphs go),
  `include/llama.h` `llama_set_adapter_cvec_gate`. Graphs: `src/models/qwen35.cpp`, `qwen35moe.cpp` (`build_cvec(inpL, -1)`
  after the word lookup, `build_cvec` in `graph_mtp` after its word lookup and after `mtp_post_ffn`); `qwen4exp.cpp`
  (`build_cvec(res_hc, il)` after each layer, before `l_last`; the word lookup; `graph_mtp`'s word lookup and its residual).
- **How, server:** `common/arg.cpp` `--refusal-dial` (env `LAMPLIGHT_REFUSAL_DIAL`) sets `common_params::refusal_dial`;
  `get_res_props` answers `refusal_dial`. `post_context` knows `"refusal"`; `SERVER_TASK_TYPE_CONTEXT` handles it first
  (501 with the key off, alone only), `set_refusal` reads the file with `common_control_vector_load` (n_layer + 1, so a
  `direction.n_layer` for MTP loads), maps places and weights, refuses while a slot is busy, keeps `refusal_dirs/scales/gated`,
  and `refusal_apply` sends it to `ctx_tgt` and to `ctx_dft` when that is an MTP guesser (no draft model, or an MTP head of
  the same size); prompt caches emptied. `load_model` puts it back after the guesser is made (a remade context or a wake).
- **Also:** `common/arg.cpp` `--control-vector-scaled` splits each item at its last `:` (Windows paths).
- **Words:** off / nothing set / strength 0: the graph is the plain one, words are plain decoding's.
- **Upstream files:** `include/llama.h`, `src/llama-adapter.{h,cpp}`, `src/llama-context.{h,cpp}`, `src/models/qwen35.cpp`,
  `src/models/qwen35moe.cpp`, `src/models/qwen4exp.cpp`, `common/arg.cpp`, `common/common.h`,
  `tools/server/server-context.cpp`, `tests/CMakeLists.txt` (target `test-refusal-dial`), `tests/test-llama-archs.cpp` (`<functional>` for MSVC).
- **Re-check on rebase:** upstream's `llama_adapter_cvec` (layer 0 has no tensor; tensors for il < n_layer only); every
  `build_cvec` call; when upstream adds `build_cvec` to `qwen4exp` or a Qwen 4 arch, keep one call per layer.
- **Tests:** `lamplight/tests/refusal-dial.py` (+ `refusal-dial-step.cpp`); stand-in rows `lt-refusal-cuda`, `lt-refusal-vk`.

### 0331-ple2: a second hash head into freed rows of the word-pair table (Models, word-table model 1b)
- **Why:** Models trains a second n-gram hash head that reuses table rows freed by their A11 sweep (handoffs #59, Dec 14).
- **Keys (in the file):** `qwen4exp.ple2.n_heads` (0 = off), `.ngram_size` (default 3, 1 to the PLE n-gram size), `.layer_multipliers`, `.head_slots`.
  Tensors `ple2_rows` (I32), `ple2_token_mask` (I8), `blk.N.ple2_proj`, `blk.N.ple2_gate` (`src/llama-arch.{h,cpp}`, `gguf-py/gguf/constants.py`,
  `gguf_writer.py` `add_ple2_*`).
- **How:** `src/models/qwen4exp.cpp` `load_arch_hparams` (keys, slot offsets), `load_arch_tensors` (the four tensors, type checks);
  `src/llama-model.cpp` reads rows and mask to the host after load (`ple2_rows_host`, `ple2_mask_host`, bitset `ple2_hidden`; a row past the table
  stops the load). `llm_graph_input_qwen4exp_ple::set_input` hashes `ctx[0..m-1]` into slots (`idx2`) and sets cover (all masks 1);
  the keep step (0305) also zeros first-head lookups on hidden rows (`keep` input made when 0305's mask or ple2 is on); one prefetch for both heads.
  `build_inp_ple` makes `ple2_emb` (`get_rows`, the table's scale, `* cover2`, reshaped to {head_dim * n_heads, T}); `build_ple` adds (0333 moved this to `build_ple2_add`, run on every listed layer)
  `ple2_gate * (ple2_proj x ple2_emb)` to every hc stream. `src/models/models.h` graph member `ple2_emb`. Converter `conversion/qwen4exp.py`.
- **Words:** files without the keys: unchanged. Gate 0: the zeroed-rows copy's words exactly (x + 0 is exact).
- **Re-check on rebase:** the n-gram `ctx` vector in `set_input` (the head reads the same window as head 1); `build_ple`'s return shape.
- **Tests:** `lamplight/tests/ple2.py <built checkout> [work]`.

### 0335-guppi-vk-parity: GUPPI on Vulkan as on CUDA (the owner, Dec 17)
- **Key:** `LLAMA_GUPPI_HEAT_SLOW_C` (default `LLAMA_GUPPI_HEAT_C` - 15). `tools/server/server-guppi.h` `guppi_live::heat_slow_c`.
- **Key 3:** `LLAMA_GUPPI_VK_LEND=1`. `ggml/src/ggml-vulkan/ggml-vulkan.cpp` `ggml_backend_vk_buffer_from_ptr` (after `ggml_backend_vk_buffer_get_base`, which returns the context's `sub_base` for a lent part; `free_buffer` only drops the shared VkBuffer), reg proc address `ggml_backend_vk_buffer_from_ptr`; `ggml-vulkan-types.h` `ggml_backend_vk_buffer_context::sub_base`; `src/llama-moe-cache.cpp` lend lookup (after the rpc one); GUPPI `can_lend`. **Re-check on rebase:** the Vulkan buffer interface and `vk_tensor_offset` (offsets from `vk_ptr_base`).
- **Key 2:** `LLAMA_GUPPI_VK_WARM` (on with GUPPI on Vulkan) sets `LLAMA_WARMUP_FULL_STEP=1`: `common/common.cpp` `common_init_from_params` warm-up pads its tokens to one whole step (`llama_n_ubatch`). `LLAMA_GUPPI_VK_MARGIN_MIB` (default 1024): `guppi_plan_load`, after the card list, raises `margin` when a card's reg is named Vulkan and `LLAMA_GUPPI_MARGIN_MIB` is unset (tests: `LLAMA_GUPPI_TEST_BACKEND=Vulkan`). `LLAMA_GUPPI_FREE_FIX` (on): `tools/server/server-context.cpp` GUPPI tick spill block also fires when `guppi_free_now_mib` < `llama_live_guard_margin_mib` while idle, and drops a spill while the card has 512 MiB over that (test key `LLAMA_GUPPI_TEST_FREE`); `guppi_settle_at_load` (from `guppi_start`, with `LLAMA_WARMUP_FULL_STEP`) remakes the context with a bigger `LLAMA_MOE_CACHE_FILL_SPARE_MIB` until free >= kept + `LLAMA_GUPPI_SETTLE_HEADROOM_MIB` (512), twice at most. `LLAMA_VK_SCRATCH_LOG=1`: `ggml-vulkan.cpp` `ggml_vk_preallocate_buffers` logs scratch growth with the op (`vk_scratch_op`, set in `ggml_vk_build_graph`), `ggml-vulkan-buffers.cpp` `ggml_vk_ensure_sync_staging_buffer` logs host staging growth; 128 MiB and up always.
- **Live guard:** `src/llama-live-guard.cpp` `check_edge`: a spill counts only while the card has less than `margin` + 512 MiB free.
- **Cards:** `guppi_plan_load` "the cards": `p.devices` (-dev) if set, else GPU-type devices, IGPU only when none (mirrors `llama_model_load`'s pick in `src/llama.cpp`; re-check on rebase).
- **How:** `guppi_live::tick` heat block: `slow` needs `n_slow >= 3` and a reading of at least `heat_slow_c`, or no reading (`heat_c < 0`).
- **Words:** waits only; same words.
- **Re-check on rebase:** ours only (server-guppi).
- **Tests:** `lamplight/tests/guppi.py` (heat block).

### 0373-guppi-vk-ring: GUPPI sends Vulkan's uploads from RAM through the host ring, read-ahead on its own thread (LLAMA_GUPPI_VK_RING)
- **Where:** `tools/server/server-guppi.cpp` experts-in-RAM branch, right after 0339's `LLAMA_MOE_PINNED_UPLOAD_VK` block: sets `GGML_VK_UPLOAD_RING_MIB=256` and `LLAMA_MOE_CACHE_READ_AHEAD_THREAD=1` on Vulkan. `ggml/src/ggml-vulkan/ggml-vulkan.cpp`: `g_vk_ring_host_bytes` / `ggml_backend_vk_host_bytes` (after `vk_ptr_base`), counted in `ggml_vk_upload_ring_take` and `ggml_vk_cleanup`, proc address `ggml_backend_vk_host_bytes`. `src/llama-live-guard.cpp` `shared_use_mib`: takes it off with CUDA's pinned bytes.
- **Words:** same bytes in the same slots; same words (desktop rows r1, r3, t1-t3).
- **Re-check on rebase:** upstream's `set_tensor_async` staging path in ggml-vulkan (0339's ring sits in front of it); `ia_threaded` in `llama-moe-cache.cpp` `ia_init`.
- **Tests:** `lamplight/tests/moe-read-ahead.py` (thread rows), `lamplight/tests/vk-upload-ring.py`, `lamplight/tests/guppi.py`.

### 0406-moe-backward: the expert routing backward pass (GGML_OP_MUL_MAT_ID_BACK, batched GET_ROWS_BACK)
- **Where:** `ggml/include/ggml.h` (`GGML_OP_MUL_MAT_ID_BACK` after `GGML_OP_FLASH_ATTN_EXT_BACK`, `ggml_mul_mat_id_back`); `ggml/src/ggml.c`: `GGML_OP_NAME` / `GGML_OP_SYMBOL` (count 104), `ggml_mul_mat_id_back` (after `ggml_mul_mat_id`), `ggml_get_rows_back` (batched asserts, 4-D result), `ggml_compute_backward` cases `DIV` (repeat_back for a broadcast divisor), `MUL_MAT_ID`, `ADD_ID`, and `ggml_build_backward_expand`'s `ignore_src[2]` for both; `ggml/src/ggml-cpu/ops.cpp` `ggml_compute_forward_mul_mat_id_back` (before `get_rows_back`) and the batched `get_rows_back_f32` / `_f32_f16` loops, `ops.h`; `ggml-cpu.c` (forward switch, `n_tasks = n_threads`, work size: one row of K floats per thread); `ggml-cpu.cpp` `supports_op`; `ggml/src/ggml-rpc/ggml-rpc.cpp` `bob_wire_ops` (wire 106), `ggml/include/ggml-rpc.h` (count 104).
- **Words:** no change to any forward pass; only backward graphs use it.
- **Re-check on rebase:** upstream's `ggml_compute_backward` / `ggml_build_backward_expand` (if upstream adds its own MUL_MAT_ID backward, take theirs and keep the test), `ggml_get_rows_back`, the CPU `get_rows_back` kernels, the op enum tail (keep wire 106).
- **Tests:** `tests/test-backend-ops.cpp` (`test_mul_mat_id_back`, grad mode marks CUDA graphs with -1 ids "not supported" as eval mode does, `ggml_set_param(b)` in small F32 `test_mul_mat_id`, batched `test_get_rows` grad); `lamplight/tests/moe-backward.py` + `moe-backward-step.cpp` (links a shared build, or a static one's `ggml/src/**/libggml*.a` as on the stand-in pod); card rows `lt-moeb-cuda` / `lt-moeb-vk` (`lt_moeb` in `lamplight/bench/standin/pod-bench.sh`: the op checks, grad mode, the PyTorch check).

### 0407-moe-backward-cuda: MUL_MAT_ID_BACK and batched GET_ROWS_BACK on CUDA
- **Where:** `ggml/src/ggml-cuda/mmid-back.{cu,cuh}` (`ggml_cuda_op_mul_mat_id_back`, `ggml_cuda_mul_mat_id_back_supported`, kernel `k_mul_mat_id_back`); `ggml/src/ggml-cuda/getrows.cu` `k_get_rows_back_float` (batch loop over grid z; strided gradient and row ids, as the picks are a view of argsort's output) and `ggml_cuda_op_get_rows_back`; `ggml-cuda.cu`: include, `ggml_cuda_compute_forward` case, `supports_op` cases.
- **Words:** no forward change.
- **Re-check on rebase:** `convert.cuh` `ggml_get_to_fp32_cuda`, upstream's `getrows.cu` back kernel.
- **Tests:** `test-backend-ops -o MUL_MAT_ID_BACK`, `-o GET_ROWS_BACK`, `moe-backward.py . CUDA0` (card run pending).

### 0408-moe-backward-vulkan: MUL_MAT_ID_BACK and batched GET_ROWS_BACK on Vulkan
- **Where:** `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_id_back.comp` (new), `get_rows_back.comp` (batch loop over z), `vulkan-shaders-gen.cpp` (`mul_mat_id_back_<type>` in the `type_names` loop, after `get_rows_`); `ggml-vulkan-push-constants.h` `vk_op_mul_mat_id_back_push_constants`; `ggml-vulkan-types.h` `pipeline_mul_mat_id_back[GGML_TYPE_COUNT]`; `ggml-vulkan.cpp`: pipelines after `get_rows_back_f32` (`LT_MMID_BACK`), `ggml_vk_mul_mat_id_back_supported` / `ggml_vk_mul_mat_id_back` (before `ggml_vk_acc`), the `GET_ROWS_BACK` elements (z = batches), the graph node switch and `supports_op` cases.
- **Words:** no forward change.
- **Re-check on rebase:** `dequant_funcs.glsl` (`dequantize`, `get_dm`), `type_names`, upstream's `get_rows_back.comp`.
- **Tests:** as 0406 with a Vulkan build (`GGML_VK_VISIBLE_DEVICES=0` for llvmpipe).

### 0403-flash-attn-back: backward pass of flash attention, sparse top-k masks included (GGML_OP_FLASH_ATTN_EXT_BACK)
- **Where:** `ggml/include/ggml.h` (`GGML_OP_FLASH_ATTN_EXT_BACK` at the end of `enum ggml_op`, `ggml_flash_attn_ext_back`, `ggml_flash_attn_ext_back_offs`); `ggml/src/ggml.c` (op name and symbol tables, count 103; `ggml_flash_attn_ext_back` after `ggml_flash_attn_ext_get_lse`; `ggml_compute_backward` case `GGML_OP_FLASH_ATTN_EXT`, views of the packed result into q/k/v grads); `ggml/src/ggml-rpc/ggml-rpc.cpp` `bob_wire_ops` (105); `ggml/src/ggml-cpu/ops.cpp` `ggml_compute_forward_flash_attn_ext_back` (`ggml_fa_back_ctx`, before `ggml_compute_forward_moe_doorbell`), `ops.h`; `ggml/src/ggml-cpu/ggml-cpu.c` (forward switch, n_tasks, work size); `tests/test-backend-ops.cpp` `test_flash_attn_ext_back` (before `test_lightning_indexer`) and its cases in `make_test_cases_eval` (before lightning_indexer).
- **Words:** inference unchanged (runs only in backward graphs).
- **Re-check on rebase:** upstream's `ggml_compute_backward` / `ggml_build_backward_expand`, `ggml_flash_attn_ext_impl` (op params: scale, max_bias, softcap; src[3] mask, src[4] sinks, src[5] kv_rows), the CPU flash attention's ALiBi slope and softcap; a new upstream op shifts `GGML_OP_COUNT` and the rpc wire list.
- **Tests:** `test-backend-ops grad -o FLASH_ATTN_EXT` (CPU), `test-backend-ops -o FLASH_ATTN_EXT_BACK`, `lamplight/tests/fa-back.py`.

### 0404-flash-attn-back-cards: 0403 on CUDA and Vulkan
- **Where:** `ggml/src/ggml-cuda/fattn-back.{cu,cuh}` (new; `fab_rows`, `fab_keys`), `ggml-cuda.cu` (include, compute switch, `supports_op`); `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_back.comp` (new; spec constants PASS and KV_F16), `vulkan-shaders-gen.cpp` (`flash_attn_back_f32`), `ggml-vulkan-push-constants.h` (`vk_op_flash_attn_back_push_constants`, 128 bytes), `ggml-vulkan-types.h` (`pipeline_flash_attn_back[2][2]`), `ggml-vulkan-common.h`, `ggml-vulkan.cpp` (pipelines before the lightning indexer's, `ggml_vk_flash_attn_back` before `ggml_vk_lightning_indexer`, build-graph switch, `supports_op`).
- **Words:** inference unchanged.
- **Re-check on rebase:** ours only (the files are new); `ggml_vk_dispatch_pipeline` / `ggml_vk_sync_buffers` signatures.
- **Tests:** as 0403 (on CUDA0 / Vulkan0; software Vulkan needs `GGML_VK_VISIBLE_DEVICES=0`).

### 0405-fa-back-check: flash attention gradients against the non-flash path and PyTorch
- **Where:** `lamplight/tests/fa-back-check.cpp`, `lamplight/tests/fa-back.py`, `lamplight/bench/fa-back/` (stand-in kit: `pod-bench.sh`, `summarize.py`, `CONTEXT.md`) (no engine change).
- **Tests:** itself: `python3 lamplight/tests/fa-back.py` (needs torch for the PyTorch half; `FA_BACK_BACKENDS=CPU,Vulkan0,CUDA0` picks backends; `--bins <folder>` checks .bin files written on another PC, e.g. a card PC without torch).

### 0392-guppi-vk-driver-share: the spare held for the Vulkan driver goes back to the expert cache once its share is in
- **Where:** `tools/server/server-guppi.cpp` 0383 block: `LLAMA_GUPPI_VK_PINNED_SPARE_MIB` default 3072 (was 2560). `ggml/src/ggml-vulkan/ggml-vulkan.cpp`: `ggml_backend_vk_driver_mib(int device)` before `ggml_backend_vk_graph_compute` (uses 0385's `ggml_vk_mem_trace_usage` and `dev_local_bytes`), proc address `ggml_backend_vk_driver_mib`. `tools/server/server-context.cpp`: `guppi_driver_mib` (before `guppi_free_now_mib`; test file `LLAMA_GUPPI_TEST_DRIVER`) and a block in `guppi_tick` after the spill / short-of-free fix: lowers `LLAMA_MOE_CACHE_FILL_SPARE_MIB` and calls `guppi_move`, undone at once if the share is gone after.
- **Words:** same words (the cache only gets bigger; the hits are the same experts).
- **Re-check on rebase:** ours only (0335, 0383, 0385).
- **Tests:** `lamplight/tests/guppi.py` (0392 rows: nothing before the share, given back once it is in, off with the key, nothing on a card without room).

### 0385-vk-mem-trace: card memory outside the Vulkan backend's buffers, per graph (GGML_VK_MEM_TRACE=1)
- **Where:** `ggml/src/ggml-vulkan/ggml-vulkan.cpp`: `ggml_vk_mem_trace_on` / `ggml_vk_mem_trace_usage` / `ggml_vk_mem_trace_graph` before `ggml_backend_vk_graph_compute`, called at its end. `ggml-vulkan-types.h`: `vk_device_struct::dev_local_bytes`, `vk_buffer_struct::counted_dev_local` (taken off in `~vk_buffer_struct`). `ggml-vulkan-buffers.cpp` `ggml_vk_create_buffer`: counts card-local, non-imported memory.
- **Words:** no change to what is computed (the trace waits for each graph, so it is slower when on).
- **Re-check on rebase:** upstream's `ggml_vk_create_buffer`, `~vk_buffer_struct` and the end of `ggml_backend_vk_graph_compute`.
- **Tests:** none of its own; checked on software Vulkan (lines print, gap rises at the first steps). The card run is npc vk-ra11.

### 0383-guppi-vk-pinned: pinned load on by default on Vulkan too, with a bigger cache-fill spare (LLAMA_GUPPI_VK_PINNED_SPARE_MIB)
- **Where:** `tools/server/server-guppi.cpp` `guppi_plan_load`, the 0371/0374/0378 block: `pin_want` now also on Vulkan unless `LLAMA_GUPPI_VK_PINNED_DEFAULT=0`; after load mode none is chosen, on Vulkan (and no hand-set `LLAMA_GUPPI_MARGIN_MIB`) `LLAMA_MOE_CACHE_FILL_SPARE_MIB` (set earlier in the experts-home block, 0353) gets `LLAMA_GUPPI_VK_PINNED_SPARE_MIB` added, read by the expert cache's fill in `src/llama-context.cpp`.
- **Words:** same words as the memory map (npc vk-ra8, md5); a row that overfills reads at step 256 and its words differ.
- **Re-check on rebase:** ours only (0353, 0371, 0374, 0377, 0378).
- **Tests:** `lamplight/tests/guppi.py` (0378/0383 row: pinned on Vulkan by default with the spare note, none with a hand-set margin, off with `LLAMA_GUPPI_VK_PINNED_DEFAULT=0`).

### 0417-gdn-fuse: a delta-net layer's conv state and inputs in the kernels that read them, CUDA (GGML_CUDA_GDN_FUSE=0 off)
- **Where:** `ggml/src/ggml-gdn-fuse.h` (new, shared with 0418): `ggml_gdn_gather_conv` / `ggml_gdn_gather_inputs` (graph_optimize: put a run's nodes together, keep what it reads allocated) and `ggml_gdn_match_conv` / `ggml_gdn_match_inputs` (graph_compute: check everything a kernel relies on). `ggml/src/ggml-cuda/ggml-cuda.cu`: `ggml_cuda_gdn_fuse_on` / `_note`, `ggml_cuda_try_fuse_gdn_conv`, `ggml_cuda_try_fuse_gdn_inputs` before `ggml_cuda_try_fuse_inkling2`; the hook in `ggml_cuda_try_fuse` before the inkling2 one; the gathers at the top of `ggml_backend_cuda_graph_optimize`. `ssm-conv.{cu,cuh}`: `ggml_cuda_ssm_conv_state` (`n_slots`, `slot_s` are ours), `ssm_conv_state_f32`. `gated_delta_net.{cu,cuh}`: the `prologue` template flag, `ggml_cuda_gated_delta_net_prologue`, `_prologue_supported`.
- **Words:** same; each step rounds as the op it stands for (`gdn_rms_norm_scale` copies `rms_norm_f32`'s order of sums).
- **Re-check on rebase:** the node order of `build_conv_state`, `build_conv_state_store`, `build_conv_state_replay` and the qkv/gate code of the Qwen graphs (the finder follows it node by node: a changed graph is not fused, it does not break); `rms_norm_f32`, `ssm_conv_f32`, `ggml_cuda_op_silu_single` (the arithmetic is copied); upstream's own version of these fusions once `BASE` has #33868 / #34076 / #34386: keep the slots form and K > 1, take the rest from upstream.
- **Tests:** `test-backend-ops -o SSM_CONV_STATE` and `-o GDN_PROLOGUE` (structs after `test_gated_delta_net_replay`), `lamplight/tests/gdn-fuse.py` with `gdn-fuse-step.cpp`, each with the key off and on.

### 0418-vk-gdn-fuse: the same on Vulkan (GGML_VK_GDN_FUSE=0 off)
- **Where:** `vulkan-shaders/ssm_conv_state.comp`, `vulkan-shaders/gdn_inputs.comp` (new; in `vulkan-shaders-gen.cpp` after `ssm_conv_f32`); `ggml-vulkan-push-constants.h` `vk_op_ssm_conv_state_push_constants`, `vk_op_gdn_inputs_push_constants`; `ggml-vulkan-types.h` `pipeline_ssm_conv_state_f32[2][2]`, `pipeline_gdn_inputs_f32`, `fused_gdn`; `ggml-vulkan.cpp`: pipelines beside `rms_norm_*` and `ssm_conv_f32`, `ggml_vk_gdn_fuse_on` ... `ggml_vk_fuse_gdn` before `ggml_vk_op_f32_opt_step_adamw`, dispatch in the CONCAT, GET_ROWS and RMS_NORM cases of `ggml_vk_build_graph`, first in the fusion chain of `ggml_backend_vk_graph_compute` (it checks its own memory, the generic overlap check takes two outputs at most), `gdn_run` / `in_gdn_run` in `ggml_vk_graph_optimize`.
- **Words:** same bytes on software Vulkan; the reduction and functions are those of `rms_norm.comp` (block 128, same subgroup variant), `unary.comp` and `ssm_conv.comp`.
- **Re-check on rebase:** those three shaders' arithmetic; `ggml_vk_graph_optimize`'s two passes (a run's nodes must not be pulled out of it); `fused_ops_write_mask`; `RMS_SHADER`'s choice of variant.
- **GUPPI:** the smaller buffers changed its reading step on a 16 GB card, so on Vulkan `LLAMA_GUPPI_STEP_SHARE` went from 0.125 to 0.13 (`tools/server/server-guppi.cpp`).
- **Tests:** as 0417, on `Vulkan0`.

### 0419-vk-gdn-slots-cm: long steps with rollback slots on the chunked delta-net kernel (GGML_VK_GDN_SLOTS_CM=1)
- **Where:** `ggml/src/ggml-vulkan/ggml-vulkan.cpp` `ggml_vk_gdn_slots_cm_on` and `newest_only` in `ggml_vk_gated_delta_net` (upstream: `K == 1` only).
- **Relies on:** `llama_memory_recurrent` setting `rs_max = 0` for a ubatch longer than `n_rs_seq + 1` tokens; the slots after the newest stay unwritten, as with CUDA's `ggml_cuda_gdn_mma_launch`.
- **Words:** the chunked kernel's rounding, the same as without rollback slots.
- **Tests:** `test-backend-ops -o GDN_PROLOGUE` (the 65- and 257-token cases with K 4), on a card with cooperative matrices.

### 0430-hc-gate-fuse: sigmoid and scale inside the hyper-connection kernel when the input scale is shared (off unless GGML_CUDA_HC_GATE_FUSE=1, GGML_VK_HC_GATE_FUSE=1)
- **Where:** `ggml/src/ggml-cuda/ggml-cuda.cu`: the UNARY, SCALE, DSV4_HC_POST pattern in `ggml_cuda_can_fuse` and `ggml_cuda_try_fuse`; `dsv4-hc.{cu,cuh}` `ggml_cuda_op_dsv4_hc_post`: `gate_scale_in` may be null while `gate_scale_out` is set. `ggml/src/ggml-vulkan/ggml-vulkan-types.h` `hc_post_sigmoid_gate_pattern` / `_edges`; `ggml-vulkan.cpp` `ggml_vk_can_fuse_hc_post_sigmoid_gate`, its match in `ggml_backend_vk_graph_compute`, `keep_pattern` in `ggml_vk_graph_optimize`, the UNARY case of `ggml_vk_build_graph`, `scale_in` in `ggml_vk_dsv4_hc_post`.
- **Words:** same bytes on software Vulkan; the kernel's gated path is the one the older fusion uses, with an input scale of 1.
- **Re-check on rebase:** drop it once `BASE` has #33707 and #33710 (keep the keys if a card needs it off).
- **Tests:** `test-backend-ops -o DSV4_HC_POST` (`gate_prescaled` cases), `lamplight/tests/hc-gate-mask.py`.

### 0431-vk-top-k-mask: Qwen 4's selection mask in one Vulkan kernel (GGML_VK_TOP_K_MASK=0 off)
- **Where:** `ggml/src/ggml-vulkan/vulkan-shaders/top_k_mask.comp` (new; `top_k_mask_f16` / `_f32` in `vulkan-shaders-gen.cpp`); `ggml-vulkan-push-constants.h` `vk_op_top_k_mask_push_constants` (128 bytes at most) and its `init_pushconst_tensor_offsets`; `ggml-vulkan-types.h` `pipeline_top_k_mask_f16` / `_f32`; `ggml-vulkan.cpp` `ggml_vk_top_k_mask_on`, `ggml_vk_top_k_mask`, the TOP_K_MASK cases of `ggml_vk_build_graph` and `ggml_backend_vk_device_supports_op`.
- **Relies on:** `build_qsa_sel` in `src/models/qwen4exp.cpp` uses the op only where the device says it supports it, and the small ops elsewhere.
- **Words:** same bytes on software Vulkan as the small ops.
- **Re-check on rebase:** upstream's own shader once `BASE` has it: keep the block tables per slot (`n_tab`, 0420) and the 16-byte fill.
- **Tests:** `test-backend-ops -o TOP_K_MASK`, `lamplight/tests/hc-gate-mask.py`.

### 0434-mv-group, 0435-cache-gate-up, 0436-moe-down-sum: fewer launches per layer on CUDA (all off by default)
- **Where:** `ggml/src/ggml-cuda/mmvq.cu`: `mul_mat_vec_q`'s `group_t` pack, `mmvq_should_use_small_k`, `mul_mat_vec_q_group_*`, `ggml_cuda_mul_mat_vec_q_group` (0434); `mul_mat_vec_q_moe_sum`, `ggml_cuda_mul_mat_vec_q_moe_sum` (0436). `ggml-cuda.cu` before `ggml_cuda_try_fuse`: `ggml_cuda_try_fuse_mul_mat_vec_q_group`, `ggml_cuda_fusion_reorder_mul_mat_vec_q` (0434), `ggml_cuda_note_cache_gate_up` (0435's count, called after `ggml_cuda_try_fuse`), `ggml_cuda_put_expert_views_first` (0435), `ggml_cuda_match_moe_down_sum`, `ggml_cuda_try_fuse_moe_down_sum` (0436); the calls at the start of `ggml_backend_cuda_graph_optimize` and in `ggml_cuda_try_fuse`.
- **Relies on:** 0434: an op that writes memory its result doesn't view is a `GGML_OP_CUSTOM` (0366's fills) or AdamW, which stop the reorder. 0436: `mul_mat_vec_q_moe` and `moe_weighted_reduction_f32` keep their loop and order; change one and the fused kernel must follow, or the words differ.
- **Re-check on rebase:** drop 0434 for upstream's once `BASE` has #34307, and keep the FLYX and hint checks.
- **Tests:** `test_mul_mat_group`, `test_moe_down_sum`, `test_moe_gate_up` in `tests/test-backend-ops.cpp`.

### 0437 to 0443 (without 0440): small kernel ports from upstream (all off by default)
- **Where:** CUDA: `mmvq.cu` `mmvq_gate_split_on`, `mmvq_should_use_small_k` and the split loop in `mul_mat_vec_q` (0437, plus `split_gate` in `common.cuh`); `mmid.cu` `mm_ids_helper`'s `by_expert` (0438); `mmvf.cu` `ggml_cuda_should_use_mmvf`'s F32 case (0439); `concat.cu` `concat_cont`, `concat_cont_cuda` (0443). Vulkan: `ggml-vulkan.cpp` `ggml_vk_get_rows_fast` and the `get_rows_shaders` table, `vulkan-shaders/get_rows.comp`, `get_rows_quant.comp`, `vulkan-shaders-gen.cpp` (0441); `vulkan-shaders/topk_moe.comp` `fixed_bounds` (0442).
- **Relies on:** 0441: every type with a `pipeline_get_rows` line needs a row in `get_rows_shaders`, else it keeps the wide shape. 0438: the count of tiles stays rows / width + experts.
- **Re-check on rebase:** drop each for upstream's once `BASE` has its pull request: #33019, #34805, #34348, #34419, #33170, #33463.
- **Tests:** `test-backend-ops -o MUL_MAT_FUSION`, `MUL_MAT_ID`, `MUL_MAT`, `GET_ROWS`, `TOPK_MOE`, `CONCAT` with the keys on.

### 0444-qsa-rows: Qwen 4 attends over lists of picked cells (LLAMA_QSA_ROWS=1; GUPPI on for Qwen 4 with MTP on CUDA)
- **Where:** `src/models/qwen4exp.cpp` `qsa_top_k_rows`, `sel_group`, `n_sel_rows`, `build_qsa_sel`, `build_attn_qsa`; `src/llama-graph.{h,cpp}` `LLM_FUSED_OP_QSA_ROWS` and `build_attn_mha`'s last parameter `rows_op`; `src/llama-context.cpp` the probe "attention over the picked cells" (before the kv_rows one); `src/llama-cparams.h` `qsa_rows`, `auto_fqr`. The internal op `ggml_internal_top_k_rows`: `ggml/src/ggml-cpu/ops.cpp` `ggml_compute_forward_top_k_rows`, `ggml/src/ggml-cuda/top-k-mask.cu` `ggml_cuda_op_top_k_rows`, registered in `moe-plan.cu`; `ggml-backend-meta.cpp`. GUPPI: `tools/server/server-guppi.cpp` `qsa_rows_by_guppi`, set before the plan's measures (the context needs about 230 MiB less with it) and unset when 0342 turns the guesser off; it asks for one chat memory (one slot or `kv_unified`).
- **Relies on:** flash attention's row lists (`src[5]`); `pool_idxs` holds one table per slot in dim 2 (0420).
- **Re-check on rebase:** drop it for upstream's once `BASE` has #33007; keep the tables per slot, the cap in `n_sel_rows` and the key.
- **Tests:** `lamplight/tests/qsa-rows.py` with `qsa-rows-step.cpp`; `test_top_k_rows` and the QSA cases of `test_flash_attn_ext_kv_rows` in `tests/test-backend-ops.cpp`; GUPPI's choice in `lamplight/tests/guppi-mtp.py`.

### 0445-vk-fa-rows: Vulkan flash attention over row lists (GGML_VK_FA_ROWS=1)
- **Where:** `ggml/src/ggml-vulkan/ggml-vulkan.cpp` `ggml_vk_flash_attn` (`kv_rows`, `use_kv_rows`, `compact_kv`), `get_fa_tuning_params*`, `get_fa_pipeline_state` (flag 512), the FLASH_ATTN_EXT case of `ggml_backend_vk_device_supports_op`; `ggml-vulkan-common.h`, `-types.h`, `-push-constants.h` (`n_kv_cache`); shaders `flash_attn_base.glsl` (`USE_KV_ROWS`, `GATHER_KV`), `flash_attn.comp`, `_cm1`, `_cm1_flip`, `_cm2` (own `_rows` builds), `_decode_phase_1/2`, `flash_attn_kv_rows_copy.comp` (new), `dequant_q8_0.comp`; `ggml.c` the checks on q inside `if (kv_rows)`. CUDA: `ggml_cuda_fattn_div_rowsum` in `fattn-common.cuh`, used where the MMA and vec kernels and the combine kernels divide by the row sum.
- **Relies on:** 0135 and 0243 share these files: `lse_base` in `flash_attn.comp` uses `p.ne3 - 1`.
- **Re-check on rebase:** drop it for upstream's once `BASE` has #33172, and put the key's check back only if a card needs it off.
- **Tests:** `test_flash_attn_ext_kv_rows` in `tests/test-backend-ops.cpp`, `lamplight/tests/qsa-rows.py <build>/bin Vulkan0`.

### 0446-vk-top-k-rows: the lists made on the card, and faster tiles over them
- **Where:** `ggml/src/ggml-vulkan/vulkan-shaders/top_k_rows.comp` (new; three builds in `vulkan-shaders-gen.cpp`); `ggml-vulkan-push-constants.h` `vk_op_top_k_rows_push_constants` (124 of 128 bytes); `ggml-vulkan-types.h` `pipeline_top_k_rows`, `vk_top_k_rows_*`; `ggml-vulkan.cpp` `ggml_vk_top_k_rows`, `ggml_vk_internal_op_supported`, the CUSTOM case of `ggml_vk_build_graph`; in `ggml_vk_flash_attn` the fold for row lists, `use_mask_opt` and flag 1024 (`KV_INTERLEAVE` in `flash_attn_base.glsl`, `j_step` in `flash_attn_cm2.comp`).
- **Relies on:** 0205's token fold; 0444's op and its `n_group`; subgroup ballots with full subgroups and workgroups of 256, else the op is refused and the mask stays.
- **Re-check on rebase:** drop it for upstream's once `BASE` has #34421; keep `n_tab` (0420).
- **Tests:** `test_top_k_rows` and the long-list cases of `test_flash_attn_ext_kv_rows`, `lamplight/tests/qsa-rows.py`.

### 0447-sparse-quant-kv: sparse attention over a quantized chat memory (GGML_CUDA_SPARSE_QUANT_KV=1; Vulkan with 0445)
- **Where:** `ggml/src/ggml-cuda/fattn-common.cuh` `ggml_cuda_fattn_sparse_quant`, the row lists (`rows`, `n_rows`) before the f16 conversion in `launch_fattn`; `fattn.cu` `sparse_decode` in `ggml_cuda_get_best_fattn_kernel_any`. `ggml/src/ggml-vulkan/ggml-vulkan.cpp` `ggml_vk_flash_attn`: `dequant_cache`, `kv_scratch_rows`.
- **Relies on:** `ggml_get_to_fp16_rows_cuda` has a converter for the type, and K and V hold one stream.
- **Re-check on rebase:** drop it for upstream's once `BASE` has #33682 and #34421.
- **Tests:** `test_flash_attn_ext_kv_rows` with 16 lists over a short quantized cache.

### 0433-vk-moe-fuse: an expert layer in two kernels (GGML_VK_MOE_FUSE=1; GUPPI on for Qwen 4 with MTP on Vulkan)
- **Where:** new shaders `vulkan-shaders/mul_mat_vec_moe.comp` and `mul_mat_vec_moe_dot.glsl`, `dequantize4` for q2_K, q3_K, q5_K and q6_K in `dequant_funcs.glsl`, variants in `vulkan-shaders-gen.cpp`; `ggml-vulkan-push-constants.h` `vk_op_moe_vec_push_constants`; `ggml-vulkan-types.h` `vk_moe_vec_key`, `vk_moe_fusion`, the patterns, `pipeline_moe_vec`, `fused_moe`; `ggml-vulkan.cpp` `ggml_vk_moe_vec_shader` before `ggml_vk_load_shaders`, `ggml_vk_moe_*` before `ggml_vk_mul_mat_vec_id_q_f16`, the match in `ggml_backend_vk_graph_compute`, the dispatch in the MUL_MAT and MUL_MAT_ID cases, `moe_chain` and the weight views put first in `ggml_vk_graph_optimize`.
- **Relies on:** the node order of `build_moe_ffn`: gate and up products, GLU; down product, MUL by the weights, one VIEW per expert, ADDs. A MUL by a weight scale, a LoRA or the processor's share of the experts ends the chain and the separate kernels run.
- **Ours:** the key, the merged gate+up pattern, striped banks (`ggml_vk_moe_weights_ok`, `ggml_vk_moe_expert_stride`), the views of the cache's banks put first, `GGML_VK_MOE_GATE_UP_TOKENS`; `ggml_vk_moe_read_keys` reads the keys into the context in `ggml_backend_vk_init`; `tools/server/server-guppi.cpp` `guppi_plan_load`, after 0416's block, `LLAMA_GUPPI_VK_MOE_FUSE`.
- **Re-check on rebase:** upstream keeps weight scales in the op (`ggml_mul_mat_ext`); once `BASE` has it, `ggml_vk_moe_src_scale` returns `ggml_get_src_scale(t, 0)`.
- **Tests:** `lamplight/tests/vk-moe-fuse.py`, `test_moe_gate_up` and `test_moe_down_sum` in `tests/test-backend-ops.cpp`.

### 0432-vk-graph-replay: a graph that repeats submits its recorded commands again (GGML_VK_GRAPH_REPLAY=1)
- **Where:** `ggml/src/ggml-vulkan/ggml-vulkan-types.h` `vk_graph_node_properties`, `vk_graph_resources`, `vk_cached_graph`, `vk_graphs` / `active_capture_graph` in the context; `ggml-vulkan-common.h` `ggml_vk_dispatch_pipeline_impl` (a capture's own descriptor sets); `ggml-vulkan.cpp` `ggml_vk_graph_reuse_enabled` ... `ggml_vk_graph_replay` before `ggml_backend_vk_graph_compute`, the capture's start and end inside it, the list of submissions in `ggml_vk_compute_forward`, `ggml_vk_graph_retire`, clean-up in `ggml_vk_graph_cleanup` / `ggml_vk_cleanup`.
- **Relies on:** everything a graph does being in its commands. An op that copies on the host while it is recorded, or that reads state from outside its tensors and parameters, must mark the capture `disabled` (host copies already do). 0366's fill has its host address in its parameters, so it is compared.
- **Ours:** the key; the in-place check behind an unchanged `uid` in `ggml_vk_graph_update_required`; the barrier at the start of a graph only with the key.
- **Re-check on rebase:** take upstream's version once `BASE` has #34011 and keep the in-place check.
- **Tests:** `lamplight/tests/vk-graph-replay.py`, `tests/test-backend-tensor.cpp`.

### 0457-table-read-probe: test-table-read times scattered table reads (lab tool)
- **Where:** `tests/test-table-read.cpp` (new), built by `tests/CMakeLists.txt` (`llama_build(test-table-read.cpp LINK ggml)`, after test-export-graph-ops). Reads the GGUF header with `gguf_init_from_file` to find the tensor's offset, row size and row count.
- **Relies on:** gguf's tensor offsets (`gguf_get_data_offset` + `gguf_get_tensor_offset`) and the table being a plain matrix (`nb[1]` row step).
- **Words:** no engine change.
- **Re-check on rebase:** the gguf API names; nothing in the engine.
- **Tests:** run it on any GGUF with `--tensor token_embd.weight` in each mode; the npc probe job reads an unrelated big file before each run so every run starts cold.

### 0450-vk-topk-ballot: top-k search counts its ranges with subgroup ballots (GGML_VK_TOPK_BALLOT=1, off)
- **Where:** `ggml/src/ggml-vulkan/vulkan-shaders/topk_nary_search.comp`, spec constant 3 `BALLOT_COUNT`, the "Count how many values are in each bucket" step of the N-ary search; `ggml/src/ggml-vulkan/ggml-vulkan.cpp`: `device->topk_ballot` read from the key just before `ggml_vk_load_shaders(device)` (so the spec constant is set when `pipeline_topk_f32[i]` is made), and passed as the 4th spec constant of the `topk_nary_search` pipelines; `ggml-vulkan-types.h` `vk_device_struct::topk_ballot`.
- **Relies on:** the nary pipeline's buckets being `SUBGROUP_SIZE` (= 2^`SUBGROUP_SIZE_LOG2`) and its full-subgroup requirement (lane j owns bucket j). The argsort fallback (`topk_argsort.comp`) and the radix path (`topk_radix_select.comp`, incl. the QSA fusion) are untouched.
- **Words:** the counts are the same, so the picks are the same; same words.
- **Re-check on rebase:** upstream's `topk_nary_search.comp` counting loop and the nary pipeline's spec constants.
- **Tests:** `test-backend-ops -o TOP_K` (`test_top_k_relu` rows) with and without the key; `test-backend-ops perf -o TOP_K` for the indexer shapes (2048 rows, k 512).

### 0428-export-graph-ops-nextn: test-export-graph-ops takes --nextn (lab tool)
- **Where:** `common/arg.cpp`, the `--nextn` flag: `LLAMA_EXAMPLE_EXPORT_GRAPH_OPS` added to its examples (sets `params.load_mtp`).
- **Words:** none (a lab tool).
- **Re-check on rebase:** upstream's `--nextn` flag and `tests/test-export-graph-ops.cpp`.
- **Tests:** by hand: `test-export-graph-ops -m <qwen4exp with MTP in the file> --nextn -o ops.txt`, then `test-backend-ops perf -b <dev> --test-file ops.txt`.

### 0427-guppi-slot-chat-floor: several chats share one chat memory (-kvu) with the one-chat floor
- **Where:** `tools/server/server-guppi.cpp` `guppi_plan_load`: right before `n_seq` is set, `slot_unified` (`n_parallel > 1`, not already `-kvu`, `b.exps_bytes > 0`, no `LLAMA_GUPPI_SLOT_UNIFIED=0`, no hand-set `LLAMA_GUPPI_CHAT_FLOOR`, `LLAMA_GUPPI_SLOT_CHAT_FLOOR` > 0) sets `p.kv_unified = true`, so `n_seq` is 1 and the plan is the one-chat plan; where `chat_floor` is set, `slot_floor` (a memory per slot) shares one floor of `max(65536, per-slot x n_seq)`; both notes are pushed next to `plan["chat_floor"]`.
- **Keys:** `LLAMA_GUPPI_SLOT_UNIFIED=0` a memory per slot (shared floor); `LLAMA_GUPPI_SLOT_CHAT_FLOOR=0` the old 64K a slot; a hand-set `LLAMA_GUPPI_CHAT_FLOOR` keeps the old plan.
- **Words:** the chat's size and layout only.
- **Re-check on rebase:** ours only (0328 chat floor); upstream's unified-only idle-slot clearing in `server-context.cpp` (`try_clear_idle_slots`).
- **Card:** npc vkgap2 (Dec 22): 8 slots, `-kvu` writes 126 (Vulkan) / 196 (CUDA) summed tok/s against 91 / 119 with a memory per slot; one 48K chat on `-np 8` reads whole.
- **Tests:** `lamplight/tests/guppi-mtp.py` (0427 rows: 4 slots on a long-context tiny qwen4exp), `lamplight/tests/guppi.py`, `lamplight/tests/idx-one-slot-steps.py`.

### 0426-prefetch-file-read: a prompt's word-table rows are read with plain file reads (LLAMA_PROMPT_PREFETCH_READ=1, off)
- **Where:** `src/llama-prompt-prefetch.cpp` `llama_prompt_prefetch_start`: with the key, the background thread skips `llama_prefetch` and first has `LLAMA_PROMPT_PREFETCH_THREADS` threads, each with its own buffered `llama_file`, read the rows' 4 KiB pages (64 rows per claim in prompt order, pages sorted, neighbours in one read) and throw them away, then the usual touch runs; it logs `file reads done: N pages in M reads, X s; touch Y s`. The table's file and offset: `llama_model::can_prefetch_file` (`src/llama-model.h`, next to `can_prefetch`), filled in `src/llama-model.cpp` where `per_layer_tok_embd` joins `can_prefetch` (`ml.get_weight(...)->idx/offs`, `ml.file_paths`).
- **Words:** reads only; same words.
- **Re-check on rebase:** with 0344; the loader's `get_weight` / `file_paths`.
- **Tests:** `lamplight/tests/prompt-prefetch.py` (rows `read: ...`).

### 0423-guppi-pin-live: pinned and registered experts give RAM back under GUPPI's free line, for any brain
- **Where:** `src/llama-model.cpp` loader, before the plain host alloc: with `llama_pin_pieces_wanted()` (`src/llama-load-stream.cpp`, `LLAMA_PINNED_PIECES`), no mlock, a host buffer type and a `_exps` tensor in the ctx, each expert tensor gets its own buffer (`pin_piece`, file idx/offs from `ml.get_weight`), the rest share one (`ggml_tallocr`). `llama_model::pin_to_map` (maps the file lazily into `mappings`, bounds + 64-byte alignment + first/last 4 KiB compared, `ggml_backend_dev_buffer_from_host_ptr` on the CPU device, re-points `data`/`buffer` and views, frees the own buffer), `pin_take_back` (worker thread copies one table; swapped in at the next call), `pin_state`. `src/llama-moe-cache.cpp`: `llama_ram_register_release/take/state` (0109's runs, `rr_brain.released`), `llama_moe_cache::host_experts_quiesce`, `in_graph_pause`. `src/llama-context.cpp` `llama_pin_experts_live` (synchronize, stream-ahead drain, quiesce, pause in-graph; registered runs first, then tables). `tools/server/server-guppi.cpp` `guppi_live::tick` block before 0387 (`pin_live_mib`), `init_from_env` (`pin_live`), plan after the 0377 PINNED_STREAM block (`LLAMA_PINNED_PIECES=1`). `tools/server/server-context.cpp` `guppi_tick` (fills `pin_home_mib`/`pin_mapped_mib`, acts, trims after a move; JSON `pin_moved_mib`, `pin_mapped_tables`).
- **Key:** `LLAMA_GUPPI_PIN_LIVE=1` (off by default; `=0` off even with `LLAMA_PINNED_PIECES=1`). Uses 0386's `LLAMA_GUPPI_RAM_CACHE_HOLD_MS` and `LLAMA_GUPPI_RAM_CACHE_GROW_GAP_MIB`.
- **Words:** same bytes from the file; the same words (checked before, during and after).
- **Re-check on rebase:** the loader's per-ctx alloc branch and `ggml_backend_alloc_ctx_tensors_from_buft`, `ml.get_weight`, `llama_mmap`, `ggml_backend_view_init`; ours 0109, 0366, 0387.
- **Tests:** `lamplight/tests/guppi.py` (0423 rows), `lamplight/tests/moe-register-ram.py` (0423 rows).

### 0499-crash-report: Windows crashes write their code and stack to the server log (LLAMA_CRASH_REPORT=1, off)
- **Where:** `common/common.cpp` `lamplight_crash_filter` / `lamplight_crash_where`, set in `common_init` (every tool that calls it).
- **Key:** `LLAMA_CRASH_REPORT=1`.
- **Words:** no change.
- **Re-check on rebase:** `common_init`.
- **Tests:** none here (Windows only); the npc s2 rerun.

### 0494-plain-mask-reuse: masks without cell lists no longer refuse graph reuse with several chat slots
- **Where:** `src/llama-graph.h` `llm_attn_mask::may_rows` (set in `build_attn_inp_attn_mask`), `src/llama-graph.cpp` `can_reuse_attn_mask`. The dsa, iswa, msa and hybrid inputs fill `attn_mask.raw` with `build_attn_inp_kq_mask` themselves, so `may_rows` stays false and `can_reuse_kq_mask` decides.
- **Key:** none (`LLAMA_GRAPH_REUSE_DISABLE=1` is llama.cpp's own switch for all reuse).
- **Words:** same.
- **Re-check on rebase:** upstream has the fault in 3eb48dc7; drop this if it is fixed there. A new place that makes `rows` must set `may_rows`.
- **Tests:** `lamplight/tests/hy4-flash.py` step `reuse`; `graphs reused` in the server log.

### 0511-moe-scratch-lend: the working memory only big reading steps use holds experts while writing
- **Where:** `ggml/src/ggml-alloc.c` `ggml_gallocr_get_chunk`, `ggml/src/ggml-backend.cpp` `ggml_backend_sched_get_chunk` (a compute buffer's parts and what the last plan uses of each). `src/llama-moe-cache.cpp` the `sl_*` members (section before the drive tier): `sl_begin` appends a group whose banks sit at fixed places in the compute buffer, `sl_end` gives the layers back, `sl_lose` empties the slots; `layer::ig_read` / `read_group()` is the group a big step reads a lent layer through (used by `ip_*`, `ia_*`, `copy`), `binding::lent` the view small graphs read, `sl_build` / `sl_run` whether a graph reads the lent slots. `src/llama-graph.cpp` `llm_graph_input_moe_cache` (carries that flag and the lending's generation, so older graphs aren't reused) and. `src/llama-context.cpp` `moe_scratch_*`: measured in `sched_reserve` before the worst-case graph, lent at its end; `process_ubatch` calls `moe_scratch_before_graph` after the graph is planned and before its inputs are set; `memory_update` empties the slots.
- **Key:** `LLAMA_MOE_CACHE_SCRATCH=1` (off), `LLAMA_MOE_CACHE_SCRATCH_MARGIN_MIB`.
- **Words:** same.
- **Re-check on rebase:** anything new that computes on the context's scheduler must go through `process_ubatch` or call `scratch_lose()` first; chunks in `ggml-alloc.c`; llama.cpp's own #33473 if its cache is ever taken.
- **Tests:** `lamplight/tests/moe-scratch-lend.py` (a Vulkan device; `LAMPLIGHT_TEST_BRAIN` for another small brain).

### 0512-moe-scratch-alias: 0511's slots count as weights to the backends
- **Where:** `ggml/src/ggml-backend.cpp` `ggml_backend_buffer_new_alias`; `src/llama-moe-cache.cpp` `sl_bufs` (made in `sl_begin`, freed in `sl_end`), `sl_set_run` (clears the banks before the first small graph after a big one, only where the backend pads tensors: CUDA).
- **Key:** `LLAMA_MOE_CACHE_SCRATCH=1`.
- **Words:** same.
- **Re-check on rebase:** a backend that compares `iface.free_buffer` to know its own buffers (RPC does).
- **Tests:** `lamplight/tests/moe-scratch-lend.py`; the CUDA part needs a card.

### 0513-guppi-scratch-lend: GUPPI lends the reading memory to the expert cache on CUDA
- **Where:** `tools/server/server-guppi.cpp` between the 0422/0425 own-step note and 0503's (sets `LLAMA_MOE_CACHE_SCRATCH=1`, list `lend_archs`); `src/llama-moe-cache.cpp` `log_stats` (`sl_logged`).
- **Key:** `LLAMA_GUPPI_SCRATCH_LEND` (0 off, 1 any backend; default CUDA only), `LLAMA_GUPPI_SCRATCH_LEND_ARCHS` (default nemochonk).
- **Words:** same.
- **Re-check on rebase:** must stay after the block that sets `LLAMA_MOE_CACHE_BORROW=0`.
- **Tests:** `lamplight/tests/guppi.py` 0513 rows.

### 0514-guppi-lend-hy4: the same for Hy4.1 flash, on CUDA and Vulkan
- **Where:** `tools/server/server-guppi.cpp` the 0513 block (`vk_lend_card`, `lend_archs` per backend, `borrows`).
- **Key:** 0513's. **Words:** same.
- **Re-check on rebase:** `ggml_backend_vk_buffer_from_ptr` is what tells a Vulkan card.
- **Tests:** `lamplight/tests/guppi.py` 0514 row.

### 0515-scratch-lend-more: small batches keep only what cached reading needs
- **Where:** `src/llama-context.cpp` `moe_scratch_measure` (measures one batch size that fits every group's slots, and 32), `process_ubatch` before the graph is made (ends the lending for a batch too big for it, `moe_scratch_lent_tokens`; `moe_scratch_between` falls back to `moe_scratch_from_32`); `src/llama-moe-cache.cpp` `sl_fit_tokens`, `sl_begin`'s `max_tokens`.
- **Key:** `LLAMA_MOE_CACHE_SCRATCH=1`. **Words:** same.
- **Re-check on rebase:** `get_slot_map`'s rule for which batches read a group from its slots; `sl_fit_tokens` must follow it.
- **Tests:** `lamplight/tests/moe-scratch-lend.py` "few slots" rows.

### 0534-vk-moe-fill-async: Vulkan copies missing experts next to the other kernels

- **What:** `GGML_VK_MOE_FILL_ASYNC=1` (off; GUPPI sets it, 0535: `tools/server/server-guppi.cpp`, right after `LLAMA_MOE_CACHE_IN_GRAPH`). The fill (0366) has no waits of its own any more; the graph's dependency search places them.
- **Where:** `ggml/src/ggml-vulkan/ggml-vulkan.cpp` `ctx->moe_fill_async` (read in `ggml_vk_moe_read_keys`, once a context, because GUPPI measures before it sets keys), `ggml_vk_is_moe_fill`, `ggml_vk_moe_fill` (its two `ggml_vk_sync_buffers`); `ggml_vk_build_graph` (a fill reads its `src[0]`, the plan, and writes its `src[1]`, the bank; fills of one plan never clash); `ggml_vk_graph_optimize` (`is_src_of`: fills of one plan are independent; the window grows from 20 to 48 nodes at a fill, to reach the shared expert). `ggml-vulkan-types.h` `unsynced_fill_banks`, `unsynced_fill_plan`.
- **Look at it:** `GGML_VK_SYNC_LOGGER=1` prints every node and every wait.
- **Test:** `lamplight/tests/moe-in-graph.py`, rows 0534.

### 0533-moe-fill-async: CUDA copies missing experts next to the other kernels

- **What:** `GGML_CUDA_MOE_FILL_ASYNC=1` (off). `lamplight_moe_fill` (0366) runs on a side stream; the main stream waits per bank.
- **Where:** `ggml/src/ggml-cuda/moe-plan.{cu,cuh}` `ggml_cuda_moe_async` (stream, `fork` event, one `done` event for each open copy), `_join`, `_join_banks`, `_reads`, `_miss`, `moe_async_needs`; `ggml_cuda_moe_fill` launches there. `common.cuh`: `moe_async` in `ggml_backend_cuda_context`, `miss` / `miss_pass` in `ggml_cuda_mm_fusion_args_device`. `mmvq.cu`: `mul_mat_vec_q` returns early for the experts of the other pass; `ggml_cuda_mul_mat_vec_q` launches pass 1, waits for the banks, launches pass 2 with the same launch parameters. `ggml-cuda.cu`: `ggml_cuda_moe_async_can_split`, the join before `ggml_cuda_try_fuse`, the assert after it, the join at the end of the graph; `ggml_cuda_moe_fill_hoist` in `ggml_backend_cuda_graph_optimize`.
- **Mind:** a new fusion that starts before a node that reads a bank must wait for that bank's copy (the assert catches it). A captured chunk (CUDA graphs cut in chunks) does not end while a copy is open. HIP and MUSA keep the old way.
- **Rebase:** upstream has its own version in `internal-ops.cu`; ours stays while the plan (0366) is ours.

### 0516-guppi-lend-nano-vk: Mistral 5 Nano lends its reading memory on Vulkan too
- **Where:** `tools/server/server-guppi.cpp` the 0513 block (`lend_archs`, one list for both backends).
- **Key:** 0513's. **Words:** same.
- **Tests:** `lamplight/tests/guppi.py` 0514 row.

### 0517-vk-host-not-device: pinned host memory never lands on the card's own memory
- **Where:** `ggml/src/ggml-vulkan/ggml-vulkan-buffers.cpp` `ggml_vk_host_malloc`, after the host-visible check: `!dev0->uma && eDeviceLocal` -> destroy, warn once, return nullptr; callers (`ggml_backend_vk_host_buffer_type_alloc_buffer` -> CPU buffer, 0339's `ggml_backend_vk_pinned_alloc`) already handle nullptr.
- **Key:** `GGML_VK_HOST_DEVICE_LOCAL=1` old way. **Words:** same.
- **Re-check on rebase:** the memory-type list passed to `ggml_vk_create_buffer` there; upstream may add its own check.
- **Tests:** npc Nano Vulkan check.

### 0518-guppi-vk-pin-cap: GUPPI counts the pinning cap on Vulkan too
- **Where:** `tools/server/server-guppi.cpp` `guppi_pin_cap_mib` (Windows: half of the RAM, now also for Vulkan); used by the 0496 note before `LLAMA_MOE_CACHE_IN_GRAPH`.
- **Key:** `LLAMA_GUPPI_VK_PIN_CAP=0` CUDA only. **Words:** same.
- **Tests:** `lamplight/tests/guppi.py` 0518 row.

### 0519-vk-fa-no-cm2: a lab key that keeps flash attention off coopmat2
- **Where:** `ggml/src/ggml-vulkan/ggml-vulkan.cpp` `get_fa_tuning_params` (the `FaCodePath` pick).
- **Key:** `GGML_VK_FA_NO_COOPMAT2=1` (off by default). **Words:** other shader, check per card.
- **Re-check on rebase:** upstream's FA path pick.
- **Tests:** npc iq2-20 (no gain).

### 0520-guppi-vk-tight: Vulkan off coopmat2 with a small spare when RAM is short of the experts
- **Where:** `tools/server/server-guppi.cpp` after `llama_host_ram_mib` (before the first `guppi_measure_at`, which makes the card); `ggml/src/ggml-vulkan/ggml-vulkan.cpp` `ggml_backend_vk_device_made` (proc in `ggml_backend_vk_reg_get_proc_address`). The spare it sets is read by the 0383/0392 block (`LLAMA_GUPPI_VK_PINNED_SPARE_MIB`).
- **Key:** `LLAMA_GUPPI_VK_TIGHT=0` off; test-only `LLAMA_GUPPI_TEST_VK_MADE=1`. **Words:** coopmat1 shaders instead of coopmat2 (same words run to run on npc).
- **Re-check on rebase:** `GGML_VK_DISABLE_COOPMAT2` must still be read at device creation (`ggml_vk_get_device`, `ggml_vk_print_gpu_info`); anything new that makes the card before GUPPI's plan turns 0520 into a note only.
- **Tests:** `lamplight/tests/guppi.py` 0520 row; npc Nano Vulkan check.

### 0527-moe-focus: learn which experts matter, then stop streaming the others
- **Where:** `src/llama-moe-focus.{h,cpp}` (counters on the card, the choice `llama_moe_focus_decide`, saving); `src/llama-graph.cpp` `build_moe_ffn` (the bias on the picks right before "select top n_group_used expert groups"; `build_moe_focus_counts` after `ffn_moe_out`, 0548) and `can_reuse` in `src/llama-graph.h`; `src/llama-context.cpp` (made after the MoE cache, `sched_reserve`, the start of `process_ubatch` and after its `graph_compute`); `src/llama-moe-cache.cpp` `focus_place`, `focus_resident`, `focus_swap`, `rc_fill`, `lru.home` in `victim`, `rc_class::stay` in `rc_victim`; `src/models/nemochonk.cpp` (no route-ahead 0351 while experts are stopped); `include/llama.h` `llama_moe_focus_get`, shown in `/context`'s GUPPI part (`focus`) by `tools/server/server-context.cpp`.
- **Key:** `LLAMA_MOE_FOCUS=1` (off by default), `_LEARN`, `_EVERY`, `_LOSS`, `_MARGIN`, `_READ_MARGIN`, `_RESIDENT_MIB`, `_SAVE`. **Words:** the same while learning and with `_LOSS=0`; else changed (Turbo only).
- **Re-check on rebase:** how `build_moe_ffn` makes `selection_probs` for each gating function (a new one needs its own bias), the MoE cache's victim pick, and that the counters' graph (measuring or not, stopping or not) is part of graph reuse.
- **Tests:** `lamplight/tests/moe-focus.py` (`FOCUS_DEV=Vulkan0`, `LT_BIN` for another build); `moe-ram-cache.py`, `moe-drive.py`, `moe-drive-standin.py`, `moe-cache-lfru.py`, `moe-learn.py` for the cache it edits.

### 0613-focus-credits: who did something like expert focus before
- **What:** notes only. Strata's route tail skip and fading counts (also in Strata-HotRod and Basalt) as similar earlier work of 0527 and 0531; the comparison is in PATCHES.md.

### 0529-focus-trace: a record of what each count saw
- **Where:** `src/llama-moe-focus.cpp` `collect` (writes), `after` and `measure` (every batch, every 16 words).
- **Key:** `LLAMA_MOE_FOCUS_TRACE=<file>` (off, lab). **Words:** no change by itself.

### 0530-guppi-check-until-fits: the plan's real check goes on until the chat fits
- **Where:** `tools/server/server-guppi.cpp` `guppi_plan_load`, the "check the pick with the real measure" loop.
- **Key:** `LLAMA_GUPPI_CHECK_ALL=0` three tries as before; test-only `LLAMA_GUPPI_TEST_CHECK_OVER=N`. **Words:** same (a smaller chat).
- **Tests:** `lamplight/tests/guppi.py` 0530 row.

### 0531-focus-topics: the choice follows the topic
- **Hooks:** `src/llama-moe-focus.cpp`: `after()` (a reading step after 16 small batches is a new prompt), `stopping()` (its first step stops nothing), `collect()` (two records: `n`/`d` this topic, `ln`/`ld` all chats), `finish()` (`lost_avg`), `decide()` (one choice for reading steps, a gentler one for writing: tensors `off` and `offw`, `mul`/`add`); `src/llama-context.cpp` `process_ubatch` passes the batch size to `stopping()`.
- **Rebase:** nothing outside 0527's own files but that one call.
- **Tests:** `lamplight/tests/moe-focus.py`.

### 0540-focus-warmup: nothing is learned from the warm-up
- **Hooks:** `common/common.cpp` (`llama_moe_focus_pause` around the warm-up), `src/llama-context.cpp` `process_ubatch` (paused: no measuring, no stopping, no `after()`), `include/llama.h`.
- **Rebase:** both pause calls must stay around every warm-up decode.
- **Tests:** `lamplight/tests/moe-focus.py`.

### 0548-focus-same-words: the count leaves the merged kernels merged
- **Hooks:** `src/llama-graph.cpp` `build_moe_ffn` (`router_weights` before the dials, `experts_raw` before the weighting, the call after `ffn_moe_out`) and `build_moe_focus_counts`; `src/llama-moe-focus.h` `on_vulkan`.
- **Re-check on rebase:** what a card merges around the experts: `ggml_cuda_topk_moe_fusion`, `ggml_cuda_match_moe_weighted_reduction`, Vulkan's `TOPK_MOE_*` and `MUL_MAT_ID_MUL`. The count may read only what such a kernel reads or writes, never what lies inside it.
- **Tests:** `lamplight/tests/moe-focus.py` (0548 row, Vulkan: the merged kernels are counted). CUDA: a run with `LLAMA_MOE_FOCUS_LEARN=1000000000` must write a plain run's words.

### 0573-focus-reads-before: the count reads before a scale or norm that CUDA merges

- **Where:** `src/llama-graph.cpp` `build_moe_focus_counts` (the part that measures the energy: `scale`, `norm`).
- **Why:** `ggml_cuda_match_moe_weighted_reduction` also matches `(experts * expert_scale) * router_weight`, and `ggml_cuda_can_fuse` RMS_NORM + MUL; both need the tensor in between to have one reader.
- **Rebase:** if upstream lets the merged weighted sum take in another step before the weighting, the count must read before that one too.
- **Tests:** `lamplight/tests/moe-focus-reads.py` (Vulkan's count of the weighted outputs is the reference; `FOCUS_DEV=CUDA0` checks the words on a CUDA card).

### 0608-0610, 0612 scored stand-ins: a loaded expert plays one that isn't worth the wait
- **Where:** `src/llama-moe-standin.{h,cpp}` (the choice `choose`, the pair sums `learn` and `fit`, the price in `end_step`, the scores file `llama_moe_scores`); `src/llama-moe-focus.cpp` owns it (`make`, `set_sizes`, `load_scores`, `save_scores`; its tensors lie with 0527's counters); `src/llama-moe-cache.cpp` `copy` (`fetch` before the wait, `choose` before the plan, `apply` after the uploads, `none` for lookups read otherwise), `rc_holds`, `bg_*` (the background reads; `rc_shrink` waits for them), `set_standin`, `standin_run`; `src/llama-graph.cpp` `build_moe_ffn` (`ffn_moe_standin_w` before the lookup, the factors by expert after it) and `build_moe_focus_counts` (the picks' outputs against each other, and `own`); `cparams.moe_standin` in `src/llama-context.cpp` `process_ubatch` and `can_reuse`; `src/models/nemochonk.cpp` (no route-ahead); `tools/server/server-guppi.cpp` after the 0528 block (0610, 0612).
- **Must hold:** the factors are read after the lookup in the graph's order, because the lookup's copy call sends them. What the host reads of a layer (weights, products) is read in that same call, before its one wait. Any new way out of `copy` before `choose` must call `none`.
- **Rebase:** with 0527, 0043 and 0060.
- **Tests:** `lamplight/tests/moe-standin-score.py` (`FOCUS_DEV`, `LT_BIN` as moe-focus.py), `moe-focus.py`, `moe-standins.py`, `moe-ram-cache.py`; `guppi.py` 0610 and 0612 rows.

### 0528-guppi-focus: GUPPI turns 0527 on, Turbo only
- **Where:** `tools/server/server-guppi.cpp` right before the 0393 block, after the drive tier's (0350/0363).
- **Key:** `LLAMA_GUPPI_FOCUS=1` with `LLAMA_GUPPI_TURBO=1` ; since 0532 Turbo alone is enough on CUDA, since 0541 on Vulkan too, `LLAMA_GUPPI_FOCUS=0` off. **Words:** changed.
- **Tests:** `lamplight/tests/guppi.py` 0528 and 0532 rows.

### 0622-embd-map / 0623-guppi-embd-map: the word table reads from the file's map when RAM is tight (off by default)
- **Where:** `src/llama-model.cpp` the 0423 host-buffer branch in `load_tensors` (`is_embd`, `pimpl->embd`), the move right after `load_all_data` ("word table on the map"), `llama_model::pin_move_to_map` (shared with `pin_to_map`); `src/llama-load-stream.cpp` `llama_embd_map_wanted`; `tools/server/server-guppi.cpp` the 0623 block before 0423's.
- **Keys:** `LLAMA_EMBD_MAP=1` (engine, `--load-mode none`), `LLAMA_EMBD_MAP_WARM=0` (skip the read through the file cache); `LLAMA_GUPPI_EMBD_MAP=1` (off by default: costs 6-10% of write speed on npc; with it, on when RAM is tight), `LLAMA_GUPPI_RAM_RUN_MIB` (2048).
- **Words:** the same (the same bytes).
- **Re-check on rebase:** the word table's name and that nothing repacks it at load (the move compares the first and last pages with the file).
- **Tests:** `lamplight/tests/guppi.py` rows "0622"/"0623".

### 0618-nano-mtp-rollback: the rollback keeps the state at the end of each word for Nano's 3 updates per word
- **Where:** `src/models/delta-net-base.cpp` `build_recurrent_attn` (`steps_per_token`, `K_op`, the snapshot view's stride `r * state_size_per_snap`); `src/models/models.h` its declaration; `src/models/nemochonk.cpp` `build_gdp` passes `r`.
- **Key:** none (a fix). `LLAMA_RS_REPLAY=1` (0130) was already right and is untouched.
- **Words:** MTP on Nano = plain.
- **Re-check on rebase:** upstream's snapshot rollback in `build_recurrent_attn` (slot 0 = newest update) and any other brain that feeds several updates per word to it.
- **Tests:** `lamplight/tests/nano-mtp-rollback.py <checkout>` (`LT_DEV=Vulkan0` for Vulkan).

### 0504-cuda-top-k-ties: a top-k of one or two rows is the same run to run on CUDA
- **Where:** `ggml/src/ggml-cuda/top-k.cu` `ggml_cuda_op_top_k` (`cub_top_k`; the `bitonic_short` test and the radix call before `top_k_cub`).
- **Key:** `GGML_CUDA_TOP_K_CUB=1` takes CUB's DeviceTopK again.
- **Words:** the same run to run (the fix); ties go to the lowest columns.
- **Re-check on rebase:** upstream's thresholds in `top-k.cu` and any new DeviceTopK use (it is asked for `determinism::not_guaranteed`).
- **Tests:** npc only (no card here): iq2-27 (Dec 25), 6 of 6 explain passes gave one md5.

### 0522-sched-names-node: the scheduler names the step no backend can run
- **Where:** `ggml/src/ggml-backend.cpp` `ggml_backend_sched_require_backend`, called from pass 4 of `ggml_backend_sched_split_graph` in place of its two asserts.
- **Re-check on rebase:** any new `GGML_ASSERT(*cur_backend_id != -1)` in pass 4.

### 0523-amx-grouped-out: DeepSeek V4's grouped output weight stays out of AMX memory
- **Where:** `src/llama-arch.cpp` `LLM_TENSOR_ATTN_OUT_A` has `src1_noncont`; `src/llama-model-loader.cpp` `buft_for_tensor` honors it for that tensor in every architecture (0080 and 0490 list architectures for `attn_k_b`, `attn_v_b`).
- **Loader:** `src/llama-model-loader.cpp` `stream_read` (0200) sends a weight in one piece to a buffer that belongs to the processor (AMX, repacked).
- **Graphs:** `src/models/deepseek4.cpp`, `deepseek41.cpp`, `dflash.cpp`: `ggml_mul_mat(layer.wo_a, permuted rows)`.
- **Re-check on rebase:** drop it if AMX learns strided src1 (`ggml/src/ggml-cpu/amx/amx.cpp` `supports_op`).
- **Tests:** `lamplight/tests/dsv41-guppi.py`, first row (only fails without the fix on a processor with AMX).

### 0524-kv-one-buffer: chat memory past a card's limit for one buffer
- **Where:** `src/llama-kv-cache.cpp` `kv_can_store`, asked for each layer's K and V in the constructor, throws; `tools/server/server-guppi.cpp`: the check measure halves the chat when no context can be made at it; `on_cards` in the whole-brain test (experts measured in RAM are not on the card); `host_base`, `host_over` keep the working memory in RAM of a chat or a reading step inside free RAM.
- **Re-check on rebase:** `cpy_k`, `cpy_v` still write with `ggml_set_rows` from F32 rows with I64 indices.
- **Tests:** the sparse DeepSeek files of handoffs #140 on software Vulkan (`GGML_VK_VISIBLE_DEVICES=0`).

### 0525-guppi-split-files: GUPPI reads every file of a split brain
- **Where:** `tools/server/server-guppi.cpp` `guppi_all_files`, used by `guppi_read_brain`; a word table in a later part stays out of the hand-set RAM count (`b.tensors`). `attn_kv.weight` (DeepSeek V4) counts as a layer with chat memory.
- **Tests:** `lamplight/tests/dsv41-guppi.py`.

### 0526-guppi-guesser-home: a guesser's experts go to RAM when the card is short
- **Where:** `tools/server/server-guppi.cpp` `guppi_plan_load`, right after the plan with the experts home is measured: sets `speculative.draft.tensor_buft_overrides`, takes them off `ram_avail`, measures again. Never with hand-set `-otd`, `--cpu-moe-draft` or `-sm tensor`.
- **Re-check on rebase:** `common_base_params_to_speculative` still hands the draft its own overrides.

### 0536-fill-slow-scratch: the filled cache leaves the scratch of experts without a fast batch kernel
- **Where:** `src/llama-context.cpp` `moe_slow_type`, `moe_slow_scratch`, `moe_slow_scratch_on` (above the constructor), used in `sched_reserve`'s `measure_fill` (0072). The scratch itself: `ggml/src/ggml-cuda/ggml-cuda.cu` `ggml_cuda_mul_mat_id`, the path that syncs (`src1_sorted`, `dst_sorted`), then `ggml_cuda_mul_mat_cublas`.
- **Rebase:** keep `moe_slow_type` in step with `ggml_cuda_should_use_mmq` (`ggml-cuda/mmq.cu`).
- **Not covered:** a borrowed read (0048) with a step bigger than the measured one takes more of this scratch; GUPPI's own spare holds it (1533 MiB at 16 GB for this brain).
- **Tests:** `lamplight/tests/moe-cache-fill.py` (0536 rows, TQ1_0 experts).

### 0537-guppi-guesser-share: no guesser file when most experts can't be on the card
- **Where:** `tools/server/server-guppi.cpp`, right before 0526's block (clears `p.speculative.types` and `p.speculative.draft.mparams`, measures again).
- **Tests:** `lamplight/tests/dsv41-guppi.py` (0537 rows).

### 0551-trace-whole: the trace's mass, neurons and heads worked out on the card, without stops
- **Turned on by:** the server for `expert_trace_mass`, `expert_trace_heads` and `expert_trace` without experts (`expert_trace_begin` -> `llama_set_keep_trace`); `LLAMA_EXPERT_TRACE=stop` = the eval callback as before (`server_expert_trace::cb_eval`, kept for that and for a card without room).
- **API:** `include/llama.h` `enum llama_keep_trace`, `llama_set_keep_trace`, `llama_get_kept_trace_values`, `llama_get_kept_trace_shape`. The picks, or the busiest groups or heads, still come from `llama_get_kept_expert_ids`; `llama_set_keep_expert_ids(true)` is the kind EXPERTS.
- **Context:** `src/llama-context.cpp`: 0021's kept tensors twice, `ids_keep` (i32) and `vals_keep` (f32), both made by `keep_make`, with one scratch tensor per device (`cparams.trace_scratch`); `keep_read`, `keep_sort`; `set_keep_trace` reserves at once, so a full card is found out there and not in an answer. The card keeps sums of squares, `get_kept_trace_values` takes the root and multiplies by the kept weights.
- **Graph:** `src/llama-graph.cpp` `build_trace_picks`, `build_trace_groups` (heads from `llm_graph_context::cb` at `kqv_out`, neurons from `build_trace_neurons` before the down projection in `build_ffn`, `ricursive.cpp`, `raon1nano.cpp`), `build_trace_mass` (end of `build_moe_ffn`). They only list nodes in `llm_graph_result::trace_nodes`; `place_trace_nodes`, the last step of `llama_model::build_graph`, joins them.
- **The mass reads:** CUDA: the plain expert outputs and the weights, because the weighting is inside its merged sum; where a norm makes the plain outputs (Muse Spark), CUDA merges it with the weighting, so the norm's input is read and the output's size worked out (s/(s/n + eps)). Vulkan: the weighted outputs, because the down projection is merged with the weighting; where 0433 may merge the sum too (`GGML_VK_MOE_FUSE`, up to 8 tokens) a down projection of its own.
- **ggml:** `GGML_TENSOR_FLAG_ASIDE` + `ggml_graph_place_aside` (`ggml.c`): a node that only watches goes right behind the last node it reads; `ggml_backend_sched_split_graph` takes such nodes out before a backend's `graph_optimize` and puts them back after. `ggml_sum_sqr_runs`: a `GGML_OP_SUM_ROWS` with the run length in `op_params[0]`: `ggml-cpu/ops.cpp`, `ggml-cuda/sumrows.cu`, `vulkan-shaders/sum_sqr_runs.comp`. Other backends would ignore the parameter, so `set_keep_trace` refuses them.
- **Gone:** `llama_moe_cache::set_ids_sink` (0021): cached layers' picks are copied like the others.
- **Words:** those of an untraced run, by the rule that the nodes own their memory (`view_src` is a kept or scratch tensor) and aren't seen by `graph_optimize`.
- **Beside 0548:** both read `experts_raw` at the end of `build_moe_ffn`; `build_trace_mass` sits after `ffn_moe_weighted`, 0548's count after `ffn_moe_out`.
- **CUDA kernels here** are launched with `ggml_cuda_kernel_launch`, which lets a kernel start before the last one has ended (`GGML_CUDA_PDL`): each must call `ggml_cuda_pdl_sync()` before its first read. `trace-whole.py` checks it on a card by running once with no early starts.
- **Re-check on rebase:** new merges that hide `kqv_out`, the activation, the plain outputs (CUDA) or the weighted ones (Vulkan); a feed-forward block built outside `build_ffn` (no neurons then: call `build_trace_neurons`); `VK_MOE_SUM_MAX_TOKENS` against `LLM_TRACE_VK_FUSE_TOKENS`.
- **Tests:** `lamplight/tests/trace-whole.py`, `trace-whole-archs.py` + `trace-whole-step.cpp`, `test-backend-ops -o SUM_SQR_RUNS`, `trace-kept.py`.

### 0561-android-build, 0562-iphone-build: Lamplight for phones (no engine change)
- **Where:** `lamplight/ci/android-build.sh`, `lamplight/ci/ios-build.sh`, `.github/workflows/lamplight-phones.yml`, `lamplight/tests/phone-build.py`.
- **How an app uses it:** compile `llama.cpp/` with the script's `app` settings. Loops are a model setting: `llama_model_params.kv_overrides` with `dory2.num_loops` (int, 2 is NVIDIA's advice; the file says 4).
- **Settings that matter:** `GGML_NATIVE=OFF`; `GGML_BACKEND_DL=ON` with `GGML_CPU_ALL_VARIANTS=ON` (`ggml/src/CMakeLists.txt`, `android_armv*`: the app picks the best `libggml-cpu-*.so` for the chip when it starts; a build with one plain armv8 `ggml-cpu` lacks the dot-product and i8mm kernels); `GGML_OPENMP=OFF`; `LLAMA_BUILD_APP=OFF` (without the tools the command-line app does not compile: no `build-info.h`); `ANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON`.
- **Chat memory of Dory 2.0 at 2 loops:** 36 KB a word per_loop, 24 KB last_loop (4,096 words: 144 and 96 MiB), plus 30 MiB of state. `last_loop` works, but read in steps of 32 its odds sit at KLD 0.011 from per_loop's, about as far as the 2.4 GB file is from the full one.
- **The check's limit:** one PC scores KLD 0.0031 against itself with `--no-repack` on the 2.4 GB file, so the phone build is held to twice that control, not to a fixed number.
- **File type:** `ggml-cpu/repack.cpp` has grouped arm kernels for Q4_K, Q5_K and Q6_K but none for IQ4_XS, so Q4_K_M reads 1.5 times as fast on arm.
- **Metal:** refuses the 64 x 32 delta-net state (`ggml-metal-device.m`), so that step runs on the processor. GitHub's Mac can't check Metal: its virtual graphics reports `simdgroup reduction = false` and `simdgroup matrix mul. = false`, so `ggml-metal-device.m` refuses nearly every step (`test-backend-ops -o GATED_DELTA_NET` runs 0 tests there) and the odds check with `-ngl 99` says little about Metal.
- **Re-check on rebase:** the variant names in `ggml/src/CMakeLists.txt`.

### 0550-nemotron-l-out: `l_out` and the control vector after every Nemotron-H layer
- **Where:** `src/models/nemotron-h.cpp`, the layer loop after the residual add (`build_cvec`, `cb "l_out"`); both taken out of `build_ffn_layer`.
- **Words:** unchanged without a control vector. **Key:** none (a fix).
- **Re-check on rebase:** upstream has both at the end of `build_ffn_layer`.
- **Tests:** `lamplight/tests/nemotron-l-out.py`.

### 0549-eval-tap: collect values beside a normal run, without stopping it
- **Why:** the eval callback cuts the graph at every wanted node, so merged kernels run apart and round differently.
- **Hook:** `ggml/src/ggml-impl.h` `struct ggml_graph_tap` and `ggml_cgraph::tap` (last field; both initialisers in `ggml.c`). A backend that supports it answers the proc address `GGML_GRAPH_TAP_PROC` and calls `tap->done(tap, backend, cgraph, first, count, can_wait)` after every step it queues (a node, or all nodes of a merged kernel).
- **Scheduler:** `ggml/src/ggml-backend.cpp` `ggml_sched_tap` (which values are wanted, `written()` = is it in memory after a merged step, host memory chunks, `hand_over()` to the callback); the tap branch in `ggml_backend_sched_compute_splits`; `ggml_backend_sched_set_eval_tap`, `..._get_eval_tap_hidden`.
- **CUDA:** `ggml-cuda.cu` `ggml_cuda_graph_evaluate_and_capture` (`tap_done` after views, merged steps and single nodes); no captured CUDA graph with a tap. **Vulkan:** `ggml-vulkan.cpp` graph loop (after each step, then `ggml_vk_sync_buffers`), no replay with a tap, `in_tap` guards the copy path that waits. **Processor:** `ggml-cpu.c` `ggml_cpu_tap`.
- **llama:** `llama_set_eval_tap`, `llama_get_eval_tap_hidden`; `src/llama-context.cpp` `sched_set_eval` replaces every direct call that sets the scheduler's callback; `common/common.cpp` `common_collect_tap`.
- **Tools:** `tools/imatrix/imatrix.cpp` (`IMATRIX_TAP`), `tools/act-dump/act-dump.cpp` (`on_tensor`, one-word steps in the decode loop), `tools/cvector-generator/cvector-generator.cpp`.
- **Keys:** `LLAMA_COLLECT=stop`, `LLAMA_EVAL_TAP_MIB`.
- **Words:** a plain run's.
- **Re-check on rebase:** a new way out of a backend's node loop that skips `done`; new places that set the scheduler's callback; positional initialisers of `ggml_cgraph`.
- **Not moved over:** `mtmd` debug (the server's trace got a way of its own, 0551), `examples/eval-callback`.
- **Tests:** `lamplight/tests/eval-tap.py`, `eval-tap-step.cpp`, `act-experts.py`.

### 0571-guppi-vk-home, 0591-guppi-vk-home-experts: GUPPI turns 0572 on for brains with experts on Vulkan (`LLAMA_GUPPI_VK_HOME` 0 never, 1 always)
- **Where:** `tools/server/server-guppi.cpp` `guppi_plan_load`, before the share-work block (0466). It must stay before the first measure: the key is read once, at the first card buffer.
- **Dense brains (0591):** left out (`b.exps_bytes` is 0): they fill the card, and a buffer brought home leaves no room for the driver's own share.
- **Dense brains with a DFlash guesser (0592, 0593):** `vk_guesser_room`, in the same block, gives them the check and makes the default of `LLAMA_GUPPI_VK_WHOLE_SPARE_MIB` 1024 (`vk_whole_spare`, further down). `LLAMA_GUPPI_VK_GUESSER=0` clears the guesser there, before anything reads it.
- **Other programs on the card (0650, 0651):** `vk_guesser` beside 0579's key counts what they hold. Just before `---- apply ----`, too little chat makes `guppi_plan_load` call itself once with `g_vk_guesser_left`, from the settings as asked (`p_asked`); the two rounds keys the made card has already read are set again.
- **Dense brains without a guesser (0652):** `vk_dense` in the same place reads the card's free memory before and after setting 0579's key; a drop of over 64 MiB sets `vk_others`, which `vk_whole_spare` reads for its 1024.
- **q8_0 chat first on Vulkan (0654, on since 0655):** in `guppi_plan` (`tools/server/server-guppi.cpp`), right after the expert-cache q8_0 sort of `fams`, `LLAMA_GUPPI_VK_Q8_CHAT=1` with `on_vk && on_card && !experts_home`, the brain's arch in `LLAMA_GUPPI_VK_Q8_CHAT_ARCHS` (default `dory2`), no hand-set chat type (`g_kv_by_hand`) and no f16 floor puts the plain q8_0 layout first; a plan note names it.
- **q8_0 chat on by default (0655):** the same test now reads `LLAMA_GUPPI_VK_Q8_CHAT != "0"`, so 0654 is on unless set to 0; the note names the off switch.
- **Tests:** `lamplight/tests/guppi.py` (0571, 0591, 0592, 0593, 0650, 0651 and 0652 and 0654 rows).

### 0579-card-true-free: free card memory without what other programs hold (`GGML_CARD_TRUE_FREE=1`)
- **Where:** `ggml/src/ggml-backend.cpp` `ggml_backend_dev_true_free` (NVML loaded at run time, card found by the PCI id in the device's props), called by `ggml_backend_dev_memory` and `ggml_backend_dev_get_props`; `ggml/src/CMakeLists.txt` links `ggml-base` with `CMAKE_DL_LIBS`. `tools/server/server-guppi.cpp` `guppi_plan_load` sets the key for brains with experts on CUDA (`LLAMA_GUPPI_TRUE_FREE` 0 never, 1 always), before the first reading of the cards.
- **Relies on:** everyone asking for free card memory through those two calls. It only lowers the figure, so 0068's WDDM budget isn't counted twice.
- **With the live guard (0175) and game check (0287):** both read the same figure, so a program that opens later counts for them. The game check is off unless `LLAMA_GUPPI_GAME=1`.
- **Re-check on rebase:** a direct `iface.get_memory` call, or a backend whose props lose `device_id`.
- **Tests:** `lamplight/tests/guppi.py` (0579 rows; `GGML_CARD_TRUE_FREE_TEST=<file>` stands in for NVML).

### 0572-vk-home-check: is a new card buffer really on the card (`GGML_VK_HOME_CHECK=1`)
- **Where:** `ggml/src/ggml-vulkan/ggml-vulkan-buffers.cpp` `ggml_vk_create_buffer_device` (upstream's body is `ggml_vk_create_buffer_device_any` now; `ggml_vk_fill_speed`); `ggml-vulkan-types.h` `away_bytes`, `fill_best`, `vk_buffer_struct::away`; `ggml-vulkan.cpp` `ggml_backend_vk_away_mib` (proc address). `src/llama-live-guard.cpp` `vk_away_mib`, `llama_live_guard_state::away_mib`; `tools/server/server-context.cpp` `guppi_tick`, the spill block. `ggml/src/ggml-alloc.c`: one log line when working memory is made again.
- **Relies on:** a new buffer's content being nobody's yet (the check writes zeros); `device->fence` and the compute queue's own command pool, as `ggml_vk_buffer_memset` uses the transfer queue's; `ggml_vk_mem_trace_usage` (0385, 0569) for the room left.
- **Not a step cap:** `away_mib` doesn't go into `check_edge`, a smaller step reads slower still.
- **Re-check on rebase:** upstream adding a memory choice to `ggml_vk_create_buffer_device`.
- **Tests:** `lamplight/tests/moe-scratch-lend.py`, `lamplight/tests/guppi.py` (0572 rows), `lamplight/tests/vk-home-probe.cpp`.

### 0615-cvec-nano-dory, 0616-cvec-refuse, 0617-cvector-pairs: control vectors and the dial on Nano and Dory 2, and an error elsewhere
- **0615 where:** `src/models/dory2.cpp`: `build_cvec(cur, -1)` after the word lookup, `build_cvec(cur, il)` at the end of `build_layer` (il counts every loop's layers). `src/models/nemochonk.cpp`: the word lookup in `build_trunk` and `build_mtp`, the MTP layer's output, and after each layer, where the streams `[n_stream, n_embd*T]` are turned to `[n_embd, n_stream, T]` for `build_cvec` and back, only when `cvec_at(il)` says something acts there. Both graphs now name `model.input_embed`.
- **0615 tools:** `tools/cvector-generator/cvector-generator.cpp` `callback_data::stream_first`, `tools/act-dump/act-dump.cpp` `act_state::stream_first`: on `nemochonk`, `l_out-<il>` is read as `[n_stream, n_embd*rows]` and its stream mean kept.
- **0616 engine:** `src/llama-adapter.h` `graph_place_note/has/any` (a mutable set of places, il + 1), noted by every `llm_graph_context::build_cvec` and `cvec_at` (`src/llama-graph.cpp`); `llama_context::has_adapter_cvec_place` makes the graphs first when none was built yet; `include/llama.h` `llama_adapter_cvec_has_place`. `common/common.cpp` `common_can_control_vector`: any layer from 1 to n_layer - 1.
- **0616 server:** `tools/server/server-context.cpp`: `can_cvec`, `can_refusal` set in `load_model` right after the context; `cvec_cannot` (the words); the checks in `SERVER_TASK_TYPE_CONTEXT` and `SERVER_TASK_TYPE_CVEC`; `set_refusal`'s `put` leaves out places the graph lacks (the MTP place asks the guesser's context when there is one). `server_context_meta::can_refusal` for `/props`.
- **0617 where:** `cvector-generator.cpp` `main`: `prepare_entries`' result is no longer ignored.
- **Words:** nothing set: the graphs are as before.
- **Re-check on rebase:** upstream adding its own `build_cvec` to either model (keep one call per layer); a model that holds its stream in another shape and skips `build_cvec` when nothing acts must call `cvec_at`, or 0616 takes it for one that can't; nemochonk's stream layout, which the two tools read by its arch name.
- **Tests:** `lamplight/tests/cvec-nano-dory.py` (also makes the tiny Dory 2 and Nano-with-MTP brains for others), `lamplight/tests/refusal-dial.py` + `refusal-dial-step.cpp`.

### 0598-lora-expert-products, 0599-lora-tail, 0600-vk-lora-tail: a LoRA costs less while writing
- **0598 where:** `ggml/src/ggml-cuda/ggml-cuda.cu` `ggml_cuda_get_lora_id_path`, asked at the end of `ggml_cuda_mul_mat_id_needs_sync` (so CUDA graphs stay on) and in `ggml_cuda_mul_mat_id` after the block-wise matrix check. The A part: `ggml_cuda_mul_mat_vec_f` (`mmvf.cu`, `MMVF_MAX_ROWS_ANY_BATCH`: up to 64 rows at any number of tokens; F16 with ids sums in F32). The B part: new `lora-b.{cu,cuh}` `ggml_cuda_op_lora_b`.
- **0599 where:** `ggml-cuda.cu` `ggml_cuda_try_fuse_lora_tail`, first in `ggml_cuda_try_fuse`; `struct ggml_cuda_lora_tail` in `lora-b.cuh`.
- **0600 where:** `ggml/src/ggml-vulkan/ggml-vulkan.cpp` `ggml_vk_lora_tail_nodes`, `ggml_vk_lora_tail_ok`, `ggml_vk_fused_lora_scale`, the branches in `ggml_vk_mul_mat_vec_q_f16` and `ggml_vk_mul_mat_vec_id_q_f16`, `lora_tail` in `ggml_vk_graph_optimize` (keeps the nodes together); `lora_scale` at the end of both push-constant structs; flags in `ggml-vulkan-types.h` and `vulkan-shaders/mul_mat_vec_iface.glsl`; `lora_tail()` in `mul_mat_vec_base.glsl`.
- **0601 where:** `common/arg.cpp` `--lora-scaled`.
- **0602 where:** `src/llama-adapter.cpp` `llama_lora_expert_card_buft` and the `card_bytes` part of `llama_adapter_lora_init_impl` (which buffer each LoRA pair goes to).
- **0603 where:** `tools/server/server-guppi.cpp`, just before 0351's route-ahead.
- **Words (0598):** the old fallback stores the sorted inputs in the weight's type (`type_src1_sorted`), F16 for an F16 LoRA, and multiplies with cuBLAS or MMF; the new kernels keep F32. With `GGML_FLOAT_MUL_F32=1` (0624) both work in 32 bits.
- **Relies on:** the shape `llama-graph.cpp` `build_lora_mm` / `build_lora_mm_id` builds: `B x (A x cur)`, scale, (own-picks mask), add. If that changes, the single steps run as before.
- **Not done:** the fusions of the brain's own weights that a LoRA breaks (gate + up, shared expert, delta net) stay broken; LoRA parts of layers kept in RAM live beside their weight: without the expert cache they run on the processor, with it they are copied to the card every step unless 0602 is on.
- **Re-check on rebase:** upstream's id handling in `mmvf.cu`, the push constants and binding flags of `mul_mat_vec`, upstream adding a LoRA fusion of its own.
- **Tests:** `test-backend-ops -o LORA_DELTA` (test and perf); `lamplight/tests/lora-speed.py` (a real brain, before and after, same words).

### 0595-lora-chat-memory, 0596-lora-kept, 0597-live-lora: LoRAs on a running server
- **0595 where:** `tools/server/server-common.cpp` `lora_memory_key` (uid and strength of every LoRA that is on), `are_lora_equal` (only those that are on count). `server-task.h` `server_prompt::lora`; `server-task.cpp` `server_prompt_cache::{alloc,find_better,has_better,load}` compare it. `server-context.cpp` `lora_memory_stale` (slot choice, save before a switch, `launch_slot_with_task`), which sets `slot.prompt.lora`. `server_prompt::clear()` leaves the key alone: the prompt is cleared during a request too.
- **0596 where:** `common/common.cpp`: `common_model_placement` no longer refuses LoRAs, `g_kept_lora` holds them beside `g_kept_model` between two contexts (freed before it), the constructor takes them back by pointer; `common_init_result::lora_load` / `lora_free`; `common_adapter_lora_info::uid`. `server-context.cpp` `lora_refresh` in `guppi_move`'s `put_back`. `server-guppi.cpp` `lora_bytes`.
- **0597 where:** `server-context.cpp` `live_lora_load`, `live_lora_unload`, `lora_ids_check`, `SERVER_TASK_TYPE_LIVE_LORA`; routes in `server.cpp` / `server-context.h`; flag in `common/arg.cpp`, `common_params::live_lora`.
- **Relies on:** `llama_context::set_adapters_lora` setting `sched_need_reserve`, so the graphs (and `graph_max_nodes`, which counts `model.loras`) are made again before the next step; an adapter is taken off the context and the card is waited for before it is freed. The expert cache's fill (`LLAMA_MOE_CACHE_FILL`) measuring free card memory after the LoRAs are loaded.
- **Ids:** the place in `params_base.lora_adapters`. An unloaded one leaves an empty entry (no path, no `ptr`), skipped by `GET /lora-adapters`.
- **Watch:** each switch between LoRA sets makes the working memory again; two chats at once with different LoRAs do so every step, as upstream. Layers moved live onto the card (`card_layers`) keep their LoRA parts where they were loaded.
- **Re-check on rebase:** upstream's LoRA handling in `launch_slot_with_task`, the prompt cache's signatures, the adapter loop in `common_init_result`.
- **Tests:** `lamplight/tests/live-lora.py`; `lamplight/tests/live-lora-real.py` (a real brain and card, GUPPI on).

### 0594-guppi-drive-trim: 0574 and the uncut small pieces on by themselves
- **Where:** `tools/server/server-guppi.cpp`, the drive tier part of the plan, after 0372 (`drive_trim`).
- **Key:** `LLAMA_GUPPI_DRIVE_TRIM` (on with CUDA; 0 off; 1 for other cards). Keys set by hand win.
- **Watch:** a `GGML_*` key the card reads once is read during `common_fit_measure`, so GUPPI can't set it after that.
- **Tests:** `lamplight/tests/guppi.py` (0594 row).

### 0578-small-reads: small prompt pieces stay off the memory map
- **Where:** `ggml/src/ggml-cuda/ggml-cuda.cu` `ggml_backend_cuda_device_offload_op`, `ggml/src/ggml-vulkan/ggml-vulkan.cpp` `ggml_backend_vk_device_offload_op`, `ggml/src/ggml-rpc/ggml-rpc.cpp` (the stand-in card's `GGML_RPC_TEST_OFFLOAD`): `MUL_MAT_ID` has its own smallest batch. `tools/server/server-context.cpp` `ckpt_min_piece`: the user-message break in the prompt loop.
- **Keys:** `GGML_MOE_OFFLOAD_MIN_BATCH`, `LLAMA_CKPT_MIN_PIECE` (GUPPI sets the second, 0594). Unset, every path is the old one.
- **Why there:** `llama-moe-cache.cpp` `get_slot_map` gives no map to a step that needs more experts than a layer's slots, so the scheduler decides who computes it, and below the smallest batch it picks the processor. The layer copies (`sched_copy_experts`) already look in the RAM cache, then the drive.
- **Watch:** with `--moe-cache-cpu-share` above 0, `get_cpu_map` asks `offload_op` too, so the processor's share ends at the new smallest batch.
- **Tests:** `lamplight/tests/small-reads.py`.

### 0583-tokenize-threads: long texts become tokens on several threads (`LLAMA_TOKENIZE_THREADS`)

- `src/llama-vocab.cpp` `llama_vocab::impl::tokenize_threads`: where to cut, which splitters allow it, joining the parts.
- **Rebase:** a new or changed splitter rule in `unicode.cpp` for one of the covered types: check that no token can cross a line break followed by a printable ASCII character other than `/`.
- **Tests:** `lamplight/tests/tokenize-threads.py` (with `tokenize-threads-step.cpp`).

### 0584-spec-prompt-skip: a DFlash guesser reads only the end of a prompt (`LLAMA_SPEC_PROMPT_SKIP=1`)

- `common/speculative.cpp`: `common_speculative_process(..., n_rest)`, `common_speculative_prompt_skip`, `window()` of an implementation, the row cut in `common_speculative_impl_draft_dflash::process`.
- `src/llama-model.cpp` + `llama-ext.h` `llama_model_swa_window_all`: the window when every layer has it.
- `tools/server/server-context.cpp`, before `common_speculative_process`: how many prompt positions each slot still has to read.
- **Tests:** `lamplight/tests/spec-prompt-skip.py`.

### 0574-moe-drive-trim: the drive tier leaves no second copy of experts in RAM
- **Where:** `src/llama-moe-cache.cpp`: `dt_on`, `dt_release` (experts in `rf_ring`, then the word table through `llama_trim_pages`), the inner-page check in `dr_resident`, `rc_take` (map pages go back after the copy), `rf_note` (a range pushed out of the full list goes back), `rp_tick` and `ram_cache_resize` (map pages before the cache is cut), a report line `map pages given back`.
- **Key:** `LLAMA_MOE_DRIVE_TRIM`. Off, every path is the old one.
- **Words:** unchanged: the same bytes, read from the file instead of its map.
- **Watch:** on Windows `VirtualUnlock` over the whole word table (103 GiB for DeepSeek V4.1 Flash) has not been timed.
- **Tests:** `lamplight/tests/moe-ram-cache.py` (0574 rows; `LAMPLIGHT_BIN` picks the build).

### 0570-ckpt-fork: a context checkpoint where two prompts part
- **Where:** `tools/server/server-context.cpp`: `server_slot::ckpt_fork_pos` (reset where the slot state becomes `SLOT_STATE_PROCESSING_PROMPT`); set right after the checkpoint search, before the invalid ones are erased (`n_prefix` against `n_past`); the prompt loop breaks there next to the user-message break; `is_fork` in the two `do_checkpoint` conditions.
- **Key:** `LLAMA_CKPT_FORK` (`server_context_impl::ckpt_fork`). Only acts when a checkpoint restore gave back at least 96 tokens less than the shared prefix, so a brain that can go back to any token never gets one.
- **Words:** a few change on a real card (npc, Qwen 4): the prompt is cut into other batches, as every checkpoint does.
- **Re-check on rebase:** the names `n_prefix`, `do_checkpoint`, `near_prompt_end`.
- **Tests:** `lamplight/tests/ckpt-fork.py`.

### 0547-guppi-drive-cpu-share: no processor share of the misses beside the drive tier
- **Where:** `tools/server/server-guppi.cpp`, in the "experts don't fit free RAM" branch, right before 0350's drive tier block (sets `p.moe_cache_cpu_share` to 0, so 0362's thread cap applies too). The share itself: `src/llama-moe-cache.cpp` `cpu_share`, `cpu_share_q`.
- **Tests:** `lamplight/tests/guppi.py` (0547 row).

### 0556-spec-suffix: the repeat guesser (`--spec-type ngram-suffix`)
- **Where:** `common/ngram-suffix.{h,cpp}` (new: the store, a ring of linked tokens with two look-up tables); `common/speculative.cpp` `common_speculative_impl_ngram_suffix` (`sync` feeds the store and learns, `choose` weighs a round, `print_stats` one log line), first in `common_speculative_init`'s order, in the type map, `common_speculative_type_to_str`, `common_speculative_n_max`, `spec_type_is_lookup` (0226); `common/common.h` the type and `need_n_rs_seq` (15 pending rows with `LLAMA_RS_REPLAY=1`); `common/CMakeLists.txt`.
- **Keys:** `LLAMA_SPEC_SUFFIX_N_MAX`, `LLAMA_SPEC_SUFFIX_COST`, `LLAMA_SPEC_SUFFIX_TOKENS`, `LLAMA_SPEC_SUFFIX_ALWAYS`. Rounds, times and what was learned: the `repeat guesser:` line with `LLAMA_TRACE=1` or `-lv 4`.
- **Relies on:** `common_speculative_draft` asking the guessers in order and stopping at the first that answers; the MTP guesser's `process()` and `accept(is_other)` keeping it in step through rounds it didn't guess; `dp.n_max` as the cap; the prompt handed to `draft()` growing by the kept words only.
- **Re-check on rebase:** the `COMMON_SPECULATIVE_TYPE_COUNT` assert, and that a new model guesser is not listed in `spec_type_is_lookup`.
- **Tests:** `lamplight/tests/spec-suffix.py` (tiny Qwen 4, Qwen 3.5 MoE and dense brains, one chat and four), `lamplight/tests/spec-suffix-store.cpp`.

### 0557-guppi-repeat, 0559-guppi-repeat-on: GUPPI puts the repeat guesser beside Qwen 4's MTP head (on)
- **Where:** `tools/server/server-guppi.cpp` `guppi_plan_load`, right after the block that turns MTP on, before anything is measured.
- **Key:** `LLAMA_GUPPI_REPEAT` (on; 0 turns it off). It comes on when nothing or only `draft-mtp` was asked for (0577: the `none` that `--spec-type` leaves in front of the list doesn't count). When the plan turns MTP off (0342), the repeat guesser goes with it.
- **With `LLAMA_SPEC_GATE` (0034):** a pause stops every guesser, this one too, so text that repeats during a pause is written word by word. The repeat guesser weighs its own rounds and needs no gate. Tiny Qwen 4 with a gate of 0.3 and a draft length of 1: 188 guessed words kept, 249 without the gate.
- **RAM (0575 guppi-repeat-ram):** `repeat_mib` (`LLAMA_GUPPI_REPEAT_RAM_MIB`, 512) comes off `ram_avail` right after free RAM is read, so everything that places by RAM sees it; `ram_whole` is the free RAM without it (0520 uses that). `repeat_off()` drops the guesser and gives the RAM back: before the measure with no card, else in the experts-in-RAM block before 0341, which measures again after. Anything new that reads free RAM in `guppi_plan_load` should use `ram_avail`.
- **Tests:** `lamplight/tests/spec-suffix.py` (GUPPI rows), `lamplight/tests/guppi-mtp.py` (RAM).

### 0576-guppi-chats-line: saved chats keep GUPPI's free RAM (on with GUPPI)
- **Where:** `tools/server/server-task.{h,cpp}` `server_prompt_cache::ram_line_mib`, `keep_line()` (reads free RAM again after each entry, because entries can share checkpoints), called in `update()` after 0121's floor; `tools/server/server-context.cpp` `guppi_start` sets the line, `guppi_tick` calls `keep_line(256)` before it reads free RAM, so chats go before the experts give RAM back.
- **Key:** `LLAMA_GUPPI_CHATS_LINE` (on; 0 off).
- **Not covered:** checkpoints of the chats in the slots (up to `--ctx-checkpoints` each) aren't saved chats and stay.
- **Relies on:** `update()` running after a save and the load that follows it, so the chat about to be loaded isn't the one that goes.
- **Tests:** `lamplight/tests/prompt-cache.py` 4a.

### 0558-rs-replay-state: a saved chat state carries only the pending rows in use (on with `LLAMA_RS_REPLAY=1`)
- **Upstream files:** `src/llama-memory-recurrent.{h,cpp}`.
- **Hook:** `state_write()` hands over to `state_write_trim()` when `state_trim` is set (constructor: replay on, Qwen 3.5 / 3.5 MoE / Qwen 4, no householder steps, no tensor split over cards) and the copy isn't one kept on the card (`LLAMA_STATE_SEQ_FLAGS_ON_DEVICE`: its buffer would be made anew each time the size changes). `state_read_data()` hands over to `state_read_trim()` when the state says so (`STATE_TRIMMED` stands where `s_trans` does, so a build without 0558 turns the state down). `state_rows_trim()` lists the bytes of a row to keep.
- **Relies on:** the rows' layout of 0130: r and p are [window | pending], spk and spv [pending], spgb [gates | betas], columns last. A tree round's path (`rs_path`, 0260) is saved in replay order, so the loaded rows are a plain run.
- **Why:** 15 guesses a round (0556) make 16 pending rows, 27 MiB a state on Qwen 4 35B; the server keeps two states for each cached prompt.
- **Re-check on rebase:** a new recurrent tensor in a cell, or another order of the pending rows (`build_conv_state_replay`, `build_recurrent_attn_replay`), has to go into `state_rows_trim()`; `rs-replay-state.py` fails if it doesn't.
- **Tests:** `lamplight/tests/rs-replay-state.py` (tiny Qwen 4 and Qwen 3.5 MoE, processor: whole states and checkpoints with 0 to 16 pending rows go on with the same numbers to the last bit). On npc: PATCHES.md 0558.

### 0503-step-squeeze: the reading step halves at load when it would take over half of the expert cache
- **Where:** `src/llama-context.cpp` `sched_reserve`, the 0072 fill check (`measure_fill`, `cut_of`, `moe_cache->memory_breakdown()` for the real cache size; sets `cparams.n_ubatch` and `n_tokens`); `tools/server/server-guppi.cpp` after the 0422/0425 own-step note (sets `LLAMA_MOE_CACHE_FILL_HALVE_STEP=1`).
- **Key:** `LLAMA_GUPPI_STEP_SQUEEZE` (0 off, 1 any backend; default CUDA only); engine `LLAMA_MOE_CACHE_FILL_HALVE_STEP`. Not with `LLAMA_MOE_CACHE_FILL_STEP`.
- **Words:** follow the step size.
- **Re-check on rebase:** `sched_reserve`'s n_tokens and the borrow block that also changes `n_ubatch`.
- **Tests:** `lamplight/tests/moe-cache-fill.py`, `guppi.py` 0503 rows.

### 0502-rc-class-reserve: the RAM cache's size classes never move after their lists are made
- **Where:** `src/llama-moe-cache.cpp` RAM cache setup (`rc_classes.reserve` before the class loop); `rc_class::pos` holds iterators into `rc_class::lru`.
- **Key:** none (a fix).
- **Words:** no change.
- **Re-check on rebase:** anything that adds to `rc_classes` after setup must not let the vector grow.
- **Tests:** `lamplight/tests/moe-ram-cache.py`, `moe-drive.py`; npc iq2 s2 (`LLAMA_GUPPI_STATIC_EXPS=0`).

### 0501-pin-live-swap: tables read back go in place without waiting for more room
- **Where:** `include/llama.h` `llama_pin_live.ready`; `src/llama-context.cpp` `llama_pin_experts_live` (`r.ready`); `tools/server/server-guppi.h` `guppi_in.pin_ready`; `tools/server/server-context.cpp` `guppi_tick` input; `tools/server/server-guppi.cpp` the 0423 block (`in.pin_ready` -> `pin_live_mib = 1`); `src/llama-model.cpp` `pin_take_back` worker (`LLAMA_PIN_TEST_READ_MS`).
- **Key:** none (follows 0423's `LLAMA_GUPPI_PIN_LIVE`). Test-only `LLAMA_PIN_TEST_READ_MS`.
- **Words:** no change (same bytes).
- **Tests:** `lamplight/tests/guppi.py` 0501 row.

### 0500-pinned-refused-honest: plain RAM handed back under the pinned name is counted as plain
- **Where:** `src/llama-moe-cache.cpp` drive tier staging ring (`dr_stage_buf`, `dr_pinned`) and `rc_add_chunk` (`rc_pin_ok`, the "pinned / plain" count): `ggml_backend_buffer_get_type(buf) != host` -> refused.
- **Key:** none (a fix).
- **Words:** no change.
- **Re-check on rebase:** ggml-cuda's host buffer fallback to `ggml_backend_cpu_buffer_type()`.
- **Tests:** `lamplight/tests/moe-ram-cache.py`, `moe-drive.py`.

### 0498-pin-live-read: pinned tables come home by plain file reads, not through the map
- **Where:** `src/llama-model.cpp` `llama_model::pin_take_back`: the worker reads each table from `pin_paths[idx]` at `offs` (`llama_file`, 4 threads, one file handle each), and falls back to the map; log lines "are read back from the brain's file" and "read back in". `tools/server/server-context.cpp` `guppi_tick` JSON `pin_copying`.
- **Key:** 0423's.
- **Words:** the bytes the move compared with the file; the same words.
- **Re-check on rebase:** `llama_file` (`seek`, `read_raw`).
- **Tests:** `lamplight/tests/guppi.py` (0423/0497 row: "(0 tables through the map)").

### 0497-pin-live-batch: pinned tables come home in one copy, as much as the room allows
- **Where:** `src/llama-model.cpp` `pin_job_t` (`pieces`, `bufs`, `drop`), `llama_model::pin_take_back` (collects mapped tables up to the asked bytes, at least one; one worker copies them all; all swapped in at the next call), `pin_to_map` (`drop`), `pin_state` (`copying`).
- **Key:** 0423's.
- **Words:** same bytes; the same words.
- **Re-check on rebase:** ours only (0423).
- **Tests:** `lamplight/tests/guppi.py` (0423/0497 row).

### 0496-guppi-pin-cap: GUPPI plans for the driver's pinned-memory cap (half of the RAM on Windows)
- **Where:** `tools/server/server-guppi.cpp` `guppi_pin_cap_mib` (GlobalMemoryStatusEx on Windows with CUDA; `LLAMA_GUPPI_TEST_PIN_CAP_MIB`), used before the 0371 in-graph block in `guppi_plan_load` (`pin_short`: experts in RAM + 1 GiB > cap -> no `LLAMA_MOE_CACHE_IN_GRAPH`, a note). `ggml/src/ggml-cuda/ggml-cuda.cu` `ggml_backend_cuda_host_buffer_type_alloc_buffer`: a WARN when the driver refuses (not with `GGML_CUDA_NO_PINNED`).
- **Key:** follows `LLAMA_GUPPI_PINNED` / `LLAMA_GUPPI_IN_GRAPH`; a hand-set `LLAMA_MOE_CACHE_IN_GRAPH` wins.
- **Words:** no change (the lookup is exact either way).
- **Re-check on rebase:** upstream's CUDA host buffer type (4 GiB max size, fallback to CPU buffers).
- **Tests:** `lamplight/tests/guppi.py` (0496 row).

### 0495-pin-live-align: 0423 moves tables that the file aligns at 32 bytes, and stands down only when one can move
- **Where:** `src/llama-model.cpp` loader pieces branch (`pc.offs` only when `w->offs % 32 == 0`), `pin_to_map` (32-byte check, `why` set), `pin_state` (`movable`); `src/llama-model.h` `pin_state_t::movable`; `src/llama-context.cpp` `llama_pin_experts_live` (quiet + in-graph pause only with `movable > 0`, `stuck_mib`); `include/llama.h` `llama_pin_live::stuck_mib`; `tools/server/server-context.cpp` `guppi_tick` (`pin_home_mib` from movable tables, JSON `pin_stuck_mib`).
- **Key:** 0423's (`LLAMA_GUPPI_PIN_LIVE=1`).
- **Words:** same bytes; the same words.
- **Re-check on rebase:** GGUF `general.alignment`, the CPU backend's `TENSOR_ALIGNMENT` (32).
- **Tests:** `lamplight/tests/guppi.py` (0423 row "tables 32-byte aligned").

### 0422-guppi-cuda-own-step-all: Mistral 5 Nano on CUDA reads too with its own step, no borrowed reading
- **Where:** `tools/server/server-guppi.cpp` `guppi_plan_load`, 0425's check before the 0048 borrowed-reading block: the `b.arch == "qwen4exp"` test is now `own_arch` (`LLAMA_GUPPI_CUDA_OWN_STEP_ARCHS`, default `qwen4exp,nemochonk,hy_v4_flash` (the last since 0509), `all` = every brain), so `cuda_card` + experts in RAM -> `LLAMA_MOE_CACHE_BORROW=0` (note names 0425, 0422).
- **Key:** `LLAMA_GUPPI_CUDA_BORROW=1` borrows again; a hand-set `LLAMA_MOE_CACHE_BORROW` wins.
- **Why:** `src/llama-moe-cache.cpp` `get_slot_map`: in-place long reads (0069) need `!bw_on`, so borrowing brings back the layer copy and its working memory; `src/llama-context.cpp` 0072 fill check shrinks the cache by it.
- **Words:** follow the step size; same words on the Nano rows (prompts under 2048 tokens).
- **Re-check on rebase:** ours only (0048, 0069, 0425).
- **Tests:** `lamplight/tests/guppi.py` (0422 rows), `guppi-mtp.py` (0425 rows).

### 0425-guppi-cuda-own-step: Qwen 4 on CUDA reads with its own step, no borrowed reading
- **Where:** `tools/server/server-guppi.cpp` `guppi_plan_load`, just before the 0048 borrowed-reading block (after `can_lend`): `cuda_card` (every planned card's registry has `ggml_backend_cuda_buffer_from_ptr`, or `LLAMA_GUPPI_TEST_BACKEND=CUDA` in tests), qwen4exp, experts in RAM -> `env_set("LLAMA_MOE_CACHE_BORROW", "0")` and a plan note; the borrow block then takes its else branch (measured steps).
- **Key:** `LLAMA_GUPPI_CUDA_BORROW=1` borrows again; a hand-set `LLAMA_MOE_CACHE_BORROW` wins.
- **Words:** follow the step size (2048 vs 4096), repeat run to run (npc md5).
- **Re-check on rebase:** ours only (0048, 0328).
- **Tests:** `lamplight/tests/guppi-mtp.py` (0425 rows).

### 0424-guppi-idx-slot-pools: GUPPI turns 0420 on with several slots
- **Where:** `tools/server/server-guppi.cpp`, next to 0344's prompt prefetch: qwen4exp and `n_parallel != 1` -> `env_set("LLAMA_IDX_SLOT_POOLS", "1")` plus a plan note.
- **Key:** `LLAMA_GUPPI_IDX_SLOT_POOLS=0` off; a hand-set `LLAMA_IDX_SLOT_POOLS` wins.
- **Words:** the same (0420's test rows and the 0424 rows).
- **Tests:** `lamplight/tests/idx-one-slot-steps.py` (0424 rows).

### 0420-idx-slot-pools: one indexer pool table per slot of a step (qwen4exp)
- **Where:** `src/llama-memory-hybrid-idx.h` / `.cpp`: `slot_pools` (read in the constructor from `LLAMA_IDX_SLOT_POOLS`, qwen4exp with k-pools only), `kpool_state::slot_seq` / `n_pool_slot` (filled at the end of `kpool_build_state`: slot-major runs check, P = padded largest pool count), `get_n_kpool` / `get_n_kpool_slots` / `get_n_kpool_slot`, `set_input_kpool` (slot tables after the global new-pool loop, `all_reps` for the padding of new pools, the mask row width P). `src/models/qwen4exp.cpp` `llm_graph_input_kpool` (pool_idxs [kpool, P, S], pool_mask [P, n_tokens], `can_reuse` checks S) and the indexer block of `build_qsa_sel` (q / weights / mask reshaped to S batches, `ggml_top_k_mask` with the per-slot table, `get_rows` batched by slot in the unfused path). `ggml/src/ggml.c` `ggml_top_k_mask` (blocks may have ne[2] = top_k's ne[3]), `ggml/src/ggml-cpu/ops.cpp` and `ggml/src/ggml-cuda/top-k-mask.cu` (block row + (i3 % ne2)*nb2).
- **Key:** `LLAMA_IDX_SLOT_POOLS=1` (off unless set).
- **Words:** the same (test). S = 1 without the key builds the old graph exactly.
- **Re-check on rebase:** ours (qwen4exp QSA and the hybrid-idx memory are ours or upstream's newer code). A step with 0412 tree pools keeps the one global table (`kpool_build_state` skips slot mode when `tree_pools` is not empty); tree pools inside slot tables are a follow-up.
- **Tests:** `lamplight/tests/idx-one-slot-steps.py` (0420 rows), `test-backend-ops -o TOP_K_MASK` (bblk cases); card rows M4c/M5c/M4v in `lamplight/bench/stockrace/`.

### 0411-idx-one-slot-steps: a big prompt step holds one slot with one KV stream (qwen4exp indexer memory)
- **Where:** `src/llama-batch.cpp` / `.h` `llama_batch_allocr::split_equal` (new last argument `n_multi_max`, default 0: after the sequence sets and their start indices are found, a step of more than `n_multi_max` tokens keeps the first set only); `src/llama-memory-hybrid-idx.cpp` `llama_memory_hybrid_idx::init_batch` (reads `LLAMA_IDX_MULTI_SEQ_MAX` once, passes it only when the attention cache has one stream).
- **Key:** `LLAMA_IDX_MULTI_SEQ_MAX=N` (off unless set; Avalon uses 256).
- **Words:** the same (test: four slots against each prompt alone).
- **Re-check on rebase:** `split_equal`'s signature and its sequence-set block (upstream changes it now and then); the `split_equal` call in hybrid-idx's `init_batch` (n_keep_tail for rollback stays the third argument).
- **Tests:** `lamplight/tests/idx-one-slot-steps.py`; card rows M1c/M2c/M3c/M1v/M3v in `lamplight/bench/stockrace/` (client `slots.py`).

### 0416-graph-slots: the last N small graphs stay ready, so batches of changing sizes don't rebuild them (GUPPI: on for Qwen 4)
- **Why:** `llama_context` keeps one graph (`gf_res_prev_active`); any other batch shape builds, splits and allocates again, and CUDA's captured graph (keyed by the first node) is lost. Numbers in `PATCHES.md`.
- **How:** `src/llama-context.h` / `.cpp`: `graph_slots` (each an `llm_graph_result` and a scheduler), `graph_slot_get` (finds or makes, called at the top of `process_ubatch`), `graph_slots_usable` (when not), `graph_slots_drop` (next to every `gf_res_prev_active = nullptr` and before the scheduler is made again), `sched_last()` (the scheduler of the last graph: every reader of results uses it instead of `sched.get()`). `ggml/src/ggml-backend.cpp` `ggml_backend_sched_new_shared` (a scheduler without memory of its own), `ggml/src/ggml-alloc.c` `ggml_gallocr_set_owner` (graphs lie in the owner's buffers; fails if they don't fit, then the big scheduler takes the batch) and `ggml_gallocr_get_buffers_gen` (the owner's buffers moved: slots start anew). `src/llama-kv-cache.cpp` `llama_kv_cache_copies_gen` (a layer's second copy, 0036 / 0039 / 0252, went on or off). `src/llama-sampler.cpp` `llama_sampler_backend_has_inputs`.
- **GUPPI:** `tools/server/server-guppi.cpp`, before 0424's block: qwen4exp -> `env_set("LLAMA_GRAPH_SLOTS", 8 or 16)` plus a plan note; `LLAMA_GUPPI_GRAPH_SLOTS=0` off, a hand-set key wins.
- **Keys:** `LLAMA_GRAPH_SLOTS=N` (off unless set or GUPPI sets it), `LLAMA_GRAPH_SLOTS_TOKENS` (16), `LLAMA_GRAPH_TIMES=N` (log only).
- **Words:** the same (test below).
- **Upstream files:** `ggml-alloc.{h,c}`, `ggml-backend.{h,cpp}`, `llama-context.{h,cpp}`, `llama-sampler.{h,cpp}`.
- **Re-check on rebase:** new `sched.get()` uses after a compute must be `sched_last()`; new places that drop `gf_res_prev_active` or reset `sched` need `graph_slots_drop()`; anything new that a graph shares with the last one built goes into `graph_slots_usable`; a back end buffer that gets a `reset` function can't be shared (the allocator refuses it).
- **Tests:** `lamplight/tests/graph-slots.py` (counts graphs made, same words); any other test with `LLAMA_GRAPH_SLOTS=8` in the shell: `tree-verify.py`, `spec-tree.py`, `eagle4.py`, `moe-borrow.py`, `moe-learn.py`, `moe-cache-lfru.py`, `test-llama-archs` passed so (cloud CPU, Dec 22).

### 0415-tree-min-worth: guesses worth less than LLAMA_SPEC_TREE_MIN stay out of an MTP tree (off)
- **Why:** a checked guess costs card time (more with experts in RAM); weak ones cost more than they bring. Numbers in `PATCHES.md`.
- **How:** `common/spec-tree.h` `spec_tree_grower::floor`: `add` drops a guess whose path chance is under it (its children would be worth less still), so `next` stops early and `finish` gives a smaller tree or none. `common/speculative.cpp` reads the key.
- **Words:** the same as plain decoding (test below).
- **Upstream files:** `common/speculative.cpp`.
- **Re-check on rebase:** nothing beyond 0413.
- **Tests:** `lamplight/tests/mtp-trees.py` (100 random trees with a floor; server rows "weak guesses left out"; cloud CPU, Dec 22: all passed).

### 0414-server-tree-slots: every writing chat gets a guess tree, checked in one batch beside prompts (off unless LLAMA_SPEC_TREE)
- **Why:** 0262 gave a tree only to a lone chat and made prompts wait for it, so several chats fell back to chains.
- **How:** `tools/server/server-context.cpp`: the draft params ask for a tree for every slot (`tree_width` = the room left in the chat, `n_max` = the words left); `handle_last_sampled_token` adds each round anywhere in the batch; prompts are added as usual. `decode()` calls `tree_rounds_settle(off)` before `common_speculative_process`: per slot the walk (`spec_tree_words`, `spec_tree_depth`), `llama_tree_commit`, `common_speculative_tree_kept`; then one `llama_tree_compact`, `batch.view` without the dropped rows (`tree_up` 0) and every slot's `i_batch` / `spec_i_batch` moved to the new rows. The verify step takes `spec_tree_words` as the accepted words. A sub-batch that would cut a round (only after a halving for want of room) fails the decode with a message.
- **Words:** the same as plain decoding (tests below).
- **Upstream files:** `tools/server/server-context.cpp`.
- **Re-check on rebase:** anything new that reads `batch.view` or a batch index between `decode()` and `post_decode()`; the call of `common_speculative_process` in `decode()`.
- **Tests:** `lamplight/tests/mtp-trees.py` (four chats, one or separate memories), `spec-tree.py`, `eagle4.py` (cloud CPU, Dec 22: all passed).

### 0413-mtp-trees: trees of guesses from an MTP head, likeliest branches first, learned as it goes (off unless LLAMA_SPEC_TREE)
- **Why:** FLYX PR 557 (enwove/flyx, Apache-2.0): trees whose edges are calibrated from what the checks kept. Our MTP drafter only guessed chains.
- **How:**
  - `common/spec-tree.h`: `spec_tree_calibration` (FLYX's Platt fit per depth; `edge`, `observe`) and `spec_tree_grower` (`add` a row's candidates, `next` the best that have not run, `finish` the tree with its best chain in front).
  - `common/speculative.cpp`, `common_speculative_impl_draft_mtp`: `trees[seq]`, `tree_step` inside the chain's step loop, rows with `tree_up` -1 / `-2 - parent row` (0412), hidden rows kept on the host by round row, `seq_rm` of the round after the last step; `tree_kept` teaches the calibration (new virtual, `common_speculative_tree_kept`); `begin` resets it unless `LLAMA_SPEC_TREE_LEARN=always`. `common_speculative_draft` no longer trims trees to `n_max`; `common_speculative_get_output_limits`' `step_tree` room of 16 rows a sequence covers MTP.
  - `src/llama-graph.cpp` `rs_tree_set_input`, `rs_tree_can_reuse`, `llama_memory_recurrent_context::tree_shape_fit`: a tree graph has room for the most paths and depth seen, smaller trees run padded, so the graph is reused. `kq_mask_can_build`: false for a tree ubatch (the refusal in `llama_kv_cache::tree_unsupported` is gone).
  - `src/llama-kv-cache.cpp`: `seq_rm`, `seq_keep` and `clear` end the open rounds they cut.
- **Words:** the same as plain decoding (tests below); on cards the usual rule for Qwen 4 MTP holds (checks of several rows round differently from one, the same request gives the same words).
- **Upstream files:** `common/speculative.{h,cpp}`, `src/llama-graph.cpp`, `src/llama-kv-cache.cpp`, `src/llama-memory-recurrent.{h,cpp}`.
- **Re-check on rebase:** the MTP drafter's `draft()` loop and `process()` / `accept()`; the replay graph's tree part in `delta-net-base.cpp` (0260).
- **Tests:** `lamplight/tests/mtp-trees.py` (rule against a Python copy of FLYX's; server on Qwen 4 with a tight and an open indexer and Qwen 3.5 MoE; cloud CPU, Dec 22: all passed), `tree-verify.py` (position mask rows).

### 0412-qwen4-tree-rounds: Qwen 4 checks guess trees in one pass, several chats at once; open rounds can grow (no key; callers ask)
- **Why:** 0260 refused qwen4exp (indexer pools, n-gram inputs, the n-gram convolution's wider window), so its MTP guesses could only be a chain. FLYX PR 557 (enwove/flyx, Apache-2.0) checks trees on Qwen 4.
- **How:**
  - Open rounds: `llama_kv_cache::tree_rounds` (`tree_round`: stream, cells, parents, in decode order; was `tree_cells`) is opened by a root row, added to by `up > 0` and `up <= -2` rows in `apply_ubatch`, closed by `tree_commit` or any ordinary row of the sequence; `prepare()` puts it back after its dry run. `set_input_tree_mask` reads the round, not the ubatch, and walks the mask by its own column groups (`kv_rows`: one a sequence). `find_slot` keeps the sliding window before an open round's root.
  - Growth: `llama_batch_allocr::init` (`seq_grows`: no "Y = X + 1" check; a growing run is its sequence's only rows), `tree_cut`, `ubatch_add` (an ubatch without tree rows has no `tree_up`); `llama_memory_i::tree_can_grow`, `llama_tree_can_grow`, refused in `llama_context::decode` when a recurrent layer is there.
  - Indexer: `src/llama-memory-hybrid-idx.cpp`: `kpool_rows` (`rank`, round `node` of each row), `kpool_cell_back`, `kpool_state::tree_pools` (one per guess whose rank ends a block: members = its ancestors' cells, key in its own cell), appended after the ordinary pools at the end of each sequence's list; `set_input_kpool` shows a tree pool to its own row and its descendants only and leaves the open tail to each branch. The ordinary layout ends at the round's root until `tree_commit`.
  - N-grams: `llama_kv_cache::get_prev_tokens` walks the round's parents, then the cells before the root.
  - N-gram convolution: `llm_graph_input_rs` `n_conv_p`, `rep_cols2`, `tree_conv_p` (a second window beside the delta net's); `build_conv_state_replay` picks by width; `src/models/qwen4exp.cpp` `build_ple`.
  - `llama_tree_gdn_on` now includes `LLM_ARCH_QWEN4EXP`; a recurrent memory with no layers (an MTP context) only moves positions on commit.
- **Words:** the same as plain decoding (tests below).
- **Upstream files:** `src/llama-batch.{h,cpp}`, `src/llama-kv-cache.{h,cpp}`, `src/llama-memory.h`, `src/llama-memory-hybrid.h`, `src/llama-memory-hybrid-idx.{h,cpp}`, `src/llama-memory-recurrent.{h,cpp}`, `src/llama-graph.{h,cpp}`, `src/llama-context.cpp`, `src/llama-ext.h`, `src/models/delta-net-base.cpp`, `src/models/qwen4exp.cpp`.
- **Re-check on rebase:** 0260's list; upstream's `kpool` layout and `set_input_kpool`; `get_prev_tokens`; the PLE convolution's history in `build_ple`; the mask's column groups (`get_n_kv_slices`).
- **Tests:** `lamplight/tests/tree-verify.py` (cloud CPU, Dec 22: 71 of 71; hiding the tree pools or reading a sibling's n-gram makes it fail).

### 0410-trellis-had64: coded experts with 64-point sides and K % 128 == 64 on the card path (CUDA), fused input side on Vulkan
- **Where (CUDA):** `ggml/src/ggml-cuda/libtrellis/include/libtrellis.h` `TQ_HAD64_OUT` / `TQ_HAD64_IN` (Lamplight additions block); `src/common.cuh` `tq::hadamard64`, `tq::hadamard_side`; `src/gemm_i8.cu` `prologue_i8` (`had` 0/1/2, `nb` rounded up, entries past K zero and never stored), `row_scales8` / `finish8` (64-point epilogue), `Tiling::T64X4` + `launch_k`, `layout` (K % 128 -> 4 k-tile chunks; xq blocks rounded up), `check_sides`, the entry points (K % 64). `ggml/src/ggml-cuda/trellis.cu` `trellis_op::i8_in_fused` / `i8_out_fused` / `i8_flags`, `ggml_cuda_trellis_id_card` (K % 64, 64- or 128-point sides), `ggml_cuda_op_trellis_id_card`.
- **Where (Vulkan):** `vulkan-shaders/trellis_q8_runs.comp` (new; specialization L = 64 / 128), `vulkan-shaders-gen.cpp`; `ggml-vulkan-types.h` `pipeline_trellis_q8_runs[2]`; `ggml-vulkan-push-constants.h` `vk_op_trellis_q8_runs_push_constants`; `ggml-vulkan.cpp` pipeline creation (after `trellis_q8`) and `ggml_vk_trellis` (`q8_runs`: input side skipped, dispatched in the `mvq` branch). Key `LAMPLIGHT_TRELLIS_VK_Q8_RUNS=0`.
- **Words:** CUDA: shapes that ran the host path now run the int8 card path (the same rounding the card path already has for 128-point sides). Vulkan: same bits fused or not (test).
- **Re-check on rebase:** ours only (0139's libtrellis additions and trellis shaders).
- **Tests:** `tests/test-trellis` (expert modes 2 and 3: 384 -> 320 with a 128-point input and 64-point output side, 320 -> 384 the other way round), `lamplight/tests/nemotron-cut-trellis.py` (a cut tiny Nemotron-H with TRL2-4 experts in that shape: loads, CPU KLD 2e-6 against the decoded file, Vulkan fused = unfused). `tests/test-backend-ops` (eval: the same two shapes as experts; perf: Cascade's real expert shapes, TRL3/TRL4 against Q2_0). CUDA: compiled only (sm_120); card kit `lamplight/bench/trl64/` (`Standin-Runs: kit:trl64`: test-trellis and test-backend-ops on CUDA's card path, the old host path and Vulkan, perf of Cascade's experts).

### 0409-cascade3-bench: Nemotron-Labs Cascade 3 on one rented card (stand-in kit, no engine change)
- **Where:** `lamplight/bench/cascade3/` (`pod-bench.sh`, `summarize.py`, `tool.py`, `CONTEXT.md`), run by `lamplight/bench/standin/pod-bench.sh`'s `kit:` hook.
- **Words:** no engine change.
- **Re-check on rebase:** nothing in llama.cpp; the Q8_0 file's URL.
- **Tests:** the kit itself (`bash -n`, `summarize.py` on an empty folder).

### 0396-nemotron-cut-experts: cut Nemotron-H MoE brains (WickTrim) with a different expert count per layer
- **Where:** `conversion/nemotron.py` `NemotronHModel._layer_expert_counts` (config `num_experts_per_layer` or router rows), used by `modify_tensors`' expert merge and `set_gguf_parameters` (count and top-k arrays when they differ); `src/models/nemotron-h.cpp` `load_arch_tensors`, the MoE branch: router rows must equal `n_expert_layer(i)` when `n_expert_varies()`.
- **Words:** uncut files unchanged; a cut file gives its own (exact) odds.
- **Re-check on rebase:** upstream's per-layer router sizing in `nemotron-h.cpp` (Puzzle); 0312's `n_expert_varies` refusals in `llama-context.cpp`, `llama-expert-tiers.cpp`, `llama-adapter.cpp`.
- **Tests:** `lamplight/tests/nemotron-cut-hf-match.py`.

### 0395-nemotron-cascade-3: Nemotron-Labs Cascade 3's chat template and test (no engine change)
- **Where:** `models/templates/nvidia-Nemotron-Labs-Cascade-3-30B-A3B.jinja` (new, the release's template); `tests/test-chat.cpp`, the block after NVIDIA Nemotron-3 Nano. The brain runs on `nemotron_h_moe` as it is (`src/models/nemotron-h.cpp`, `conversion/nemotron.py` `NemotronHModel`); its template is picked up by `common/chat.cpp`'s Qwen3-Coder check.
- **Words:** no engine change; same words.
- **Re-check on rebase:** drop it if upstream adds the same template; keep the test block.
- **Tests:** `test-chat` (Cascade 3 block).

### 0421-guppi-register-probe: no 0109 where the driver refuses to register the map (LLAMA_GUPPI_REGISTER_PROBE)
- **Where:** `tools/server/server-guppi.cpp` `guppi_probe_register` (after `env_unset`; maps the file's first 4 MiB, POSIX `mmap` / Windows `MapViewOfFile`, calls the CUDA backend's `ggml_backend_cuda_host_register` / `_unregister` by proc address), called in `guppi_plan_load`'s `LLAMA_MOE_REGISTER_RAM` / `LLAMA_MOE_PINNED_UPLOAD` loop; a refusal leaves `registered` false for the 0371/0378 pinned block.
- **Words:** pinned instead of mapped; same words (vk-ra5/vk-ra6 md5).
- **Re-check on rebase:** `ggml/src/ggml-cuda/ggml-cuda.cu` `ggml_backend_cuda_host_register` (0109) and its proc-address names.
- **Tests:** `lamplight/tests/guppi.py` (0421 row).

### 0394-ram-cache-pressure-log: 0393's report line once per give-back
- **Where:** `src/llama-moe-cache.cpp` `log_stats(bool last)` (the RAM cache part; `rp_logged`), called with `true` from the destructor.
- **Words:** log only.
- **Re-check on rebase:** ours only (0016, 0393).
- **Tests:** `lamplight/tests/moe-ram-cache.py` (0394 row).

### 0393-ram-cache-pressure: the RAM cache gives RAM back by itself mid-step (LLAMA_MOE_RAM_CACHE_FREE_MIB)
- **Where:** `src/llama-moe-cache.cpp` `rp_*` members (after `rc_bytes`), `rp_init` (called after `rc_init`), `rp_tick` (before `rc_shrink`), called after `rf_tick` in `copy()` and `ip_copy()`, and at the start of `dr_copy_flush`; report line after the RAM cache's in `log_stats`. `llama_moe_cache::set_ram_drain` (`src/llama-moe-cache.h`), set right after both `make_unique<llama_moe_cache>` in `src/llama-context.cpp` to `stream_ahead_drain`. `tools/server/server-guppi.cpp` `guppi_plan_load` (after the 0350/0363 drive block: sets the key to `ram_keep`), `guppi_live::tick` (`rc_seen_mib`, `server-guppi.h`: an engine cut starts the hold).
- **Words:** fewer experts in RAM; the same bytes go up; same words.
- **Re-check on rebase:** ours only (0050, 0054, 0060, 0067, 0382, 0386).
- **Tests:** `lamplight/tests/moe-ram-cache.py` (0393 rows), `lamplight/tests/guppi.py` (0393 rows; 0386 rows set the key to 0).

### 0400-linattn-back: gradients through linear attention (SSM conv, Mamba-2 scan, gated delta net), processor
- **Where:** `ggml/include/ggml.h`: `GGML_OP_SSM_CONV_BACK`, `GGML_OP_SSM_SCAN_BACK`, `GGML_OP_GATED_DELTA_NET_BACK` (after `GGML_OP_TRELLIS_GET_ROWS`), `ggml_ssm_conv_back`, `ggml_ssm_scan_back`, `ggml_gated_delta_net_back`, `ggml_linattn_back_chunk` (before the lightning indexer). `ggml/src/ggml.c`: op names and symbols (count 105), the constructors before `ggml_win_part` (packed size: grads, then (n_ck + chunk + work areas) states), `ggml_linattn_src_needs_grad` / `ggml_linattn_back_part` before `ggml_compute_backward`, its cases `GGML_OP_SSM_CONV`, `GGML_OP_SSM_SCAN` and `GGML_OP_GATED_DELTA_NET` (before `GGML_OP_NONE`). `ggml/src/ggml-cpu/linattn-back.{h,cpp}` (in `ggml-cpu/CMakeLists.txt`), dispatch and `n_tasks` in `ggml-cpu.c`. `ggml/src/ggml-rpc/ggml-rpc.cpp`: wire ops 105-107. `tests/test-backend-ops.cpp`: `test_linattn_grad`, `test_linattn_back` (before `test_gated_delta_net_replay`), cases before the gated delta net cases.
- **Words:** inference never builds these ops; same words.
- **Re-check on rebase:** upstream's `GGML_OP_*` list and count asserts, `ggml_compute_backward`'s switch, the forward ops' layouts (`ggml_ssm_scan` packed y + K state slots, `ggml_gated_delta_net_impl` scores + K slots, its 1/sqrt(S_v) scale and the q/k head and sequence broadcast).
- **Caller rule:** `ggml_ssm_scan_back` and `ggml_gated_delta_net_back` read the start state from the forward's state source when the backward runs; in a model graph that is recurrent memory the forward has already overwritten (gradients off by up to 7%). Build the forward on a saved (or zeroed) start-state copy, as `llama-grad-stats` does (0397-0399, PR 167).
- **Tests:** `test-backend-ops grad -o SSM_CONV_GRAD|SSM_SCAN_GRAD|GATED_DELTA_NET_GRAD`, `lamplight/tests/linattn-back.py <build/bin>` (PyTorch).

### 0401-linattn-back-cuda: the same on CUDA
- **Where:** `ggml/src/ggml-cuda/linattn-back.{cu,cuh}`; `ggml-cuda.cu`: include, `ggml_cuda_compute_forward` cases after `GGML_OP_GATED_DELTA_NET`, `supports_op` cases after `GGML_OP_GATED_DELTA_NET` (`ggml_cuda_linattn_back_supported`).
- **Words:** inference never builds these ops.
- **Re-check on rebase:** `warp_reduce_sum`, `WARP_SIZE` in `common.cuh`.
- **Tests:** `test-backend-ops -b CUDA0 -o SSM_CONV_BACK|SSM_SCAN_BACK|GATED_DELTA_NET_BACK` against the processor, grad mode; stand-in rows `lt-linattn-cuda`.

### 0402-linattn-back-vulkan: the same on Vulkan
- **Where:** `ggml/src/ggml-vulkan/vulkan-shaders/{ssm_conv_back,ssm_scan_back,gated_delta_net_back}.comp` (in `vulkan-shaders-gen.cpp` after `ssm_conv_f32`); `ggml-vulkan-push-constants.h`: `vk_op_linattn_*_push_constants` after `vk_op_ssm_conv_push_constants`; `ggml-vulkan-types.h`: `pipeline_ssm_conv_back_f32`, `pipeline_ssm_scan_back_f32`, `pipeline_gated_delta_net_back_f32[2]`; `ggml-vulkan.cpp`: pipelines after `pipeline_ssm_conv_f32`, `ggml_vk_linattn_back_supported` / `ggml_vk_linattn_back` before `ggml_vk_ssm_scan`, the graph-node case after `GGML_OP_SSM_SCAN`, `supports_op` after `GGML_OP_SSM_CONV`.
- **Words:** inference never builds these ops.
- **Re-check on rebase:** `ggml_vk_tensor_subbuffer` (misaligned views: q, k, v, x, B, C pass their element offset), `get_misalign_bytes`.
- **Tests:** `test-backend-ops -b Vulkan0` as for CUDA (passes on llvmpipe); stand-in rows `lt-linattn-vk`.

### 0397-grad-ops: backward cases for sigmoid, tanh, clamp, concat, pad
- **Where:** `ggml/src/ggml.c` `ggml_compute_backward`: `GGML_UNARY_OP_SIGMOID` / `GGML_UNARY_OP_TANH` after SOFTPLUS in the unary switch; `GGML_OP_CONCAT`, `GGML_OP_PAD`, `GGML_OP_CLAMP` before `GGML_OP_NONE`. `GGML_OP_MUL_MAT`'s src0 branch: the broadcast sum-back over dims 2 and 3 (views + `ggml_repeat_back`) replaces upstream's `tmp->ne[3] == 1` assert. `GGML_OP_RMS_NORM` and `GGML_UNARY_OP_SILU` / `GGML_GLU_OP_SWIGLU`: a strided x goes through `ggml_cont`. `ggml-cuda.cu` and `ggml-vulkan.cpp` `supports_op` RMS_NORM_BACK / SILU_BACK: src1 must be contiguous.
- **Words:** forward unchanged.
- **Re-check on rebase:** upstream may add its own cases for these ops (then drop ours); upstream's MUL_MAT src0 branch.
- **Tests:** `test-backend-ops grad -o CONCAT` (and PAD, CLAMP, SIGMOID, TANH).

### 0398-grad-stats: llama-grad-stats, calibration gradients (output-side Fisher numbers)
- **Where:** `src/llama-context-grad.cpp` (new: `llama_context::grad_init` sets `cparams.training`, flash attention off, re-reserves; `grad_stats` builds the graph, cross-entropy loss, flags `res->t_inp_embd` as the parameter, `ggml_build_backward_expand`, a sum of squared gradients per MUL_MAT / MUL_MAT_ID with a weight as src0, runs it through the scheduler); `src/llama-context.h` (declarations after `opt_init`); `include/llama.h` (`llama_grad_stats_callback`, `llama_grad_init`, `llama_grad_stats`, before the closing `extern "C"`); `tools/grad-stats/` (the tool, GGUF writer, `--grad-sample` / `--grad-span` taken out of argv before the common parser, `tokenize_spans`); `tools/CMakeLists.txt`, `src/CMakeLists.txt`. In `grad_stats`: MXFP4/NVFP4 MUL_MAT(_ID) nodes of the forward get `ggml_prec_set_src(GGML_PREC_Q8, 1)` before the copy into the backward graph (`LLAMA_GRAD_W4A4`); the zeroed start states (`grad_start_state`, swapped in for GATED_DELTA_NET_BACK src5 and SSM_SCAN_BACK src0 when they read the recurrent memory), unused input leafs expanded into the graph before allocation, expert ids copied when strided; in the tool, `LLAMA_GRAD_DUMP` (`dump_cb`, set after `llama_grad_init`); the `grad_row_mask` input (0/1 per row, multiplied into the logits before the loss), the sampling pass (all-zero labels and mask, logits read, labels drawn, inputs set again).
- **Hooks into llama.cpp:** the training path of `build_attn` (`cparams.training`: K and V used directly, `get_n_kv() == n_tokens`), `graph_params`, `output_reserve`, `balloc`, `memory->init_batch`, as `opt_epoch_iter`.
- **Words:** decode unchanged (only the tool calls it).
- **Re-check on rebase:** `opt_epoch_iter` and `opt_init` (we mirror them), `build_inp_embd`'s `t_inp_embd`.
- **Tests:** `lamplight/tests/grad-stats.py`.

### 0429-grad-stats-save: save() sizes its pool with each tensor's padding
- **Where:** `tools/grad-stats/grad-stats.cpp` `save()`, the `meta` sum (`GGML_PAD(..., GGML_MEM_ALIGN)` per tensor).
- **Words:** tool only.
- **Re-check on rebase:** ours only (0398).
- **Tests:** `lamplight/tests/grad-stats.py` ("save, many weights").

### 0642-ported-credits: credits and licence texts for ported code
- **Why:** Models (handoffs #181): 0106 and 0197 carry code from Strata-HotRod and Avalon without saying so in the files.
- **How:** comments at `la_learner` in `src/llama-moe-cache.cpp` and at the top of `ggml/src/ggml-alloc-plan.h`;
  `licenses/LICENSE-strata-hotrod`; `lamplight/ci/copy-licenses.sh`, called by the three Pack steps of
  `.github/workflows/lamplight.yml`. New ported code: its notice goes in `licenses/` (copied by itself) or in its own
  folder (add a line to that script).
- **Words:** no engine change.
- **Re-check on rebase:** ours only.

### 0641-refusal-latch-default: the refusal dial's default cut is latch (the dial stays off)
- **Why:** Models (handoffs #104): latch kept every code reply at stock and stopped refusals; 0580 removed its cost.
- **How:** `tools/server/server-context.cpp` `set_refusal`: `latch = gated` before the `cut` key is read; the echo's
  `cut_in_use` (`latch`, `gate` when `thresholds_from` is none, `above`, `whole`, `ungated`). No engine change.
- **Tool:** `lamplight/tools/refusal-calibrate.py` measures with `"cut": "above"`.
- **Re-check on rebase:** ours only (0329, 0440, 0449, 0580).
- **Tests:** `lamplight/tests/refusal-dial.py`.

### 0580-refusal-latch-lean: the latch cut adds nothing while nothing is latched, beyond the leans it decides on
- **Why:** Models (handoffs #104): latch cost about 7% of writing speed on a 4090 even when it never tripped.
- **How:** `src/llama-adapter.{h,cpp}` `gate_apply(..., lstate)`, `gate_never` (threshold 1e30): lstate 0 returns `cur`
  untouched (a never place adds no node; a deciding place hands back only the lean), lstate 2 is 0329's gate with no mask
  and no lean handed back, lstate 1 is 0449's mask. `src/llama-graph.{h,cpp}`: `llm_graph_input_gate_latch::state_of`
  (0 none, 1 some, 2 all of the ubatch's tokens latched), kept in the input so `can_reuse` drops a graph of another
  state; the mask tensors are made only for state 1; `build_cvec` expands a counted-only lean into `gf`.
- **Upstream files:** `src/llama-adapter.{h,cpp}`, `src/llama-graph.{h,cpp}`.
- **Re-check on rebase:** the graph reuse check still asks every input's `can_reuse`; the reserve graph is built with no
  token latched (a mixed ubatch's few extra tensors are allocated when first needed).
- **Tests:** `lamplight/tests/refusal-dial.py`, `lamplight/tests/refusal-latch-speed.py`.

### 0449-refusal-gate-latch: the refusal dial decides once from the prompt, then the whole reply has the gate or none (off)
- **Why:** Models (handoffs #104): 0440's cuts did not stop refusals, but its thresholds told harmful from harmless prompts.
- **How, engine:** `src/llama-adapter.{h,cpp}`: `gate_latch`, `gate_latched` (seq ids), `gate_set_latch`,
  `gate_set_seq_latched`; `gate_apply` in latch mode: relu(c) times a per-token mask (thresholds only count). `gate_set`
  clears it. `src/llama-graph.{h,cpp}`: `llm_graph_input_gate_latch` (`gate_latch`, `gate_latch_out` for output-only rows,
  filled from the marked seqs; skips a tensor with no buffer), made once in `build_cvec`. `src/llama-context.{h,cpp}`:
  `set_adapter_cvec_gate_latch` (reserve), `set_adapter_cvec_gate_seq_latched` (input values only),
  `get_adapter_cvec_gate_first_open` (first open position from `from`, up to `seq_pos_max`). `include/llama.h`: the three.
- **How, server:** `tools/server/server-context.cpp`: `server_slot` `refusal_kv_mode/_trip/_place` (how the memory was
  read), `refusal_latched`, `refusal_trip_*`, `refusal_reread`, `refusal_answer_scan`; `prompt_save` refuses latched memory,
  `prompt_load` and `prompt_clear` reset the mode. `refusal_latch_begin` (after the cache/checkpoint n_past, before
  `pos_next`) caps reuse; `refusal_latch_check_prompts` (in `update_slots` after each decode, before the `n_cmpl` copy)
  drops and re-reads a tripped prompt; `refusal_latch_check_answer` (writing slots, before their batch); `refusal_mark`
  (target and MTP guesser). `set_refusal`: `cut` latch, `latch_in_answer`. Slot save/restore: `<file>.refusal`.
  `refusal_gate_end`: `latched`, `trip`. `server-task.{h,cpp}` `server_prompt_cache::replaced`.
- **Tool:** `lamplight/tools/refusal-calibrate.py --harmful` (places that separate, halfway thresholds, 1e30 elsewhere).
- **Upstream files:** `src/llama-adapter.{h,cpp}`, `src/llama-graph.{h,cpp}`, `src/llama-context.{h,cpp}`, `include/llama.h`,
  `tools/server/server-context.cpp`, `tools/server/server-task.{h,cpp}`.
- **Re-check on rebase:** the `n_past` block in `update_slots` (cache reuse, checkpoints) still ends before `pos_next`; the
  `n_cmpl` child copy still follows decode; `server_prompt_cache::load` still moves the found prompt in one place.
- **Tests:** `lamplight/tests/refusal-dial.py`, `lamplight/tests/refusal-dial-step.cpp`.

### 0440-refusal-gate-threshold: the refusal dial opens only above a threshold per place, and says when it opened (off)
- **Why:** Models (handoffs #104): 0329's gate moved every row with x.r > 0, so ordinary answers moved; a closed gate must be stock.
- **How, engine:** `src/llama-adapter.{h,cpp}`: `gate_thr` (per place) and `gate_whole`; `gate_apply` makes
  `relu(scale_bias(c, 1, -t))` (above) or `c * step(c - t)` (whole), nothing new when t = 0; `apply_to`/`gate_apply` hand
  the lean `c` back. `gate_set_thresholds`; `gate_set` resets t to 0. `src/llama-graph.{h,cpp}`: `build_cvec` marks `c` as
  an output and keeps it in `llm_graph_result::t_gate_c` (place, rows per token, output rows only).
  `src/llama-context.{h,cpp}`: after each ubatch's compute, `gate_count` reads every `c` back (async gets, one sync) and
  keeps per sequence and position which places opened, and per place the highest lean; `get_adapter_cvec_gate_stats`
  reads up to the sequence's last position (`seq_pos_max`), `reset_adapter_cvec_gate_stats`. `include/llama.h`:
  `llama_set_adapter_cvec_gate_thresholds`, `llama_get_adapter_cvec_gate_stats`, `llama_reset_adapter_cvec_gate_stats`.
- **How, server:** `tools/server/server-context.cpp` `set_refusal`: keys `thresholds` and `cut`, the file's
  `lamplight.refusal.thresholds` (`refusal_file_thresholds`, gguf); `refusal_apply` sends them to the target and MTP guesser
  contexts; `refusal_gate_begin` (prompt start), `refusal_gate_prompt_done` (first word), `refusal_gate_end`
  (`send_final_response`) fill `timings.refusal_gate` (`server-common.{h,cpp}` `server_slot_stats::refusal_gate`).
- **Tool:** `lamplight/tools/refusal-calibrate.py` (thresholds from harmless prompts, written into a copy of the file).
- **Upstream files:** `src/llama-adapter.{h,cpp}`, `src/llama-graph.{h,cpp}`, `src/llama-context.{h,cpp}`, `include/llama.h`,
  `tools/server/server-context.cpp`, `tools/server/server-common.{h,cpp}`.
- **Re-check on rebase:** `decode` still runs `extract_layer_inputs` after compute (the count goes right after it); the
  graph-reuse check still drops graphs on `sched_need_reserve`; `ggml_step` and `ggml_scale_bias` on CUDA and Vulkan.
- **Tests:** `lamplight/tests/refusal-dial.py`, `lamplight/tests/refusal-dial-step.cpp`.

### 0399-grad-outprod-q: OUT_PROD with quantized or F16 weights on CUDA and Vulkan
- **Where:** `ggml/src/ggml-cuda/out-prod.cu` (`ggml_cuda_out_prod_q`, called from `ggml_cuda_out_prod` when src0 is not F32); `ggml/src/ggml-cuda/ggml-cuda.cu` `supports_op` OUT_PROD (any src0 type with a to-F32 converter, whole rows). `ggml/src/ggml-vulkan/vulkan-shaders/out_prod_q.comp` (new: quantized A read in place, get_rows' pairing), `out_prod.comp` (`A_TYPE`), `vulkan-shaders-gen.cpp` (`out_prod_f16`; `out_prod_<type>` in the type loop after get_rows), `ggml-vulkan-types.h` (`pipeline_out_prod_f16`, `pipeline_out_prod_q[]`), `ggml-vulkan.cpp` (pipelines after `out_prod_f32`; `ggml_vk_out_prod_type_ok`, `ggml_vk_out_prod_q` before `ggml_vk_out_prod`, which routes there when src0 is not F32 or src1 not contiguous; `supports_op` OUT_PROD). `tests/test-backend-ops.cpp` (0399 OUT_PROD rows).
- **Words:** forward unchanged (OUT_PROD is only used by backward passes).
- **Re-check on rebase:** upstream's OUT_PROD on both backends (it may add quantized support), the push-constant layout `vk_op_binary_push_constants`, `dequant_funcs.glsl`.
- **Tests:** `test-backend-ops -o OUT_PROD` (`-b Vulkan0`, `GGML_VK_VISIBLE_DEVICES=0` for llvmpipe).

### 0390-ram-cache-keep-4g: the RAM cache keeps 4 GB free after the load again (LLAMA_MOE_RAM_CACHE_KEEP_MIB)
- **Where:** `src/llama-moe-cache.cpp` `rc_init`, 0376's keep block: default `keep` 4096 (0384 had 8192).
- **Words:** more experts in RAM; same bytes, same words.
- **Re-check on rebase:** ours only (0060, 0376, 0384, 0386).
- **Tests:** `lamplight/tests/moe-ram-cache.py` (0376 rows).

### 0389-lookahead-drive-skip: guesses on the drive alone are left to the drive tier (LLAMA_MOE_LOOKAHEAD_DRIVE_SKIP)
- **Where:** `src/llama-moe-cache.cpp` `la_prefetch` (the guess loop, before a victim slot is taken): `dr_on && la_on_drive(ln, e)` skips; `la_on_drive` (before `la_prefetch_all`) checks `dr_of` + `dr_resident` per matrix; `log_stats` "guessed ahead: N experts on the drive alone".
- **Words:** where experts sit only; same words.
- **Re-check on rebase:** ours only (0041, 0050, 0351).
- **Tests:** `lamplight/tests/moe-route-ahead.py` (0389 rows).

### 0387-guppi-ram-trim-live: mapped expert pages go back under the free line, any brain (LLAMA_GUPPI_RAM_TRIM)
- **Where:** `tools/server/server-guppi.{h,cpp}` `guppi_live::trim_live` / `trim_live_ms` (`init_from_env`), the RAM part of `guppi_live::tick` (after 0386's RAM cache, before `LLAMA_GUPPI_RAM`'s pins); `tools/server/server-context.cpp` `guppi_tick` (`out.trim` -> `llama_model_trim_ram`; nothing asked turns it off), `guppi_start`.
- **Words:** pages come back from the file; same words.
- **Re-check on rebase:** ours only (0287, 0386).
- **Tests:** `lamplight/tests/guppi.py` (0387 rows).

### 0386-guppi-ram-cache-live: the RAM cache gives RAM back and takes it again while running (LLAMA_GUPPI_RAM_CACHE_LIVE)
- **Where:** `src/llama-moe-cache.cpp` RAM cache block (0060): `rc_chunk` / `rc_chunks` (each piece owns its pinned buffer or plain memory), `rc_add_chunk` (used by `rc_init` and `rc_grow`), `rc_shrink` (coldest pieces by mean LRU place; their entries leave the LRU and `slot_of`), `rc_grow` (the size class furthest under its share); `llama_moe_cache::ram_cache_resize` (synchronizes every card, `ia_wait`). `src/llama-context.cpp` `llama_moe_ram_cache_resize` (drains 0067's stream ahead first), `include/llama.h` `llama_ram_cache_live`. `tools/server/server-guppi.{h,cpp}` `guppi_live::rc_*`, the RAM part of `guppi_live::tick` (before 0287's pins); `tools/server/server-context.cpp` `guppi_tick` (reads and applies `rc_mib`), `guppi_start`, `guppi_json` live `ram_cache_mib` / `ram_cache_max_mib`.
- **Words:** fewer or more experts in RAM; the same bytes go up; same words.
- **Re-check on rebase:** ours only (0060, 0287, 0376, 0384).
- **Tests:** `lamplight/tests/guppi.py` (0386 rows), `moe-ram-cache.py`, `moe-drive.py`, `moe-cache-lfru.py`.

### 0384-ram-cache-keep-8g: the RAM cache keeps 8 GB free after the load (LLAMA_MOE_RAM_CACHE_KEEP_MIB)
- **Where:** `src/llama-moe-cache.cpp` `rc_init`, 0376's keep block: default `keep` 8192.
- **Words:** fewer experts in the RAM cache, more read from the drive; same bytes, same words.
- **Re-check on rebase:** ours only (0060, 0376).
- **Tests:** `lamplight/tests/moe-ram-cache.py` (0376 rows).

### 0382-moe-drive-layer-copy: long reads' layer copies read from the drive tier, not the map (LLAMA_MOE_DRIVE_LAYER_COPY)
- **Where:** `src/llama-context.cpp` `sched_copy_experts`: the `upload` lambda's map runs go through `from_map` (whole experts to `llama_moe_cache::drive_copy`, the rest from the map), and `drive_copy_flush` after the layer's runs. `src/llama-moe-cache.cpp` impl `dr_copy` / `dr_copy_flush` (after `dr_work`, the drive tier block): `dr_want` per expert, map runs sent at once, drive runs queued in `dr_lc_jobs` and sent by `dr_upload`; stats line "layer copies read" after the drive tier line in `log_stats`. `src/llama-moe-cache.h`: `drive_copy`, `drive_copy_flush`.
- **Words:** same bytes in the same places; same words.
- **Re-check on rebase:** upstream's `sched_copy_experts` (the expert copy callback; #32807/#32809 per-pass copies).
- **Tests:** `lamplight/tests/moe-drive.py` (0382 rows, `GGML_RPC_TEST_OFFLOAD=1`).

### 0381-guppi-static-exps-far: no expert layers kept on the card when RAM is far short (LLAMA_GUPPI_STATIC_EXPS_DRIVE)
- **Where:** `tools/server/server-guppi.cpp` `guppi_plan_load`, 0341's "experts stay home" block: after `cap_mib` (half the card), `want_mib > cap_mib` sets `want_mib = 0` with a note, before `LLAMA_GUPPI_STATIC_EXPS_MIB` is applied. The drive tier (0350/0363, `LLAMA_MOE_DRIVE` further down) then turns on as before.
- **Words:** placement only; same words.
- **Re-check on rebase:** ours only (0341, 0350, 0363).
- **Tests:** `lamplight/tests/guppi.py` (0381 row in the 0341 block).

### 0380-vk-pinned-not-spill: Vulkan's pinned host memory isn't counted as a spill
- **Where:** `ggml/src/ggml-vulkan/ggml-vulkan.cpp` `ggml_backend_vk_host_bytes` (0373's proc): adds every `vk_instance.host_allocations` entry (made by `ggml_vk_host_malloc` in `ggml-vulkan-buffers.cpp`) to the upload ring bytes. Read by `src/llama-live-guard.cpp` `shared_use_mib`.
- **Words:** no change to what is computed; same words.
- **Re-check on rebase:** upstream's `vk_instance.host_allocations` (multi-device host imports landed there).
- **Tests:** `lamplight/tests/vk-upload-ring.py` (software Vulkan; the Windows count needs a card).

### 0378-guppi-pinned-cuda: pinned load on by default again, not on Vulkan (LLAMA_GUPPI_PINNED)
- **Where:** `tools/server/server-guppi.cpp` `guppi_plan_load`, the 0371/0374 block: `pin_want` = `LLAMA_GUPPI_PINNED=1`, or the key unset and no Vulkan device (`vk_dev`); then load mode none, the in-graph lookup (0366) and 0377's stream follow as before.
- **Words:** same words as the memory map (npc vk-ra6, md5).
- **Re-check on rebase:** ours only (0371, 0374, 0377).
- **Tests:** `lamplight/tests/guppi.py` (0378 row; 0371/0374 rows use `LLAMA_GUPPI_PINNED=0` for the mapped side).

### 0377-guppi-pinned-stream: a pinned load reads the experts past the file cache (LLAMA_GUPPI_PINNED_STREAM)
- **Where:** `tools/server/server-guppi.cpp` `guppi_plan_load`, right after 0371/0374's in-graph block: with `p.load_mode == LLAMA_LOAD_MODE_NONE` on the card, sets `LLAMA_LOAD_STREAM=1` (read live since 0374 by `src/llama-load-stream.cpp` `llama_load_stream_on`; used in `src/llama-model-loader.cpp` `load_all_data` `stream_read`, unbuffered reads of RAM tensors of 8 MiB or more when mmap is off).
- **Words:** same bytes into the same buffers; same words.
- **Re-check on rebase:** ours only (0200, 0371, 0374).
- **Tests:** `lamplight/tests/guppi.py` (0377 row; the 0371 pinned serve row now loads with the stream and still matches the mapped words).

### 0379-mem-watch: RAM report lines while answering (LLAMA_LOAD_MEM_REPORT=1)
- **Where:** `src/llama-load-stream.cpp` `llama_load_mem_watch` (declared in `llama-load-stream.h`); called from `src/llama-context.cpp` `llama_context::decode` right after `process_ubatch`.
- **Words:** reads counters only; same words.
- **Re-check on rebase:** the decode loop around `process_ubatch`.
- **Tests:** `lamplight/tests/load-stream.py` (RAM watch rows).

### 0376-ram-cache-fit: the drive tier's RAM cache fits the RAM free after the load; the memory report shows in the server log
- **Where:** `src/llama-moe-cache.cpp` `rc_init` (after `want`: `rf_avail_mib()` against `LLAMA_MOE_RAM_CACHE_KEEP_MIB`; test key `LLAMA_MOE_RAM_CACHE_TEST_AVAIL_MIB`; `llama_load_mem_report("RAM cache made")` once on). `src/llama-load-stream.cpp` `llama_load_mem_report` (warnings when `LLAMA_LOAD_MEM_REPORT` is set by name).
- **Words:** a smaller RAM cache only moves where misses are read from; same words.
- **Re-check on rebase:** ours only.
- **Tests:** `lamplight/tests/moe-ram-cache.py` (shrink and none-free rows), `lamplight/tests/load-stream.py`.

### 0375-moe-in-graph-striped: the in-graph fill copies by both strides; the host takes the card's state before lending
- **Where:** `src/llama-moe-cache.cpp` `ig_build_fill` (third int64 param: `w->nb[2]`); `bw_clear_group`, `bw_rewarm` and `upload_slots` start with `ig_host()`. `ggml/src/ggml-cuda/moe-plan.cu` `moe_fill_kernel` (`row_size` host, `slot_size` bank), `moe_fill_host`, `ggml_cuda_moe_fill_supported` (no contiguous bank needed; expert = `nb[1]*ne[1]`). `ggml/src/ggml-vulkan/ggml-vulkan.cpp` `ggml_vk_moe_fill_host`, the fill's supports check and `ggml_vk_moe_fill` (binding ends at the last slot's expert); `vulkan-shaders/moe_fill.comp` and `ggml-vulkan-push-constants.h` (`slot_words`). `ggml/src/ggml-cpu/ops.cpp` `ggml_cpu_moe_fill_supported`, the fill in `ggml_compute_forward_internal`. Layout note in `ggml/src/ggml-moe-plan.h`.
- **Words:** the plan's experts land in their slots; same words as the host plan.
- **Re-check on rebase:** ours only (0051 `bw_stripe` sets the bank and view strides).
- **Tests:** `lamplight/tests/moe-in-graph.py` (server row: write, long read, write with `LLAMA_MOE_CACHE_BORROW=1`).

### 0374-guppi-pinned-off: 0371's pinned load opt-in; 0200's keys read live
- **Where:** `tools/server/server-guppi.cpp` `guppi_plan_load`, 0371 block: `LLAMA_GUPPI_PINNED == "1"`. `src/llama-load-stream.cpp` `llama_load_stream_on`, `llama_load_mem_report_on` (no static).
- **Words:** unchanged.
- **Re-check on rebase:** ours only.
- **Tests:** `lamplight/tests/guppi.py` (0371/0374 rows), `lamplight/tests/load-stream.py`.

### 0372-guppi-load-stream: the drive tier brings the load stream with it (LLAMA_GUPPI_LOAD_STREAM)
- **Where:** `tools/server/server-guppi.cpp` `guppi_plan_load`, `!ram_fits` branch, right after 0363 sets `LLAMA_MOE_DRIVE=1`: `LLAMA_LOAD_STREAM=1` (read by `src/llama-load-stream.cpp` `llama_load_stream_on`, used in `src/llama-model-loader.cpp` `load_all_data`).
- **Words:** same bytes into the same buffers; same words.
- **Re-check on rebase:** ours only (0200, 0350, 0363).
- **Tests:** `lamplight/tests/guppi.py` (0372 rows).

### 0371-guppi-in-graph: GUPPI loads the experts pinned and plans the cache inside the graph (LLAMA_GUPPI_PINNED, LLAMA_GUPPI_IN_GRAPH)
- **Where:** `tools/server/server-guppi.cpp` `guppi_plan_load`, experts-in-RAM branch right after the REGISTER_RAM / PINNED_UPLOAD loop: `p.load_mode = LLAMA_LOAD_MODE_NONE` (only from AUTO) when `ram_fits` and REGISTER_RAM is not on (always on Vulkan), then `LLAMA_MOE_CACHE_IN_GRAPH=1` with load mode none and no processor share. Fill widths: `CUDA_MOE_FILL_BLOCKS` (`ggml/src/ggml-cuda/moe-plan.cu`), `VK_MOE_FILL_GROUPS` (`ggml-vulkan.cpp`). `ggml/src/ggml-rpc/ggml-rpc.cpp` `rpc_supports_op_local` and `rpc_server::supports_op`: no `GGML_OP_CUSTOM`.
- **Words:** placement only; same words.
- **Re-check on rebase:** `common_params::load_mode` and `LLAMA_LOAD_MODE_*` (upstream's `-lm`); upstream's RPC may learn to carry internal ops (then keep ours refused: the fill holds a host address).
- **Tests:** `lamplight/tests/guppi.py` (0371 rows); card rows l1, v1 in `lamplight/bench/nemochonk`.

### 0366-moe-cache-in-graph: the card plans the expert cache and copies its misses inside the graph (LLAMA_MOE_CACHE_IN_GRAPH=1)
- **Where (ggml):** `ggml/include/ggml.h` `GGML_INTERNAL_OP_PARAMS`; `ggml/src/ggml-impl.h` `ggml_internal_op_id`; `ggml/src/ggml.c` `ggml_op_desc` (the op's id). `ggml/src/ggml-moe-plan.h`: the state layout and the plan (`ggml_moe_plan_run`, host and CUDA). CPU: `ggml/src/ggml-cpu/ops.cpp` `ggml_compute_forward_internal`, `ggml_cpu_internal_op_supported` (from `ggml_compute_forward_custom` and `ggml-cpu.cpp` supports_op). CUDA: `ggml/src/ggml-cuda/moe-plan.cu/.cuh` (`moe_plan_kernel`: parallel CRF, one-thread hit moves, warp victim search, its own copy of `ggml_moe_plan_run`'s choices; `moe_fill_kernel` from upstream's `cache_fill`, `GGML_CUDA_MOE_FILL_BLOCKS`); `ggml-cuda.cu` `GGML_OP_CUSTOM` in `ggml_cuda_compute_forward` and supports_op. Vulkan: `vulkan-shaders/moe_plan.comp` (32 invocations, 8 search the lists), `moe_fill.comp` (`GGML_VK_MOE_FILL_GROUPS`), `vulkan-shaders-gen.cpp`, `ggml-vulkan-types.h` `pipeline_moe_plan/fill`, `ggml-vulkan-push-constants.h`, `ggml-vulkan.cpp` `ggml_vk_internal_op_supported`, `ggml_vk_moe_plan`, `ggml_vk_moe_fill` (full barriers around both: they write state and banks the graph does not see; a bank past `maxStorageBufferRange` is filled in parts, push constants `slot_lo/slot_hi`, `GGML_VK_MOE_FILL_PART_SLOTS` test key), `GGML_OP_CUSTOM` in `ggml_vk_build_graph` and supports_op.
- **Where (llama):** `src/llama-moe-cache.cpp` impl `ig_*` block before `copy()`: `ig_init` (end of the constructor; the NOT USED reasons), `ig_build_plan`, `ig_build_fill`, `in_graph_wanted`, `in_graph_lookup`, `ig_upload`/`ig_download` (state <-> `moe_cache_lru`), `ig_host` (called by `copy()` after a slot-map hit, `copy_experts`, `lend`, `restore`, `restore_behind`, `begin/end_read_layout`), `in_graph_sync` (ends a long read's zone with `ip_end` first, asserts no 0048 slot is lent, runs 0056's `bw_rewarm` before the upload), `log_stats` line. `moe_cache_lru::class_of` uses `ilogb`. `src/llama-graph.cpp` `llm_graph_input_moe_cache` and the in-graph branch of `build_moe_cache_slots`; `src/llama-graph.h` `moe_in_graph_input`; `src/llama-context.cpp` destructor `in_graph_flush`.
- **Words:** placement only; same words, and the cache's totals match the host plan's.
- **Re-check on rebase:** upstream has its own internal ops (`ggml_internal_*`, `internal-ops.cu`) and its own cache with an in-graph lookup: keep `ggml_internal_op_id`/`GGML_INTERNAL_OP_PARAMS` as upstream's, and our op ids (`lamplight_moe_*`) apart from theirs.
- **Tests:** `lamplight/tests/moe-in-graph.py` (Vulkan); card rows `i1`-`i4`, `iv`, `iw` in `lamplight/bench/nemochonk`.

### 0365-route-ahead-after-long-read: no route-ahead slots while a long read's zone is out
- **Where:** `src/llama-moe-cache.cpp` `get_route_ahead_map` and `ra_copy`: `ip_active` joins `lent || filling || reading`.
- **Words:** placement only; same words.
- **Re-check on rebase:** ours only (0071 `ip_begin`/`ip_end`, 0351).
- **Tests:** `lamplight/tests/moe-route-ahead.py` (0365 row).

### 0476-guppi-vk-whole-spare: on Vulkan, a whole-card plan keeps room for the driver's share (on with GUPPI)
- **Where:** `tools/server/server-guppi.cpp` `guppi_plan_load`: `vk_whole_spare` and `minus_spare` before the "all on the card" block; `fits_all` checks with the spare taken off; right after that block (`!experts_home`) the spare goes onto `margin` and `avail`, with a note. Key `LLAMA_GUPPI_VK_WHOLE_SPARE_MIB` (512, 0 off); a hand-set `LLAMA_GUPPI_MARGIN_MIB` wins.
- **Words:** placement and chat size only; same words.
- **Re-check on rebase:** with the experts in RAM, 0383/0392's fill spare holds the driver's share instead (unchanged).
- **Tests:** `lamplight/tests/guppi.py` (0476 rows).

### 0478-guesser-room: the plan counts the guesser's hidden rows and draft head (on)
- **Where:** `src/llama-context.cpp` `memory_breakdown` (`buf_h_nextn_dev`, and for an MTP context the draft head and, in a measuring load, the rows to come); `src/llama-model.{h,cpp}` `can_output_sign` (split from `make_output_sign`), `output_sign_size`. Readers: `guppi_add_guesser` and `guppi_card_check` in `tools/server/server-guppi.cpp`, the fit in `common/fit.cpp`.
- **Relies on:** `h_nextn_dev_alloc`'s size (`n_embd_out` x (`n_batch` + `n_seq_max`), F32) and `common_speculative`'s rule for rows on the card: one trained head with its own chat memory (not Gemma 4's assistant, not several heads).
- **Words:** on CUDA they differ from before the change (another cache size) and repeat; the same on Vulkan (card run, Dec 23). Only the expert cache or the chat gets smaller.
- **Re-check on rebase:** any new buffer an MTP guesser makes on the card must be counted here.
- **Tests:** `lamplight/tests/guppi-mtp.py` (the wide-vocabulary rows).

### 0477-rollback-slots: chats that share a step can always take their guesses back (on)
- **Where:** `src/llama-memory-recurrent.{h,cpp}` `prepare`'s `rs_lost` (compares each sequence's `rs_max` after its own ubatch with later ones); the two passes (`alone`) of `init_batch` in `llama-memory-recurrent.cpp`, `llama-memory-hybrid.cpp`, `llama-memory-hybrid-iswa.cpp` and `llama-memory-hybrid-idx.cpp`, the second with `split_equal`'s `n_multi_max = 1` (0411).
- **Relies on:** `find_slot` moving a cell only when a ubatch holds several sequence sets, and setting `rs_max = 0` on the cell it moves out. With `LLAMA_RS_REPLAY=1` a brain that keeps its last tokens pending (0130) loses nothing and is not split again.
- **Words:** same odds as each chat run alone, up to rounding.
- **Re-check on rebase:** drop it if upstream copies the snapshots with the cell or splits around it; any new hybrid memory with its own `init_batch` needs the second pass.
- **Tests:** `lamplight/tests/rollback-slots.py` with `rollback-slots-step.cpp`.

### 0469-gemma4-prune-mask-pos: Gemma 4 keeps every row when the attention mask is positions (on)
- **Where:** `src/models/gemma4.cpp` graph, right after `prune_shared` is worked out: `prune_shared = false` when `inp_attn_full.self_attn_mask(_swa).raw` is the 0026 positions list (I32), with one log line. The pruning is upstream's (rows before the first KV-shared layer, one chat only); it calls `ggml_get_rows` on the mask tables.
- **Words:** same words (the pruned rows were never read for outputs).
- **Re-check on rebase:** upstream's TODO there (an `out` mask built in `set_input`) would remove the get_rows on the mask; any other arch that takes rows of `self_attn_mask.raw` needs the same.
- **Tests:** `lamplight/tests/gemma4-prune-mask-pos.sh <bin> <gemma-4 gguf>`.

### 0479-table-window-maps: the word-table window stays one mapping (on with 0030)
- **Where:** `src/llama-table-window.cpp` `reserve()` (mmap `PROT_READ|PROT_WRITE`, `MAP_NORESERVE`), `commit()` (nothing to do on Linux), `decommit()` (`MADV_DONTNEED` only), and the commit error in `llama_table_window_ensure` (prints `strerror(errno)`).
- **Why:** one `mprotect` per scattered page made two kernel maps each; past `vm.max_map_count` the window could not take a page (ENOMEM) and `llama_prefetch_rows` aborted (Bob #89, A40, Qwen 4 GSQ, Dec 23).
- **Safety:** a page given back now reads zeros instead of faulting; `last_use` still marks it gone and every gather reads its pages first (0030's rule). Windows keeps VirtualAlloc commit/decommit.
- **Words:** same words.
- **Re-check on rebase:** none upstream (our own file).
- **Tests:** `lamplight/tests/table-window-maps.sh <checkout, built with tests> [work]` (strace: a tiny window that keeps giving pages back makes no mprotect calls of its own, and the same words; the old code made 207 more on the tiny brain); `lamplight/tests/table-window.py` for the words. Shown by hand (not in the test, the limit is machine-wide): one mprotect per scattered page fails with ENOMEM after max_map_count/2 pages.

### 0364-nemochonk-no-mask-pos: Mistral 5 Nano keeps the mask table (0026 off for it)
- **Where:** `src/llama-context.cpp` constructor, right after `LLAMA_KQ_MASK_POS` is read: `kq_mask_pos = false` for `LLM_ARCH_NEMOCHONK` and `LLM_ARCH_KIMI_K31` (same indexer read in `src/models/kimi-k31.cpp`). Reader: `src/models/nemochonk.cpp` `build_indexer_mask` (`attn->self_attn_mask.raw` into `ggml_lightning_indexer` and `build_top_k_mask`).
- **Words:** same words (the table and the positions give the same mask).
- **Re-check on rebase:** any other arch whose graph reads `self_attn_mask.raw` needs the same.
- **Tests:** `lamplight/tests/moe-route-ahead.py` (0364 row).

### 0363-guppi-drive-default: drive tier on by default when the experts don't fit RAM (LLAMA_GUPPI_DRIVE=0 off)
- **Where:** `tools/server/server-guppi.cpp` `guppi_plan_load`, `!ram_fits` branch: the 0350 block's condition is now `LLAMA_GUPPI_DRIVE != "0"`.
- **Words:** placement only; same words.
- **Re-check on rebase:** ours only.
- **Tests:** `lamplight/tests/guppi.py` (0350/0363 row).

### 0362-guppi-threads: processor threads capped when the experts run on the card (on with GUPPI, LLAMA_GUPPI_THREADS)
- **Where:** `tools/server/server-guppi.cpp` `guppi_plan_load`, experts-in-RAM branch after the REGISTER_RAM / PINNED_UPLOAD loop: `p.cpuparams`, `cpuparams_batch`, `speculative.draft.cpuparams(_batch)` `n_threads` = cap when equal to `common_cpu_get_num_math()` and above it, only with `on_card` and `moe_cache_cpu_share <= 0`.
- **Words:** thread count only; same words.
- **Re-check on rebase:** `postprocess_cpu_params` (`common/arg.cpp`) still fills the default before `guppi_plan_load`.
- **Tests:** `lamplight/tests/guppi.py` (0362 row).

### 0391-stockrace-bench: Lamplight against stock llama.cpp on the main brain (no engine change)
- **Where:** `lamplight/bench/stockrace/` (`pod-bench.sh`, `load.py`, `summarize.py`, `CONTEXT.md`, `README.md`), run by the stand-in's `lamplight/bench/standin/pod-bench.sh` `kit:<name>` case. Builds Lamplight and stock llama.cpp (CUDA, Vulkan) on the pod; rows Lc Sc Lv Sv Tc Tv Hc Hv by default, N4c N5c N5v (MTP draft length 4 / 5 through `LLAMA_GUPPI_MTP_RAM_NMAX`) and M1c M2c M3c M1v M3v (8 slots, `slots.py`, 0411) by name only.
- **Words:** no engine change. The kit compares each row's words with the Lamplight row of its backend (reported only: stock's sampling and step sizes may differ).
- **Re-check on rebase:** none (bench only). Move `UP_REF` to the newest stock tag when racing again; check stock's `--spec-type draft-mtp` and `--spec-draft-n-max` names.
- **Tests:** the kit is the test (a rented card).

### 0356-nemochonk-bench: Mistral 5 Nano bench kit (no engine change)
- **Where:** `lamplight/bench/nemochonk/` (`pod-bench.sh`, `summarize.py`, `CONTEXT.md`, `README.md`), run by the stand-in's `lamplight/bench/standin/pod-bench.sh` `kit:<name>` case. Builds Lamplight, stock llama.cpp and chonk.cpp on the pod; rows l1 c1 l2 u1 r1 r2 c2 u2 v1 v2 x2.
- **Words:** no engine change. The kit checks that Lamplight's MTP and route-ahead rows give plain's words.
- **Re-check on rebase:** none (bench only). Re-check chonk.cpp's `scripts/build_linux_cuda.sh` flags and its 16 GB command when it moves.
- **Tests:** the kit is the test (a rented card).

### 0351-moe-route-ahead: experts picked before the mixer go up while it runs (off, LLAMA_MOE_ROUTE_AHEAD=1)
- **Where:** `src/llama-moe-cache.cpp`: `layer::ra_map` (host I32 [1, n_expert], SPLIT flag, in `ctx_host`, counted in `n_tensors_host`), `ra_on`/`ra_of`/stats, init next to 0041's (`LLAMA_MOE_ROUTE_AHEAD`, `_INLINE` for tests; NOT USED with cpu share > 0 or `LLAMA_MOE_LOOKAHEAD`), `get_route_ahead_map`, `ra_copy` (reads the early picks, `la_prefetch_all(il, {il})` with `la_k`/`la_max` set to the batch's picks), `copy()` dispatches `ra_of` first; log `routed ahead: N lookups, M experts uploaded behind the mixer`. `src/llama-moe-cache.h` (`get_route_ahead_map`). `src/models/nemochonk.cpp` `build_route_ahead` (router logits on the shortcut input, sigmoid unless the bias is on logits, + bias, `argsort_top_k`, `get_rows` of the map on the cache's backend, expanded before the mixer), called in `build_trunk`. `tools/server/server-guppi.cpp`: `LLAMA_GUPPI_ROUTE_AHEAD=1` sets it for nemochonk with experts in RAM.
- **Words:** placement only (layer's own lookup waits on the event, `la_wait`); same words.
- **Re-check on rebase:** ours only; 0041's `la_*` side stream; the nemochonk graph's layer order.
- **Tests:** `lamplight/tests/moe-route-ahead.py`.

### 0350-guppi-drive: drive tier for a brain bigger than RAM plus card (off, LLAMA_GUPPI_DRIVE=1)
- **Where:** `tools/server/server-guppi.cpp` `guppi_plan_load`, in the `!ram_fits` branch after the "don't fit free RAM" warning: sets `LLAMA_MOE_DRIVE=1` and `LLAMA_MOE_RAM_CACHE_MIB` (free RAM less RAM_FREE less 2048) unless hand-set.
- **Words:** placement only; same words.
- **Re-check on rebase:** ours only.
- **Tests:** `lamplight/tests/guppi.py` (0350 row in the 0341 block).

### 0349-nemochonk: Mistral 5 Nano / Flash (upstream #35028, #35052, #35206)
- **Where:** `src/models/nemochonk.cpp` (new: hparams, tensors, trunk with 3-stream wide residual, GDP mixer via `build_recurrent_attn` with 3 Householder steps padded to a square state, MQA with the indexer's top-k mask, MoE with latent down/up and shortcut read, MTP graph); `src/models/models.h` (`llama_model_nemochonk`); `src/llama-model.cpp` (`llama_model_mapping`, `create_memory`: `needs_mem_idx` and the qwen4exp filter list include `LLM_ARCH_NEMOCHONK`, `filter_idx = filter_attn`; rope type none); `src/llama-arch.{h,cpp}` (arch, `router_bias_space`, `ssm.decay_min`, `hc_head_read`, `hc_moe_read`; hybrid, rs-rollback, no-save lists); `src/llama-hparams.{h,cpp}` (`ssm_householder_count`, `relu_clamp`, `router_bias_on_logits`, `ssm_decay_min`); `src/llama-graph.{h,cpp}` (`build_relu_clamp` in `build_ffn` / `build_moe_ffn` RELU_SQR, router bias on logits, `build_attn(... , mask)` on the KV overload: `kq_mask = mask ? mask : raw`, Progressive Memory's `tiers_can` needs `mask == nullptr`; `llm_graph_input_rs::n_rep_stride`); `src/llama-context.cpp` (`auto_fkvr` off for nemochonk; `rs_replay` list); `src/llama-memory-recurrent.cpp` (pending k/v/gb rows times the Householder steps); `src/models/delta-net-base.cpp` (`build_recurrent_attn_replay` n_steps); converter `conversion/nemochonk.py`, `conversion/{mistral,pixtral}.py`, `convert_hf_to_gguf.py`, `gguf-py/gguf/{constants,gguf_writer,tensor_mapping}.py`; `models/templates/mistralai-NemoChonk.jinja`; `tools/mtmd/mtmd-{image,impl,model}*` (vision preprocessing); `tests/test-llama-archs.cpp`, `tests/test-mtmd-impl.cpp`.
- **Words:** a new brain; nothing else changes. The `relu_clamp` and router-bias hooks are 0 / off for every other brain.
- **Re-check on rebase:** drop the port when the base reaches upstream `67c5ad3dd`; keep Lamplight's `build_attn` mask handling (0039 tiers) and the `create_memory` list.
- **Tests:** `test-llama-archs -a nemochonk` (CPU, Vulkan on llvmpipe: OK).
### 0361-guppi-mmproj-ram: a dense brain that can't fit beside the picture reader sends it to RAM (Dec 20, Glimmer 1.5 card run)
- **Where:** `tools/server/server-guppi.cpp` `guppi_plan_load`, right after the first `measure_line()`: dense brain (`b.exps_bytes == 0`), reader on the card (`mm_mib > 0`), and the sharpest-to-smallest layout's last (q8_0) at `na` (4096) not fitting `avail` -> `p.mmproj_use_gpu = false`, `p.mmproj_device = nullptr`, `mm_on_card` cleared, `measure_line()` again; `mm_moved`; plan JSON `mmproj_ram`.
- **Keys:** `LLAMA_GUPPI_MMPROJ_RAM=0` (never move it).
- **Words:** placement only; same words.
- **Re-check on rebase:** `server-context.cpp` still loads the reader with `params_base.mmproj_use_gpu` after `guppi_plan_load` (the plan writes the same `common_params`).
- **Tests:** `lamplight/tests/guppi.py` (0361 block, tiny dense brain `make_dense`); card run rows `lt-glimmer-*` and `lt-glimmer-small-*` in `bench/standin/pod-bench.sh`.

### 0353-guppi-mmproj: GUPPI leaves the picture reader its room (owner, Dec 20, for Muse Glimmer 1.5)
- **Where:** `tools/server/server-guppi.cpp` `guppi_plan_load`, after the Vulkan margin block: `mm_on_card` (card name -> bytes from `mtmd_get_memory_usage` with the server's own `mtmd_context_params`: `use_gpu`, `mmproj_device`, `flash_attn_type`, image token limits, `mtmd_batch_max_tokens`), `mm_mib`; `measure_line` takes it off each card's `avail` (by `guppi_measure::name`); `LLAMA_MOE_CACHE_FILL_SPARE_MIB` adds `mm_mib`; plan JSON `mmproj_mib`. Links `mtmd` (the server target already does).
- **Keys:** `LLAMA_GUPPI_MMPROJ=0` (old way), `LLAMA_GUPPI_TEST_MMPROJ_MIB` (tests).
- **Words:** placement and sizes only; same words.
- **Re-check on rebase:** `server-context.cpp` `load_model` still adds the reader to `fit_params_target` after GUPPI sets it to the margin (both then say the same room); `mtmd_get_memory_usage`'s signature.
- **Tests:** `lamplight/tests/guppi.py` (0353 block).

### 0352-muse-glimmer-15: Muse Glimmer 1.5 pictures and video (owner, Dec 20; llama.cpp #35153, #35170, #35195)
- **Upstream files:** `tools/mtmd/models/muse-glimmer.cpp`, `tools/mtmd/models/models.h`, `tools/mtmd/mtmd-impl.h` (`PROJECTOR_TYPE_MUSE_GLIMMER_1_5`), `mtmd-model.{h,cpp}`, `mtmd-graph.cpp`, `mtmd-subcontext.cpp`, `mtmd-image.{h,cpp}`, `mtmd.{h,cpp}`, `mtmd-helper.cpp`, `conversion/muse_glimmer.py`, `gguf-py/gguf/constants.py`, `tests/test-mtmd-impl.cpp`.
- **Hooks:**
  - Graph `mtmd_graph_muse_glimmer::build`: `swap_pos_wh` only for 1.0; `patch_embeddings_1` present -> `build_inp_temporal_merge` (exact two-frame kernel), else a frame pair is averaged into the one folded slab, else `build_inp`; after `inv_perm` a `pf` x `pf` `ggml_pool_2d` average for video (`hparams.video_pool_factor`, 2 on 1.5); `build_mm` override sets `GGML_PREC_BF16` accumulation.
  - `mtmd_model_loader` hparams: `video_pool_factor` (2), `video_max_frame_tokens` (256), `video_max_frames` (600) for 1.5; 1.0 keeps 1, 144, 96. `n_output_tokens{,_x,_y}` take `is_video` (defaults false; Lamplight callers unchanged).
  - `mtmd_subcontext::get_dummy_batch`: 1.5 warms up with a frame pair. `encode`: `muse_glimmer_ds_perm` over the pooled grid.
  - `mtmd_image_preprocessor_muse_glimmer::preprocess_video_frame`, `get_video_max_frames`.
  - `mtmd.cpp`: `vid_beg`/`vid_end` = `<|vid_start|>`/`<|vid_end|>`; no `<|image_start|>`/`<|image_end|>` around Glimmer video pairs; `mtmd_video_config_init` Glimmer branch (frame count); `mtmd_get_video_config` picks `MTMD_VIDEO_TEMPLATE_MUSE_GLIMMER` (`mtmd.h`).
  - `mtmd-helper.cpp` `mtmd_helper_video_seq`: `ts_per_n_frames` 2 for Glimmer, float32 linspace frame picks, `Time: X.Xs` / `<|vid_frame_separator|>` stamps; `probe` (our ffmpeg path, hand-placed): n_frames from duration x fps when the container leaves it out.
  - Converter `MuseGlimmerVisionModel`: `use_ij_pos_encoding` picks the 1.5 type (`video_compression_ratio` must be 4); the pt=2 kernel is written as two slabs.
- **Words:** new brain support; 1.0 pictures run the same sums (both slabs added for a still picture).
- **Re-check on rebase:** drop the patch once BASE has #35153, #35170 and #35195; keep only the `probe` fallback if the ffmpeg helper survives.
- **Tests:** stand-in rows `lt-glimmer-cuda`, `lt-glimmer-vk` (`lamplight/tests/muse-glimmer-15-real.py`, the real 1.5 on a card held to 16 GB, GUPPI on); `lamplight/tests/muse-glimmer-15.py <checkout> [work]` (tiny made-up 1.5 through the converter and `llama-mtmd-cli`; `test-mtmd-impl`); `lamplight/tests/trainable-roundtrip.py MuseGlimmerForConditionalGeneration@1.5`.

### 0360-standin-cards: a stand-in request picks its cards (Standin-Card, no engine change)
- **Where:** `lamplight/bench/standin/dispatch.mjs`: `CARD_ALIAS`, `CPU_FLAVORS`, `cardName`, `expandCards` (after `IMAGE`); requests are expanded where `standin-queue/requests` is read (`.flatMap(expandCards)`); `fitsNpc` refuses card requests; the twin hold skips card siblings; `job`'s `capMin` skips `HARD_MIN`; `rent` takes `req.cards` (and `cpu:` bodies). `.github/workflows/standin.yml`: `Standin-Card` line, `card` input, `card` in the request JSON.
- **Re-check on rebase:** nothing upstream; RunPod's v2 pod body (`gpu` or `cpu: {id, vcpuCount}`).
- **Tests:** `node lamplight/tests/standin-cards.mjs <checkout>`.

### 0453-standin-life: a chosen-card pod with its own cap lives by its real price (no engine change)
- **Where:** `lamplight/bench/standin/dispatch.mjs`: `MAX_CAP`, `DISK_H`, `MIN_MS`, `lifeFor` (after `DEFAULT_CAP`); `priceOf` (GraphQL `gpuTypes`, before `branchDir`); `job`: `byPrice` (= `req.cards` and an own cap), cap cut to `MAX_CAP` (floor check unchanged); `rent`: listed price per card and cloud before each POST (skip over `maxp`, `env.CAP_MIN`), `life` after the rental (real price, capped by what the pod was told), the 1.25x price guard, the loop's cost-cap stop.
- **Re-check:** RunPod's GraphQL `gpuTypes { securePrice communityPrice }` and the v2 pod answer's `cost.perHour`.
- **Tests:** `node lamplight/tests/standin-life.mjs <checkout>`; `node lamplight/tests/standin-cards.mjs <checkout>`.

### 0481-old-paths: test tools and the stockrace kit find the code root after 0452 (no engine change)
- **Where:** `lamplight/tests/{act-experts,moe-lora-share,replay-long}.py` (SRC to `llama.cpp/` when it holds CMakeLists.txt), `lamplight/tests/qwen4-prep.py` (gguf-py from `llama.cpp/` or the old place), `lamplight/bench/stockrace/pod-bench.sh` (`LONG` through `code_dir`).
- **Re-check:** any new reader of llama.cpp's files uses `[ -f llama.cpp/CMakeLists.txt ]` (AGENTS.md rule).
- **Tests:** py_compile on each; act-experts.py given the repo root now gets past the gguf import (fails later only for want of a built llama-act-dump here).

### 0480-standin-host-log: each stand-in pod logs its host (no engine change)
- **Where:** `lamplight/bench/standin/start.sh` `host_log()` and the `host-pcie.csv` sampler, before `pod-bench.sh` starts.
- **Out:** `host.txt` and `host-pcie.csv` in the pod's output (so in `out.tgz` on standin-results), one `host:` line in STATUS.
- **Safety:** read-only checks; `bandwidthTest` only if the image has it, 60 s at most. Nothing leaves the pod but the results.
- **Tests:** the function was run in this container (CPU and RAM lines); the PCIe lines show on the next card pod (unproven in our lab, as we have yet to test).

### 0482-dflash-tensor-split: DFlash2, DSpark and LiLiCorr guessers with split mode tensor (on, a fix)
- **Why:** `TOP_K`, `ARGSORT`, `SOFT_MAX` and `GET_ROWS` over the word scores need whole rows; the meta backend splits the output head by vocabulary (`GGML_BACKEND_SPLIT_AXIS_0` on the scores).
- **Where:** `src/models/dflash.cpp`: `dflash_head_is_split` (the owner of the head, the draft's or the target's through `ctx_other`), `dflash_on_host`, `dflash_gather_scores`; used in `graph<false>` before the d2t scatter, `build_dflash2_selector`, `build_lilicorr_scores`, `build_dspark_markov_head` (also the DeepSeek V4, V4.1 and Mistral Large 4 drafts). `src/llama-model.cpp` `llama_meta_device_get_split_state`: LiLiCorr's own layers mirrored. `ggml/src/ggml-backend-meta.cpp` `handle_per_row`: the abort names the node.
- **Words:** with no split nothing changes; with it, the guesses of an unsplit run, and the target checks every guess.
- **Not covered:** DSpine is refused. The meta backend skips `graph_optimize` (llama.cpp #35367 and #35486 pass it through; not taken yet, it has to be checked against our own fusions).
- **Re-check on rebase:** upstream #27858 may land with its own version; keep one. A new guesser head that searches the word scores needs `dflash_on_host` too.
- **Tests:** `lamplight/tests/dflash-split.py` (with `dflash-split.cpp`), `lamplight/tests/dspine.py`, `lamplight/tests/inkling-dspark.py`; two real cards: `lamplight/bench/dflash-split/`.

### 0483-draft-one-card: a guesser on one card or on the processor beside a split target (on, fixes)
- **Where:** `src/llama-context.cpp` `supports_embd_row`; `src/models/dflash.cpp` `build_inp_target_features`; `common/speculative.cpp` `common_base_params_to_speculative` (`cpu_only`).
- **Re-check on rebase:** upstream has #35226 and #35642; #34901 is open.
- **Tests:** `lamplight/tests/dflash-split.py` (card0 and cpu rows), `test-arg-parser`.

### 0484-one-kv-head-split: split mode tensor with a single key/value head (on, a fix)
- **Where:** `ggml/src/ggml-backend-meta.cpp` `is_one_row_on_one_card`, in `handle_reshape` (before the last-dimension rule) and `handle_view`.
- **Re-check on rebase:** upstream has a later, narrower check in `handle_reshape` (`complete_rows`); ours replaces it.
- **Tests:** `lamplight/tests/dflash-split.py` (rows without a guesser), `test-llama-archs` on two devices.

### 0485-standin-two-cards: a stand-in pod can have several cards (no engine change)
- **Where:** `lamplight/bench/standin/dispatch.mjs`: `cardCount`, `cardId` (`a5000x2` becomes `<RunPod id> x2`), `rent` (listed price times the cards, `gpu.count`, `podCards`).
- **Re-check on rebase:** ours only.
- **Tests:** `lamplight/tests/standin-cards.mjs`, `lamplight/tests/standin-life.mjs` (0485 rows).

### 0486-guppi-tensor-split: GUPPI plans split mode tensor card by card, and counts DFlash guessers (on, fixes)
- **Where:** `ggml/src/ggml-backend-meta.cpp` `ggml_backend_meta_{dev,buft}_n_cards`, `_card`, `ggml_backend_meta_buffer_card_sizes`, `ggml_backend_meta_ctx_card_sizes` (the slices `alloc_buffer_n` would make, without memory), declared in `ggml/include/ggml-backend.h`; `handle_mul_mat` (a mirrored matrix times rows that sit whole on one card: the turned quantized chat memory). `src/llama-memory.cpp` `llama_memory_bufs::add_breakdown`, used by `src/llama-model.cpp` `memory_breakdown`; `src/llama-context.cpp` `memory_breakdown` (`add`, the DFlash layer inputs), `guard()` and the `LLAMA_KQ_MASK_POS` device check (a split's device has no registry). `common/fit.cpp` `common_memory_breakdown_rows` (a row for each card), `common_fit_measure` (`common_fit_kept`). `tools/server/server-guppi.cpp`: `split_tensor`, `expert_cache`, `guppi_add_guesser` (`ctx_other`), the step cap before `step_cap`.
- **Re-check on rebase:** the slices in `ggml_backend_meta_ctx_card_sizes` must be made as `ggml_backend_meta_buffer_type_alloc_buffer_n` makes them; any new place that fills a memory breakdown must go through `add_breakdown` or `add`; when upstream teaches `--fit` tensor splits, drop our step cap note and let it move layers.
- **Tests:** `lamplight/tests/dflash-split.py` (part 3 and the q8_0/q4_0 rows), `lamplight/tests/guppi.py`; two real cards: `lamplight/bench/dflash-split/` rows `tg`, `tp`, `sg`.

### 0458-standin-cpu-disk: a CPU pod asks for 80 GB of container disk (no engine change)
- **Where:** `lamplight/bench/standin/dispatch.mjs` `rent`: the POST's `disk` (80 for `cpu:` cards, 90 for cards).
- **Re-check:** RunPod's CPU pod disk limit (HTTP 400 "Container Disk must be less than or equal to 80", Dec 23).
- **Tests:** `node lamplight/tests/standin-life.mjs <checkout>`.

### 0456-standin-one-pod: a chosen-card pod with its own cap gets no second pod (no engine change)
- **Where:** `lamplight/bench/standin/dispatch.mjs`: `capAsked`, `onePod` (before `job`); `rent`'s end: `retry-pod:` (pod restarted, no status) and `retry:` (no Vulkan) end in CHECK for `onePod`; the loader's cut-off rerun ends in CHECK for `onePod` (after the sweep).
- **Re-check:** nothing upstream.
- **Tests:** `node lamplight/tests/standin-life.mjs <checkout>` (the restarting CPU pod gets no second pod).

### 0455-standin-card-order: a request's own cards are tried card first, each on both clouds (no engine change)
- **Where:** `lamplight/bench/standin/dispatch.mjs` `rent`: the `tries` list (card x cloud pairs) the loop walks; `req.cards` = card first (each card secure, then community), the stock list keeps cloud first.
- **Re-check:** nothing upstream.
- **Tests:** `node lamplight/tests/standin-life.mjs <checkout>` (the A40 is rented on community before the A6000 on secure).

### 0358-pinned-kit: other projects' kits on the stand-in by pinned URL and sha256 (no engine change)
- **Where:** `lamplight/bench/pinned/pod-bench.sh`, run by `lamplight/bench/standin/pod-bench.sh`'s `kit:<name>` case; reads `EXTRA_ROWS` (the request's `Standin-Rows`).
- **Re-check on rebase:** nothing upstream; keep the stand-in's `kit:` case and the `EXTRA_ROWS` name.
- **Tests:** `lamplight/tests/pinned-kit.sh <checkout>`.

### 0370-borrow-sync: queued cache copies finish before a borrowed step's inputs are set (on)
- **Where:** `src/llama-moe-cache.cpp` `bw_before_graph` (called from `llama_context::process_ubatch` right before `res->set_inputs`): `ggml_backend_synchronize` on the lending card before and after the `bw_clear_group` moves, only for steps past the own step; key `LLAMA_MOE_CACHE_BORROW_SYNC`; member `bw_sync_logged`.
- **Words:** as a plain run at that step.
- **Re-check on rebase:** the order of `borrow_before_graph` and `set_inputs` in `process_ubatch`.
- **Tests:** `lamplight/tests/moe-borrow.py` (three same-words checks depend on it).
- **Status:** does not fix the desktop Vulkan lending fault (vk-lend9); Vulkan lending stays off (`LLAMA_GUPPI_VK_LEND` unset).

### 0369-vk-range-check-dispatch: every Vulkan dispatch binding checked (GGML_VK_RANGE_CHECK, diagnosis, off)
- **Where:** `ggml/src/ggml-vulkan/ggml-vulkan-common.h` `ggml_vk_dispatch_pipeline` (after the push-constant assert; helpers `ggml_vk_range_check_on/_take/_first` above it); `ggml-vulkan.cpp` `ggml_vk_tensor_subbuffer` (the tensor against its own ggml buffer).
- **Words:** same (log only).
- **Re-check on rebase:** upstream's `ggml_vk_dispatch_pipeline`.

### 0368-vk-range-check: Vulkan descriptors checked against their buffer (GGML_VK_RANGE_CHECK, diagnosis, off)
- **Where:** `ggml/src/ggml-vulkan/ggml-vulkan.cpp` `ggml_vk_tensor_subbuffer`, after the misalign step: offset + size against `buffer->size` and `maxStorageBufferRange`, logged.
- **Words:** same (log only).
- **Re-check on rebase:** upstream's `ggml_vk_tensor_subbuffer`.

### 0355-vk-scratch-presize: Vulkan scratch buffers sized up front (GGML_VK_PREALLOC_*_MIB, diagnosis, off)
- **Where:** `ggml/src/ggml-vulkan/ggml-vulkan.cpp` backend context init, right after `ctx->prealloc_size_split_k = 0;`: the three sizes read from the keys; `ggml_vk_preallocate_buffers` then makes them that big at first use.
- **Words:** same.
- **Re-check on rebase:** upstream's prealloc fields in the context init.

### 0354-vk-perf-ring: Vulkan's op timer runs next to the pinned ring (GGML_VK_PERF_LOGGER, debug only)
- **Where:** `ggml/src/ggml-vulkan/ggml-vulkan.cpp` `ggml_backend_vk_graph_compute`, the `vk_perf_logger_enabled` block that makes the query pool: upstream's `GGML_ASSERT(ctx->compute_ctx.expired())` dropped; `ggml_vk_get_compute_ctx` takes the open context (queued uploads) or makes one.
- **Words:** timer only; same words.
- **Re-check on rebase:** upstream's perf-logger block (query pool, first timestamp).
- **Tests:** `lamplight/tests/vk-upload-ring.py <checkout> <bin>` (llvmpipe).

### 0348-vk-lend-groups: on Vulkan every group lends, and groups that can't be laid out slot by slot are left out
- **Where:** `src/llama-moe-cache.cpp`: member `bw_vk` (next to `group_split_ran`), set where `bw_init` finds `ggml_backend_vk_buffer_from_ptr`; the 0346 condition in borrowed-reading init is now `group_split_ran || bw_vk`. In `bw_all_init`, after the `order.size() < 2` check, groups whose `bw_slot_bytes(ig).first == 0` are dropped from `order` (logged "leaves N of M groups ... out of the lending"); one group left lends alone, striped (`bw_order = {it}`, `bw_g = it`); `LLAMA_MOE_CACHE_BORROW_SKIP_GROUPS=0` gives the old refusal.
- **Why:** desktop vk-lend4: one group needed 44% padding, so all-groups lending refused; after GUPPI's remake no split ran, so only the first group lent.
- **Words:** the left-out groups are placed after the lent ones and never lent; same experts, same words (moe-borrow.py).
- **Re-check on rebase:** `bw_slot_bytes`'s refusals; `bw_setup`'s placement of `bw_order` groups first.

### 0346-vk-lend-all: after 0339's split every run of the cache lends (Vulkan lending)
- **Where:** `src/llama-moe-cache.cpp`: member `group_split_ran` (next to `bw_zero_test_skip`), set where 0339 logs "is split into ... runs"; in borrowed-reading init (before the views are made) `bw_all_init()` runs when `LLAMA_MOE_CACHE_BORROW_ALL_GROUPS` is unset and the split ran (=0 off, =1 as before).
- **Why:** one 0339 run lent 735 MiB, step 4096 borrows 899 MiB on the desktop, so lending turned itself off.
- **Words:** 0074's lending order; same words (moe-borrow.py).
- **Re-check on rebase:** `bw_all_init`'s refusals; 0339's split.

### 0345-vk-lend-measure: the fused ops are settled before the MoE cache measures the working memory (on; LLAMA_FUSED_EARLY=0 off)
- **Where:** `src/llama-context.cpp` `llama_context::sched_reserve`, right after `const int n_outputs = n_seqs;` and before 0072's cache-fill measure and 0048's borrowed-reading measure: calls `resolve_fused_ops(mctx.get(), n_seqs)` when there is an MoE cache and either measure will run. The later call (before the worst-case reserve) then does nothing (its `auto_*` flags are cleared).
- **Why:** on Vulkan the fused top-k mask falls back ("not supported, set to disabled"), making the real step bigger than the measured one; the lent region was too small, so the warm-up's lent 4096 step ran past it (device lost) or `bw_before_graph` aborted.
- **Words:** the same graphs as before; only the measure (and so the cache size and reading step) is right.
- **Re-check on rebase:** new fused-op probes in `resolve_fused_ops`; anything in `sched_reserve` that measures graphs before the end.
- **Tests:** `lamplight/tests/vk-lend-measure.py <checkout>` (Vulkan build; llvmpipe works).

### 0367-prefetch-mmproj: 0344's prefetch is skipped on a server with a picture reader (crash fix, Dec 20)
- **Where:** `tools/server/server-context.cpp`, the 0344 block after `slot.prompt.tokens.keep_first(n_past)`: `if (!input_tokens.has_mtmd)` around `get_tokens()` and `llama_prefetch_prompt`.
- **Words:** same.
- **Re-check on rebase:** with 0344; if `server_tokens` gains a raw token view that works with media, the prefetch can use it instead of skipping.
- **Tests:** by hand: `llama-server` with a tiny Glimmer 1.5 (`lamplight/tests/muse-glimmer-15.py` work files) and `--mmproj`, a text and a picture request; card rows `lt-glimmer-*` (PR 141).

### 0344-prompt-prefetch: the word-table rows of a whole prompt are read in the background (LLAMA_PROMPT_PREFETCH=1, off)
- **Where:** `src/llama-prompt-prefetch.{h,cpp}` (`llama_prompt_prefetch_rows`, `llama_prompt_prefetch_start` / `_stop`, struct `llama_prompt_prefetch`); `src/llama-context.{h,cpp}` member `prompt_prefetch`, `llama_context::prefetch_prompt`, public `llama_prefetch_prompt` (`include/llama.h`, next to `llama_set_step_use`); `~llama_context` stops it right after `synchronize()`. Called from `tools/server/server-context.cpp` right after `slot.prompt.tokens.keep_first(n_past)` (the `SLOT_STATE_STARTED` branch), with the whole prompt and `n_past` as the start.
- **How:** only for `LLM_ARCH_QWEN4EXP` with `per_layer_tok_embd` read lazily (`model.can_prefetch`) and no table window (0030 reads its own rows). The rows are the first head's: the same n-gram hash as `llm_graph_input_qwen4exp_ple::set_input` (`src/models/qwen4exp.cpp`), predecessors from the prompt itself, an EOS or the prompt start cuts the window; each row once, in prompt order. One `llama_prefetch` for all of them, then `LLAMA_PROMPT_PREFETCH_THREADS` (16) threads read one byte per 4 KiB page, 64 rows per claim; a new prompt or the context's end stops it. The second head (0331 ple2) is not read ahead.
- **GUPPI:** `tools/server/server-guppi.cpp`, before the live-guard turn-on: sets `LLAMA_PROMPT_PREFETCH=1` when `b.arch == "qwen4exp"` and the key is unset (`LLAMA_GUPPI_PROMPT_PREFETCH=0` off; `hy_v4_flash` only with `=1`, 0490). Desktop Dec 19: cold read Vulkan 718 -> 869 / 832, CUDA 1,195 -> 1,402, same words.
- **Words:** reads only; same words.
- **Re-check on rebase:** the hash in `set_input` (any change there must be copied to `llama_prompt_prefetch_rows`); the server's prompt start (`keep_first(n_past)`).
- **Tests:** `lamplight/tests/prompt-prefetch.py <checkout>` (needs `LLAMA_BUILD_TESTS=ON` for `test-llama-archs`; test key `LLAMA_PROMPT_PREFETCH_DUMP=file` writes each call's rows).

### 0343-moe-touch-ram: the experts in RAM are read into memory right after load (LLAMA_MOE_TOUCH_RAM=1, off)
- **Where:** `src/llama-moe-cache.cpp` `impl::touch_init` (called after `bw_init` at the end of the constructor), members `touch_thread` / `touch_stop`; `~impl` stops and joins the thread first.
- **How:** collects `{data, nbytes}` of every cached physical layer's host expert tensors (`llama_moe_cache_layer_experts`, host buffers only), calls `llama_prefetch` (`src/llama-mmap.cpp`), then reads one byte per 4 KiB page; checks the stop flag every 64 MiB. A static flag makes it once per process (GUPPI remakes contexts).
- **Words:** reads only; same words.
- **Re-check on rebase:** `llama_prefetch`'s signature; the MoE cache constructor's end.
- **Tests:** `lamplight/tests/moe-touch-ram.py <checkout>` (stand-in card, GUPPI off).
- **Desktop (vk-touch2, Dec 19):** touch done in 3.8 s, cold Vulkan read 656 vs 668 / 666 without: no gain, stays off.

### 0339-vk-upload-ring: Vulkan uploads from RAM without a wait per piece (Models, handoffs #76)
- **Keys:** `GGML_VK_UPLOAD_RING_MIB=N` (off unless set), `LLAMA_MOE_PINNED_UPLOAD_VK=1` (needs `LLAMA_MOE_PINNED_UPLOAD=1`; GUPPI sets both on Vulkan with the experts in RAM: `tools/server/server-guppi.cpp` `guppi_plan_load`, after the REGISTER_RAM / PINNED_UPLOAD loop, `on_vk`; `LLAMA_GUPPI_VK_PINNED=0` off). Card run Dec 18: read +74%, writes +6-17%, same words.
- **Ring:** `ggml/src/ggml-vulkan/ggml-vulkan.cpp` `ggml_vk_upload_ring_take` (before `ggml_backend_vk_set_tensor_2d_async`): reads the key once per backend, makes a host-visible buffer (`ggml_backend_vk_context::upload_ring`, `ggml-vulkan-types.h`), hands out 256-byte aligned places; a piece that doesn't fit the rest calls `ggml_vk_synchronize`. `ggml_backend_vk_set_tensor_2d_async`: when `ggml_vk_buffer_write_2d_async` finds no pinned source, the bytes are copied into the ring and a `copyBuffer` is queued on the copy context (as for pinned memory) instead of the staging buffer plus `ggml_vk_synchronize`. `ggml_vk_synchronize` sets `upload_ring_pos` back to 0 at its end. The totals print at backend cleanup ("upload ring (0339)").
- **Pinned ring:** `ggml_backend_vk_pinned_alloc` / `ggml_backend_vk_pinned_free` (wrap `ggml_vk_host_malloc` / `ggml_vk_host_free`), reg proc addresses of the same names. `src/llama-context.cpp` `llama_pinned_upload::init` looks them up after CUDA's when the key is set; uploads from them are found by `ggml_vk_host_get` and queued without staging; the slots' events are Vulkan events.
- **Teardown fix:** `~llama_context` calls `free_upload_rings()` (defined at the end of `src/llama-context.cpp`) right after `synchronize()`, so 0057's ring and 0059's stream-ahead are freed while the backends (members declared after them) still live.
- **Warm-brain A/B (vk-ab1, Dec 19):** pinned ring off 1,097 vs on 1,143 / 1,091: run 2's gain was the cold first row (0343); the ring stays on, gain within noise.
- **Lending on Vulkan (0048 under `LLAMA_GUPPI_VK_LEND=1`):** the card faulted (device lost) at the first borrowed step on the desktop: 0051 lays a group's banks out slot by slot, so each bank view spans the whole 8.2 GB group, past what one Vulkan shader reads (4 GiB `maxStorageBufferRange`, 32-bit indexes). `src/llama-moe-cache.cpp`: (1) in the constructor, before "within a device the budget is split", `LLAMA_MOE_CACHE_GROUP_MAX_MIB=N` splits a group whose share of the cache passes N into runs of whole layers (default 4032 on a Vulkan card when `LLAMA_MOE_CACHE_BORROW=1`, unset elsewhere, 0 off; never groups with looped layers or runs too small for two tokens' experts); (2) `bw_slot_bytes`: on Vulkan a group whose striped span still passes 4 GiB lends its first bank only (warning "past what a Vulkan shader reads"); `LLAMA_MOE_CACHE_BORROW_TEST_VK_SPAN=N` (bytes) puts that limit on any card for tests. Card test (vk-lend2, 48cc1a2): the split ran, the card still faulted at the same address (0x200378a20) at the warm-up step, so the cause is elsewhere (suspects: the 8.9 GB region as one Vulkan buffer behind `ggml_backend_vk_buffer_from_ptr`, the scratch growth during the first lent step, striped views through `MUL_MAT_ID`); first-bank lending (`LLAMA_MOE_CACHE_BORROW_FIRST_BANK=1`) runs.
- **Words:** same bytes to the same place, in queue order; same words. The split only changes which slots hold which experts.
- **Re-check on rebase:** upstream changes to `ggml_backend_vk_set_tensor_2d_async`, `ggml_vk_synchronize` or the host allocation table (`ggml-vulkan-buffers.cpp`); the Vulkan descriptor range for `MUL_MAT_ID` (if upstream splits big src0 bindings, the split can go).
- **Tests:** `lamplight/tests/vk-upload-ring.py <checkout> <bin folder>` (llvmpipe: `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json GGML_VK_VISIBLE_DEVICES=0`); `lamplight/tests/moe-borrow.py <checkout>` (three 0339 checks; it now runs with GUPPI off and Vulkan cards hidden, so the stand-in card is the only card).

### 0342-guppi-mtp-ram-share: MTP off when most experts live in RAM (Lightsmith, handoffs #77 card run)
- **Where:** `tools/server/server-guppi.cpp` `guppi_plan_load`, before the `LLAMA_GUPPI_MTP_RAM_NMAX` block: `mtp_share` = (experts kept on the card + sum of `avail` less `predict(pick, n)`) / `exps_bytes`; below `LLAMA_GUPPI_MTP_RAM_SHARE` sets `p.speculative.types = {NONE}` and clears `mtp_by_guppi`. Plan JSON `mtp_experts_on_card_share`. 0341's kept-layer note names the layers.
- **Words:** MTP off gives plain decoding's words.
- **Re-check on rebase:** ours only.
- **Tests:** `lamplight/tests/guppi-mtp.py` (0342 rows).

### 0341-guppi-static-exps: experts RAM can't hold stay on the card (Lightsmith, handoffs #77 card run)
- **Where:** `tools/server/server-guppi.cpp`: `guppi_brain::exps_layer`, `guppi_brain::tensors` (filled in the gguf read); `guppi_plan_load` "experts stay home" block: `hand_host_mib` (non-expert tensors a hand-set host override matches), the RAM shortfall, whole layers from the last down into `exps_on_card` (with the MTP layer), `g_exps_cpu_regex` excludes them; `exps_home_bytes` and `hand_host_mib` feed the later RAM checks (`ram_fits`, `reg_fits`). Test key `LLAMA_GUPPI_TEST_RAM_AVAIL_MIB` after `llama_host_ram_mib`.
- **Words:** placement only; same words.
- **Re-check on rebase:** ours only; expert tensor names (`LLM_FFN_EXPS_REGEX`).
- **Tests:** `lamplight/tests/guppi.py` (0341 block).

### 0648-guppi-static-exps-cards: with several cards the experts kept are spread over all of them (`LLAMA_GUPPI_STATIC_EXPS_SPREAD=0` off)

- **Where:** `tools/server/server-guppi.cpp`: `guppi_layer_cards` (which card a block goes to), the `spread` loop in 0341's block of `guppi_plan_load`; `dev_free` from `measure_line`; `guppi_brain::n_blocks`.
- **Relies on:** the loader's split rule (`src/llama-model.cpp` `load_tensors`, `splits` and `get_layer_buft_list`): `guppi_layer_cards` repeats it. The first measured line having every expert on the cards.
- **Re-check on rebase:** that split rule.
- **Tests:** `lamplight/tests/guppi-cards.py`.

### 0340-guppi-ot-experts: GUPPI sends experts home beside hand-set -ot (Lightsmith, handoffs #77 follow-up)
- **Where:** `tools/server/server-guppi.cpp` `guppi_plan_load`, after `user_overrides`: `user_places_experts` (each hand-set pattern `std::regex_search`ed against sample expert names; an unreadable pattern counts as placing experts; `LLAMA_GUPPI_OT_EXPERTS=0` forces it), `experts_by_hand`; the "experts stay home" block runs unless `experts_by_hand` and writes its override into the first free entry after the hand-set ones (end marker kept).
- **Words:** placement only; same words.
- **Re-check on rebase:** ours only (server-guppi); expert tensor names (`LLM_FFN_EXPS_REGEX`).
- **Tests:** `lamplight/tests/guppi.py` (0340 block).

### 0338-fit-overrides: --fit next to hand-set -ot (Lightsmith, handoffs #77)
- **Where:** `common/fit.cpp` `common_params_fit_impl`, where the fit used to refuse hand-set overrides: counts them (`n_user_tbo`), copies them to the front of the fit's buffer (`tbo_base`), and from then on writes its own after them (`tensor_buft_overrides = tbo_base + n_user_tbo`, `ntbo` less them); every `mparams.tensor_buft_overrides =` points at `tbo_base`.
- **Words:** placement only; same words.
- **Re-check on rebase:** every write to `tensor_buft_overrides` in `common_params_fit_impl` (upstream may add more).
- **Tests:** `lamplight/tests/fit-overrides.py <built checkout> <brain with per_layer_token_embd> [work]`.

### 0359-linux-cuda-12: the Linux CUDA backend matches the official Ubuntu CUDA build Bob installs (Bob, handoffs #92)
- **Where:** `.github/workflows/lamplight.yml`: job `detect` (`cudaverlinux` = oldest official `ubuntu-cuda-<ver>` build of the tag, `sort -V | head -1`), job `linux-cuda` (builds with it via `lamplight/ci/linux-build.sh cuda`), job `linux` "Pack" (fails when `libggml-cuda.so` needs another `libcudart.so.<major>`; sets `BE_CUDA`). `lamplight/ci/brainengine-json.sh` writes `"cuda"` when `BE_CUDA` is set.
- **Why:** releases 51-52 took 13.5 (newest of 12.8 and 13.5 at b12359): `libcudart.so.13` missing beside the 12.8 base, Bob refused the install.
- **Re-check on rebase:** which `ubuntu-cuda-*` builds the new tag ships, and which one Bob installs over; the oldest must still know our newest card (sm_120 needs 12.8 or later).
- **Tests:** the Pack step's NEEDED check; `objdump -p libggml-cuda.so | grep NEEDED` on the download.

### 0337-bob-brainengine-json: the build marker Bob reads, in every engine folder (Bob, handoffs #69)
- **Where:** `lamplight/ci/brainengine-json.sh`; called from the Windows and Linux "Pack" steps of `.github/workflows/lamplight.yml`.
- **How:** writes `bob-brainengine.json` (version = release tag string, base, at; engine, name, llamaBuild, commit ignored by Bob) from BEV/TAG/GITHUB_SHA, or from VERSION/BASE/git.
- **Re-check on rebase:** nothing in llama.cpp; only the workflow's pack steps.
- **Tests:** run the script on an empty folder and read the JSON back.

### 0334-ple2-table: the second hash head's own table (Models #65, spec section 1c)
- **Tensor:** `ple2_table.weight` {ple_head_dim, total slots}, optional (`LLM_TENSOR_PLE2_TABLE`, layer input, `GET_ROWS`; gguf-py `PLE2_TABLE`).
- **How:** `qwen4exp.cpp` `load_arch_tensors` makes `ple2_table` (not required) and `ple2_rows` only without it. `src/llama-model.cpp` reads the
  mask to the host in either mode; `ple2_hidden` stays empty with a table. `set_input`: `idx2` = the slot itself; no prefetch of it on the first
  table. `build_inp_ple`: `get_rows(ple2_table, rows2)`, no first-table scale. The inputs are made when `ple2_mask_host` is set (both modes).
- **Words:** gates 0 = the brain without ple2, exactly.
- **Re-check on rebase:** the two modes in `set_input` and `build_inp_ple`.
- **Tests:** `lamplight/tests/ple2.py`.

### 0333-ple2-layers: the second hash head adds at every listed layer (Models #65)
- **Key:** `qwen4exp.ple2.layers` (u32 array, 0-based, main layers only; left out = `ple.layers`). `src/llama-arch.{h,cpp}` `LLM_KV_PLE2_LAYERS`,
  `llama_hparams::ple2_layers` (bitset), read in `qwen4exp.cpp` `load_arch_hparams` after the slots; gguf-py `PLE2_LAYERS`, `add_ple2_layers`.
- **How:** `load_arch_tensors` creates `ple2_proj` / `ple2_gate` on every listed layer (no longer only inside the PLE block). The layer loop calls
  `build_ple2_add(res_hc, il)` right after the PLE block, before `build_hc_mix` (so `layer_inp-<il>`, 0332's fit target, is taken before it);
  `build_ple` no longer adds ple2. `ple2_emb` (0331, `build_inp_ple`) is built once and read by every listed layer.
- **Words:** files without the key: as 0331. Gates 0: the zeroed-rows copy's words exactly.
- **Re-check on rebase:** the order PLE block -> ple2 add -> mixer in the layer loop.
- **Tests:** `lamplight/tests/ple2.py` (needs `llama-act-dump` built).

### 0332-act-dump-qwen4: act-dump's stream on Qwen 4 (hc mean), and the stream entering a layer (lab only)
- **Why:** Models' word-table model 1b fits each PLE layer to the teacher-minus-student gap at the stream entering it (handoffs #65).
- **How:** `tools/act-dump/act-dump.cpp`: `act_state::prefix` (`l_out-`, `l_last-` on qwen4exp, `layer_inp-` with `--act-at in`) and
  `hc_mean` (an [n_embd, hc, T] tensor is averaged over hc on the host, summed in stream order then scaled like `hc_stream_mean`);
  `layer_of(name, prefix)`; `--act-at in` calls `llama_set_embeddings_layer_inp` for every asked layer. `info.json` adds `at`, `tensor`.
- **Engine hooks it reads:** `src/models/qwen4exp.cpp` `cb(res_hc, "l_last", il)` and `res->t_layer_inp[il] = hc_stream_mean(...)` /
  `cb(..., "layer_inp", il)` (taken before `build_ple`).
- **Words:** no engine change.
- **Re-check on rebase:** those two names in qwen4exp; if upstream gives qwen4exp an `l_out`, drop the `l_last` case.
- **Tests:** `lamplight/tests/act-dump-qwen4.py <built checkout> [work]` (runs `ple2.py` for its files).

### 0315-live-cvec-act-dump: a control vector set live, and the hidden state after every layer (lab only, off)
- **0327:** `--act-tensors in,act,out` adds per-expert files for MoE layers: see 0327 below.
- **Why:** Lightsmith's ask A14 (Dec 7): the model lab's steering sweeps and layer / sparse-autoencoder studies used two
  pod-only patches on the old engine (the Forge's `0014-live-control-vector`, `0015-act-dump`). Written fresh for Lamplight,
  same routes, flags and file layout so the lab's readers (`interp.py`) work unchanged.
- **How, live vector:** `common/arg.cpp` `--live-control-vector` (env `LAMPLIGHT_LIVE_CONTROL_VECTOR`) sets
  `common_params::live_cvec`. `tools/server/server.cpp` registers `GET/POST /control-vector` (and the router's proxies);
  `server-context.cpp`: `cvec_handler` posts `SERVER_TASK_TYPE_CVEC`; `process_single_task` refuses it (501) when the key is
  off, else `set_cvec` parses `{}`/`{"clear":true}`, `{"file","scale","start","end"}` (via `common_control_vector_load`) or
  `{"entries":[{layer,index,value}]}`, refuses while a slot is busy, calls `llama_set_adapter_cvec` (which sets
  `sched_need_reserve`, so reused graphs are dropped), keeps `cvec_data/start/end`, and empties slot prompts and the
  prompt cache. `load_model` puts a live vector (or a live clear) back on a context remade by `POST /context` or a wake.
- **How, act-dump:** `tools/act-dump/act-dump.cpp`. `on_tensor` (eval callback) asks for `l_out-<il>` of the chosen
  layers and appends each row (f16 or f32) to `layer-<il>.<dtype>`; one prompt = one batch (n_batch/n_ubatch/n_ctx raised to
  `--act-max`), memory cleared between prompts; every token is an output when the last layer is read (it is pruned to
  the output rows otherwise); rows per layer are checked against the prompt's tokens (a looped layer fails loudly).
- **Words:** key off, the route answers an error and nothing else runs: words are plain decoding's. Key on with no vector
  set: plain too. Cleared: back to plain exactly. act-dump is a separate tool and samples nothing.
- **Re-check on rebase:** `llama_adapter_cvec::apply` and `llm_graph_context::build_cvec` (where the vector is added, and the
  `l_out` name right after it in each model file); `common_control_vector_load`'s file format; the server task switch.
- **Limits:** model files without `build_cvec` ignore the vector (live or at load): bert-likes, mamba/rwkv bases, dory,
  inkling2(-loop), mistral4, granite-moe, hy-v4, hunyuan-dense, lfm2moe, phimoe, nemotron-h-moe, plamo2, minicpm, metis16
  and the drafter heads (eagle3, dflash, gemma4-assistant). A separate draft model (`-md`) gets no vector: drafts may be
  kept less often, the words are still the target's.
- **Tests:** `lamplight/tests/live-cvec.py <checkout, built> [work] [server args]` (tiny made-up brain; `LT_MODEL=<gguf>`
  runs it on a real model). On a rented card: `Standin-Runs: lt-cvec-cuda lt-cvec-vk` (hook `lt_cvec` in
  `lamplight/bench/standin/pod-bench.sh`, reported by `summarize.py` under Tests). Dec 8, RTX 5080: ALL PASS on CUDA and Vulkan, tiny brain and Qwen3.8-27B.

### 0276-qwen4-convert: Qwen 4 and Qwen 4 MoE checkpoints convert to qwen4exp
- **Why:** transformers #51678 adds `qwen4` (dense) and `qwen4_moe`, the Qwen4-Exp design under new class names; our converter didn't know the names.
- **How:** `conversion/qwen4exp.py` registers the four Qwen 4 class names on the qwen4exp text model and the two ConditionalGeneration ones on its vision model; `ple_layer_ids` may be absent. `conversion/__init__.py` lists them.
- **Words:** checked against transformers' own classes on tiny random brains (max KLD 1e-6).
- **Upstream files:** `conversion/qwen4exp.py`, `conversion/__init__.py`.
- **Re-check on rebase:** when upstream llama.cpp adds its own Qwen 4 arch, compare tensor names and decide whether to read its files too.
- **Tests:** `lamplight/tests/qwen4-hf-match.py` (needs a transformers with Qwen 4).
### 0658-latent-groups: latent experts behind several down/up pairs (Edge0)
- **Why:** Edge0-120B and 145B squeeze Qwen3.8-Flash-Next's experts to a narrower width behind 8 pairs of projections a layer. Kimi K3, Nemotron 3 and Mistral Nano 5 have one pair, which their graph files build around `build_moe_ffn`; with several the input depends on the pick, so it has to happen inside.
- **How:** `llm_graph_moe_latent` (`src/llama-graph.h`), the last argument of both `build_moe_ffn` overloads. After the picks and the look-ahead (which keep the full-width `cur`): `get_rows(group, picks)` gives one-hot rows, `argmax` the pair of each pick, `down * cur` reshaped to [n_latent, n_group, n_tokens] and `get_rows` by pair gives one input row for each pick, which `mul_mat_id` already takes. After the weights: the outputs times the one-hot rows (a plain product over the picks) sum them by pair, then `up`. Node names `ffn_moe_latent_pick`, `_down`, `_in`, `_sum`. The doorbell is refused (its ring hands over one full-width row). `src/models/qwen4exp.cpp`: the two keys, `ffn_latent_down/up/group` and the narrower expert shapes in `load_block` for trunk layers only (the MTP block keeps full-width experts), `build_layer_ffn`. Keys and names: `src/llama-arch.{h,cpp}`, `src/llama-hparams.h` (`n_expert_latent_groups`), `src/llama-model.h`, `src/llama-model-saver.cpp`, `gguf-py/gguf/{constants,gguf_writer}.py`; `src/llama-quant.cpp` never quantizes the one-hot table.
- **GUPPI, expert cache:** both go by tensor names (`_exps`) and sizes, so nothing changed; the ways down and up (1.3 or 2.5 GiB) count as part of the brain that stays on the card. The MTP block's full-width experts form their own cache group.
- **Upstream files:** the ones above.
- **Re-check on rebase:** `build_moe_ffn`'s order (picks, look-ahead, slot lookup, experts, weights, sum); `if (latent != nullptr)` replaces the views and adds at the end, which CUDA and Vulkan merge with the down product for other brains (not here).
- **Tests:** `lamplight/tests/latent-groups.py` (needs torch and a transformers with Qwen 4).

### 0659-edge0-convert: Edge0 packs to GGUF
- **Why:** Edge0 ships only Strata's pack (a skeleton GGUF plus raw expert files).
- **How:** `lamplight/tools/edge0-to-gguf.py`; its header says how each pack file is laid out. Order facts that cost time to find: gate and up columns hold weight times scale; the ways up are stored pair after pair and go side by side here; the guessing head's 2-bit experts store all codes first and all scales last, gate and up rows by turns.
- **Upstream files:** none.
- **Re-check on rebase:** the merged tensor names follow `conversion/qwen4exp.py` (`_SHARED_INPUT_MERGES`).
- **Tests:** `lamplight/tests/edge0-pack.py <converted.gguf>` compares a few experts with Qwen's own weights.

### 0669-one-copy: one copy of the layers a file repeats (Agnes)
- **Why:** Agnes 3.1 Flash uses layers 16-19 three times and its files hold them three times.
- **How:** `src/llama-one-copy.{h,cpp}` (new): `llama_one_copy_find(paths)` reads the headers, finds repeats by `ffn_gate_inp.weight`, compares every weight and keeps the answer for the program (by path, size and time), so the measuring passes cost nothing more. `src/llama-model-loader.cpp`: `one_copy_init` at the first `create_tensor` (drops a layer's experts where the placement overrides put them in other memory than the first's), then `create_tensor` returns the first one's tensor when it sits in the same buffer type's context; `one_copy_made` lists where each is loaded. Layers point at the same `ggml_tensor`, as in our looped brains, so the MoE cache's `phys_of` (0091) shares slots. Experts are shared only between layers of one card: the cache's `bindings` map a weight to one card's bank (sharing across two cards gave other odds in the test). `llama_model::one_copy` holds the pairs; `src/llama-adapter.cpp` and `src/llama-model-saver.cpp` refuse.
- **Upstream files:** `src/CMakeLists.txt`, `src/llama-model-loader.{h,cpp}`, `src/llama-model.{h,cpp}`, `src/llama-adapter.cpp`, `src/llama-model-saver.cpp`, `src/llama-ext.h`.
- **Re-check on rebase:** `create_tensor`'s `TENSOR_DUPLICATED` block (ours sits after it) and that `init_mappings` still adds every tensor of the file to `size_data`.
- **Tests:** `lamplight/tests/one-copy.py` (`ONE_COPY_DEV=Vulkan0` or `CUDA0` for a real device).

### 0670-guppi-one-copy: GUPPI counts repeated layers once
- **How:** `tools/server/server-guppi.cpp` `guppi_read_brain` takes the repeats (`llama_model_file_repeats`, `src/llama-ext.h`) out of `exps_bytes`, `exps_layer` and `tensors`, and keeps `exps_again` (layer -> its repeats) for the pattern that keeps layers on the card and for copies on other cards.
- **Upstream files:** none (our own file).
- **Tests:** the same.

### 0671-one-rounding: a file whose repeats share one rounding
- **How:** `lamplight/tools/one-rounding.py`; same rule for a repeat as 0669. Tensors whose type differs between the copies are left and listed.
- **Upstream files:** none.
- **Tests:** the same.

### 0657-agnes-convert: Agnes 3.1 checkpoints convert to qwen4exp
- **Why:** Agnes 3.1 Flash is the Qwen 4 MoE design under new class and layer type names; our converter didn't know them.
- **How:** `conversion/qwen4exp.py`: the two Agnes class names on the text model, the ConditionalGeneration one on the vision model, and `_LAYER_TYPE_NAMES`, applied to `layer_types` in `__init__` (before `qwen.py` writes `attention.recurrent_layers` and reorders the V heads from it). `conversion/__init__.py` lists the names.
- **Upstream files:** `conversion/qwen4exp.py`, `conversion/__init__.py`.
- **Re-check on rebase:** drop it if upstream registers `AgnesMoe*` itself.
- **Tests:** `lamplight/tests/qwen4-hf-match.py`, the `agnes` brain.
### 0260-tree-rounds: guess trees checked in one pass (no caller yet; delta-net brains behind LLAMA_TREE_GDN=1)
- **Why:** FLYX (enwove/flyx, Apache-2.0) checks drafters' trees (EAGLE-2 style) in one pass, so a round can try several guesses at a depth. Its kernels are its own; this is the same rule inside llama.cpp.
- **How:**
  - Batch: `llama_batch_ext::token::tree_up` (-1 root, k > 0 parent k rows earlier), copied into `llama_ubatch::tree_up`. `llama_batch_allocr::init` checks a round (one sequence, tokens, parents first, one position down, the sequence's last entries), `tree_tail` per seq; `split_simple`/`split_seq` back off with `tree_cut`, `split_equal` widens `n_keep_tail` so a round is never cut.
  - Mask: `llama_kv_cache_context::set_input_attn_mask` calls `llama_kv_cache::set_input_tree_mask` after the plain fill: each row hides the round's rows that aren't its ancestors (the plain pass already hid deeper ones). Works with `kv_rows` columns (0026's rows list) and both table types; the position-made masks refuse (`tree_unsupported`).
  - Commit: `apply_ubatch` records each round's cells (`tree_cells`); `tree_commit` drops the other rows' cells and leaves the head after the round, so later words keep cell order = position order until the cache wraps. `llama_memory_i::tree_unsupported/tree_commit` (iswa and hybrid forward to both parts).
  - Outputs: `llama_context::tree_compact` moves the kept rows down in logits, embeddings, backend-sampling buffers, layer-input and nextn host copies and their device copies (`layer_inp_dev`, `h_nextn_dev`), and rewrites `output_ids`; `tree_n_rows` is the last batch's size.
  - Delta-net (`cparams.tree_gdn`, `llama_tree_gdn_on`: qwen35 and qwen35moe, replay on, `LLAMA_TREE_GDN=1`): `llm_graph_input_rs` gets `rep_rows`/`rep_rows_gb` (pending rows in replay order, every ubatch) and, for a tree ubatch, `tree_rows/tree_seq/tree_out/tree_conv` from `rs_tree_plan_make` (root-to-leaf paths, padded with the leaf). `build_conv_state_replay` gathers each row's window ([window | ancestors]) and convolves rows one by one; `build_recurrent_attn_replay` runs the replay and first row (state after the replay), then every path from that state, and gathers each row's output. The round stays pending; `llama_memory_recurrent::tree_commit` stores the path (`rs_path`), which `set_input_rep` turns into `rep_rows` and the conv window columns. `can_reuse` compares the tree's shape (`rs_tree_can_reuse`, every hybrid input too).
- **Words:** the same as plain decoding (tests below); odds as close as a chain of the same rows.
- **Upstream files:** `src/llama-batch.{h,cpp}`, `src/llama-ext.h`, `common/common.{h,cpp}`, `src/llama-memory.h`, `src/llama-kv-cache.{h,cpp}`, `src/llama-kv-cache-iswa.{h,cpp}`, `src/llama-memory-hybrid.{h,cpp}`, `src/llama-memory-recurrent.{h,cpp}`, `src/llama-cparams.h`, `src/llama-context.{h,cpp}`, `src/llama-graph.{h,cpp}`, `src/models/delta-net-base.cpp`.
- **Re-check on rebase:** a new `llama_ubatch` field needs every aggregate initializer (`/*.tree_up =*/`); the mask fill's column layout (`kv_rows`); the replay graph in `delta-net-base.cpp` (0130) and `find_slot`'s pending bookkeeping; any new hybrid input class needs `rs_tree_can_reuse`. CUDA fuses the delta-net op with the state copy after it and then leaves the op's own state output unwritten: the tree path reads the stored copy (`s_st`), and `ggml_cuda_try_gdn_cache_fusion` refuses to fuse when anything else in the layer reads that output (Dec 3: trees wrote junk on npc's 5070 Ti before this).
- **Tests:** `lamplight/tests/tree-verify.py` (Dec 3, cloud CPU: 12 of 12). The CUDA fix needs a card to show; the processor never fuses.

### 0261-dflash2-trees: DFlash2 guesses as a tree (a caller asks: 0262)
- **Why:** FLYX (enwove/flyx, Apache-2.0) draws DFlash2's guesses as a tree: the chain, then branches best first. A round then covers the second-best words at early depths, where chains miss most.
- **How:** `common/spec-tree.h`: `spec_best_first_tree(width, depths, k, cand, score, drafts, parents)` (FLYX's `ops/draft/ref.h` rule; `score(p, d, c)` takes the place `p` of the candidate before, as our lattice is laid out: row `beg + d + 1`, scores at `top_k + p*top_k`) and `spec_round_shape`. `common_speculative_draft_params::tree_width/result_parents` (last fields); the DFlash2 branch of `common_speculative_impl_draft_dflash::draft` builds the tree when both are set and it is not sampling; `common_speculative_draft` empties `result_parents` first and trims it with the guesses.
- **Upstream files:** `common/speculative.{h,cpp}`, new `common/spec-tree.h`.
- **Re-check on rebase:** the lattice layout of `build_dflash2_selector` (`src/models/dflash.cpp`); the draft params' aggregate initializers (new fields stay last).
- **Tests:** `lamplight/tests/spec-tree.py`, part 1 (Dec 3, cloud CPU: 300 of 300).

### 0262-server-tree-rounds: llama-server checks guess trees (off unless LLAMA_SPEC_TREE)
- **Why:** puts 0260 and 0261 to work: one pass checks a tree of DFlash2 guesses.
- **How:** `server_context::spec_tree_width` (from `LLAMA_SPEC_TREE` at load; refused where `llama_tree_unsupported` says so, on checkpoint memory, capped by `n_rs_seq - 1`). At draft time a slot asks for a tree only when it is the only slot writing and its checks are greedy-or-sampled (no rejection, no synthetic acceptance, no embeddings input). `handle_last_sampled_token` adds the anchor (`tree_up -1`) and each guess one position below its parent (`server_batch::token::tree_up`, rendered into the view; `server_batch::has_tree`), and the batch then takes no prompts. After the decode, the drafter's `common_speculative_process` is skipped for a tree batch; the verify step walks the tree (`spec_tree_parents`), commits, compacts, builds a batch of the kept rows (anchor at the committed path's start) and runs the drafter's catch-up on it, renumbers `spec_i_batch` to the compacted rows, and the chain code after it reads the walk as a chain. `server_output_limits` and `common_params_speculative::need_n_rs_seq` grow with the key. Tests only: `LLAMA_SPEC_TREE_TEST_TRUTH` plants known answers on random paths.
- **Upstream files:** `tools/server/server-context.cpp`, `common/common.h`.
- **Re-check on rebase:** the verify block (`common_sampler_sample_and_accept_n` path) and where `common_speculative_process` runs after the decode; the draft-param initializer in `update_slots`.
- **Tests:** `lamplight/tests/spec-tree.py`, part 2 (Dec 3, cloud CPU: all passed).

### 0263-eagle4-drafter: EAGLE-4 drafters as eagle3 files
- **Why:** FLYX (enwove/flyx, Apache-2.0) runs EAGLE-4 drafters (one layer like EAGLE-3, per-tap norms, the normalised output carried on, a low-rank candidate head). Our eagle3 path held all but those parts.
- **How:** keys `%s.norm_per_tap`, `%s.norm_output`, `%s.candidate_count` (`LLM_KV_NORM_PER_TAP/NORM_OUTPUT/CANDIDATE_COUNT`, `hparams.eagle4_*`), tensors `cand_down`/`cand_up` (`LLM_TENSOR_CAND_DOWN/UP`, `llama_model::cand_down/cand_up`). `src/models/eagle3.cpp`: 1-8 taps when EAGLE-4; the encoder norms `[n_embd_tgt, n_taps, n_tokens]` column by column and multiplies by `enc.output_norm`; the decoder puts the normed output in `t_h_nextn`; the candidate head is `top_k(cand_up(cand_down(g)))`, `get_rows` of the head, a batched `mul_mat`, `set_rows` into a -inf row; an optional sliding window uses the iswa attention input. `common/speculative.cpp`: the eagle3 drafter takes 1-8 taps when the file says `norm_per_tap`. Converter: `conversion/llama.py` (`is_eagle4`), gguf-py constants and writer.
- **Upstream files:** `src/llama-arch.{h,cpp}`, `src/llama-hparams.h`, `src/llama-model.h`, `src/models/eagle3.cpp`, `common/speculative.cpp`, `conversion/{__init__,llama}.py`, `gguf-py/gguf/{constants,gguf_writer}.py`.
- **Re-check on rebase:** upstream eagle3 graph changes (`graph<false>`), `ggml_get_rows`/`ggml_set_rows` shape rules, the eagle3 converter block in `conversion/llama.py`.
- **Tests:** `lamplight/tests/eagle4.py` (Dec 3, cloud CPU: all passed).

### 0264-eagle-trees: EAGLE-2 trees from EAGLE-3/EAGLE-4 drafters (off unless LLAMA_SPEC_TREE)
- **Why:** FLYX (enwove/flyx, Apache-2.0) checks EAGLE-4's guesses as EAGLE-2 trees beside its chains (3.79 against 3.15 words a round in its chat test).
- **How:** `common_speculative_impl_draft_eagle3::draft_tree` (called from `draft` after the root step when the only drafting sequence asks for a tree, drafts are greedy and `llama_tree_unsupported(ctx_dft)` is null): nodes (token, parent, depth, summed log p, output row), the frontier re-run each step as a tree round with `common_batch::token::tree_up` (anchor row first, `seq_rm` from the anchor's position before each step and after the last), outputs read by batch row (`_ith` readers), the chain kept in the beam, the picks trunk-first. The draft context's output room grows to 16 rows a sequence with the key (`common_speculative_get_output_limits`... `eagle_tree`). The server side is 0262's.
- **Upstream files:** `common/speculative.cpp`.
- **Re-check on rebase:** the eagle3 drafter's `draft()` root step and `process()`/`accept()` pending-pair rules (0262 calls `process` on the kept rows, then `accept`).
- **Tests:** `lamplight/tests/eagle4.py`, tree part (Dec 3, cloud CPU: all passed).

### 0265-dspine-drafter: Tencent's DSpine drafters as dflash files
- **Why:** FLYX (enwove/flyx, Apache-2.0) runs DSpine block drafters (tencent/Qwen3-8B-DSpine-b16, tencent/Qwen3.8-27B-DSpine-b16). Our DFlash path had the block and the context taps; DSpine adds causal blocks and a code bridge.
- **How:** key `%s.dspine.bridge_eps` (`LLM_KV_DSPINE_BRIDGE_EPS`, `hparams.dspine_bridge_eps`); tensors `blk.N.dspine_read`, `blk.N.dspine_write`, `dspine_codebook`, `dspine_gate` (+bias), `dspine_pred`, `dspine_prev` (`LLM_TENSOR_DSPINE_*`); `selector_top_k` is the walk's width (2-16), `attention.causal` must be true. `src/models/dflash.cpp`: `build_dspine_write` after every layer of `graph<false>` (rms, read, unit code times sqrt(C), the anchor row's code from the codebook, gate/pred/prev, the message shifted one row, `x += rms * write m`), keeping the last layer's x, rms and gate code; `build_dspine_lattice` writes DFlash2's lattice layout (row r: top-k candidates, then the score of each candidate after each candidate of row r-1: the full head's logit of the row with the last write redone using that token's code). `common/speculative.cpp` reads it as DFlash2 (`selector_top_k > 0`). Converter: `DSpineModel` in `conversion/qwen.py` (config checks as FLYX's, stacked reads/writes split per layer, version tensors must be 1, the terminal projection must be zero).
- **Upstream files:** `src/llama-arch.{h,cpp}`, `src/llama-hparams.h`, `src/llama-model.h`, `src/models/dflash.cpp`, `src/llama-context.cpp` (graph node estimate), `conversion/{__init__,qwen}.py`, `gguf-py/gguf/{constants,gguf_writer}.py`.
- **Re-check on rebase:** the DFlash `graph<false>` layer loop and its selector call; `build_dflash2_selector`'s lattice layout (the walk in `common/speculative.cpp` reads both).
- **Tests:** `lamplight/tests/dspine.py` (Dec 3, cloud CPU: all passed).

### 0266-drafter-rings: a drafter's memory as a sliding ring (off unless LLAMA_DRAFT_WINDOW)
- **Why:** FLYX (enwove/flyx, Apache-2.0) keeps its MTP layer's exact window as a ring (`mtp_window`, `mtp_ring`). A drafter's cache at the full context is memory the card could use for the target's.
- **How:** `llama_cparams::draft_window`, set in the `llama_context` constructor from `LLAMA_DRAFT_WINDOW` for an MTP context (`LLAMA_CONTEXT_TYPE_MTP`) or a DFLASH/EAGLE3 model. `llama_model::create_memory`, plain-cache branch (no SWA of the model's own): the cache gets `n_swa = window`, `LLAMA_SWA_TYPE_STANDARD`, and `GGML_PAD(min(n_ctx_seq, window*(unified ? n_seq_max : 1) + n_ubatch), 256)` cells, as `llama_kv_cache_iswa` sizes its SWA cache; the cache's own window masks and frees cells. Logs "drafter memory: a ring of N cells".
- **Upstream files:** `src/llama-cparams.h`, `src/llama-context.cpp`, `src/llama-model.cpp`.
- **Re-check on rebase:** `create_memory`'s default branch (the plain `llama_kv_cache` call) and which branch MTP contexts of hybrid brains take.
- **Tests:** `lamplight/tests/dspine.py` (window part), `lamplight/tests/draft-window.py` (Dec 3, cloud CPU: all passed).

### 0267-drafter-requant: draft weights quantized once into a cached copy (off unless LLAMA_DRAFT_WEIGHTS)
- **Why:** FLYX (enwove/flyx, Apache-2.0) loads drafters at Q8_0 beside GGUF targets (`draft_weights=auto`); published DFlash2, DSpine and EAGLE-4 drafters are bf16, twice the bytes a draft reads.
- **How:** `common_draft_requant` in `common/speculative.cpp`, called on a single-file draft before `common_model_load` in `common_speculative_init_result`: reads the GGUF header (`gguf_init_from_file`, no data), returns the path unchanged when the key is unset or unknown or nothing is float; else quantizes with `llama_model_quantize` (`pure`, the key's ftype, `tt_overrides`: every already-quantized tensor at its own type, `dspine_|selector_|markov_|cand_|lilicorr_|conv_base|conv_proj` at F16) to `<stem>.lamplight-<type>.gguf.part`, renames it, and loads it; a copy at least as new as the draft is reused.
- **Upstream files:** `common/speculative.cpp`.
- **Re-check on rebase:** `common_speculative_init_result`'s draft load; `llama_model_quantize_params` fields.
- **Tests:** `lamplight/tests/dspine.py`, requant part (Dec 3, cloud CPU: all passed).
### 0268-session-keys: a slot per named session (`LLAMA_SESSION_KEY=1`), from FLYX
- **Why:** coding agents (Claude Code, Codex, sub-agents) share a long system prompt and often the first question; choosing slots by prompt alone puts two sessions on one slot, so each pushes the other's chat out and every turn reads the whole prompt again. FLYX (enwove/flyx, Apache-2.0) keys slots by the client's session header.
- **How:** `server-common.cpp` `lamplight_session_key()`: header (case-insensitive) or `prompt_cache_key`, trimmed, at most 512 bytes, no control bytes; SHA-256 of length-framed value + agent id, first 32 hex digits (`vendor::hash` linked into `server-context`). `server-task.h` `task_params::session_key`. `server-context.cpp`: `server_slot::session_owner` (set in `launch_slot_with_task`), `get_keyed_slot()` (own slot that the prompt continues: whole history or at least half kept; then an open slot; then a slot to take over), called from `get_available_slot()` before the similarity pick; the prompt cache update rules after it are unchanged.
- **Words:** no change (slot choice only).
- **Upstream files:** `tools/server/server-context.cpp`, `server-common.{h,cpp}`, `server-task.h`, `tools/server/CMakeLists.txt`.
- **Re-check on rebase:** upstream moved slot choice into a scheduler after b12359 (see 0129); port `get_keyed_slot()` there.
- **Tests:** `lamplight/tests/session-keys.py` (with 0269 and 0270).

### 0269-queue-limits: bounded wait for a slot (`LLAMA_QUEUE_LIMIT`, `LLAMA_QUEUE_TIMEOUT_MS`), from FLYX
- **Why:** with every slot busy, llama-server defers new requests without limit; a client waits forever. FLYX bounds the queue and the wait.
- **How:** `server_task::t_deferred_ms` (set on the first `server_queue::defer`). `server_queue::take_deferred_if()` takes waiting tasks out (deferred, or popped back to the main queue to retry). `server-context.cpp`: past the limit a new task gets `ERROR_TYPE_UNAVAILABLE` (503) instead of being deferred; `expire_waiting()` at the top of `update_slots()` answers tasks that waited too long.
- **Words:** no change.
- **Upstream files:** `tools/server/server-context.cpp`, `server-queue.{h,cpp}`, `server-task.h`.
- **Re-check on rebase:** the deferred queue's shape (`queue_tasks_deferred`, `pop_deferred_task`).
- **Tests:** `lamplight/tests/session-keys.py`.

### 0270-supersede: a retry ends the request it repeats (`LLAMA_SUPERSEDE=1`), from FLYX
- **Why:** an agent that times out and retries, or sends a follow-up without waiting, leaves the first request generating into the void and holding its slot; the retry then waits for it.
- **How:** `server-context.cpp` `supersede_for()` before slot choice (first try only): running slots of the same session key, and waiting tasks of that key (`take_deferred_if`), whose prompt the new one continues (`lamplight_continues_prompt`: all of it but at most 16 trailing tokens, the generation prompt) get `send_error(..., ERROR_TYPE_INVALID_REQUEST)` "superseded" and `slot.release()`. Parent/child (n > 1) tasks are left alone.
- **Words:** no change.
- **Upstream files:** `tools/server/server-context.cpp`, `server-queue.h`.
- **Re-check on rebase:** with 0268.
- **Tests:** `lamplight/tests/session-keys.py` (0268, 0269 and 0270; needs a tiny brain, `test-llama-archs -a '^llama$' -o DIR`, with `llama.context_length` raised to 8192).

### 0271-grammar-check: backend sampling kept with a grammar, the host checks each word (`LLAMA_GRAMMAR_CHECK=1`), from FLYX
- **Why:** `common_sampler_init` turned backend sampling off whenever a request had a grammar, so tool-call and JSON requests lost it for every word, though the grammar only ever rejects a few. FLYX checks a round's words against the grammar after the round and chooses again only at the first rejected word.
- **How:** libllama: `llama_set_sampler_keep_logits(ctx, seq, keep)` (a `std::set` beside `sampling.samplers`; `needs_raw_logits()` also copies the raw logits when an output's sequence is in it) and `llama_get_logits_raw_ith()` (`llama_get_logits_ith` returns the backend sampler's filtered list when there is one). common: `common_sampler::grammar_check`, `set_logits_raw()`, `apply_chain_on_host()` (a chain attached to the backend skips its backend samplers in `apply`, so each sampler is applied by hand); `common_sampler_sample` checks a backend-chosen token with the grammar and on rejection runs grammar + chain on the raw logits (`grammar_first` callers always get the host's choice under the grammar). Server: after `llama_set_sampler`, `llama_set_sampler_keep_logits(ctx, slot, backend && grammar_check)`; reset on slot reset.
- **Words:** the same as host sampling with the grammar (greedy checked; with temperature the backend's random draw differs from the host's, as backend sampling always did).
- **Upstream files:** `include/llama.h`, `src/llama-context.{h,cpp}`, `common/sampling.{h,cpp}`, `tools/server/server-context.cpp`.
- **Re-check on rebase:** upstream's backend sampling is young (`[EXPERIMENTAL]`); if upstream lets grammars run on the backend, drop this.
- **Tests:** `lamplight/tests/grammar-check.py` (6 checks, CPU, tiny brain).

### 0272-documents: PDF and Office documents in chat requests (`LLAMA_DOCUMENTS=1`), FLYX's readers
- **Why:** agents send documents (Claude Code's Read of a PDF arrives as a `document` block in a tool result; Codex sends `input_file`); llama-server refused them. FLYX reads them in C++ with tight limits.
- **How:** `tools/server/flyx/core/document/*`: FLYX f9098de, unchanged (Apache-2.0; `flyx/LICENSE`, `flyx/NOTICE`, `flyx/README.lamplight.md`), built as the C++20 static library `flyx-document`. `tools/server/flyx/core/{interfaces,vision,os,hub,resources}/*.h`: Lamplight's small stand-ins for the FLYX headers it includes (content parts, a clock, SHA-256 over `vendor::hash`, no core ledger, no image decoding). `server-documents.{h,cpp}`: `server_document_text()` (data URI or base64 or text -> `flyx::document::to_parts`, text only). `server-common.cpp`: `server_file_part_text()`; `oaicompat_content_load_media()` turns a `file` part into a `text` part. `server-chat.cpp`: Responses `input_file` -> `file` part; Anthropic `document` (base64, text or content source; `title`, `context`, `pages`) -> `file` part, or straight to text inside a `tool_result`.
- **Words:** no change for requests without documents. llama.cpp's templates join a message's text parts with a line break, so a blank line follows `</document>` when more text comes after it (FLYX gives none); the document text itself is FLYX's byte for byte.
- **Upstream files:** `tools/server/CMakeLists.txt`, `server-common.{h,cpp}`, `server-chat.cpp`.
- **Re-check on rebase:** the content-part loop in `oaicompat_content_load_media` and the Anthropic/Responses converters. To update the readers, copy FLYX's `core/document/*` again.
- **Tests:** `lamplight/tests/documents.py` (13 checks, adapted from FLYX's `documents.py`: PDF, .docx, .pptx, .xlsx, text with context, a tool result's PDF, pages, URL refused, damaged file, off).

### 0232-flyx-rounds: FLYX's 1-16 row kernels on GGUF block weights (`GGML_CUDA_FLYX_ROUNDS=1`)
- **Why:** FLYX (enwove/flyx, Apache-2.0) writes ~1.2x faster than Lamplight plain on our 27B on a 5070 Ti (69 vs 58 t/s plain, both measured on the same card); its round kernels should be much of that, unproven in our lab, as we have yet to test.
- **Key:** `GGML_CUDA_FLYX_ROUNDS=1` (off by default). `GGML_CUDA_PDL=0` also turns off FLYX's dependent launches. Build: `GGML_CUDA_FLYX` (CMake, on; needs a CUDA arch of 80 or newer in the list).
- **How:** `ggml/src/ggml-cuda/flyx/` holds FLYX's round kernels, decoder tables and tuning tables (see its `LAMPLIGHT.md` for what changed), built as a static library without `-use_fast_math`. `ggml-cuda.cu`: the buffer type `CUDA<n>_FLYX` (offered through `ggml_backend_dev_get_extra_bufts`), which packs a weight on upload and unpacks it on read; `supports_op` lets only MUL_MAT (src0 a whole, 2-D, supported weight; f32 src1/dst) read it; `ggml_cuda_mul_mat` sends it to `ggml_cuda_flyx_mul_mat`: 1-16 rows run FLYX's staging kernel and round kernel, more rows unpack into pool scratch and run `ggml_cuda_mul_mat`. The fusions that read src0 directly skip FLYX weights. `src/llama-model.cpp` `make_gpu_buft_list`: extra buffer types before the default one, so a weight lands in the FLYX buffer when its op allows it.
- **Left out (next patches, 0233-0241):** FLYX's SwiGLU epilogue (`round_glu`), stacked launches (gate+up, q/k/v in one), the side stream, its prefill kernel, the fused GDN round, qwen4exp hyper-connections, fused producer staging. PDL is already upstream ggml-cuda's.
- **For Vulkan (lane 3):** the ideas that carry over: 8-bit rows with sums per 16 staged once per pass; weight payload/scales split so each lane loads aligned 16-byte chunks; per-card tables picking rows-per-warp and columns-per-block by row count; a split-K pass with a last-block-sums counter for few rows and wide K. The kernels themselves (int8 MMA via inline PTX, cp.async) are CUDA-only.
- **Limits:** one CUDA card; sm_80+; brains that read a matrix weight through a view are not supported with the key on.
- **Types FLYX can't pack** (Q1_0, F16 ...) in a FLYX buffer stay plain ggml bytes: `ggml_cuda_flyx_packs(t)` decides, and only packed tensors take the FLYX paths (set/get/memset, `supports_op`, `ggml_cuda_is_flyx`). 0230 makes its Q1_0 head copy in the output head's buffer type, which crashed with a divide by zero before.
- **Words:** not bit-identical with the key off (other summing order); identical across row counts.
- **Tests (Dec 3, cloud, no card):** the FLYX library builds for sm_86 and sm_120a with CUDA 13.5 and has no missing symbols; `ggml-cuda.cu` and `llama-model.cpp` compile; the pack/unpack round trip and the device unpack's byte map are right for all 21 types (`flyx/lamplight_blocks.cu` test, 37 random blocks each). Not run on a card yet. On the 5070 Ti: `GGML_CUDA_FLYX_ROUNDS=1` vs unset with the 27B UD-IQ3_XXS: llama-bench `-p 0 -n 128`, MTP on and off, and KLD against key-off logits. Unproven in our lab, as we have yet to test.
- **Re-check on rebase:** `make_gpu_buft_list`, the fusion checks in `ggml-cuda.cu`, and `ggml_backend_buffer_i` (new members). The FLYX buffer type is told apart by its address, never by a function pointer: MSVC folds identical functions (Dec 3, npc: every CUDA buffer was taken for a FLYX one, so the 27B stopped at load even with the key off).


### 0233-flyx-stage-once: one 8-bit staging per shared input (`GGML_CUDA_FLYX_STAGE_ONCE=1`)
- **Why:** the Dec 3 npc profile (`bob-wip/flyx/profile/`) found ~1,900 kernels a token against FLYX's ~600; ~470 of ours were 0232's staging kernels, one before every round, though q/k/v, gate/up and a delta-net layer's qkv/z/b/a share an input.
- **Key:** `GGML_CUDA_FLYX_STAGE_ONCE=1` (off by default), with 0232's key on. Lossless (the same staged bits feed the same kernels).
- **How:** `flyx/lamplight_blocks.cu` splits `round()` into `round_stage()` and `round_gemm()`. `ggml-cuda.cu`: `ggml_cuda_flyx_stage` holds one entry a backend context (the last staged src1: tensor, data address, K, rows, row stride) and its buffer, which is allocated once (outside graph capture, for 16 rows of the device's widest FLYX weight, `k_max`, from `get_alloc_size`) and never moved, since captured graphs keep its address. `ggml_cuda_flyx_mul_mat` stages only when the entry differs. `graph_compute` clears the entry at its start; `ggml_backend_cuda_free` frees the buffer. Stream 0 only (concurrent branches take the pool as before).
- **Re-check on rebase:** the start of `ggml_backend_cuda_graph_compute` and `ggml_backend_cuda_free`.
- **Tests:** compiles (cloud). On npc: kernels per token and t/s with the key on and off (3 repeats each), and the same words with it on and off. Unproven in our lab, as we have yet to test.

### 0234-flyx-norm-q8: residual add + RMS norm + 8-bit staging in one kernel (`GGML_CUDA_FLYX_NORM_Q8=1`)
- **Why:** the Dec 3 npc kernel list: every layer ran `add | rms_norm | stage_q8 | round` twice, where FLYX runs `k_rmsnorm_q8 | round`.
- **Key:** `GGML_CUDA_FLYX_NORM_Q8=1` (off by default), with `GGML_CUDA_FLYX_STAGE_ONCE=1` and `GGML_CUDA_FLYX_ROUNDS=1`.
- **How:** `ggml-cuda/flyx-norm.cu` `k_flyx_add_rms_norm_q8`: one block a row, ggml's vectorized `rms_norm_f32` block sizes and order (so the sums are the same), writes the ADD's and MUL's outputs and the rows in 8 bits where 0233's stage entry keeps them (`round_q8_planes`, FLYX's `round_q8_at` layout). `ggml-cuda.cu` `ggml_cuda_try_fuse_flyx_norm_q8`, first in `ggml_cuda_try_fuse` at an ADD: `ggml_can_fuse_subgraph({ADD, RMS_NORM, MUL}, outputs {ADD, MUL})`, f32 contiguous 1-16 rows, a one-row f32 weight, a FLYX MUL_MAT on the product within 9 nodes, the MUL's output overlapping none of add, a, b or the weight (the ADD may be in place: ggml's generic `ggml_cuda_check_fusion_memory_ranges` refused that, so the first A/B never fused), stream 0 only. It then sets the stage entry to the MUL's output, so that round skips its staging.
- **Words:** the same bits as without it (unproven in our lab, as we have yet to test).
- **Re-check on rebase:** `rms_norm_f32_dispatch`'s vectorized block sizes and `rms_norm_f32`'s do_vec arithmetic (norm.cu): the fused kernel must match them.

### 0252-kv-strata: StrataFlux past the split (`LLAMA_KV_STRATA`, Turbo only)
- **Keys:** `LLAMA_KV_STRATA=<type>`; `LLAMA_KV_STRATA_MIN` and `LLAMA_KV_STRATA_MAX` (defaults 32 and 256) are the lower and upper bounds of how many cells it picks per word; also `_DENOM`, `_RECENT`, `_ROWS`.
- **What:** off unless `LLAMA_KV_STRATA=<type>` (with 0036's `LLAMA_KV_SPLIT=N`); lossy, so Turbo only. StrataFlux attention past the split, ported from FLYX (enwove/flyx, Apache-2.0, `attention_strata.cu`; StrataFlux: Hyun et al., 2026). The card keeps a low-bit, rotated copy of every cell (`q2_kv`, `q3_0`, `q4_0` or `q8_0`, laid out head by head). Writing past the split, each row's query scans the whole copy on the card, each KV head picks its most attended cells (`clamp(n/LLAMA_KV_STRATA_DENOM, MIN, MAX)`, defaults 16, 32, 256; the newest `LLAMA_KV_STRATA_RECENT`=64 always), the processor reads only those cells' exact K and V from RAM, and the copy's attention is corrected with them (equation 8). That part is merged with the exact attention over the card's own cells by their log-sum-exps. Up to `LLAMA_KV_STRATA_ROWS`=16 rows a batch (guess-ahead rounds), each row on its own, so a row's words never depend on the batch. K and V rotation is forced on so cache, copy and query share one basis. A save/restore makes the copy again from RAM; a K shift marks it stale and the layer reads as the split alone. Built only from ggml ops every backend has (CPU, CUDA, Vulkan); a card that can't run them on the copy's type logs `!!! LLAMA_KV_STRATA NOT USED on <card>: it can't run <op>` and reads the RAM copy on the card. NOT USED without the split or for an unknown type. FLYX's other memory items were already in Lamplight: compact GDN state slots are upstream's rs_replay (0130 `LLAMA_RS_REPLAY=1`), load-time session reserve is llama.cpp's KV at load plus 0193 `LLAMA_RESERVE_AT_LOAD`, and its VMM tiering (card plus pinned RAM in one range) is what 0036 plus this patch do. Gain unproven in our lab, as we have yet to test. Test: `tests/kv-strata.py` (with every cell picked the words match the split alone: single rows, 8-row batches, Qwen 3.5's hybrid kind, the server's save/restore, Vulkan on lavapipe; its Vulkan checks need 0254 and 0256).

### 0253-prompt-cache-disk: the prompt cache spills to disk (`LLAMA_CACHE_DISK`)
- **What:** off unless `LLAMA_CACHE_DISK=DIR[:GiB]` (default 16 GiB). After FLYX's `--kv-disk` (enwove/flyx, Apache-2.0). What llama-server's prompt cache (`--cache-ram`) would drop to make room goes to a file in DIR instead (`lamplight-prompt-*.bin`: the tokens, the draft tokens and every checkpoint), and comes back when a prompt picks it. Oldest files go first when the folder's budget is full; the files go when the server stops. A chat bigger than `--cache-ram` itself now goes straight to disk instead of being skipped. A folder it can't use logs `!!! LLAMA_CACHE_DISK=... NOT USED` and the cache works as before. Lossless (the same bytes come back). Fits the RAM guard: RAM is shed to disk instead of lost. Gain unproven in our lab, as we have yet to test. Test: `tests/prompt-cache-disk.py`.

### 0254-kv-split-vulkan-quant: the split runs on Vulkan with a quantized cache (on, a fix)
- **What:** on (a fix). 0036's split stopped on Vulkan with a quantized cache (`q8_0`, `q4_0` ...) at the first word past the split: the card's part scores its keys with the heads apart, a layout Vulkan's quantized product refuses (`GGML_ASSERT(ggml_vk_dim01_contiguous(src0) ...)`). When the card can't take it, its part is turned to f32 first. CUDA and the processor are unchanged. Found by 0252's Vulkan test. Note: on lavapipe the split's words drift from the whole chat on the card on the random test brain from early on (f16 too, before and after this fix); flash attention with sinks passes `test-backend-ops` there, so it looks like rounding on near ties, unproven in our lab, as we have yet to test on a real Vulkan card.

### 0255-cuda-q2_kv-mmvq: a CUDA vector kernel for the 2-bit copy (on, speed only)
- **What:** on (speed only). A CUDA vector kernel for `q2_kv` (0046), the 2-bit copy 0252 scans every word: one thread a block, each code byte spread to four bytes and met with four q8_1 bytes in a `dp4a`, so the copy is read once instead of unpacked in full through cuBLAS every word. Up to `MMVQ_MAX_BATCH_SIZE` columns; bigger batches still go to cuBLAS. Same results as the dequantized product up to rounding. Compiled for sm_86 and sm_120 (Dec 3, cloud, no card); speed unproven in our lab, as we have yet to test. Test: `test-backend-ops -o MUL_MAT -p q2_kv` (two new cases).

### 0256-vulkan-q2_kv-dmmv: Vulkan vector products for q2_kv and q3_0 (on)
- **What:** on. Vulkan vector products for `q2_kv` and `q3_0` (0046, 0038), so 0252 can scan a 2-bit or 3-bit copy on a Vulkan card (before, it fell back with `NOT USED ... a vector product`). The generic `mul_mat_vec.comp` with 0135's dequantizers, all three reduction modes, f32 and f16 B; `supports_op` allows these types only where the vector path runs (one column, or up to the device's column limit). Test: `test-backend-ops -o MUL_MAT -p "q2_kv|q3_0"` on lavapipe (4 of 4), `tests/kv-strata.py` (Vulkan q2_kv and q3_0 copies used, words match).

### 0242-vk-round-rows: rounds of up to 16 rows on Vulkan's matrix-vector kernels (`GGML_VK_ROUND_ROWS=N`)
- **Why:** FLYX (enwove/flyx, Apache-2.0) verifies 1..16-row speculative rounds with kernels that read each weight once for all rows; Vulkan stopped at 8 rows (4 on coopmat2), so wider rounds read the weights tile by tile.
- **How:** `mul_mat_vec_max_cols` is 16 (pipeline arrays and creation loop; pipelines compile lazily), `mul_mat_vec_default_cols` = 8 keeps upstream's limit. `ggml_vk_round_rows()` reads `GGML_VK_ROUND_ROWS`; `ggml_vk_mul_mat_vec_max_cols()` returns it when set. `ggml_vk_mul_mat_vec_cols_fit()` (cols x rows a workgroup x subgroup x 4 threads x 4 bytes <= maxComputeSharedMemorySize) guards widths over 8. `ggml_vk_use_mul_mat_vec_id` takes up to max(8, round rows) tokens. The `dst->ne[0] == 1` swap path keeps upstream's 8.
- **Key:** `GGML_VK_ROUND_ROWS=N` (1..16); unset = upstream.
- **Upstream files:** `ggml/src/ggml-vulkan/{ggml-vulkan.cpp,ggml-vulkan-types.h}`.
- **Re-check on rebase:** new matrix-vector shaders whose shared memory grows with NUM_COLS; upstream changing `mul_mat_vec_max_cols`.
- **Tests:** see 0243 (`test-round-rows`, `test-backend-ops` 9..16 rows).

### 0243-vk-exact-rounds: a row's result does not depend on its round (`GGML_VK_EXACT_ROUNDS=1`)
- **Why:** greedy guess-ahead keeps its words only when a verified row's logits are the bits of decoding that token alone. FLYX (enwove/flyx, Apache-2.0) builds every round kernel that way. On Vulkan, rows 9..16 switched from the matrix-vector to the tiled kernels, the MMVQ choice changed between 1 and 2+ rows, IQ3_S changed threads a block at 5 columns, and flash attention's split-K (and, for one-head attention, its tile) followed the token count.
- **How:** `ggml_vk_exact_rounds()`; `ggml_vk_round_rows()` returns 16 under it. `ggml_vk_should_use_mmvq`: n <= 16 is decided as n = 1. `ggml_vk_flash_attn`: `exact_round` (key on, <= 16 tokens) lets the GQA layout take up to 16 tokens, computes split_k with workgroups_x (or Tr) = 1 and then splits K/V at fixed 256-position steps (split_kv = 256 rounded to the alignment), tunes gqa_ratio 1 with N = 1, turns off sparse gather, the 0205 fold and the Xe path. `mul_mat_vec_iq3_s.comp`: spec constant 3 `FIXED_TPB` (16 under the key). `mul_mat_vec.comp`: spec constant 4 `EXACT_SUMS` writes the K_PER_ITER 8 sums as explicit fma chains; every f32/f16 matrix-vector pipeline gets ids 3 and 4 (unused ids are ignored by Vulkan). The per-column sums of the matrix-vector shaders already do not depend on NUM_COLS or NUM_ROWS.
- **Key:** `GGML_VK_EXACT_ROUNDS=1`.
- **Upstream files:** `ggml/src/ggml-vulkan/{ggml-vulkan.cpp,vulkan-shaders/mul_mat_vec_iq3_s.comp}`, `tests/CMakeLists.txt`; new `tests/test-round-rows.cpp`.
- **Re-check on rebase:** any new N-dependent choice in `ggml_vk_flash_attn` or `ggml_vk_should_use_mmvq`; matrix-vector shaders whose per-thread split depends on NUM_COLS (run `test-round-rows Vulkan0 --exact`).
- **Tests:** `test-round-rows Vulkan0 --exact` (fails on any differing bit); `test-backend-ops` with the key on.

### 0624-float-mul-f32: products of float weights in 32 bits, for measuring (`GGML_FLOAT_MUL_F32=1`)

- **CUDA:** `ggml-cuda/common.cuh` `ggml_cuda_float_mul_f32` (the key) and `cublas_handle` (no TF32); `mmf.cu` `ggml_cuda_should_use_mmf` says no; `ggml-cuda.cu` `ggml_cuda_mul_mat_cublas` (compute type) and `ggml_cuda_mul_mat_id` (`type_src1_sorted`); `mmvf.cu` (accumulation type, twice); `solve_tri.cu` sets the math mode back.
- **Vulkan:** `ggml-vulkan.cpp` `ggml_vk_float_mul_f32` (the key), the block ahead of the tile selectors in `ggml_vk_load_shaders`, `ggml_vk_float_f32_pipelines`, `f32_map` in `ggml_vk_mul_mat_q_f16` and `ggml_vk_mul_mat_id_q_f16`; `ggml-vulkan-types.h` `vk_matmul_pipeline_key::float_f32`; shaders `matmul_bf16_f32_fp32` and `matmul_id_bf16_f32_fp32` (`vulkan-shaders-gen.cpp`), `B_TO_FLOAT_TYPE` in `mul_mm_funcs.glsl`.
- **Off:** every path is as before.
- **Re-check on rebase:** a new CUDA float kernel or a new caller of `ggml_cuda_should_use_mmf`; `ggml_cuda_mul_mat_id_needs_sync` must agree with `ggml_cuda_mul_mat_id` (both ask `ggml_cuda_should_use_mmf`); new uses of `f16_type` or of the staged input's size in the two Vulkan functions.
- **Test:** `lamplight/tests/float-mul-f32.py`, `float-mul-f32-step.cpp`.

### 0625-input-sums-op: sums of x x^T of what a matrix reads, beside the graph (`llama_set_input_sums`, `ggml_add_gram`)

- **ggml:** `GGML_OP_ADD_GRAM` at the END of the op list (`ggml.h`, `ggml.c`; RPC wire number 110 in `ggml-rpc.cpp`, `ggml-rpc.h`). src[0] = x, src[1] = picks or none, op_params[0] = the first expert of these sums; the result is a view of the sums [n, n + 1, experts]. Lower triangle only; the last row's first number is the row count, a u32.
- **Kernels:** `ggml-cpu/ops.cpp` `ggml_compute_forward_add_gram`; `ggml-cuda/add-gram.{cu,cuh}`; `vulkan-shaders/add_gram.comp` (`ADD_GRAM_LIST` = the first pass) with `ggml_vk_add_gram` in `ggml-vulkan.cpp`. Card kernels: pass one lists each expert's rows (at most one a token, so a token's picks must differ), pass two makes tiles of 32 x 32.
- **Engine:** `include/llama.h` `llama_input_sum`, `llama_set_input_sums`; `src/llama-context.cpp` `set_input_sums` (also `graph_max_nodes`); `src/llama-cparams.h` `input_sums`, `input_sums_gen` (graph reuse); `src/llama-graph.cpp` `llm_graph_result::place_input_sums`, called last in `llama_model::build_graph`: finds the listed weights by name in `MUL_MAT` and `MUL_MAT_ID` nodes, so no architecture needs code. `picks_end` (set in `build_moe_ffn`): a node that reads picks waits for the end of the router's merged kernel.
- **Off:** `cparams.input_sums` is null and nothing is added.
- **Limits:** other backends don't know the op. Weights read through the MoE cache go by the cache's names and slots, so they are not found.
- **Re-check on rebase:** new ops upstream go before ours in the wire list (`bob_wire_ops`), `GGML_OP_COUNT` asserts; what 0551 says about nodes that only watch.
- **Tests:** `test-backend-ops -o ADD_GRAM`; 0626's.

### 0626-input-sums-tool: `llama-input-sums` writes those sums for a text (lab only)

- **Where:** new `tools/input-sums/`; `tools/CMakeLists.txt`; in the downloads: `.github/workflows/lamplight.yml`, `lamplight/ci/linux-build.sh` (as 0566).
- **How:** the first step runs under an eval callback that stops at nothing (`on_node`): it notes which weights are read, which of them read the same input, and where that input lies. `sums_piece` = some experts of one input, at most 1 GiB; each pass takes as many as there is room for. `biggest_layer` makes `-fit` leave room before the brain loads. `probe_rows`: the first step asks for one output, so inputs with fewer rows belong to layers that need all outputs.
- **Tests:** `lamplight/tests/input-sums.py`, `input-sums-step.cpp` (`compare` sets two runs side by side).

### 0627-squeeze-card-notes: 0624 to 0626's card results in their notes

- Words only (`PATCHES.md`, `CAPABILITIES.md`). On a rebase: nothing to move.

### 0552-cuda-exact-rounds: a row's result does not depend on its round on NVIDIA cards (`GGML_CUDA_EXACT_ROUNDS=1`)
- **Where:** `ggml/src/ggml-cuda/common.cuh` (`ggml_cuda_exact_rounds`, `_products`, `_unfuse`, `GGML_CUDA_EXACT_MAX_ROWS`, `exact_paused`); `fattn-common.cuh` (`ggml_cuda_fattn_exact_rounds`, `exact_split`: 256 K/V positions a block) and `fattn.cu` (kernel and tile choice); `ggml-cuda.cu` (`ggml_cuda_exact_unfused` in every matrix-product fusion check and before 0434's groups, the row split at the top of `ggml_cuda_mul_mat` after the FLYX branch, `ggml_cuda_exact_ids_split` in `ggml_cuda_mul_mat_id` and `_needs_sync`, `ggml_backend_cuda_set_exact_rounds`); `mmvq.cu` `ggml_cuda_mmvq_exact_cols`; `src/llama-context.cpp` (a guesser's context pauses it); `src/llama-model-loader.cpp` (`g_head_may_pack`: the target's head may go in the FLYX buffer); `common/speculative.cpp` (`spec_exact_rows_cap`, 15 guesses).
- **Key:** `GGML_CUDA_EXACT_ROUNDS=1`; parts: `GGML_CUDA_EXACT_PRODUCTS=0`, `GGML_CUDA_EXACT_UNFUSE=0`. Best with 0232 and 0233.
- **Relies on:** `calc_nwarps` in `mmvq.cu` deciding the sum order (GB10 and rows of 4096 or less, the small_k kernels, take one row a launch); `ggml_cuda_should_use_mmq_few`.
- **Re-check on rebase:** new matrix-product fusions (they need the `ggml_cuda_exact_unfused` check), new choices by row count in `fattn.cu`, `mmvq.cu`, `mmid.cu`; new guesser architectures in the `llama-context.cpp` list.
- **Tests:** `test-round-rows CUDA0 --exact`; `lamplight/tests/round-graph.cpp` (build line in its first comment).

### 0553-vk-exact-8bit: 0243 for 8-bit activations and the norm fusion (`GGML_VK_EXACT_ROUNDS=1`)
- **Where:** `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vecq.comp` (spec constant 4 `EXACT_SUMS`) and `mul_mat_vecq_funcs.glsl` (`mmvq_add_dot_product`, `mul_q8_1`: explicit fma chains under it); `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (`exact_ids` for the MMVQ pipelines; the ADD + RMS_NORM merge skipped under `ggml_vk_exact_rounds()`).
- **Key:** `GGML_VK_EXACT_ROUNDS=1`.
- **Re-check on rebase:** a new type in `mul_mat_vecq_funcs.glsl` needs its `EXACT_SUMS` branch; new fusions that fire for one row only.
- **Tests:** `test-round-rows Vulkan0 --exact`; `test-backend-ops -o MUL_MAT` with the key on and off.

### 0554-vk-rounds-q8: 8-bit activations for IQ2 and IQ3 rounds (`GGML_VK_ROUNDS_Q8=1`)
- **Where:** new `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vecq_iq23.comp`; `vulkan-shaders-gen.cpp` (`is_iq23_quant`, `arr_dmmv_<type>_q8_1_f32_*`); `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (`ggml_vk_rounds_q8`, `ggml_vk_should_use_mmvq` before 0244's table, the five pipelines beside the other MMVQ ones, the Q8_1 type list in `ggml_vk_get_dequantize_mul_mat_vec`).
- **Key:** `GGML_VK_ROUNDS_Q8=1`; `GGML_VK_FORCE_MMVQ` and `GGML_VK_DISABLE_MMVQ` win.
- **Relies on:** the grids in `types.glsl` (`iq2xxs_grid`, `iq3s_grid` ...), `block_q8_1_x4`, `reduce_result` in `mul_mat_vec_base.glsl`. A shader compiler without `GL_EXT_integer_dot_product` (Ubuntu 24.04's glslc) builds none of the 8-bit shaders and tests pass without running them: look for "GL_EXT_integer_dot_product supported" in the configure log.
- **Re-check on rebase:** upstream adding its own IQ2/IQ3 MMVQ shaders (drop ours if they win); no expert (`_id`) version here.
- **Tests:** `test-round-rows Vulkan0 --exact -v` (the "row 0 alone" line changes with the key), `test-backend-ops test|perf -o MUL_MAT`.

### 0555-guppi-dense-rounds: GUPPI turns the exact rounds on for dense brains with a DFlash guesser (CUDA 0552 + 0232 + 0233; Vulkan 0243 + 0554)
- **Where:** `tools/server/server-guppi.cpp`, `guppi_plan_load`, after the share-work block (0466).
- **Key:** `LLAMA_GUPPI_ROUNDS=0` off, `=1` for every guesser; a hand-set key of the three wins.
- **Relies on:** the keys being read once, at the first tensor placed or product run (CUDA) or when the card is made (Vulkan, `ggml_backend_vk_device_made`), so the block must stay before the picture reader's and GUPPI's first measure.
- **Tests:** `lamplight/tests/guppi.py` (0555 lines).

### 0581-vk-grid-q8: 8-bit activations for IQ4_NL and for IQ2, IQ3 and IQ4_NL experts (`GGML_VK_ROUNDS_Q8=1`)

- **Shaders:** `vulkan-shaders/mul_mat_vecq.comp` + `mul_mat_vecq_funcs.glsl` (IQ4_NL, 32 weights an iteration), `mul_mat_vecq_iq23.comp` with `MUL_MAT_ID`; the code that decodes one group of 8 weights moved to `mul_mat_vecq_iq23_group.glsl`, which 0582 includes too. `vulkan-shaders-gen.cpp`: the `_id` variants and the IQ4_NL ones.
- **Host:** `ggml-vulkan.cpp` pipelines in `ggml_vk_load_shaders`, type lists in `ggml_vk_get_dequantize_mul_mat_vec` and `_id`, `ggml_vk_should_use_mmvq` (the key).
- **Tests:** `test-backend-ops -o MUL_MAT_ID` / `MUL_MAT` with the key; software Vulkan needs `GGML_VK_SLOW_INT_DOT=1` and a glslc with integer dot products (see 0554).
- **Rebase:** upstream has its own IQ2 / IQ3 kernels since #34121; keep ours unless theirs wins on a card.

### 0582-vk-moe-fuse-q8: 0433's merged expert kernels with 8-bit activations (`GGML_VK_MOE_FUSE=1 GGML_VK_ROUNDS_Q8=1`)

- **Shaders:** `mul_mat_vec_moe.comp` (`MOE_Q8`: binding 0 holds the 8-bit rows), `mul_mat_vec_moe_dot.glsl` `rows_dot`.
- **Host:** `ggml-vulkan-types.h` `vk_moe_vec_key.q8`; `ggml-vulkan.cpp` `ggml_vk_moe_q8` (does this product take it), `ggml_vk_moe_vec_q8_shader`, `ggml_vk_moe_activations` (converts a layer's input once, into `prealloc_y`), and the gate + up check in `ggml_vk_moe_tensors_ok`.
- **Tests:** `lamplight/tests/vk-moe-fuse.py` section 3; `test-backend-ops -o MOE_GATE_UP` / `MOE_DOWN_SUM`.

### 0587-guppi-vk-q8, 0588-guppi-prompt-skip: GUPPI turns 0581/0582 and 0584 on (`LLAMA_GUPPI_VK_Q8=0`, `LLAMA_GUPPI_PROMPT_SKIP=0` off)

- **Where:** `tools/server/server-guppi.cpp`, right after 0555's block and before 0567's: the Vulkan key is read once, when the card is made, so it is set before the first measure (`ggml_backend_vk_device_made` guards it, as for 0555).
- **On a rebase:** keep the block ahead of anything that makes the Vulkan device.
- **Test:** `lamplight/tests/guppi.py`, rows 0587 and 0588.

### 0629-guppi-mtp-any: MTP heads in a file beside the brain, and for brains other than Qwen 4 (`LLAMA_GUPPI_MTP_ARCHS=all`, off)

- **Where:** `tools/server/server-guppi.cpp`: `guppi_mtp_beside` (finds the head's file), the `mtp_arch` block near the top of the plan, `mtp_off` after the first `measure_line()` (takes MTP back out), the gate and 0555's exact rounds. `guppi_mtp_check` (called in `tools/server/server.cpp` before the plan): MTP asked for but no MTP weights in the file. `src/llama-context.cpp` `llama_init_from_model`: an MTP context without its weights is refused instead of stopping in the graph.
- **Keys:** `LLAMA_GUPPI_MTP`, `LLAMA_GUPPI_MTP_ARCHS`, `LLAMA_GUPPI_MTP_FILE`, `LLAMA_GUPPI_MTP_CHAT_MIN`.
- **Re-check on rebase:** how upstream stores MTP heads (`nextn_predict_layers`, separate files) and whether `common_speculative` still takes the head from `draft.mparams.path`.
- **Tests:** `lamplight/tests/guppi-mtp.py`.

### 0630-one-card-once: one card seen by two backends counts once (`LLAMA_GUPPI_ONE_CARD=0` off)

- **Where:** `guppi_same_card` in `tools/server/server-guppi.{h,cpp}`; used where the plan lists its cards and in `server-context.cpp` `guppi_card_free_mib`.
- **Relies on:** `ggml_backend_dev_props.device_id` holding the PCI address on CUDA and Vulkan.
- **Tests:** none on a real card yet.

### 0631-by-hand-wins: the user's own flags stay (`LLAMA_GUPPI_HAND=0` off)

- **Where:** `common/common.h` `common_params::by_hand`, `is_by_hand`; filled in `common/arg.cpp` (environment loop and command line loop) and `common/preset.cpp` `apply_to_params`; read through `hand()` in `server-guppi.cpp`. `hand_app` there knows today's apps by `LAMPLIGHT_REFUSAL_DIAL`.
- **Re-check on rebase:** `by_hand` holds every spelling of an option; if upstream renames one (`--ctx-size`, `--ubatch-size`, ...), change the `hand("...")` calls. A new place that reads options must fill `by_hand` too.
- **Tests:** `lamplight/tests/guppi.py`, `lamplight/tests/guppi-mtp.py`.

### 0632-guppi-guess-limit: the server times its own guessing limit (`LLAMA_GUPPI_GUESS=1`, off unless set)

- **Where:** `struct guppi_guess` in `tools/server/server-guppi.{h,cpp}` (no server types, so the test builds it alone); `server-context.cpp`: `guess_tune`, the slot's `guess` seat, `round_start` before the generating loop, `limit` in `get_n_draft_max`, `drafted` and `kept`. The plan sets the most and `LLAMA_SPEC_TUNE=1`. `common/speculative.cpp`: the MTP loop stops at `dp.n_max`.
- **Relies on:** 0034's gate leaving rounds alone while `in_charge()`; one chat writing (rounds with several chats aren't timed).
- **Tests:** `lamplight/tests/guess-limit.cpp`, `lamplight/tests/guppi-mtp.py`.

### 0633-guppi-prompt-reuse: llama.cpp's prompt reuse, turned on by GUPPI (`LLAMA_GUPPI_REUSE=0` off)

- **Where:** `server-context.cpp`, at the end of the load where upstream checks `n_cache_reuse`; `live.prompt_reuse` in `/context`.
- **Re-check on rebase:** upstream's own checks around `n_cache_reuse` and `llama_memory_can_shift`.
- **Tests:** `lamplight/tests/guppi.py` (0633 rows).

### 0643-window-step: a sliding window with room for borrowed reading steps (`LLAMA_KV_WINDOW_STEP=0` off)

- **Where:** `src/llama-context.cpp`, just before `model.create_memory` (sizes the window through a copy of `cparams` with a bigger `n_ubatch`) and where `moe_cache_borrow_max_ub` is set (stops at `cparams.window_ub`).
- **Relies on:** `create_memory` using `cparams.n_ubatch` only to size sliding windows (`llama-kv-cache-iswa.cpp` `size_swa` and its `dsa`, `dsv4` and hybrid relatives).
- **Re-check on rebase:** any new use of `n_ubatch` in `create_memory`; the borrowing keys read here are the ones read further down.
- **Tests:** `lamplight/tests/window-step.py`.

### 0644-trace-why: the expert trace lives through a read done again, and a missing one says why

- **Where:** `tools/server/server-context.cpp`: the `etrace` block after `llama_process`, `expert_trace_end`; `server-task.{h,cpp}` `expert_trace_why` in the three reply forms.
- **Relies on:** `llama_decode` returning 1 only before anything is computed (`LLAMA_MEMORY_STATUS_FAILED_PREPARE`).
- **Tests:** `lamplight/tests/window-step.py`.

### 0647-trace-stop-once: the trace that stops at every layer reads a layer's picks once

- **Where:** `tools/server/server-context.cpp`: `server_expert_trace::node_layer`, used by `cb_eval` for `ffn_moe_topk-<layer>` and `ffn_moe_weighted-<layer>`; `expert_trace_end` (why, for brains that route twice a token).
- **Relies on:** ggml naming a derived node "<name> (cont)", "<name> (reshaped)"; `build_moe_ffn` in `src/llama-graph.cpp` naming the picks.
- **Tests:** `lamplight/tests/trace-stop-archs.py`.

### 0585-vk-gdn-one-sum: one reduction a token in the delta net (`GGML_VK_GDN_ONE_SUM=1`)

- **Shader:** `gated_delta_net.comp`, spec constant 7 `ONE_SUM`; `reduce_partial` also takes a `vec3`. The replay loop (0130) keeps its single sum.
- **Host:** `ggml-vulkan.cpp`, where `pipeline_gated_delta_net` is made.
- **Rebase:** upstream (#35618) does it always.

### 0586-cpu-softmax-passes: fewer passes over a softmax row on the processor

- `ggml-cpu/ops.cpp` `ggml_compute_forward_soft_max_f32`, no scratch row in `ggml-cpu.c` any more. Upstream #26468 unchanged: drop it at the next rebase.

### 0567-guppi-lean-guesser: a DFlash guesser takes less of the card (`LLAMA_GUPPI_GUESSER_LEAN=0` off)
- **Where:** `tools/server/server-guppi.cpp`, `guppi_plan_load`: after 0555's block (`guesser_lean`: draft `n_ubatch` 256, `n_batch` no longer than the step, `LLAMA_SHARE_COMPUTE_BUFFERS`), the step loop (`step_chat_min`), and 0555's CUDA branch (`LLAMA_GUPPI_ROUNDS_SPARE_MIB`). `ggml-vulkan.cpp` `ggml_vk_mem_trace_graph`: rows in the trace's keys.
- **Relies on:** `llama_context::layer_inp_dev_alloc` sizing its buffer by `n_batch`; the DFlash `process` in `common/speculative.cpp` splitting by the guesser's own `n_ubatch`; 0466's rule that a guesser shares only what fits.
- **Tests:** `lamplight/tests/dflash-split.py` part 4; `lamplight/tests/guppi.py`.

### 0568-dflash-rows-early: the rows kept for a DFlash guesser are copied as soon as they exist (`LLAMA_DFLASH_ROWS_EARLY=1`, GUPPI sets it with 0567)
- **Where:** `src/llama-graph.cpp` `llm_graph_result::rows_early` (moves the `SET_ROWS` groups `build_layer_inp_dev` adds) and `llama_dflash_rows_early`; `src/llama-model.cpp` `llama_model::build_graph` calls it; `src/llama-context.cpp` `sched_reserve` (`layer_inp_changed`: only the graphs go), `set_embeddings_layer_inp`, `set_embeddings_layer_inp_dev`; `tools/server/server-guppi.cpp`, 0567's block.
- **Relies on:** `build_layer_inp_dev` adding one view, reshape and `SET_ROWS` per tapped layer, after the rest of the graph; `t_layer_inp[il]` being the tapped node; the scheduler growing its buffers by itself if a graph still needs more.
- **Tests:** `lamplight/tests/dflash-split.py`.

### 0569-vk-keep-home: tell the Vulkan driver what to keep on the card (`GGML_VK_KEEP_HOME=1`)
- **Where:** `ggml/src/ggml-vulkan/ggml-vulkan.cpp`: `ggml_vk_keep_home`, called at the end of `ggml_backend_vk_graph_compute`; the extensions in `ggml_vk_get_device` (`keep_home`); `ggml_vk_mem_trace_usage` (budget). `ggml-vulkan-buffers.cpp` `ggml_vk_create_buffer` (trace line). `ggml-vulkan-types.h` `vk_buffer_struct::home_priority`.
- **Relies on:** the scheduler marking its buffers `GGML_BACKEND_BUFFER_USAGE_COMPUTE`; upstream's `memory_priority` (`GGML_VK_ENABLE_MEMORY_PRIORITY`, one priority for all).
- **Tests:** `lamplight/tests/dflash-split.py` with the key on.

### 0244-vk-tuning-tables: per-card Vulkan tuning tables (`GGML_VK_TUNING=<file>`)
- **Why:** FLYX (enwove/flyx, Apache-2.0) keeps measured kernel choices per card (`variants/<arch>/tables/<sku>.toml`, written by `cuda_bench tune`; +4.4% plain on the 5070 Ti per its notes). ggml-vulkan's equivalents are guesses by vendor.
- **How:** new header `ggml-vulkan-tuning.h` (parser, no new dependency); `vk_device_struct::tuning` loaded at device init from `GGML_VK_TUNING` for sections whose `device =` is part of the card's name. Hooks: `ggml_vk_should_use_mmvq` (after FORCE/DISABLE and exact rounds, before the guesses), both matrix-vector workgroup heuristics (`dmmv_wg`), `ggml_vk_mul_mat_vec_max_cols` (`round_rows`, after `GGML_VK_ROUND_ROWS`). `lamplight/tools/vk-tune.py` times choices with `test-backend-ops perf`.
- **Key:** `GGML_VK_TUNING=<file>`; env keys `GGML_VK_ROUND_ROWS`, `GGML_VK_FORCE_MMVQ`, `GGML_VK_DISABLE_MMVQ` win.
- **Upstream files:** `ggml/src/ggml-vulkan/{ggml-vulkan.cpp,ggml-vulkan-types.h}`, `tests/test-backend-ops.cpp` (perf cases); new `ggml/src/ggml-vulkan/ggml-vulkan-tuning.h`, `lamplight/tools/vk-tune.py`.
- **Re-check on rebase:** the MMVQ and workgroup heuristics moving.
- **Tests:** see PATCHES.md.

### 0286-warm-pin-live: the warm tier pinned and unpinned live (POST /context `trim_ram` `unpin` / `pin`)
- **Why:** the owner asked (Dec 6) to keep about 3 GB of RAM free with the busy experts locked in RAM, giving the coldest back live and pinning more when RAM frees up. 0020 pinned once and kept the locks until the engine stopped.
- **How:** `src/llama-expert-tiers.cpp`: a `warm_state` per brain (the checked ranking, busiest first; the next one to look at; the pinned experts in rank order, each with its `llama_mlock`s). `warm_pin_more` pins in rank order until a budget or a refused lock; `llama_model_warm_pin(model, mib)` unpins from the back (coldest) with `llama_mlock::unlock()` (new: the locks had no unlock) and moves `next` back, or pins more within free RAM less `LLAMA_EXPERT_WARM_HEADROOM_MIB`. `llama_expert_tiers_forget` from `~llama_model` unlocks before the mapping goes. Server: `trim_ram` takes an object `{"unpin": N}` / `{"pin": N}`; it runs at once like the trim.
- **New API:** `llama_model_warm_pin`, struct `llama_warm_pin`.
- **Words:** unchanged (the same bytes; only what stays in RAM changes). Neighbouring experts share a page at their edges, so an unpin can let one shared page go early (the system pages it back on the next touch).
- **Upstream files:** `include/llama.h`, `src/llama-mmap.{h,cpp}`, `src/llama-model.cpp`, `tools/server/server-context.cpp` (and Lamplight's own `src/llama-expert-tiers.{h,cpp}`).
- **Tests:** `lamplight/tests/guppi.py` (Dec 6, cloud, processor): pin, unpin, pin again, bad size; the RAM watch in 0287.

### 0287-guppi: GUPPI in the engine (on by default since 0324; `LLAMA_GUPPI=0` off)
- **0328 (MTP fits 16 GB):** follow-up: `ggml_cuda_h2d_async` (bounce copy on invalid value) in `ggml_backend_cuda_buffer_set_tensor` and `ggml_backend_cuda_set_tensor_async`; `reg_fits` beside `ram_fits`; `whole_min` (`LLAMA_GUPPI_WHOLE_CHAT_MIN`) in the fits-all check. `guppi_plan_load`: `want` = chat floor with the experts in RAM (not Turbo, `LLAMA_GUPPI_HOME_CHAT=native` off); fill spare `+ conv_mib` (one layer's chat at f16); `step_top` 4096 with the experts in RAM. `g_env_orig` / `guppi_env_restore`, `guppi_card_over_mib` (server-guppi), the retry loop after `guppi_plan_load` in `tools/server/server.cpp`, `server_context::unload_failed`. `ggml/src/ggml-cuda/ggml-cuda.cu`: `ggml_cuda_pin_add/del`, `ggml_backend_cuda_pinned_bytes` (proc address), stderr line in `ggml_cuda_error`; `src/llama-live-guard.cpp` `shared_use_mib()` uses it. Re-check on rebase: `ggml_cuda_error`, the host buffer alloc/free and register functions in ggml-cuda.cu (upstream's). Shelf follow-up: `shelf` in `guppi_plan_load` (eligibility after `tiers_ok`, `whole_min` = native with it, `cache_floor` from `LLAMA_GUPPI_SHELF_CACHE_MIB`, `LLAMA_MOE_CACHE_TAIL`/`_KEEP` set beside `LLAMA_MOE_CACHE_FILL`, plan `shelf`/`shelf_keep`); `src/llama-moe-cache.cpp` `tl_take` moves the busier entries deeper before forgetting (`tl_moved`). `tl_attach` warms the shelf from RAM (`LLAMA_MOE_CACHE_TAIL_WARM`); `can_lend` in `guppi_plan_load` (proc address `ggml_backend_cuda_buffer_from_ptr` / rpc) gates the borrow branch.
- **0325 (desktop fixes):** `guppi_plan_load`: the chat search runs in a loop that halves `ub` (2048 to 512) and measures again when not even 4096 tokens fit beside the whole brain (`squeezed`), before the fit moves layers; the REGISTER_RAM turn-on checks `ram_avail - LLAMA_GUPPI_RAM_FREE_MIB >= exps_bytes`. `src/llama-live-guard.cpp` `shared_use_mib()` takes off `llama_ram_registered_bytes()` (`src/llama-moe-cache.cpp`, next to `llama_ram_registered`). Re-check on rebase: nothing upstream (all ours).
- **Why:** the owner (Dec 6): "Every dial is set automatically by GUPPI, which is part of the engine": chat memory levels (0039), chat size (native 1M for Qwen 4, YaRN up to 4M only where memory allows), the expert cache shrinking as the chat grows (256K on a 5070 Ti: cache 8000 MiB wrote 22 t/s, 4000 to 6000 wrote 61 to 72), the reading step (2048 beat FLYX), RAM pinning with live unpin (off until a test shows a gain), and giving the card and RAM back to a game, even mid-job. Bob's GUPPI did the fitting outside; 0175 moved only its live part in.
- **How (plan):** `tools/server/server-guppi.{h,cpp}` (new). `guppi_plan_load(params)` runs in `server_run_instance` right before the first `load_model`. It reads the GGUF (native size, sliding window, MLA, expert bytes, layers with attention K, head widths), lists the cards (`ggml_backend_dev_memory`), and measures with `common_fit_measure` (no_alloc) at two chat sizes at f16 to get, per card, a base plus a per-token line for the chat memory (`context`) and the working memory (`compute`). Every other layout gets its own measured line (two more measures, at sizes its rings fit in), because the card's flash attention turns a quantized cache into f16 one layer at a time for a long read and 0039's mode 2 reads a layer as f16: the desktop showed a model of that undercounting every plan. If a layout can't be measured, the f16 line's model is used (body bytes per value, each ring's window plus `LLAMA_KV_TIERS_SLACK`, one layer read as f16). The pick is checked once more with a real measure (smaller if over). If the whole brain with its native chat at the sharpest allowed memory doesn't fit, `llm_ffn_exps_cpu_override()` keeps the experts in RAM, the line is measured again, and a quarter of the card (at most the experts' size) is kept for the expert cache. Families (a body type and a ring count) are tried sharpest first for the native size; if none holds it, each family's biggest chat is found and the sharpest within 10% of the most is taken. Applied: `n_ctx`, `fit_params_min_ctx` (the fit may move layers, never shrink the chat), `cache_type_k/v`, `LLAMA_KV_TIERS`, flash attention on for quantized memory, `n_ubatch`/`n_batch`, YaRN (`rope_scaling_type`, `yarn_orig_ctx`, `rope_freq_scale`; `n_ctx_slot` lets the stretched size through), `moe_cache_size` = the floor with `LLAMA_MOE_CACHE_FILL=1`, `_FILL_SPARE_MIB` = the margin and `_FILL_STEP` = the step, `LLAMA_EXPERT_WARM_MIB` with `LLAMA_GUPPI_RAM=1`, `LLAMA_LIVE_GUARD=1`.
- **How (live):** server impl: `guppi_start` (from `init`) runs a timer thread that posts `{"guppi_tick": true}` context tasks (skipped while sleeping); the task runs at once between decode steps. `guppi_live::tick` (pure, in server-guppi.cpp) decides from free RAM, the lowest card free memory, the warm tier and whether a slot works. `guppi_move(next)` makes the context again while slots work: each working slot's sequence state (`llama_state_seq_get_data_ext`) is copied out, the old slots are kept aside, the brain is kept or loaded again as in 0035/0171, and the kept slots (request, sampler, words so far) go back with the new context's pointers, their drafts cleared and host sampling, and their state set again. Step dance: `ub_max` in `guppi_plan_load` (measured steps, or 0048 borrowing with the experts in RAM); `guppi_steps` (server-guppi.h/.cpp) is the tuner; `update_slots` calls `llama_set_step_use` (include/llama.h, `llama_context::step_use` used at the top of `llama_context::decode` before 0064's equal parts and 0175's guard) and feeds each read's time after a `llama_synchronize`; strain in `guppi_tick`. Heat guard: `guppi_heat_c()` (server-guppi.cpp: nvml by dlopen/LoadLibrary, `/sys/class/hwmon`, Windows PDH thermal zones by LoadLibrary (`guppi_heat_pdh`), `LLAMA_GUPPI_HEAT_FILE`; tests `LLAMA_GUPPI_TEST_TEMP`, `LLAMA_GUPPI_TEST_SLOW`), decided in `guppi_live::tick` (`heat_level`, `best_step_ms`, `n_slow`); `update_slots` times each step of 16 tokens or fewer (`gup_write_steps`, `gup_write_us`) and sleeps after the step at `gup_heat_level`. Weights first: `chat_floor` (`LLAMA_GUPPI_CHAT_FLOOR`) sets the `fits_all` test for `experts_home`; the layout search runs twice (`for (int pass ...)`), the second time with `cache_floor = 0` when the first left the chat under `chat_floor`. Guesser: `guppi_add_guesser` (in `guppi_measure_at`) measures `common_base_params_to_speculative(p)` with `common_fit_measure` (`LLAMA_CONTEXT_TYPE_MTP` whenever draft-mtp is asked, also for an MTP head in its own file; no model bytes when the head is in the brain's file), adding rows by card name, as `common_fit_apply`'s `common_fit_extra_model` does. `guppi_card_check` (server-guppi.cpp, called in `load_model` after the guesser is made) sums `common_memory_breakdown_rows` of both contexts per card. Outputs: `guppi_measure_at` sets `n_outputs_max` from `server_output_limits` (server-context.cpp, no longer static) plus `prompt_odds_max`, as `load_model` does; the plan's final measure (`plan_need_mib`) is compared with the loaded buffers in `guppi_card_check` (`load_need_mib` in `g_plan`). `LLAMA_GUPPI_DEBUG=1` logs each measure and each loaded row. Qwen 4 MTP default: `guppi_read_brain` sets `mtp_head` from a `blk.N.nextn.eh_proj.weight` tensor; `guppi_plan_load` sets `p.speculative.types = {DRAFT_MTP}` before any measure when the arch is qwen4exp, no draft file and no spec type were given, and `LLAMA_GUPPI_MTP` isn't 0. Game off-card params: `devices = {none}` (no card backend, so no card working memory or pool), `n_gpu_layers 0`, no expert cache, chat memory in RAM, picture reader on the processor, guesser off, half the threads. With pause (the default), `guppi_move(..., park)` keeps the working slots and their state in `gup_parked` instead of putting them back, and generation tasks are deferred (`queue_tasks.defer`) while `gup.in_game`; coming back puts the parked slots into the card context and pops the deferred tasks. Spill: `guppi_tick` reads `llama_live_guard_get(...).spill_mib` (or `LLAMA_GUPPI_TEST_SPILL`), raises `LLAMA_MOE_CACHE_FILL_SPARE_MIB` and remakes the context while idle. The tick thread also runs when only the spill watch applies; its tasks may keep the server from going to sleep (`--sleep-idle-seconds`).
- **Words:** off, nothing changes. On, the words of a server started with the chosen flags. A reply moved off the card and back mid-way gives the same words as one that never moved (test).
- **Upstream files:** `tools/server/server.cpp`, `tools/server/server-context.cpp`, `tools/server/CMakeLists.txt`.
- **Re-check on rebase:** `common_fit_measure` and `common_memory_breakdown_rows`, `common_context_params_to_llama`, the padded `tensor_buft_overrides` (arg.cpp), `server_slot`'s context pointers (`ctx_tgt`, `ctx_dft`, `mem`, `spec`, `mctx`, spec draft fields) and `load_model`'s slot setup, `n_ctx_slot`.
- **Tests:** `lamplight/tests/guppi.py <tree built with GGML_RPC=ON>` (Dec 6, cloud, processor + ggml-rpc-server stand-in card, a made-up 8-layer MoE brain with a 262,144 native chat; card sizes, card free memory and free RAM pretended with `LLAMA_GUPPI_TEST_CARD_KIB`, `LLAMA_GUPPI_TEST_CARD_FREE`, `LLAMA_GUPPI_TEST_RAM_FREE`): 35 of 35 pass. Walking the card down from roomy to tiny: f16 with the whole brain on the card, then experts in RAM with the cache filling the card, then q8_0, then smaller chats; never sharper as the card shrinks; Turbo picks a 4-bit body with 8-bit newest words where q8_0 no longer holds the native chat, and the engine runs it; two chats get no rings; YaRN 4x with room, none without; no card plans in RAM; RAM watch pins at load, unpins all under the line, pins again; a game mid-reply moves the brain off the card, the 2500-word reply keeps every word and matches a reply that never moved, it comes back after the clear spell, and the same by request. Later (Dec 6): 41 of 41 with each layout measured, the spill watch, and game pause (a paused reply and a request sent during the game both wait and finish with the same words) and cpu mode. Owner's desktop, first version: see PATCHES.md 0287. Not yet run: the fixed version on a real card, Vulkan, a real game on Windows, a separate draft brain.

### 0313-code-map-audit: every patch, key and file in the maps (no engine change)
- **What:** ENGINE-MAP sections for patches that had none, the keys no map named, the list of Lamplight's own files below; llama-cpp-map recounted from git. Handoff: `lamplight/handoffs/leftovers-audit.md`.
- **Re-check:** a script, not reading: every PATCHES.md number has a section here, and every `"LLAMA_..."`/`"GGML_..."`/`"LAMPLIGHT_..."` string our code adds on top of `lamplight/BASE` is named in a map.

### 0318-remove-losers: seven losing patches taken out
- **What:** 0142, 0194, 0224, 0227, 0229, 0277, 0280, 0282 removed (code and sections); the 0226 lookup cap that only 0224 set; `lamplight/tests/ckpt-lean.py`, `spec-gate-time.py`. List with keys and last commits: PATCHES.md "Removed patches".
- **Upstream files:** `common/speculative.cpp`, `include/llama.h`, `src/llama-context.{h,cpp}`, `src/llama-cparams.h`, `src/llama-graph.h`, `src/models/qwen35.cpp`, `src/models/qwen35moe.cpp`, `tools/server/server-context.cpp`, `tests/CMakeLists.txt` (all back to before those patches).
- **Tests:** CPU build and `test-chat` pass; CUDA and Vulkan builds pass on GitHub. MTP words on a card: next stand-in run.

## Lamplight's own files outside the patches

Files under `lamplight/` and `.github/` that no patch section names. None change llama.cpp code.

- **CI and releases:** `lamplight/ci/prepare.sh` and `publish.sh` (the by-hand release steps of `.github/workflows/lamplight.yml`), `ci/check-signed.mjs` (the unsigned-files check), `ci/watch-engines.sh` (the Monday list of what's new in the engines we take ideas from, `watch.json`).
- **Stand-in bench (0291):** `lamplight/bench/standin/client.py` (sends a run and reads results back), `readme-excerpt.txt`.
- **Handoffs:** `handoffs/standin-bench.md` (0291), `handoffs/leftovers-audit.md` (0313, 0318).
- **Tests named by no section:** `tests/bob-checks.mjs` (Bob's engine checks), `dspine-step.cpp` (0265), `eagle4-step.cpp` (0263), `grammar-any-order.cpp` and `.schema.json` (0167), `ling-cpu-share.py` (Ling with a processor share), `mask-made.cpp` (0025/0028), `tool-call-parsers-check.cpp` (0104), `tree-verify.cpp` (0260).

### 0320-capabilities: every patch's capability in one list (no engine change)

- Files: `lamplight/CAPABILITIES.md` (generated tables plus a hand-written guide), `lamplight/tools/capabilities.py` (the generator).
- Reads: `lamplight/PATCHES.md` (each patch's note, keys, default), this file's `### 0641-name: title` headings (the plain title), git subjects `Lamplight 0641` between `upstream-b12359` and the release tag / HEAD (where each patch is), and the GUPPI branch's diff (keys GUPPI sets).
- On a rebase: nothing to move. After a merge or a release: re-run it. A new patch shows up once PATCHES.md has its `- `0641-name`` line and this file its heading.
- Hand-kept parts of the script: `DEFAULT_FIX` (defaults the note doesn't state early), `AREA_FIX`, `CARD_LATER` (card results recorded after a note was written).

### 0321-no-data-out-guard: no build or push without 0298 (no engine change)
- **Why:** 0298 went into release 50 through the release branch only and was missing from lamplight-next (Dec 8); the next release would have shipped without it.
- **Files:** `lamplight/ci/check-no-data-out.sh` (the check), `lamplight/ci/prepare.sh` (runs it in every by-hand build job), `.github/workflows/lamplight-guards.yml` (runs it on every push and pull request).
- **On a rebase:** if 0298's code moves (a renamed function, a moved UI file), update the strings the check looks for in the same commit.
- **Tests:** the check itself: passes on this branch, fails on lamplight-next before the carry-over.

### 0323-icm-cleanup: routing guide, folder contracts, named-paths check (no engine change)
- **Why:** the owner's Dec 13 cleanup (ICM style: a routing file at the top, a contract in each working folder, nothing that breaks). Migration map approved Dec 13: few moves, every path with a live reader stays.
- **Files:** `lamplight/AGENTS.md` (routing and rules; root `CLAUDE.md` now only points at it), `CONTEXT.md` in `ci/`, `tools/`, `tests/`, `bench/`, `bench/standin/`, `bench/batching/`, `handoffs/`, `trainable-arch/`; `lamplight/_archive/` (this file's old opening paragraph); `lamplight/ci/check-paths.sh`, run by `.github/workflows/lamplight-guards.yml` (job `paths`).
- **What the check reads:** every `lamplight/...` path in the workflows, `ci/`, `tools/` and bench scripts (outputs listed in `WRITTEN` are skipped); the stand-in kit's `KIT` lists in `dispatch.mjs` and `npc-runner.mjs`; relative links in AGENTS.md, README.md, every CONTEXT.md and `_archive/README.md`.
- **Frozen paths:** `bench/standin/` (the laptop dispatcher reloads itself from it), `tests/`, `ci/`, `BASE`, `VERSION`, the maps.
- **On a rebase:** nothing to move. **Tests:** the check passes on this branch and fails when a kit file or `ci/watch.json` is hidden.

### 0326-moe-lora-share: LoRAs on expert weights next to the processor share, and heal adapters for stand-ins
- **Why:** Bob's ask (handoffs #35, Dec 13): a heal adapter (a LoRA on `ffn_down_exps`) for brains too big for the card, which should act only while an expert stands in for another (0043), and should not cost the processor share.
- **Share (on; `LLAMA_MOE_CACHE_LORA_SHARE=0` off):** `build_moe_ffn`'s `can_cpu_share` no longer needs `loras->empty()`; the doorbell check (0042) does. After the stand-in factor block, `lora_card` / `lora_cpu` (`llm_graph_lora_moe`, `src/llama-graph.h`) say which picks each part's LoRAs touch: the card's part next to a CPU part gets `own = get_rows(moe_cache->get_own_mask(il), slots)`; the processor's part gets `ids = cache.cpu_ids`. `build_experts` passes them on to `build_lora_mm_id` (new last argument `lm`), which reads the LoRA with `lm->ids` and multiplies its product by the mask.
- **Heal (Turbo, `LLAMA_MOE_STANDIN_HEAL=1|all`):** `llama_moe_lora_is_heal` (flag `adapter.lora.moe_heal`, read in `llama_adapter_lora_init_impl` into `llama_adapter_lora::moe_heal`; key `LLM_KV_ADAPTER_LORA_MOE_HEAL`; gguf-py `Keys.Adapter.LORA_MOE_HEAL`). A heal adapter needs `lm->heal`, else it is skipped; `heal = get_rows(get_standin_heal(il), slots)` is built only where the stand-in factor is (one-word graphs with the hook). In the cache: `layer::sp_heal` (made with `sp_scale` when `sp_heal_on`), zeroed in `sp_load`, set to 1 at each stand-in's slot in `sp_apply` and cleared there the next word (`sp_heal_dirty`). A stand-in is never one of the word's own picks, so its slot is read by the pick it plays alone.
- **Own mask:** `layer::own_mask` (made when `n_zero > 0`), filled once in `own_load` after the buffers: 1 for slots below `n_slots`, 0 for the zero slots.
- **Words:** share: lossless (on the stand-in card exactly the same words as no cache). Heal: changes the words only where stand-ins play (and stand-ins already change them).
- **Re-check on rebase:** `build_lora_mm_id`'s LoRA loop (upstream's), `build_moe_ffn`'s `build_experts` calls, the copy callback's `sp_apply`, the adapter loader's key reads.
- **Tests:** `lamplight/tests/moe-lora-share.py`.

### 0327-act-experts: what each expert really sees, per layer and per expert files (lab only, off)
- **Why:** Bob's ask (handoffs #35 item 1): real expert inputs and outputs for training heal adapters (0326).
- **Graph:** `build_moe_ffn` names the reshaped expert input `ffn_moe_in` (`cb`), right before `weight_before_ffn`. Nothing else in the engine changes.
- **Tool:** `tools/act-dump/act-dump.cpp`: `--act-tensors` (stream, in, act, out, experts), `--act-step`. The eval callback (`on_tensor` -> `ex_wanted` / `on_expert_tensor`) reads, per asked layer and step, `ffn_moe_topk`, the last `ffn_moe_weights*` tensor (since 0549 the normalised one too), `ffn_moe_in`, the activation feeding the down projection (`is_moe_act`: swiglu, swiglu_limited, silu, situ, geglu, gelu, swiglu_oai, reglu, relu, relu_sqr) and `ffn_moe_down`; at `ffn_moe_down` (`ex_emit`) every (token, pick) row goes to that expert's buffer, appended to its files by `ex_flush` every 256 MiB and at the end. A second `ffn_moe_down` in one step (a processor share) stops the tool.
- **Re-check on rebase:** the `cb` names in `build_moe_ffn` (topk, weights*, the activation names, `ffn_moe_down`); a new activation needs its name in `is_moe_act`.
- **Tests:** `lamplight/tests/act-experts.py`; `lamplight/tests/live-cvec.py` (the stream part).

### 0357-one-main-branch: `lamplight` is the one main branch (no engine change)
- **Why:** the owner, Dec 20: "Lamplight /is/ the main branch"; every other branch is a work branch until it merges.
- **Files:** `.github/workflows/mirror-next.yml` (new: `lamplight-next` follows `lamplight`, fast-forward only), `standin.yml` and `lamplight-newer.yml` (default ref `lamplight`; a `Standin: go` carried in by a merge into `lamplight` only builds), `lamplight/bench/standin/dispatch.mjs` (`SELF_BRANCH` default `lamplight`), `npc-runner.mjs` (`self_branch` default `lamplight`), `tool-limits-desktop.ps1`, `bench/batching/pod-bench.sh` (`LAMPLIGHT_REF`), `tools/capabilities.py` (wording), `lamplight/AGENTS.md`, `handoffs/one-main-branch.md`.
- **On a rebase:** nothing. **Tests:** `ci/check-paths.sh`; `node --check` on both kit scripts.

### 0448-lamplight-logo: our own logo in the README and the web UI (no engine change)
- **Why:** the owner, Dec 23: Lamplight needs its own logo, a lamp and its light.
- **Files:** `tools/ui/src/lib/assets/brand/lamplight.svg` (full logo) and `lamplight-small.svg` (no light burst, for 48 px and below); `lamplight/brand/` (0451) holds the README's pictures: logo and name for dark and light, and the four project tiles.
- **How:** `tools/ui/scripts/brand-favicons.ts` copies them into `static/` (upstream copied llama-brand's). `pwa-assets.config.ts` makes the install icons and splash screens from the full logo (`static/favicon-app.svg`, removed again by `make-icons-circular.js`, so no new page file and no new public address); `pwa-assets-dark.config.ts` makes both `.ico` files from the small one. `Logo.svelte` shows the small one in its own colours (upstream's followed the text colour).
- **Re-check on rebase:** those five files; upstream's `llama-brand` package stays in `package.json`, unused, to keep the lock file the same.
- **Tests:** `tools/ui/tests/unit/brand-favicons.test.ts`.

### 0452-root-cleanup: llama.cpp's files in `llama.cpp/`, a clean top folder (no engine change)
- **Why:** the owner, Dec 23: the GitHub front page should look like the WickTrim, Lightsmith and Bob repos, with a clean top folder.
- **Layout:** the top folder holds `.github/` (our workflows only), `.gitattributes`, `.gitignore` (ours), `CLAUDE.md`, `LICENSE`, `README.md`, `lamplight/` and `llama.cpp/`. Every other upstream file moved into `llama.cpp/` unchanged (pure renames): `README-llama.cpp.md` -> `llama.cpp/README.md`, upstream's `AGENTS.md`, `.gitignore` and `.github/` (all but `workflows/`) into `llama.cpp/`, and `LICENSE` copied to `llama.cpp/LICENSE` (CMake's `license_add_file` reads it; the top one stays). All code paths in these maps are inside `llama.cpp/`.
- **Engine files changed:** `common/CMakeLists.txt` looks for `.git` one folder up when `llama.cpp/` has none (build info keeps the commit); `tests/CMakeLists.txt` finds `lamplight/tests/refusal-dial-step.cpp` at `../lamplight` (falls back to the old place).
- **Readers fixed:** workflows check out at the top again (the code is then at `./llama.cpp`, so `llama.cpp/build/bin` and `working-directory: llama.cpp` lines still hold); `lamplight.yml`'s detect step skips pure renames (R100) and strips `llama.cpp/`; `standin.yml` builds `-S llama.cpp`; `ci/prepare.sh`, `ci/check-no-data-out.sh`, `tools/capabilities.py`, the Python, shell and node tests and the bench kits find the code root themselves (`llama.cpp/` when `llama.cpp/CMakeLists.txt` exists, else the top), so old work branches and pinned commits still work.
- **Newer llama.cpp:** `tools/try-newer.sh` and `ci/try-newer-ci.sh` replay as before (git follows the move), then run `tools/llama-subfolder.sh`, which `git mv`s any new upstream top-level file into `llama.cpp/`. `tools/export-patches.sh` splits at this commit: patches after it are made relative to `llama.cpp/`, so every patch still applies to an untouched llama.cpp.
- **Work branches made before the move:** `tools/merge-lamplight.sh` merges with `merge.directoryRenames=true` (a new file under `ggml/`, `src/` etc. lands under `llama.cpp/`), three-way merges a file whose rename git lost into its `llama.cpp/` copy, and sweeps the top folder.
- **Re-check on rebase:** run `tools/llama-subfolder.sh`; a new upstream workflow under `.github/workflows/` would land at the top and should go to `llama.cpp/.github/workflows/`.
- **Tests:** `ci/check-paths.sh` (fails on any other top-level entry and on a broken front README link), `ci/check-no-data-out.sh`, a CPU build from `llama.cpp/`.

### 0454-replay-first-parent: moving to a newer llama.cpp goes one merged pull request at a time (no engine change)
- **Why:** a plain `git rebase` (and plain `format-patch`) flattens the 54 merges in Lamplight's history and replays side-branch commits alone, before the fixes their merges carried. So the weekly check stopped on commits that need no hand, and plain patch 0152 (0203 vulkan-upstream-fixes) didn't apply in order on b12359.
- **Files:** `tools/replay.sh` (new): one cherry-pick per main-line commit (`git log --first-parent`), merges with `-m 1`, `merge.directoryRenames=true` for 0452; a stop leaves the files and a to-do list in the git folder, `--continue` goes on. `tools/try-newer.sh` and `ci/try-newer-ci.sh` call it instead of `git rebase`. `tools/export-patches.sh` writes one patch per main-line commit (a merge is its diff against its first parent), so the series always applies in order.
- **Checked:** the 161 plain patches apply in order on b12359 and give Lamplight's llama.cpp files exactly (paths left out on purpose: `.github/`, `CLAUDE.md`); replay onto b12359 plus a test change: all 181 steps go on with nothing to fix. Onto b13645 (Dec 23) the first real conflict is 0001 itself (`include/llama.h`, `src/llama-model.cpp`, `tools/server/server-task.h`): upstream changed those lines, a real port.
- **On a rebase:** nothing. **Tests:** run `tools/replay.sh` onto `lamplight/BASE`'s own commit: every step must go on.

### 0459-upstream-qwen4-fixes: Qwen 4 and Inkling 2 fixes from newer llama.cpp
- **Hooks:** `src/models/qwen4exp.cpp` `load_arch_hparams` (heads that overlap), `build_hc_mix` (the `norm` name keeps the first op on the layer's card), `build_layer_attn` (Q, K, V through `build_qkv(..., reshape = false)`); `src/llama-model.cpp` the Hadamard and `attn_qkv_gate` arch lists; `src/models/inkling2.cpp` the one-row depth mix.
- **Watch:** `build_qkv` also adds Q, K, V biases when a file has them; real Qwen 4 files have none, `test-llama-archs`' stand-in brain does, so its words differ from older builds.
- **Re-check on rebase:** upstream has all five (#34916, #34461, #33853, #34647, #35177): take upstream's side.
- **Tests:** `lamplight/tests/upstream-qwen4-fixes.py` (0459 rows).

### 0460-kpool-keep: an edit at the end of the chat keeps the indexer's earlier pools (qwen4exp)
- **Hooks:** `src/llama-memory-hybrid-idx.cpp` `kpool_layout_update` (cut at `mem_idx_stale[s]`, drop pools that reach past it, append the cells after it; a new sequence, an edit at or before `pos_min` or a cell count that doesn't add up still groups everything).
- **Keys:** `LLAMA_KPOOL_KEEP` (default 1).
- **Re-check on rebase:** upstream #32137 is the same idea without 0412's guess cells: keep our `is_guess` filter and the `cells + guesses == cells in memory` check.
- **Tests:** `lamplight/tests/upstream-qwen4-fixes.py` (0460 rows), `mtp-trees.py`, `idx-one-slot-steps.py`.

### 0461-upstream-cuda-fixes: CUDA fixes from newer llama.cpp
- **Hooks:** `ggml-cuda/ggml-cuda.cu` the RMS_NORM + MUL + ROPE fusion check, `cublasGemmBatchedEx` caller, CUMSUM in `supports_op`; `ggml-cuda/cumsum.cu`; `ggml-cuda/out-prod.cu`.
- **Re-check on rebase:** upstream has all four (#34163, #35567, #35572, #33576).
- **Tests:** `test-backend-ops -o CUMSUM`, `-o OUT_PROD`, `-o MUL_MAT`, `-o RMS_NORM_MUL_ROPE` on a card.

### 0462-upstream-vulkan-fixes: Vulkan fixes from newer llama.cpp
- **Hooks:** `ggml-vulkan/ggml-vulkan-buffers.cpp` memset, clear and copies; `ggml-vulkan.cpp` MUL_MAT_ID push constants, copy waits, radix top-k pipelines (need subgroup arithmetic and ballot); shaders `mul_mat_vec_base.glsl`, `mul_mm_cm2.comp`, `rms_norm.comp`, `unary.comp`, `topk_radix_select.comp`, `flash_attn_cm1.comp`.
- **Left out:** the WebGPU half of #32727.
- **Re-check on rebase:** upstream has all of them; the `float(...)` cast in `flash_attn_cm1.comp` is ours.
- **Tests:** `test-backend-tensor` (uneven fills), `test-backend-ops -o TOP_K`, `-o ROUND`, `-o MUL_MAT` (3 uneven cases), `-o MUL_MAT_ID`.

### 0463-upstream-server-fixes: server and chat fixes from newer llama.cpp
- **Hooks:** `tools/server/server-context.cpp` `abort_all_slots`, the global LoRA task, `cache_idle_slots(id_slot_keep)` and the retry when a saved prompt doesn't load; `tools/server/server-chat.cpp` Anthropic conversion; `common/parsers/qwen3-coder.cpp` arguments and tool choice (keeps our 0296 lookahead and tool lock); `src/llama-grammar.cpp` early exit.
- **Re-check on rebase:** upstream has all of them; `qwen3-coder.cpp` needs a hand merge with 0296.
- **Tests:** `test-chat`, `test-llama-grammar`, `test-grammar-integration`.

### 0464-upstream-host-fixes: planner and scheduler fixes from newer llama.cpp
- **Hooks:** `src/llama-context.cpp` `decode` (batch limits); `ggml/src/ggml-alloc.c` free of zero-size nodes; `ggml/src/ggml-backend.cpp` backend choice for in-place ops, async reads, and splits by the buffer type's largest block.
- **Re-check on rebase:** upstream has all of them.
- **Tests:** `test-alloc`.

### 0465-dflash-attn-tap: DFlash drafts that read the attention's input (qwen4exp)
- **Hooks:** `src/llama-cparams.h` `embeddings_layer_inp_attn`, `src/llama-context.cpp` `set_embeddings_layer_inp_attn` and the draft check in the constructor, `src/llama-ext.h`; `src/models/qwen4exp.cpp` the main graph's layer loop; `src/models/dflash.cpp` layer list checks; `common/speculative.cpp` reads the draft's key; `conversion/qwen.py` `DFlashModel`, `conversion/qwen4exp.py`, `conversion/base.py`; `gguf-py` `TARGET_FEATURE_TAP`.
- **Ours:** the width check uses `n_embd_layer_inp()` (targets whose taps are wider, as DeepSeek V4), not upstream's `n_embd`.
- **Re-check on rebase:** upstream has it.
- **Tests:** `lamplight/tests/upstream-qwen4-fixes.py` (0465 rows).

### 0466-share-work: the guesser's graphs in the main brain's compute buffers
- **Hooks:** `ggml-alloc.c` `ggml_gallocr_set_owner_limits` (on 0416's owner), `ggml-backend.cpp` `ggml_backend_sched_new_child`; `src/llama-context.cpp` `sched_new_child()`, `sched_unshare()`, `sched_children_drop()`, `share_sync()`, called from the constructor's end, destructor, `sched_new`, `sched_reserve`, `memory_update`, `process_ubatch`, `graph_reserve`; `memory_breakdown` counts shared buffers once; `tools/server/server-guppi.cpp` `guppi_add_guesser` and the plan note.
- **Must hold:** the parent is `llama_context_params::ctx_other`; the limit on the borrowing card is `borrow_own()` (0048); every use of the buffers goes through `share_sync()` first; when the parent makes its buffers again, the children's schedulers are dropped first; a kept graph is reused only while `buffers_gen` is the same.
- **Re-check on rebase:** upstream has its own version (#34202, #34863), where the child grows the parent's buffers: keep ours, theirs breaks 0048.
- **Tests:** `lamplight/tests/share-work.py` (`LLAMA_SHARE_TEST_MAX_KIB` is for it only).

### 0475-share-work-vulkan: GUPPI turns 0466 on for Qwen 4 with MTP on Vulkan
- **Hooks:** `tools/server/server-guppi.cpp` `guppi_plan_load`, after `on_vk` is known and before the first measure; `common_params::n_parallel_auto` (`common/common.h`, set in `server_prepare_params`, `server.cpp`) tells it that nobody asked for several chats.
- **Must hold:** the key is set before any measure, so the plan and the load count the same.
- **Tests:** `lamplight/tests/guppi-mtp.py`.

### 0467-vk-gdn-cm2-v2: llama.cpp's newer delta-net shader for RTX cards
- **Hooks:** `vulkan-shaders/gated_delta_net_cm2_v2.comp` (upstream's `gated_delta_net_cm2.comp` at #32860), `vulkan-shaders-gen.cpp`, `ggml-vulkan.cpp` where `pipeline_gated_delta_net_cm` is made for coopmat2; `tests/test-backend-ops.cpp` `test_gated_delta_net_replay` gates.
- **Re-check on rebase:** upstream has only the newer one: once a card shows it wins, or after the rebase, drop the older file and the key.
- **Tests:** `lamplight/tests/vk-gdn-cm2-v2.sh` on an RTX card (elsewhere it runs the other kernels only).

### 0468-aion: Aion Instruct
- **Hooks:** `src/models/aion.cpp` on `src/models/qwen3.cpp`, whose graph now takes a sliding-window cache; `conversion/aion.py`; special words in `src/llama-vocab.cpp`.
- **Re-check on rebase:** upstream has it.
- **Tests:** `lamplight/tests/upstream-small-models.py`, `test-llama-archs`.

### 0470-minimax-m3-1: MiniMax M3.1
- **Hooks:** `src/models/minimax-m3.cpp` `is_indexer_full` in place of `n_layer_dense_lead`, `extract_last`; `src/llama-model.cpp` the indexer cache's layer filter; `conversion/minimax.py`, `conversion/base.py` (MXFP8, `w1`/`w2`/`w3` experts).
- **Re-check on rebase:** upstream has it.
- **Tests:** `lamplight/tests/upstream-small-models.py`, `test-llama-archs`.

### 0471-spark-dspark: DSpark drafts for Spark 2.5
- **Hooks:** `src/models/dflash.cpp` `build_dflash_fc` (`fc_norm`), `build_dspark_block_embd` (shared with the DeepSeek V4 drafts), `wqkv_gate` in the decoder, `hidden_act`; `src/models/spark2-5.cpp`; `conversion/spark2_5.py`.
- **Ours:** upstream split `dflash.cpp` into several files, so this is written into ours by hand.
- **Re-check on rebase:** upstream has it.
- **Tests:** `lamplight/tests/upstream-small-models.py`, `test-llama-archs`.

### 0472-minicpm5-moe: MiniCPM5 MoE
- **Hooks:** `src/models/minicpm5-moe.cpp`, `conversion/minicpm.py`.
- **Re-check on rebase:** upstream has it.
- **Tests:** `lamplight/tests/upstream-small-models.py`, `test-llama-archs`.

### 0473-domyn-edge: Domyn Edge 4B
- **Hooks:** `src/models/domyn-edge.cpp`, `conversion/domynedge.py`, its word splitting in `src/llama-vocab.cpp`.
- **Re-check on rebase:** upstream has it.
- **Tests:** `lamplight/tests/upstream-small-models.py`, `test-llama-archs`.

### 0474-quark: Quark
- **Hooks:** `src/models/quark.cpp`, `conversion/quark.py`; `src/llama-model.cpp` which layers keep a conv state (upstream has `get_memory_layers()` for that).
- **Re-check on rebase:** upstream has it.
- **Tests:** `lamplight/tests/upstream-small-models.py`, `test-llama-archs`.

### 0487-dory2: NVIDIA's looped Dory 2.0
- **How:** ggml-org/llama.cpp #32766 at c7a2009 (its commits d1c1171 rectangular delta net, 20af26f model, 36e0581, a3bf0b8; the Metal kernel 57fb665 is not taken, Metal and the other backends refuse the 64 x 32 state).
- **Hooks:** `src/models/dory2.cpp` (new), `src/models/models.h`, `src/llama-arch.{h,cpp}`, `src/llama-hparams.{h,cpp}` (`ssm_d_value`, 0 = as `ssm_d_state`), `src/llama-model.{h,cpp}` (0138's `n_layer_physical`/`layer_physical`; NVFP4 scales are read once per real layer and shared by the loops), `src/llama-memory-recurrent.cpp` (pending rows), `src/llama-context.cpp` (`graph_max_nodes`), `src/llama-quant.cpp`, `src/models/delta-net-base.cpp`, `conversion/dory2.py`, `conversion/base.py` (`fast_tokenizer_only`), `gguf-py`.
- **Conversion:** the BF16 safetensors give NVIDIA's GGUF bit for bit, but for the 23 `ssm_a` rows (`-exp(A_log)`, off by one last place, 1.2e-7).
- **Delta-net step:** state [S_k, S_v, H, n_seqs], scale 1/sqrt(S_k), gate of 1 or S_k. `ggml/src/ggml.c`, `ggml-cpu/ops.cpp`, `ggml-cuda/gated_delta_net.cu` (template `<S_k, S_v>`, 64 x 32 without KDA), `ggml-vulkan/vulkan-shaders/gated_delta_net.comp` (spec constant 6 `S_K`) and `pipeline_gated_delta_net[4]` = 64 x 32.
- **Head order:** the kernel pairs value head h with key head h % 8, the weights with h / 12. `build_gdp` reorders values, gates, betas and the output, not the weights, so files stay as NVIDIA's. The per-chat state is therefore in the kernel's order.
- **Householder steps:** 3 steps a word go through one kernel call of 3 x n_tokens: the decay on the first, the read on the last.
- **Not done:** no chunked prefill kernel for 64 x 32 (CUDA's MMA and Vulkan's matrix kernels need 128 x 128), so long prompts run word by word inside the kernel; the inputs fusion (0417/0418) needs 128 too. No rollback (`llm_arch_supports_rs_rollback`), so no guess-ahead yet.
- **Re-check on rebase:** drop once upstream merges #32766, but keep the Vulkan part, the replay and the narrow keys.
- **Also:** `tests/test-llama-archs.cpp` has Dory 1.0's settings now, so a full run no longer stops there.
- **Tests:** `lamplight/tests/dory2-check.py`, `test-llama-archs -a dory2` (loops, both cache modes, against the processor), `test-backend-ops -o GATED_DELTA_NET` (`head_size_v=32`). Card: 0489's run, RTX 4090, CUDA and Vulkan, all pass (Dec 24).

### 0489-dory2-bench: Dory 2.0 on a rented card (no engine change)
- **Where:** `lamplight/bench/dory2/{pod-bench.sh,summarize.py}`, steps from `lamplight/tests/dory2-check.py`.

### 0490-hy4-flash: Tencent's Hy4 flash and Hy4.1 flash
- **How:** ggml-org/llama.cpp c9433313 (#32960: text, converter, vision, CUDA indexer for 16 heads) and 8b42ea7e (#33644: control vectors in hy_v4 and hy_v4_flash).
- **Hooks:** `src/models/hy-v4-flash.cpp` (new: loader, graph, Engram input), `src/models/hy-v4.cpp`, `src/models/models.h`, `src/llama-arch.{h,cpp}`, `src/llama-model.{h,cpp}`, `src/llama-graph.cpp`, `src/llama-kv-cache.{h,cpp}`, `src/llama-kv-cache-dsa.cpp`, `src/llama-model-saver.cpp`, `src/llama-quant.cpp`, `ggml/src/ggml-cuda/lightning-indexer.cu` (16 heads), `tools/mtmd/models/hy-v4.cpp` (new) and the other `tools/mtmd` files, `conversion/hy_v4_flash.py` (new), `gguf-py`.
- **Ours on top:** `hy-v4-flash.cpp` passes every `.scale` tensor (`wqkv_gate_s`, `wo_s`, `output_s`, the experts' `_s`); `src/llama-context.cpp`: 32 nodes a tensor in `graph_max_nodes` (upstream overrides `graph_nodes_per_tensor`, which we don't have), one chat memory for all chats, `kq_mask_pos = false` (with NemoChonk's and Kimi K3.1's); `src/llama-prompt-prefetch.cpp` `prompt_prefetch_rows_hy4` (0344); `LLAMA_TABLE_COUNT` in `llama-model.cpp` and the Engram `set_input`; `src/llama-model-loader.cpp` the strided-src1 probe (BE 0080) also for `hy_v4` and `hy_v4_flash`; `tools/server/server-guppi.cpp` next to 0344's turn-on.
- **Why the probe:** `attn_k_b` and `attn_v_b` are one matrix a head and multiply a permuted (non-contiguous) input. Squeezed, they went to the processor's AMX or repack memory, whose product refuses such an input, and no other backend may take the node: `GGML_ASSERT(*cur_backend_id != -1)`. Upstream has the fault too (`--no-repack` avoids it).
- **Word table:** `per_layer_token_embd` (`TENSOR_READ_LAZY`), 96 values x 660 million rows; 4 modules x 16 heads = 64 rows a word, hashed from this word and the two before through the file's token map (`engram_token_map`; picture words use the pad id). `prompt_prefetch_rows_hy4` copies that hash.
- **Limits:** Vulkan needs a chat layer's memory to fit one binding (`maxStorageBufferRange`): 1.2 GB for the full 1M chat, under the 4 GB that graphics cards usually allow, but over the software card's 128 MB, where GUPPI's plan stops at an abort. DFly layers in the original weights are skipped by the converter.
- **Re-check on rebase:** upstream has it from c9433313 on; keep the "ours on top" list. The hash in `set_input` and in `prompt_prefetch_rows_hy4` must match.
- **Tests:** `lamplight/tests/hy4-flash.py <bin> <gguf> [reference bin]` (steps kld words reuse prefetch maskpos guppi picture), `test-llama-archs -a hy_v4_flash`, `test-backend-ops -o LIGHTNING_INDEXER`.
### 0491-hy4-bench: Hy4.1 flash on a rented card, and a pod's disk size (no engine change)
- **Where:** `lamplight/bench/hy4/{pod-bench.sh,summarize.py}`, steps from `lamplight/tests/hy4-flash.py`; `Standin-Disk` in `.github/workflows/standin.yml` (request field `disk`) and `lamplight/bench/standin/dispatch.mjs` (`diskOf`, `lifeFor`). A dispatcher from before this gives 90 GB; the kit checks the disk first and stops.
- **0493-hy4-bench-ref:** `UP_REF` in `pod-bench.sh` is a whole commit id, and row `gc`; no engine change.
- **0521-hy4-lend-off-rows:** rows `g0` and `v0` in `pod-bench.sh`, compared in `summarize.py` (`SAME`, `MUST`); no engine change.
- **0539-hy4-lookahead (kit):** rows `l3`, `l5`, `l8`, `ld`, `lv`, `pl`; engine side: `moe_router_inp` (`llama-graph.h`), set in `build_latent_moe` (`models/hy-v4-flash.cpp`), read by the guess in `build_moe_ffn`; in `llama-moe-cache.cpp` `layer::guessed`, `la_next`, `la_ok`, and `la_drain()` in `sl_begin`, `sl_end`, `sl_lose`. **Re-check on rebase:** any brain that passes `probs_in` to `build_moe_ffn` needs `moe_router_inp` for a look-ahead.
- **0605-nano-lookahead:** `build_guess_inp` in `models/nemochonk.cpp` (declared in `models/models.h`), its result in `moe_router_inp` around `build_moe` in `build_trunk` (not the MTP layer); `router_bias_on_logits` in the guess block of `build_moe_ffn`. **Re-check on rebase:** upstream changes to the order of `hc_attn_write`, `hc_ffn_mix` and `hc_moe_read`.
- **0606-guppi-lookahead:** `tools/server/server-guppi.cpp`, the block after 0351's route ahead (after 0366's in-graph choice, which it must follow). **Re-check on rebase:** ours only.
- **0538-hy4-profile:** rows `ga`, `vf` (`run`) and `pg`, `pa`, `pu` (`prof`, `nsys_get`) in `pod-bench.sh`; `kernels.py` reads the nsys sqlite file; `PROFILE` in `summarize.py`; no engine change.
- **0510-hy4-bench-control:** row `ks` runs `hy4-flash.py` with `HY4_CONTROL=256` and llama.cpp as both builds; it leaves `control.json` in the kit's work folder, which rows `kc` and `kv` read.
- **0512-moe-scratch-alias:** rows `vi`, `vg` next to `v2`, to find which part hangs the card there.
### 0492-dfly21: Hy4.1 flash's own guess-ahead helper (DFly 2.1)
- **What it reads:** for the word at the end of a chat: the word itself (not read by the main brain yet), the main brain's last hidden state of the word before it, and the cached keys (`cache_k`: 512 latent + 64 rotary values a word) of 5 main layers. A chat of up to `indexer_top_k` (2048) words is read whole; a longer one through the cells each of those layers picked for the word before. No key or value of its own is kept between runs.
- **Main side:** `src/models/hy-v4-flash.cpp` `build_pool_select` puts the picked cells of the output words in `res->t_dfly_cells[il]` when `cparams.dfly_layers` holds the layer; `src/llama-context.cpp` `set_dfly_guesser` (turns that on, called through `llama_set_dfly_guesser` in `src/llama-ext.h`), `dfly_capture` (after each step with outputs: picks and hidden state, kept by chat and position in `dfly_rows`).
- **Guesser side:** `src/models/dfly.cpp` (loader, `target_cache`, `check_target` with the reason a main brain can't serve, `llm_graph_input_dfly`, graph), `src/llama-dfly.h` (what one run reads: B chats, W words, T rows padded to 256), `llama_context::dfly_draft` through `llama_dfly_draft`. A picked cell that no longer belongs to the chat is dropped. The guesser's context must be made with `ctx_other` = the main context (as DFlash); `encode` and `decode` refuse it.
- **Graph:** the word tables are the main brain's. Fusion of word and hidden state goes into the first three slots; each layer gathers the main rows and adds its own causal block; the base odds are worked out once for all slots, then slot after slot adds a rank-128 correction from the slot before's word, takes the top word and a confidence, all on the card, so one run gives a chat's whole guess.
- **Rounds:** `common/speculative.cpp` `common_speculative_impl_draft_dfly`; `common/common.cpp` `common_context_can_seq_rm` (nothing of its own to roll back). GUPPI counts its file and working memory like DFlash's (0486: `guppi_add_guesser`).
- **Squeezed files:** its `attn_k_b` and `attn_v_b` need the strided-src1 probe of 0490 too (`src/llama-model-loader.cpp`).
- **Converter:** `conversion/hy_v4_flash.py` `HYV4DFlyModel`, `--dfly` in `convert_hf_to_gguf.py`; the rotary halves are put in NeoX order with the same helper as the main brain's (`hy_v4_flash_rope_to_neox`), since the cached keys are.
- **Limits:** main brain and guesser on one card is what was checked; a brain spread over several cards is untested. A chat brought back from a save file is guessed for only after the first new step.
- **Dump:** `LLAMA_DFLY_DUMP=<file>` writes what each run read and gave; `dfly21.py recompute` works it out again in PyTorch.
- **Re-check on rebase:** ours alone. If upstream takes #33656, keep ours for 2.1 and check the names (`dfly`) don't collide.
- **Tests:** `lamplight/tests/dfly21.py <bin> <main gguf> <guesser gguf>`.

### 0488-dory2-lab: imatrix sees every Dory 2.0 matrix and every loop
- **Hooks:** `tools/imatrix/imatrix.cpp`: `collect_imatrix` (`is_loop`, `is_loop_cond`, the check for steps without a source), `counts_chunks`.
- **Re-check on rebase:** the name filter and the 16-row floor in `collect_imatrix`.
- **Tests:** `lamplight/tests/dory2-check.py`.

### 0506-guppi-mask-swa: GUPPI keeps the mask table for brains with a sliding window (on with GUPPI)
- **Where:** `tools/server/server-guppi.cpp` `guppi_plan_load`, where GUPPI sets `LLAMA_KQ_MASK_POS` (0026) before the measures: skipped with a note when `guppi_brain::swa` (the GGUF's `<arch>.attention.sliding_window` > 0) unless `LLAMA_GUPPI_MASK_POS_SWA=1`; `g_mask_pos_by_guppi` stays false then, so the later ring/no-ring toggles leave it alone.
- **Words:** fixes broken words on CUDA (Gemma 4 E4B at steps of 2048 and up); with the table the words are stock's rules.
- **Re-check on rebase:** remove once the cause is found and fixed. The position-mask flash attention op test (`test_flash_attn_ext_pos` in `tests/test-backend-ops.cpp`) passes on CUDA, so look past the kernel: the gemma4cu kit's P2/P8 rows (broken) against T2/T8 (clean) show it.
- **Tests:** `lamplight/tests/guppi-mask-swa.sh`; card: `lamplight/bench/gemma4cu/` (rows L, P2, P8, T2, T8).

### 0507-archs-test-win-link: the Dory 2.0 test rows link on Windows (test only)
- **Where:** `tests/test-llama-archs.cpp`, the Dory 2.0 loop rows (0487-0489): GGUF key names come from `llama_arch_kv_name` (`src/llama-ext.h`, exported) instead of `LLM_KV` (`src/llama-arch.h`, not exported from the Windows `llama.dll`).
- **Words:** no engine change.
- **Re-check on rebase:** any new test row that names keys must use `llama_arch_kv_name`; the Windows job in `.github/workflows/lamplight.yml` links `test-llama-archs.exe` against the shared `llama.dll`.
- **Tests:** the Windows build of `lamplight.yml` (it failed at the link in run 51695391418).

### 0508-release-cuda-note: release notes say which CUDA each download needs
- **Where:** `lamplight/ci/publish.sh` adds a "CUDA versions" paragraph from `BE_CUDA_LINUX` and `BE_CUDA_WIN`; `.github/workflows/lamplight.yml` passes both (the `detect` job's `cudaverlinux` and `cudaver`, only when a patch changes the CUDA backend) to both publish steps, so either step writes the same note.
- **Words:** no engine change.
- **Re-check on rebase:** if the Linux or Windows CUDA pick in `detect` changes, the note follows on its own.
- **Tests:** none; the next published release shows the paragraph.

### 0645-together: several changes in one set of runs (no engine change)

- **Files:** `lamplight/bench/together/`: `design.mjs` (`plan` picks the mix and the row order, `effects` the sums, `words`), `hunt.mjs` (`next`: the next row from the saved ones, and the search for what spoiled a row), `run.mjs` (servers, tasks, riders, `summary.md`, `fix/`), `run-together.ps1` (one build on a Windows PC, then `run.mjs`), `nano-example.json`. Test: `lamplight/tests/together.mjs`.
- **Reads from the engine:** `/health`, `/apply-template`, `/completion` (`timings`), `/v1/chat/completions`. If upstream renames a `timings` field, fix `row` in `run.mjs`.
- **0646:** `questions` in the spec (`loadSpec`, `row`) and at least 2 spare rows (`plan` in `design.mjs`).
- **Rebase:** nothing to do.

### 0542-amd-bench-kit: Lamplight on AMD graphics, ROCm and Vulkan (no engine change; from PR 56)
- **What:** the npc tests (Qwen3.8-27B UD-IQ3_XXS + its MTP file, prompts code / explain / summary, ctx 4096, greedy, 512 tokens) on AMD cards: plain, MTP n3 / n7, the npc best mix, 0242 (`GGML_VK_ROUND_ROWS=16`) and 0243 (`GGML_VK_EXACT_ROUNDS=1`), every drafted answer compared word for word with plain.
- **Note:** on a PC whose only card is built-in graphics (the Go's 780M), run `test-round-rows Vulkan0`: with no name it asks for a discrete GPU and skips.
- **Files:** `lamplight/bench/amd/`: `start.sh` + `pod-bench.sh` (a RunPod ROCm pod: builds HIP and Vulkan from `llama.cpp/`, money cap, serves results on port 8000), `client.py`, `summarize.py`; `go-bench.ps1` (Windows, Vulkan, no Python or Node); `run-go-bench.ps1` + `watch-heat.ps1` (headless, cools below 60 C before each config, stops at 95 C or a held halving of speed; closes only llama-server under `-Bin`, none without it, 0668); `readme-excerpt.txt` (prompt c). `.github/workflows/amd-bench-vulkan.yml` builds a self-contained Windows Vulkan set (llama-server, test-round-rows, DLLs) by hand, as an artifact only.
- **Re-check on a llama.cpp update:** the server's `timings` fields (`predicted_per_second`, `draft_n`, `draft_n_accepted`) and the spec flags (`--spec-type`, `--spec-draft-n-max`, `--spec-draft-p-min`).
- **Open work:** `handoffs/amd-bench.md`.

### 0168-dense-node-room: more graph room for dense brains with few tensors a layer (a fix, on)
- **Why:** Phi-4 14B (`phi3`, fused qkv and gate+up, 6 tensors a layer) stopped while loading with flash attention and a quantized KV cache: the scheduler's node table filled (`ggml_hash_insert` "fatal error"). Stock b12359 too.
- **Hook:** `src/llama-context.cpp` `graph_max_nodes`, the plain `8 x tensors` branch: `res += 16 * n_layer`. Brains with their own budget (Dory, Raon-1, Kimi K3 ...) are unchanged.
- **Re-check on rebase:** upstream changing `graph_max_nodes`' default branch. **Tests:** `lamplight/tests/dense-node-room.py`.

### 0169-glm-turn-ends: `<|user|>` and `<|observation|>` end a GLM turn (off; `LLAMA_GLM_TURN_ENDS=1`)
- **Why:** GLM-4.6V Flash names only one end token, so after a tool call it kept writing (past 11,000 tokens).
- **Hook:** `src/llama-vocab.cpp` `llama_vocab::impl::load`, the end-of-generation list: for `LLAMA_VOCAB_PRE_TYPE_CHATGLM4` with the key set, both tokens join `special_eog_ids` (upstream does this only for FLINT). Logs one INFO line when on.
- **Re-check on rebase:** the EOG token list in `load`. **Tests:** `lamplight/tests/glm-turn-ends.py`.

### 0278-cache-ram-live: the RAM cache of chats sized live (POST /context `cache_ram_mib`)
- **Why:** the conductor's memory ladder gives the prompt cache back first: up to 8 GiB, full in every 35B run we logged.
- **How:** `SERVER_TASK_TYPE_CONTEXT` reads `cache_ram_mib` after `trim_ram`: sets `server_prompt_cache::limit_size` (0 = one byte, so nothing fits, since 0 means no limit to the cache) and calls `update()`, which evicts the oldest through `evict_oldest` (0253's disk cache when on). Makes the cache when there was none and the size is above 0. Alone it answers at once; with other keys it runs first and the full answer carries `prompt_cache`. `live_guard_json` callers add `free_ram_mib` (`llama_host_ram_mib`) and `prompt_cache_mib`.
- **Words:** unchanged (a chat not in the cache is read again).
- **Upstream files:** `tools/server/server-context.cpp`.
- **Tests:** `lamplight/tests/prompt-cache.py` (the 0278 checks; all 16 pass on CPU, Dec 26).

### 0543-kv-tiers-qsa: Progressive Memory on Qwen 4's QSA attention and MTP block (with `LLAMA_KV_TIERS`)
- **What:** 0039's rings for qwen4exp. QSA (`build_qsa_sel`, `build_attn_qsa` in `src/models/qwen4exp.cpp`) used its own mask and never touched the rings, and its cache writes left them stale (`split_mark_write`), so `LLAMA_KV_TIERS` did nothing there.
- **Keys:** `LLAMA_KV_TIERS` (0039) turns it on. `LLAMA_KV_TIERS_QSA_ROUND` (default 8 words), `LLAMA_KV_TIERS_QSA_OVERLAY` (default 65536 cells), `LLAMA_KV_TIERS_QSA=gather|overlay` (tests). `LLAMA_KV_IDX_TYPE=<type>`: the indexer cache's type (unset: `-ctk`).
- **How:**
  - `build_attn_qsa` writes the main cache inside `split_write_begin/end` and every ring from the same turned K/V (as `build_attn` does), so the rings stay current.
  - `qsa_tiers_way()` picks per graph: 1 gather (n_tokens <= ROUND), 2 overlay (n_kv <= OVERLAY), 0 main only (logged once). Mode 3 (past the slack) reads main only.
  - Gather: `build_qsa_sel(..., qsa_gather *)` returns, instead of the [n_kv, n_tokens] mask, each word's picked cells (top pools + tail, liveness as the mask path) padded to 256 (`idxs`, dead slots read cell 0) and an F16 mask (0 / -inf), plus a spare entry (`idxs_ext`). Per tier, a cell -> ring slot map `F32 [1, n_kv]` is built once a graph (`qsa_tier_maps`: fill -1, `set_rows` of the tier's `tier_slots` at `tier_cells`). Per layer: `get_rows` of the main cache at `idxs_ext` (F32), then for each ring, widest first, `set_rows` of its rows into row j where the map has the cell, else into the spare row; cast to F16; `build_attn_mha` with K/V `[D, h_kv, n, n_tokens]` (one stream a word) and the gather mask.
  - Overlay: as 0039 mode 2 (`ggml_cast` to F16, rings' rows `set_rows` over it), then QSA's mask with `n_kv_max`.
  - `build_attn_inp_kv_impl` (`src/llama-graph.cpp`) makes `tier_slots`/`tier_cells` in mode 1 too; plain attention leaves them unallocated.
  - `llama_kv_cache::set_input_tier_fill` scans cells from the top down and stops once every window position present is found (one chat: `seq_pos_min(0)`).
  - The kv cache constructor drops a ring whose bits per value are below both `type_k` and `type_v` (log: `ring ... skipped: duller than the cache`).
  - `llama_memory_hybrid_idx` (`src/llama-memory-hybrid-idx.cpp`) reads `LLAMA_KV_IDX_TYPE` for the `idx_` cache.
  - MTP: `graph_mtp` calls the same `build_layer_attn`; the draft memory is its own `llama_memory_hybrid_idx` whose attention cache reads `LLAMA_KV_TIERS` like the trunk's.
- **Why:** the owner's ask (Dec 6): Progressive Memory on Qwen 4 at 256K and 1M on the 16 GB card, less card memory than flat q4_0. Gathering keeps QSA sparse (it reads n_sel cells a word, not n_kv) and needs no f16 copy, so 0039 mode 2's per-batch copy cost (found by GUPPI on brains with few KV layers) is gone for writing and MTP rounds.
- **Log:** `build_attn_qsa: Progressive Memory: QSA picks its cells, then reads each from the sharpest copy that holds it`; overlay: 0039's `reading: ... laid over the cache`; `QSA: a batch of more than N words in a chat past M cells reads the main cache`; `indexer keys kept at T (LLAMA_KV_IDX_TYPE)`; the indexer cache still says `LLAMA_KV_TIERS ... NOT USED for the idx_`.
- **Upstream files:** `src/models/qwen4exp.cpp`, `src/models/models.h`, `src/llama-graph.{h,cpp}`, `src/llama-kv-cache.cpp`, `src/llama-memory-hybrid-idx.cpp`.
- **Limits (brought up to date Dec 26, from PR 60):** `qsa_tiers_way` returns 0 (main cache only; words still go into the rings) when QSA uses several slot tables (0420) or lists of picked cells (0444, which GUPPI turns on for Qwen 4 with MTP on CUDA), since gather and overlay were written for one table and the full mask. So on GUPPI's CUDA MTP setup the rings are written but not read until that is joined up.
- **Re-check on rebase:** qwen4exp's `build_qsa_sel` (the liveness and dead-slot logic is mirrored in the gather branch), `build_attn_qsa`'s cache writes, `build_attn_mha`'s stream split, and 0039's points.
- **Tests:** `lamplight/tests/kv-tiers-qsa.py` (needs `tests/tiny-qwen4-mtp-brain.py`); see PATCHES.md.
- **Open work:** `handoffs/kv-tiers-qsa.md`.

### 0299-grow-load: a brain loaded while it downloads (`LLAMA_LOAD_GROW=1`)
- **Off unless set.** `LLAMA_LOAD_GROW=1` only (from PR 69, brought up to date Dec 26; GUPPI no longer turns it on, since it plans from a file it can't read yet). Only acts on a brain whose `<path>.lamplight-have` exists and doesn't say `done`.
- **Why:** the owner (Dec 7): loading takes longer than downloading; stream the brain onto the card as it arrives, answer once the shared core is in, and bring the other experts in as they're needed. Serverless pods (RunPod, Lightsmith's case) pay from the first second.
- **How:**
  - `src/llama-grow.{h,cpp}` (new): the side-file protocol (have: `lamplight-have 1 <size>`, `header <bytes>`, `<off> <len>`, `done`, `error <text>`; want: `<off> <len>`), a merged range set per file, `llama_grow_wait` (asks once, then polls the have file, 0.2 to 5 ms; `LLAMA_LOAD_GROW_TIMEOUT_S`, default 1800), a registry of mappings so `llama_grow_wait_ptr(p, n)` works from a pointer (one atomic load when nothing grows), `llama_grow_settle`.
  - `src/llama-model-loader.cpp`: the constructor calls `llama_grow_open` for the main file and every split before `gguf_init_from_file` (waits for the header); `init_mappings` skips the prefetch of a growing file and registers its mapping; `load_all_data` sorts a growing brain's tensors by file and offset and waits for each one, except `*_exps.weight` tensors that keep the mapping's memory (host buffer, not lazy, no `--check-tensors`), which go to `grow_deferred`.
  - `src/llama-model.{h,cpp}`: `llama_model::grow_deferred`, filled after `load_all_data`. `src/llama-mmap.cpp`: the destructor unregisters the mapping.
  - `src/llama-moe-cache.{h,cpp}`: `llama_moe_cache::grow_served(why)`: the cached layers' expert tensors when only the cache reads them (share 0, no CPU read, no doorbell, in-place long reads on, no borrowing, no look-ahead, no drive tier, no lend/read-layers, no 0019 prefetch, every group holds a whole layer). Every copy from the mapping (upload_fills, read-ahead, look-ahead, doorbell, the ranked fill, refills, the RAM cache's map copies, the read layout) calls `llama_grow_wait_ptr` first; so does the brain fingerprint for host weights. The ranked fill at load is skipped while a brain grows.
  - `src/llama-context.cpp`: at the end of the constructor, `llama_grow_settle(model.grow_deferred, moe_cache->grow_served(why))` waits for the deferred weights the cache doesn't serve.
  - `tools/grow-get/` (new, `llama-grow-get`): HEAD-less resolve with a 1-byte range (redirects by hand, the token only to the first host), the file made at full size (sparse on Windows), the header in growing prefixes parsed with `gguf_init_from_file`, then the plan: fingerprint bytes, core (merged, `--chunk-mib` pieces), experts (ranking order per layer and expert, then file order), the rest. `--jobs` workers plus `--urgent` workers that only take the want file's asks (each ask brings the same expert of the layer's other expert weights). Content-Range and ETag checked on every piece; resumes from the have file.
- **Words:** the same bytes reach the same places as a load of the finished file. The cache path on the card numbers like a full load (test 0 below).
- **Upstream files:** `src/llama-model-loader.{h,cpp}`, `src/llama-model.{h,cpp}`, `src/llama-mmap.cpp`, `src/llama-context.cpp`, `src/llama-moe-cache.{h,cpp}`, `src/CMakeLists.txt`, `tools/CMakeLists.txt`.
- **Re-check on rebase:** any new read of a host tensor's mapped bytes in the MoE cache (grep `w->data` and `ggml_backend_tensor_set` with a weight as source) needs `llama_grow_wait_ptr`; any new feature that reads experts outside the cache belongs in `grow_served`'s refusals; `load_all_data`'s tensor order and branches.
- **Tests:** `lamplight/tests/grow-load.py <tree built with GGML_RPC=ON>` (20 of 20 again Dec 26 after the update, with GUPPI off in its rows; Dec 7, cloud CPU + ggml-rpc-server stand-in card, a slow local web server): 20 of 20. Real card, real link and Windows: unproven in our lab, as we have yet to test. Real-card bench: `lamplight/bench/grow-load/` (`Standin-Runs: kit:grow-load` on a stand-in request: plain download then full load vs grow-load, Qwen4-35B-A3B UD-Q4_K_XL, words compared).
- **Open work:** `handoffs/grow-load.md`.

### 0653-cuda-runtime-download: NVIDIA's CUDA runtime as a download of its own on each release
- **Where:** `lamplight/ci/linux-build.sh` (`cuda`: keeps `libcudart`, `libcublas`, `libcublasLt` of the CUDA major and the `cuda_cudart` part's LICENSE in `build-cuda/cuda-runtime/`); `.github/workflows/lamplight.yml`: job `cuda` (step "Keep NVIDIA's CUDA runtime", artifact `cuda-runtime-win-x64`), job `windows` (Zip makes `lamplight-<v>-cudart-win-cuda-<ver>-x64.zip`, publish step), job `linux-cuda` (artifact `cuda-runtime-linux-x64`, real files only), job `linux` (Pack makes the soname links again, checks `ldd libggml-cuda.so`, packs `lamplight-<v>-cudart-linux-cuda-<ver>-x64.tar.gz`; publish step); `lamplight/ci/publish.sh` (the CUDA versions paragraph names both files).
- **Words:** no engine change.
- **Re-check on rebase:** if a newer CUDA renames or moves the DLLs (CUDA 13 put Windows DLLs in `bin\x64`; the step searches the whole folder) or the backend needs another NVIDIA library, add it here and in the `ldd` check.
- **Tests:** the release build: the Linux Pack fails if `libggml-cuda.so` doesn't find cudart, cuBLAS or cuBLASLt beside it; Windows fails if a DLL or the licence is missing.

### 0566-release-lab-tools: the downloads carry llama-imatrix and llama-act-dump
- **Where:** `.github/workflows/lamplight.yml` (Windows build targets and Pack, Linux Pack) and `lamplight/ci/linux-build.sh` (`cpu` targets): `llama-imatrix` and `llama-act-dump` are built in the main (shared, backends loaded at run time) build and packed beside `llama-cvector-generator`.
- **Words:** no engine change.
- **Re-check on rebase:** both tools must keep to the public headers (`llama.h`, `common.h`, `ggml-backend.h`): the Windows build links them against `llama.dll` (see 0507).
- **Tests:** the release build; a download must list both files.

## Removed patches

See PATCHES.md, "Removed patches": 0142, 0194, 0224, 0227, 0229, 0277, 0280, 0282 (Lamplight 0318, Dec 7 2026). Their sections were deleted here; the code is in the commits listed there.

### 0634-chat-grow: a chat memory that starts small and grows on the card (`LLAMA_KV_GROW=1`)

- **Why:** the shelf (0049, 0328) made the whole chat memory and lent the empty part to the experts. On a 16 GB card that left them 6230 MiB instead of the 7736 MiB of a plain 64K chat, because the parts that can't be lent (the indexer's rows, the guesser's memory, a bigger working memory) were full size from the start.
- **Chat memory:** `src/llama-memory.h` `grow_refuse`, `grow_size`, `grow_used`, `grow_last`, `grow_bytes`, `grow_to`, `grow_ask`, `grow_shares`: refused by default. `src/llama-kv-cache.cpp` does the work (a new buffer for each layer, `ggml_backend_tensor_copy` of the rows, back to the old size when one can't be made) with `llama_kv_cells::resize_keep`. `src/llama-memory-hybrid.h`, `src/llama-memory-hybrid-idx.cpp` (attention and indexer together) and `src/llama-kv-cache-iswa.h` pass it on. `state_read` asks for room before a saved chat looks for its cells.
- **Expert cache:** `src/llama-moe-cache.cpp` `use_take` and `use_put` carry the use counts into the next cache and upload the most used experts; `size_least` is the smallest cache that holds one token's experts; `remake_refuse` says when a cache can't be made again.
- **Context:** `src/llama-context.cpp` `grow_from` (the keys, read at every context), `grow_make_whole` (the fallback), `grow_room` (how far), `grow_to` (the move). `grow_have` is what the cache, the chat memories and the working memories share, added up and not measured. `decode` asks before the batch looks for its cells. 0072's check runs in the move with `grow_work` in place of the card's free memory. A guesser's context grows with its parent (`grow_root`).
- **CUDA:** `ggml/src/ggml-cuda/ggml-cuda.cu` `ggml_backend_cuda_trim_pool` lets go of captured graphs and the scratch pool before the move (found by `get_proc_address`).
- **Server:** `include/llama.h` `llama_chat_room`, `llama_chat_room_now`; `tools/server/server-context.cpp` `chat_room_tell` when a new prompt starts.
- **On a rebase:** the memory classes' constructors, `state_read_sinfo` in the KV cache, and where `decode` calls `sched_reserve`.
- **Test:** `lamplight/tests/chat-grow.py`.

### 0635-guppi-grow: GUPPI plans the biggest chat the card can grow to (`LLAMA_GUPPI_GROW`, on by itself on CUDA and Vulkan)

- **Where:** `tools/server/server-guppi.cpp`, just before the plan's numbers are written (`n_grow`), after everything that sets an environment key, so it sees borrowing and the drive tier. `guppi_measure_at` checks the size found on the straight line. Sets `LLAMA_KV_GROW`, `LLAMA_KV_GROW_FROM`, `LLAMA_KV_GROW_CACHE_MIN_MIB`, `p.n_ctx` and `p.fit_params_min_ctx`.
- **Test:** `lamplight/tests/guppi.py`, the 0635 rows.

### 0636-share-fit: a guesser's graphs lie in the pieces the brain's working memory has (`LLAMA_SHARE_FIT=0` off)

- **Where:** `ggml/src/ggml-alloc.c`: `caps`/`n_caps` in `ggml_dyn_tallocr`, set in `ggml_gallocr_reserve_n_impl` from the owner's chunks before the walk; `ggml_dyn_tallocr_new_chunk` makes chunks of those sizes, `ggml_dyn_tallocr_alloc` steps past the ones too small for a tensor, `ggml_gallocr_plan` (0197) keeps its plan only when it fits them. Not with `owner_max` (borrowed reading), which allows one chunk.
- **On a rebase:** upstream's chunk code in `ggml-alloc.c`.
- **Test:** `lamplight/tests/chat-grow.py` (0636 rows), `lamplight/tests/share-work.py`.

### 0637-grow-settle: a growth makes the expert cache once and starts afresh

- **Where:** `src/llama-context.cpp` `grow_to` (the measuring pass with `least_size()`; `share_failed` cleared; `live_guard->remade()`), `sched_reserve` (`grow_probe` ends it after 0072's measuring, `grow_probed` is the figure); `src/llama-live-guard.h` `remade`.
- **Test:** `lamplight/tests/chat-grow.py`, the 0637 rows.

### 0638-guppi-grow-on, 0640-guppi-grow-vk: the growing chat is GUPPI's plan on CUDA and Vulkan (`LLAMA_GUPPI_GROW=0` off)

- **Where:** `tools/server/server-guppi.cpp` `grow_on`, beside 0635's block; `cuda_card` and `vk_lend_card` say which backend.
- **Test:** `lamplight/tests/guppi.py`, the 0638 and 0640 rows.

### 0614-guppi-grow-turbo: the growing chat with Turbo, and beside the drive tier (`LLAMA_GUPPI_GROW_TURBO`, on by itself on CUDA and, 0656, Vulkan)
- **Where:** `src/llama-moe-cache.cpp`: `ram_tier` (its `swap` lists every member of 0050 and 0060 that goes along: a new one must be added there), `ram_take`, `ram_put`, `upload_slots_drive` (called by `use_put`), `remake_refuse`; `src/llama-context.cpp`: `moe_cache_drop`, `moe_cache_make`, both resets in `grow_to`, `grow_ram` in the header; `src/llama-moe-focus.cpp` `set_cache` (no cache for a moment). `tools/server/server-guppi.cpp`: `grow_reach`, `turbo_may_grow`, `turbo_home` before and at the end of the chat search; `can_lend`, `cuda_card`, `own_arch` and `vk_lend_card` moved up there; `why` in the 0635 block. 0656 is the default of `grow_turbo` there (`cuda_card || vk_lend_card`).
- **Watch:** the threads of 0050, 0060 and 0608 end in `ram_take` and start again in the next cache; a start fill (0060) under way is not taken up again.
- **Test:** `lamplight/tests/chat-grow.py` and `lamplight/tests/guppi.py`, the 0614 rows; `moe-ram-cache.py`, `moe-focus.py`, `moe-standin-score.py`.

### 0639-vk-trim: Vulkan lets go of its scratch before the chat memory changes its size

- **Where:** `ggml/src/ggml-vulkan/ggml-vulkan.cpp` `ggml_backend_vk_trim_pool` (found by `get_proc_address`): retires the captured graphs, then `prealloc_x`, `prealloc_y`, `prealloc_split_k` and both `sync_staging`. Called from `src/llama-context.cpp` `grow_to` beside `ggml_backend_cuda_trim_pool`.
- **On a rebase:** any new scratch buffer in `ggml_vk_cleanup` belongs here too.
- **Test:** `lamplight/tests/chat-grow.py`.
