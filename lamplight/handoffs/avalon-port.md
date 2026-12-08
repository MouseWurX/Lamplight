# Handoff: Avalon's speed tricks in Lamplight, and the card test of every off-by-default key (branch claude/project-thread-2ezk9p)

This file travels with the branch and is updated as the work moves. Delete it when the PR merges.

**Where it stands (Dec 7, 4 AM Edmonton):** the survey below is done (Avalon at 2526ed9b, MIT, against lamplight-next Dec 7 4:40 AM: merged GUPPI's rewritten branch (38aa00f: step tuner, LLAMA_GUPPI_STEP_TUNE=1, opt-in); sw-35b re-queued after "no RTX 5090 free".
6b34d65 plus GUPPI's branch, PR 55). The branch is GUPPI's branch with lamplight-next merged in, so its rows run with
GUPPI on, plus Lamplight 0302 (kit only): `lamplight/bench/standin/ab-suites.sh`, `ab-summary.py`, `sweep-s35.txt`,
`sweep-s27.txt`, and `pod-bench.sh` hooks. Three stand-in pods are queued by `Standin: go` commits, one suite each:
`av-35b` (Avalon vs Lamplight, same card, same file), `sw-35b` and `sw-27b` (every off-by-default speed key that never
had a card test, one key a row). No engine change yet.

**Why our Qwen 4 numbers trail Avalon's (the owner asked, Dec 7):**
- Reading 2,394 (npc, night of Dec 6, settings not recorded) vs Avalon's 4,031 (4070 12 GB): Avalon reads at
  `-ub 16384`; GUPPI picks 2048. Our own port of that trick, borrowed reading (0048, plus 0064/0065/0074), is off by
  default and GUPPI doesn't turn it on. The GUPPI thread (PR 55) is building the step tuner (start at 256, double
  while faster, fall back on spill/heat); this branch feeds it the `ll-ub-*` rows.
- Writing 98 (no MTP) vs 110 (MTP, draft 2): on 16 GB with the fit on, our MTP gave no gain (mtp-q4 kit, Dec 7);
  Avalon's MTP head shares the expert cache and its draft borrows the cache's memory (7dcc8a75, e3b932c9).
- GUPPI (PR 55) and the lossless defaults (PR 52) are not merged, so the default build runs with none of it.

**Results so far:**
- av-35b (Dec 7, run 47796505940, build 1b74cb5 = GUPPI 996bebc, Avalon 2526ed9b; out.tgz in its standin-results
  folder): same card and file. Lamplight GUPPI 114.1 tok/s writing, 1,637 reading 43K (26.3 s first word); Avalon
  155.0 / 7,958 (5.4 s), MTP n2 237.5 / 11,242 (words differ from its own plain). Same 4K step: ours 2,404 vs 6,036.
  Ours: ll-g-mtp didn't load (draft cudaMalloc 1388 MiB OOM under GUPPI); ll-ub-4096/8192 with borrowing read
  2,404 / 3,584 but GUPPI set the cache floor to 0 and chat to 314K / 240K, writing 50 / 26; ll-ub-16384 chat only
  10,240 (43K refused). Avalon: chat 64K q8_0 911 MiB, cache 11.1 GB, 93% hits. GUPPI bugs sent to its thread.
  Next: pf-35b (kernel profile of both) to aim the ports (first request found no 5090 free; re-queued).
- sw-35b (run 47801601142, GUPPI 38aa00f, 1 timed run a row, +-5%): same words and faster: 0109 REGISTER_RAM
  +15% write / +62% read, 0057 PINNED_UPLOAD +10% / +33%, 0191 PLE_GATE_FIRST +6% / +24%, 0197 ALLOC_PLAN +4% / +4%,
  0071 READ_AHEAD read +4%. Slower: LOOKAHEAD (write halves), STREAM_NEXT and lfru (read 4-5x slower),
  KQ_MASK_BUILD, READ_LAYERS, STEP_TUNE (744 vs 1,190 read). Faster read but long-read words change: LEND,
  BORROW_WRITE, ALL_GROUPS, STREAM_AHEAD. CACHE_TAIL no start. CKPT_LEAN changed words on both prompts (PR 52 turns it
  on). MTP rows: GUPPI -md OOM. Winners sent to the GUPPI thread.
- sw-27b re-run (47804027485): no off key beats plain; MTP alone ~308 tok/s on a 5090 (words differ from plain without
  PR 57's exact rounds); MTP_FUSE keeps words, 176.
- sw-27b run 1 (Dec 7, run 47796622465, 5090 held to 16 GB, build ecc3fd0, GUPPI 996bebc): plain 106.9 tok/s code,
  3,470 tok/s reading a 43K-token prompt (12.4 s first word). `GGML_CUDA_ASYNC_INPUTS`, `LLAMA_KQ_MASK_POS`,
  `GGML_ALLOC_PLAN`: same words, no gain (within 1%). MTP rows invalid for speed (ngram-mod replayed the warm-up
  answer: 552 tok/s), and GUPPI gave every MTP row only 4,096 tokens of chat ("check measure was over" three times,
  guesser 1,292 MiB) against 48,128 without MTP, so their 43K read was refused: sent to the GUPPI thread.
  `LLAMA_SPEC_GATE_TIME=1` changed the words against plain (the only MTP row that did): recheck with MTP alone before
  PR 52 turns it on by default. Re-run with MTP-only drafting queued.

- pf-35b: 1st try no nsys (fixed 6af623e), 2nd and later tries "no RTX 5090 free" (from ~13:00 UTC Dec 7). Asked
  the stand-in thread for sm_120 fallback cards (RTX 5080 16 GB) and retries. Combined-winners rows added (1e4d32a).

**Dec 8 update (owner: "extract kernel efficiency from Avalon's engine and systems and integrate into Lamplight";
keep true 1-1 parity with Vulkan: every CUDA port gets its Vulkan version in the same PR; apply an idea to our other
kernels where it fits):**
- Queued (Dec 8, $4 cap each): `av-35b` (winners together vs Avalon) and `pf-35b` (Nsight kernel profile of both
  engines); `qs-35b` (the ports, CUDA and Vulkan rows, `sweep-q35.txt`). The profile sets the order of the ports.
- 0322 card test (Dec 8, L40S held to 16 GB): LOSER, stays off. CUDA long-chat writing 0.94x and words changed on the long read; Vulkan short writing 7.6 vs 49.3. Note the L40S pod: CUDA 93 write / 419 read, Vulkan 49 / 134 (Vulkan parity gap to chase).
- Done: 0322 `LLAMA_QSA_GATHER=1` (writing reads only the picked cells; stock ops, so CUDA, Vulkan and CPU run the same
  path; processor test `lamplight/tests/qsa-gather.py`, same words). The first A/B says writing falls about the same
  for both engines after a 43K read (ours 114 -> 77, Avalon 155 -> 111), so the writing gap is per word (MoE, hc,
  GDN), not attention, and the reading gap (2,404 vs 6,036 at the same 4K step) is the big one.
- Found: we already have sparse flash attention from the mask (CUDA `use_sparse`, Vulkan `fa_sparse_compact`), and
  `ggml_flash_attn_ext_rows` (kv_rows) on CUDA and CPU but NOT on Vulkan (`supports_op` refuses `src[5]`).
- Next, in order unless the profile says otherwise: (1) QSA prompt path by tiles of 16 queries with no `[n_kv, n_tokens]`
  mask (Avalon `ggml_qsa_select_tiles`, `qsa-select.cu`, the tile-mask read in its fattn); (2) GDN prompt recurrence in
  chunks on tensor cores (Avalon `gdn-wmma.cu`, GGML_CUDA_GDN_TC2; Vulkan with coopmat); (3) the hc pre/post fusions
  (`qwen4-hc.cu`, `hc-mix.cu`); (4) MoE prompt kernels (`moe-f16.cu`, down rows in FP16, `moe-weighted-reduction`);
  (5) the expert ring / lower working memory (`moe-ring*.h`, `ubatch_fit`). Avalon's Vulkan side has only the basic
  hc and GDN shaders, so the Vulkan versions are ours to write.

**Dec 8 late (run 48156143282, GUPPI 7175ec4, L40S held to 16 GB, Qwen 4 35B):** borrowing now has room (fill
leaves 384 MiB) and the step tuner climbs 2048 -> 4096 (3,453 tok/s) and settles. GUPPI default (MTP n3): 121 write /
2,634 read of 43K; fixed step 4096 reads 3,524. Avalon on the same card: MTP 185 / 7,152, plain 101 / 5,441. n3 beats
n2 (121 vs 110). Left: (a) with MTP, steps 8192/16384 read 567/430 (big-step cache hit rate 37%; cause unknown, GUPPI
thread looking); (b) writing is faster at small steps (step 256 writes 139.5) because working memory takes cache room;
(c) MTP writing 121 vs Avalon's 185 = the MTP path itself (draft graph, hosted MoE for misses). The run for e8582bc did
not start: the stand-in test budget is used up until the owner sets a new one.

**Next run, once the owner sets a new test budget:** merge GUPPI's branch for be4327d (`LLAMA_GUPPI_OWN_STEP`, off),
then add two `av_rows`: `ll-own512` (`LLAMA_GUPPI_OWN_STEP=512`, against ll-g-plain: write tok/s and the 43K read) and
`ll-ub16k-mtp-diag` (`LLAMA_GUPPI_UBATCH=16384 LLAMA_GUPPI_DEBUG=1`, `-lv 4`, MTP default on: times the draft pass
against the target's at a big step). Resolve PATCHES.md by hand (the 0287 line conflicts).

**Still to do:**
1. Read the three pods' `ab-summary.txt` (branch `standin-results`, folders `runs/*-claude-project-thread-2ezk9p-*`).
   Winners = faster with words `a= d=`; send them to the GUPPI thread to turn on, and add the A/B pairs to the rival
   bench CSV (`/mnt/project-files/rival-bench/`, page pairs by row id).
2. Port, in this order, the missing Avalon pieces that apply to Qwen 4 (table below, "port" rows), each as its own
   patch, off by default, words checked against plain on a rented card.
3. Then npc final check only when the owner says so.

**Survey: Avalon's speed changes, Qwen 4 (qwen4exp) and generic, against Lamplight**

| Avalon | What | Lamplight | Verdict |
|---|---|---|---|
| buun expert cache, LFU, hosted MoE (9845f15e ... 18405a32) | GPU expert cache; card computes cached experts while the CPU does misses | own cache (0016-0110), doorbell 0042 | have (own design) |
| b936600f, 7dcc8a75, 5d72de36 | compute buffers borrowed from the expert cache (MTP draft too) | 0048 borrowed reading, 0065 borrow-write | have, OFF; card test in sw-35b |
| 757f62ef, 265e2a14 | end of the KV cache lent to the expert cache | 0049 shelf | have, OFF; sw-35b |
| 29e013b7, b48f0d84 | prompt step fitted to what the cache can lend, equal parts; `ubatch_fit`'s line | 0064 step fit | have, OFF; GUPPI tuner (PR 55) |
| 6f9964d2 | prompt reads cached experts in place | 0069 | have, on |
| 6d4f7591, 5942fb7b, b7eacfc6, 8b9a0f46 | expert prefetch / prompt expert ring (on by default on NVIDIA) | 0059/0067/0071 stream and read ahead | have, OFF; sw-35b |
| 03c749ef, 213b569d, 18a082bf | expert arena in registered RAM | 0060 RAM cache, 0109 register RAM | have, OFF; sw-35b |
| 9d51ead4, 9f0d0379 | cache preloaded from an expert ranking | 0016/0020 ranking | have |
| 525aff21, 5f1cdc76, 64d4edd3, 98bc077b.. | reserve at load, lean checkpoints, PLE gate first, offline alloc plan | 0193, 0194, 0191, 0197 | have, OFF (PR 52 turns 0193/0194 on); sw-35b |
| 37581e9d | MTP draft length token by token (+5%) | 0162 (PR 3, open) | port pending merge |
| 28ccdd20 | backend sampling on by default on NVIDIA | PR 52 | pending merge |
| 33367164 | MMQ without stream-k for its own types (+11% prompt, 4090) | n/a (its types) | skip until IQ*_K |
| dcf596c6 | IQ4_K / IQ5_K / IQ6_K types (its 5-bit Qwen 4 file) | none | port later (quality per bit, not speed; needed to load Avalon's file) |
| 32e1250d, f0ba8967, 05bd0648 | FP16 prompt MoE kernels at Qwen 4's shape, FP16 down rows | none | lossy math; Turbo only, after a words check |
| b7930400, 76c3c643, 7a4f6135 | prompt GDN (delta-net) in chunks on tensor cores (mma.sync), default sm_80+ | stock GDN | PORT: biggest prompt item for Qwen 4 (3 of 4 layers are delta-net); words check needed |
| 3c7e3fd5, 9e7b8cd8, 2c346ba1, d66513f4, 1200934a, e399c4cd | QSA_SELECT op, tile-list sparse attention, int8 per-query prompt attention | plain flash attention + mask | PORT: Qwen 4's long reads (19K-250K) |
| 3e892815, 1a4f992b | radix top-k for the QSA indexer | stock top-k | port with QSA |
| b48f0d84 (fused indexer top-k) | indexer top-k fused | none | port with QSA |
| e217a0ae, 0511e9a2 | multi-task kernel (QSA select in top-k, gathers and gate fused), on | none | port (writing) |
| d4e3ce75, c032eaab, 64b30036, 4fd76fb6, 3d5aa1fc, 367cf8b1, 36f8855f | hyper-connection (hc) kernels fused (down/inject 43 -> 7 us) | partly (hc_post in 16 files) | PORT: check one by one, exact |
| 2a5510b8, be372416, 5db7bb58, f6df9353, 6d5cbda8 | gated norm, GDN gates, l2 norm in conv, ssm_conv with cached state: one kernel each | partly | port (exact elementwise fusions) |
| ebc744f6, 7f5776b7, 9eea2945, dd5bcb83 | one launch for several mmvq of one activation; shared q8_1; gate+up+GLU 2-8 cols | FLYX ports 0232-0234, 0283 | compare, port what's missing |
| b7d8f5aa, e09e775f, 3370955a | MoE down weighted and summed in one MUL_MAT_ID | none | port (prompt); summing order changes -> words check |
| 5af77d38, deaca6a4 | non-temporal weight loads in mmvq / hc kernels | none | port (exact) |
| 6d60e032 | routers stored F32 holding BF16 values loaded as BF16 | none | port (exact: same values) |
| a715254c, 077f500a, e6022ec1 | qwen4exp graph: 2 nodes a token not 40, generation graph independent of context, build only the input path used | none | port (exact, CPU side) |
| fb78456b | expert tail skip, OFF for Qwen 4 | n/a | lossy; Turbo only |
| b9addc76 | copied tensors' pages dropped from the page cache after load | none | port (RAM, small) |
| c43f3ad4, e58be908, 73638450, 179ceaa1 | HIP prefill ring CPU share, queue caps, scratch | AMD only | later, with the AMD bench |
| 809e6888, a40bb4f5, 87635790 | several GPUs: per-layer cache, pipeline stages, expert split | none | skip (one-card goal) |

**Decisions already made:** words must match plain decoding (lossy only behind Turbo); GUPPI sets every dial, no hand
flags (`LLAMA_GUPPI_UBATCH` is a lab A/B key only); every new piece off until a card test shows a gain; the step tuner
is built once, in PR 55 (coordinator, Dec 7).

**Related:** [PATCHES.md](../PATCHES.md) 0302; [ENGINE-MAP.md](../ENGINE-MAP.md) section 0302; GUPPI PR 55 and its
handoff `lamplight/handoffs/guppi.md`; the stand-in kit README `lamplight/bench/standin/README.md`; Avalon
https://github.com/freriadoc/Avalon (README "Qwen4-35B-A3B", PRs #94-#100).

**Where the code is (code map):** `lamplight/bench/standin/pod-bench.sh` (hooks: `NEED27`, `NEEDVK`, `AB`, the
"Lamplight 0302" block before the op checks), `ab-suites.sh` (`av_fetch`, `av_build`, `av_run`, `av_rows`,
`sweep_rows`), `ab-summary.py`, `sweep-s35.txt`, `sweep-s27.txt`, `sweep-q35.txt`. 0322: `src/models/qwen4exp.cpp` `build_qsa_sel` (the gather block, "Lamplight 0322") and
`build_attn_qsa` (the `rows` branch). Engine files the next ports will touch:
`src/models/qwen4exp.cpp`, `ggml/src/ggml-cuda/` (gated-delta-net, fattn, topk, mmvq), `src/llama-graph.cpp`.
