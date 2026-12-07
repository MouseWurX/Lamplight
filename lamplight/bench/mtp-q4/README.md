# Qwen 4 draft-mtp kit (handoff)

Bug: `--spec-type draft-mtp` on Qwen4-35B-A3B (qwen4exp, MTP block in blk.40 with nextn.hc_head_*) exits silently in
the fit step (`--fit on`) and dies with an access violation after load (`--fit off -ngl 99 --n-cpu-moe 28`), on
next50/next56 (Windows, 5070 Ti 16 GB). The same flags without draft-mtp work.

## Where it stands (Dec 7, rented RTX 5090 held to 16 GB free)
- Crash: found and fixed, Lamplight 0300 (CUDA support check of ARANGE read a missing source; 0182 merge slip).
  Job 03: next56 and lamplight-next crash in all 4 MTP runs, backtrace ggml_backend_cuda_device_supports_op <
  ggml_backend_sched_split_graph < resolve_fused_ops (fit probe or context creation). Job 04: fixed build runs
  n-max 1/2/3, fit on and off. The fit already counts the MTP head (common_fit_apply's extra model).
- Words, not yet the same as plain (open):
  1. Plain is repeatable (job 05).
  2. Under --fit on, the MTP runs are placed differently (the head's memory counts), so some experts run on the other
     device: the first word can differ (jobs 04-06). With one placement (--fit off -ngl 99 --n-cpu-moe 28, job 08) the
     first words match and the split moves later (char ~30-260).
  3. n_rs_seq 2 alone (LLAMA_TEST_N_RS_SEQ=2, no drafting) changes plain's words; 1 doesn't; with LLAMA_RS_REPLAY=1
     it doesn't (job 07). So n-max >= 2 wants LLAMA_RS_REPLAY=1.
  4. The remaining splits were the guess checks. With PR 57's exact rounds (GGML_CUDA_EXACT_ROUNDS=1) at one
     placement (job 09), n-max 1/2/3, with and without LLAMA_RS_REPLAY=1, give the SAME words as plain on all 3
     prompts, and a repeat run is the same: plain 45-46 tok/s, n-max 2 66/59/46-50 (up to 1.4x), acceptance
     0.82/0.62/0.42.
  5. Under Lightsmith's --fit on command with exact rounds (job 10): n-max 1/2/3 write the same words as each other,
     but not plain's (first word on 2 of 3 prompts): the fit places the experts differently once the MTP head counts.
     There plain is 109/124/130 and MTP is slower (n-max 1: 107/112/106). Open: give plain and MTP one placement
     under --fit (or GUPPI), then check speed again.
- Rental Dec 7: one RTX 5090, ~97 min, ~$2.25, deleted.
- laptop-run.py here still uses RunPod's v1 REST API; the laptop's working copy was moved to the v2 API (one card
  type per request, one disk at /workspace) and a full python path. Port those before the next rental.
- Results: the laptop's results folder (job logs, srv-*.log, words-*.txt).

## How it runs
- Laptop: `python laptop-run.py <results dir>` rents one RTX 5090 (or 4090), mirrors the pod's files into the results
  dir every 30 s and always deletes the pod (DONE, cap, Ctrl+C, error). CAP_USD 5 by default, MAX_PRICE 2.0/h,
  refuses under the $20 floor when the key can read the balance.
- Pod: pod.sh clones this branch, holds the card to 15360 MiB free (vram-hold.cu), downloads Qwen4-35B-A3B UD-Q4_K_XL
  (hf-get.py), then every minute pulls the branch and runs each new `jobs/NN-*.sh` once. Push a job to run it;
  rename `jobs/99-done.sh.off` to `99-done.sh` to end the run.
- lib.inc: build <ref> <name> (CUDA sm_120, RelWithDebInfo), serve (under gdb: backtrace on a crash), ask (3 prompts,
  n_predict 300, temp 0: tok/s, draft acceptance, words), same (words vs plain).

## Code-map locations
- MTP block load: src/models/qwen4exp.cpp load_arch_tensors (nextn.* in the loop over n_layer..n_layer_all); MTP graph:
  graph_mtp in the same file. MTP memory: src/llama-model.cpp create_memory, the QWEN4EXP + LLAMA_CONTEXT_TYPE_MTP filters.
- Fit: common/fit.cpp common_params_fit_impl / common_get_device_memory_data_impl; the MTP context as the "extra model":
  common/common.cpp common_fit_apply.
- MTP draft context: common/speculative.cpp (draft-mtp), h_nextn device rows src/llama-context.cpp h_nextn_dev_alloc.

## Next
1. Job 01 (repro on next56 and lamplight-next) -> backtraces in srv-*.log.
2. Fix, as a Lamplight NNNN commit; job 02 = n-max 1/2/3 vs plain on the fixed build, words compared.
3. Kit build for Lightsmith must load Qwen 4 (12359 can't: unknown pre-tokenizer qwen4).
4. Re-tests use --moe-cache-mib 8000 --moe-cache-cpu-share 0 (Lightsmith: 32 GB RAM falls to 3 GB free without it).
5. npc final check (short, under the GPU lock) only when Squeak says npc is free.
