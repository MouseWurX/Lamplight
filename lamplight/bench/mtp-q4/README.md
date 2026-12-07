# Qwen 4 draft-mtp kit (handoff)

Bug: `--spec-type draft-mtp` on Qwen4-35B-A3B (qwen4exp, MTP block in blk.40 with nextn.hc_head_*) exits silently in
the fit step (`--fit on`) and dies with an access violation after load (`--fit off -ngl 99 --n-cpu-moe 28`), on
next50/next56 (Windows, 5070 Ti 16 GB). The same flags without draft-mtp work.

## Where it stands
- Processor only, tiny made-up qwen4exp + MTP block (lamplight/tests/tiny-qwen4-mtp-brain.py from PR #60): lamplight-next
  da20ff5 runs draft-mtp with the reported flags, fit on and off, same words as plain. So the crash needs a card or the
  real file.
- This kit reproduces it on one rented card held to 16 GB free, then tests fixes.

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
