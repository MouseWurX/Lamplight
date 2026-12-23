# Mistral 5 Nano bench (Lamplight 0356)

Lamplight against stock llama.cpp and chonk.cpp on Mistral 5 Nano (NemoChonk-Nano-95B-A7B MXFP4), on one rented card held
to 16 GB, all three built on the pod from source. Start it with a commit whose message has these lines:

```
Standin: go
Standin-Runs: kit:nemochonk
Standin-Cap: 3.5
```

Cost: one pod, at most the cap ($3.50 on the first run) and 90 minutes (the stand-in's limits). Results: branch `standin-results`, `runs/<date>-<branch>-<sha>-<run>/summary.txt`.
What each row is, and what goes in and out: `CONTEXT.md` and the top of `pod-bench.sh`.

## Defaults check (Dec 21)

After 0371-0393 (pinned load with the in-graph lookup on CUDA and Vulkan, the drive tier's RAM give-back), rows `l1`
(GUPPI's defaults, CUDA), `v1` (GUPPI's defaults, Vulkan), `u1` (stock llama.cpp) and `h1` (Lamplight by hand with
stock's settings) show how far GUPPI's own plan is from the best hand settings and from stock (run 4: stock 54.5, by
hand 48.2, GUPPI 44.8 tok/s). Cap $1.50.

Result (Dec 21, run at 697fec3, L40S held to 16 GB): write tok/s on the three prompts, GUPPI CUDA 34.7/36.6/33.6, by hand
47.6/49.1/46.0, GUPPI Vulkan 34.7/36.9/35.4, stock 53.1/55.4/52.2. The pod's driver refused to register the brain's map,
so GUPPI's CUDA plan fell back to the plain map; 0421 checks first and goes pinned. Recheck: rows l1 and h1 after 0421 (the first two tries, Dec 22, were refused by RunPod: the laptop window still held the expired key; third try Dec 23 after its restart).
