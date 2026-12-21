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
