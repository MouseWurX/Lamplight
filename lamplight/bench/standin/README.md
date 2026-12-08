# Stand-in bench: test Lamplight in the cloud instead of the owner's desktop

The default way every thread checks speed and exact words. The owner's desktop (RTX 5070 Ti 16 GB) is only for a final
check, and only when the owner says so.

**What it is:** a rented RTX 5090 on RunPod (Blackwell, the same chip family as the 5070 Ti, about $1.39/h) with its
memory held down to the desktop's free 16 GB (`vram-hold`), so GUPPI plans the way it would on the desktop.
GitHub builds every requested commit first (`.github/workflows/standin.yml`, free for this public repo), so a commit
that does not build never rents a pod; the pod then builds it with the same flags. The RunPod key never leaves the
owner's laptop: the laptop runs `dispatch.mjs`, which rents. Up to 3 pods at once (one per request), so several threads
test at the same time.

## Start a run
Push a commit whose message has the line

    Standin: go

Optional lines: `Standin-Cap: 3` (USD, default 4, at most 12), `Standin-Runs: cu-g-plain cu-g-mtp rr-cuda` (only these),
`Standin-Rows: myrow|cu|LLAMA_X=1|-md $D --spec-type draft-mtp;...` (extra rows). `Standin: build` only builds (free).
For a new kernel, `Standin-Runs` also takes op checks that need no model (none of the rows above then run, nothing is
downloaded): `op=WICKBOOK` (test-backend-ops `test` and `perf -o WICKBOOK` on CUDA0 and Vulkan0, files `tbo-op-*`,
`perf-*`) and `perf=MUL_MAT@type_a=iq2_xxs` (`perf -o MUL_MAT -p <regex>`, the plain type to beat). Either may end in
`:KEY=VALUE[:KEY=VALUE]`, environment for that run only (its files get a suffix): `op=WICKBOOK:LAMPLIGHT_WICKBOOK_CUDA_MM=mmq`. `wbprof=REPO[@d4b8,d4b12,d2b12]` profiles WickBook against stock: the shortest IQ2_XXS
`.gguf` of the public repo REPO and WickBook copies of it (`wb-fake.py`: random indices, real shapes), llama-bench pp512/tg128
on CUDA0 and Vulkan0, then per-kernel times of one prompt batch and 32 tokens (nsys on CUDA, GGML_VK_PERF_LOGGER on Vulkan).
Or: Actions tab, "Stand-in bench", Run workflow, pick a branch or commit.
GitHub then queues the request on branch `standin-queue` (`requests/<run>.json`); the laptop dispatcher picks it up
within a minute while it runs. A `CLAIMED` file appears in the results folder when its pod starts.

## The laptop dispatcher (owner's laptop, started once)
PowerShell, in a folder for its working files, with the laptop's own RunPod key in `RUNPOD_API_KEY`:

    node dispatch.mjs

It needs Node 18+ and git with push rights (results go to `standin-results`). Ctrl+C or closing the window deletes
every pod it started. If the laptop's key cannot read the balance, set `STANDIN_BUDGET_USD` to (the balance the owner
gives) - 20: the dispatcher then never commits more than that in total (spent so far in `standin-dispatch/spent.json`).
Settings: `GPU_TYPES` (sm_120 cards only, as the builds are sm_120: RTX 5090, RTX 5080, RTX PRO 5000 Blackwell, RTX PRO
6000 Blackwell), `REQUEUE_MIN` (10: when no card is free the request stays queued, its summary says `waiting:` with the
real RunPod answer, and it is tried again this often until `MAX_AGE_H`; a restarted dispatcher picks waiting requests up
again), `RETRY_MIN` (0: extra minutes of 3-minute retries inside one try), `MAX_PODS` (3), `FLOOR_USD` (20), `MAX_PRICE` (2.8),
`MAX_AGE_H` (12: older requests are skipped; a waiting one then ends `not run: no card free on RunPod for 12 h`), `STANDIN_FREE_MIB` (15360). Its log: `standin-dispatch/dispatch.log`; full pod logs: `standin-dispatch/logs/`.
The workflow file must be on the pushed branch (branches from lamplight-next after this PR merged have it).

## What it runs (27B UD-IQ3_XXS + MTP Q4_0, unsloth/Qwen3.8-27B-GGUF; prompts code / explain / summary, 512 words, greedy)
| Row | What |
|---|---|
| `cu-g-plain`, `cu-g-mtp` | CUDA, GUPPI on, Turbo off, no hand-set dials; plus prompt d, a ~16K-token read |
| `vk-g-plain`, `vk-g-mtp` | the same through Vulkan (`GGML_VK_EXACT_ROUNDS=1`) |
| `cu-cal-*`, `vk-cal-*` | the desktop reference flags (ctx 4096), to map pod numbers to the desktop |
| `rr-cuda(-exact)`, `rr-vk(-exact)` | `test-round-rows` |
| `tbo-cuda`, `tbo-cuda-shortconv`, `tbo-vk` | `test-backend-ops` against the processor (CUDA: every op but SHORT_CONV, then SHORT_CONV alone, as one of its cases aborts at ssm-conv.cu); need no model when asked for alone |

Each MTP row's words are compared with plain's (same group, same keys). The summary also gives reading speed
(tok/s on the long read), first-word time, kept drafts, the GUPPI plan of each row and its card memory.

**Desktop estimate:** every row's tok/s x (desktop reference / this pod's cal row), per backend, plain or MTP, prompt.
References are in `calibration.json` (CUDA MTP 190/102/160, plain ~59; Vulkan plain ~46, MTP n3 exact 81/61/71).
The cal rows run in every pod, so the estimate follows that pod's own speed. How well it tracks the desktop is unproven
in our lab, as we have yet to test (first desktop confirmation pending, when the owner says so).

## Results
- **Live** (owner's rule): at every new step the dispatcher pushes `STATUS` and the summary so far (first line
  `RUNNING (so far ...)`) to the run's folder, so results stream back while the pod works.
- Branch `standin-results`, folder `runs/<date>-<branch>-<commit>-<run>/`: `summary.txt`, `summary.json`, `pod.txt`
  (pod, price, minutes, cost). Read with `git fetch origin standin-results`.
- `out.tgz` (every log) is in the results folder when under 50 MB, and always on the laptop in `standin-dispatch/logs/`.
- First line of `summary.txt`: `PASS`, or `CHECK - <what failed>`.

## Money and safety
- No RunPod key on GitHub, ever (the owner's rule). Only the laptop holds it.
- Refuses to rent unless balance - this cap - what is already running stays >= $20. Refuses a pod over $2.80/h.
- The pod lives at most cap / $2.80 x 60 minutes (85 min at $4). The dispatcher deletes it at DONE or at the cap and
  checks it is gone; the pod also deletes itself at the cap when RunPod gives it a key.

## Files
`dispatch.mjs` (laptop: floor check, rent, wait, fetch, delete, push results), `start.sh` (pod: serves results on port 8000,
soft stop 8 min before the cap), `pod-bench.sh` (pod: models, memory hold, rows, tests), `client.py` (the desktop
harness in Python), `summarize.py`, `calibration.json`, `vram-hold.cu`, `readme-excerpt.txt` (prompt c's text).
Built from the Vulkan kit (`lamplight/bench/vk-nvidia`, PR #58), the CUDA kit (`lamplight/bench/cuda-stack`, PR #57),
the AMD kit (PR #56) and the batching kit (Lamplight 0279 branch).
