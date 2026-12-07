# Stand-in bench: test Lamplight in the cloud instead of the owner's desktop

The default way every thread checks speed and exact words. The owner's desktop (RTX 5070 Ti 16 GB) is only for a final
check, and only when the owner says so.

**What it is:** a rented RTX 5090 on RunPod (Blackwell, the same chip family as the 5070 Ti, about $1.39/h) with its
memory held down to the desktop's free 16 GB (`vram-hold`), so GUPPI plans the way it would on the desktop.
Builds are made by GitHub (`.github/workflows/standin.yml`, free for this public repo), so the pod never builds.
Every branch rents its own pod: several threads test at once.

## Start a run
Push a commit whose message has the line

    Standin: go

Optional lines: `Standin-Cap: 3` (USD, default 4, at most 12), `Standin-Runs: cu-g-plain cu-g-mtp rr-cuda` (only these),
`Standin-Rows: myrow|cu|LLAMA_X=1|-md $D --spec-type draft-mtp;...` (extra rows). `Standin: build` only builds (free).
Or: Actions tab, "Stand-in bench", Run workflow, pick a branch or commit.
The workflow file must be on the pushed branch (branches from lamplight-next after this PR merged have it).

## What it runs (27B UD-IQ3_XXS + MTP Q4_0, unsloth/Qwen3.8-27B-GGUF; prompts code / explain / summary, 512 words, greedy)
| Row | What |
|---|---|
| `cu-g-plain`, `cu-g-mtp` | CUDA, GUPPI on, Turbo off, no hand-set dials; plus prompt d, a ~16K-token read |
| `vk-g-plain`, `vk-g-mtp` | the same through Vulkan (`GGML_VK_EXACT_ROUNDS=1`) |
| `cu-cal-*`, `vk-cal-*` | the desktop reference flags (ctx 4096), to map pod numbers to the desktop |
| `rr-cuda(-exact)`, `rr-vk(-exact)` | `test-round-rows` |
| `tbo-cuda`, `tbo-vk` | `test-backend-ops` against the processor |

Each MTP row's words are compared with plain's (same group, same keys). The summary also gives reading speed
(tok/s on the long read), first-word time, kept drafts, the GUPPI plan of each row and its card memory.

**Desktop estimate:** every row's tok/s x (desktop reference / this pod's cal row), per backend, plain or MTP, prompt.
References are in `calibration.json` (CUDA MTP 190/102/160, plain ~59; Vulkan plain ~46, MTP n3 exact 81/61/71).
The cal rows run in every pod, so the estimate follows that pod's own speed. How well it tracks the desktop is unproven
in our lab, as we have yet to test (first desktop confirmation pending, when the owner says so).

## Results
- Branch `standin-results`, folder `runs/<date>-<branch>-<commit>-<run>/`: `summary.txt`, `summary.json`, `pod.txt`
  (pod, price, minutes, cost, deleted). Read with `git fetch origin standin-results`.
- The Actions run page: the summary, and artifact `standin-results` with `out.tgz` (every log, 30 days).
- First line of `summary.txt`: `PASS`, or `CHECK - <what failed>`.

## Money and safety
- Needs the repo secret `RUNPOD_API_KEY` (a RunPod key that can read the balance). Nobody reads it; GitHub passes it.
- Refuses to rent unless balance - this cap - what is already running stays >= $20. Refuses a pod over $2/h.
- The pod lives at most cap / $2 x 60 minutes (120 min at $4). The workflow deletes it at DONE, at the cap, and again
  in a backstop step if the run is cancelled; the pod also deletes itself at the cap when RunPod gives it a key.
- The pod gets the workflow job's own GitHub token (read-only, ends with the job) to download the builds.

## Files
`rent.py` (runs in the workflow: floor check, rent, wait, fetch, delete), `start.sh` (pod: serves results on port 8000,
soft stop 8 min before the cap), `pod-bench.sh` (pod: models, memory hold, rows, tests), `client.py` (the desktop
harness in Python), `summarize.py`, `calibration.json`, `vram-hold.cu`, `readme-excerpt.txt` (prompt c's text).
Built from the Vulkan kit (`lamplight/bench/vk-nvidia`, PR #58), the CUDA kit (`lamplight/bench/cuda-stack`, PR #57),
the AMD kit (PR #56) and the batching kit (Lamplight 0279 branch).
