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
`Standin-Rows: myrow|cu|LLAMA_X=1|-md $D --spec-type draft-mtp;...` (extra rows). An extra row may end in `|qwen4` to run on Qwen 4 35B-A3B instead of the 27B (`Q4_QUANT`, default UD-Q4_K_XL, every part of it from the first Qwen4-35B-A3B GGUF repo found, unsloth first; its MTP head is inside the file, so `--spec-type draft-mtp` with no `-md`). The pod downloads it only when a row asks. Name a row pair `q4-plain` / `q4-mtp...` so the words compare. `Standin: build` only builds (free). Cards: `Standin-Card: a5000|3090, 4090, 5090, a40|a6000, none` (one pod per comma group, first free of its `|` alternatives, `none` = no card; `@<USD>` after a group = that pod's own cap, else `Standin-Cap` per pod; no 90-minute limit, the cap sets the life; 0360; `a5000x2` = a pod with two of that card, x2 to x4, with every price and cap counted for all of them, 0485). `Standin-Disk: 180` gives the pod that many GB of disk (0491; 90 unless asked, at most 300; its price counts in the life). Another project's kit: `Standin-Runs: kit:pinned` with `Standin-Rows: pin|<https URL>|<sha256>` (see `../pinned/README.md`). A Qwen 4 row's args may name `$Q4OLD` or `$Q4NEW` (`-md $Q4NEW --spec-type draft-mtp`): Qwen's old or new MTP head (the newest "Update MTP weights" upload and the upload before the first one) from their own HF repo, converted on the pod by `q4-heads.sh` to an MTP-only file with the shipped head's tensor types; `q4heads-check.txt` says whether anything but the head changed. Put `KEYS=abc` in a row's env to skip the 16K read, and `HOLD=off` to give that row and the rest after it the whole card.
Or: Actions tab, "Stand-in bench", Run workflow, pick a branch or commit.
GitHub then queues the request on branch `standin-queue` (`requests/<run>.json`); the laptop dispatcher picks it up
within a minute while it runs. A `CLAIMED` file appears in the results folder when its pod starts.

## npc first (the owner's desktop, Dec 8)

A request that fits the 16 GB card runs on npc, through npc's own job queue, and costs nothing. `npc-runner.mjs poll`
(a scheduled task on npc) claims it on `standin-results` (summary `queued on npc: ...`) and writes one job file into the
queue; the queue runs `npc-runner.mjs run RUN` when the card is free, which builds the commit and runs `pod-bench.sh` with
`STANDIN_HOST=npc` (Git Bash in a Visual Studio x64 prompt; no card hold, builds and models kept between runs, only the
bench's own processes stopped) and pushes the status and summary so far at every step, then the results (`pod.txt` says
`pod npc`, $0). Settings: `npc-runner.json` on npc (see `npc-runner.example.json`; npc's paths never go in the repo).

What goes where: `Standin-Where: npc` (npc only, never rented), `Standin-Where: cloud` (rented), or no line: npc, unless the
request runs another kit (`kit:...`, `cuda-stack`) or asks for a big card (`Standin-MaxPrice: 2.7`). The laptop leaves a
fitting request to npc for `NPC_WAIT_MIN` (20) minutes and rents it only if npc has not claimed it by then (the runner is
off). A branch whose kit predates this (no `STANDIN_HOST` in its pod-bench.sh: merge lamplight) is rented as before.
How well npc's numbers line up with the rented cards' desktop estimate: unproven in our lab, as we have yet to test.

## The laptop dispatcher (owner's laptop, started once)
PowerShell, in a folder for its working files, with the laptop's own RunPod key in `RUNPOD_API_KEY`:

    node dispatch.mjs

It needs Node 18+ and git with push rights (results go to `standin-results`). Ctrl+C or closing the window deletes
every pod it started. If the laptop's key cannot read the balance, set `STANDIN_BUDGET_USD` to (the balance the owner
gives) - 10 (the floor, `FLOOR_USD`; the owner set $10 on Dec 8): the dispatcher then never commits more than that in total (spent so far in `standin-dispatch/spent.json`).
A new balance from the owner goes into `standin-dispatch/balance.txt` (just the number): the running dispatcher sets the
budget to it - 10 with nothing spent yet, without a restart, and renames the file `balance.used.txt`.
A test cut off because the window closed mid-run runs again when the window is back. On Windows it turns QuickEdit off
for its window at start, so a click in it cannot pause the tests. A pod without NVIDIA Vulkan (only llvmpipe) is
swapped for another when the request has Vulkan work (3 tries, then CHECK); a run that skipped Vulkan never says PASS.
Batching (the owner, Dec 7): put all of a commit's tests into one `Standin: go` push. The dispatcher runs one test at a time
per commit: the same commit with the same tests is skipped (`not run: the same commit and tests as run N`), other tests
of that commit wait until it ends, and a newer commit on the branch replaces a test not started yet (queued or waiting for a card).
It updates itself: it checks `lamplight` every `RELOAD_MIN` (10) minutes, and when `dispatch.mjs` there is newer it
starts no new test, waits for the running pods to end (at most one pod's life, `HARD_MIN`), then saves it (the old copy as `dispatch.mjs.bak`) and starts it again in the same window. A new
copy that fails within 2 minutes is rolled back and not loaded again. `SELF_UPDATE=0` turns this off. It never reloads
during a run; tests not started yet stay queued and are picked up after the reload. When it starts, a run that an earlier
copy left unfinished (CLAIMED names a pod with no final pod.txt for it) has its pod deleted if it is still up, and runs
again once (`cut-off.txt` marks the rerun; a second cut-off ends as CHECK).
Money (the owner, Dec 8: about $31 for a week): a request without `Standin-Cap:` gets $1.50; pods cost at most `MAX_PRICE`
($1.50/h) unless the commit has `Standin-MaxPrice: 2.7` (the RTX PRO cards); no pod lives over `HARD_MIN` (90) minutes; a
request with only kernel tests or Qwen 4 rows does not download the 27B. Requests drop at 6 h; one live request per branch;
a Standin: go merged into lamplight only builds. `budget-limit.txt` ("remaining_usd N") lowers what is left to spend.
Settings: `GPU_TYPES` (cheapest first: RTX 5080, L40S, RTX 5090, then RTX PRO 5000 / 6000 Blackwell; the pod builds CUDA for the
card it gets; a branch whose kit predates that, i.e. has not merged lamplight since PR 87, gets Blackwell cards only, and the desktop estimate uses that pod's own calibration rows), `REQUEUE_MIN` (10: when no card is free the request stays queued, its summary says `waiting:` with the
real RunPod answer, and it is tried again this often until `MAX_AGE_H`; a restarted dispatcher picks waiting requests up
again), `RETRY_MIN` (0: extra minutes of 3-minute retries inside one try), `MAX_PODS` (3), `FLOOR_USD` (10), `MAX_PRICE` (1.5), `DEFAULT_CAP` (1.5), `HARD_MIN` (90),
`MAX_AGE_H` (12: older requests are skipped; a waiting one then ends `not run: no card free on RunPod for 12 h`), `STANDIN_FREE_MIB` (15360). Its log: `standin-dispatch/dispatch.log`; full pod logs: `standin-dispatch/logs/`.
The workflow file must be on the pushed branch (branches from lamplight have it).

## What it runs (27B UD-IQ3_XXS + MTP Q4_0, unsloth/Qwen3.8-27B-GGUF; prompts code / explain / summary, 512 words, greedy)
| Row | What |
|---|---|
| `cu-g-plain`, `cu-g-mtp` | CUDA, GUPPI on, Turbo off, no hand-set dials; plus prompt d, a ~16K-token read |
| `vk-g-plain`, `vk-g-mtp` | the same through Vulkan (`GGML_VK_EXACT_ROUNDS=1`) |
| `cu-cal-*`, `vk-cal-*` | the desktop reference flags (ctx 4096), to map pod numbers to the desktop |
| `rr-cuda(-exact)`, `rr-vk(-exact)` | `test-round-rows` |
| `tla-cuda`, `tla-vk` | `test-llama-archs` on the card against the processor, architectures `TLA_ARCHS` (a regex, default `^ergo$`, 0312) |
| `tbo-cuda`, `tbo-vk` | `test-backend-ops` against the processor |
| `tl-35b` (only when asked, `Standin-Runs: tl-35b`) | Qwen 4 35B-A3B UD-Q4_K_XL, GUPPI on: largest tool result and reply handled well (`tool-limits.py`, 0297) |
| `lt-cvec-cuda`, `lt-cvec-vk` | only when named in `Standin-Runs`: `lamplight/tests/live-cvec.py` (0315, live control vector + `llama-act-dump`) on a tiny model and on the bench model (`-tiny`, `-27b`) |
| `lt-lora-cuda`, `lt-lora-vk` | only when named in `Standin-Runs`: `lamplight/tests/moe-lora-share.py` (0326, LoRAs next to the processor share, heal adapters for stand-ins) on a tiny made-up brain |
| `lt-linattn-cuda`, `lt-linattn-vk` | only when named in `Standin-Runs`: `test-backend-ops` for the linear-attention backward (0400-0402): `*_BACK` against the processor, `*_GRAD` against finite differences, the forward ops, and perf of the `*_BACK` ops |
| `lt-actx-cuda`, `lt-actx-vk` | only when named in `Standin-Runs`: `lamplight/tests/act-experts.py` (0327, `llama-act-dump --act-tensors` per-expert files) on a tiny made-up brain |
| `lt-refusal-cuda`, `lt-refusal-vk` | only when named in `Standin-Runs`: `lamplight/tests/refusal-dial.py` (0329, Bob's live refusal dial) on tiny made-up qwen35moe and qwen4exp brains with MTP, then the 27B with its MTP file and Qwen 4 35B-A3B (downloaded for these rows) (`-tiny`, `-27b`, `-q4`) |
| `lt-glimmer-cuda`, `lt-glimmer-vk` | only when named in `Standin-Runs`: `lamplight/tests/muse-glimmer-15-real.py` (0352/0353) on the real Muse Glimmer 1.5 (`GL_REPO`, default unsloth/Muse-Glimmer-1.5-30B-GGUF; `GL_QUANT`, default UD-Q4_K_XL; plus its mmproj, downloaded for these rows only), GUPPI on, no hand-set dials: the plan (picture reader room), a text prompt, a picture and a 10 s video (`tools/mtmd/test-1.jpeg`, `test-3.mp4`); speeds and answers in `<row>.result.json` |
| `lt-glimmer-small-cuda`, `lt-glimmer-small-vk` | the same test on a Glimmer 1.5 file that fits a 16 GB card whole (`GL_QUANT_SMALL`, default UD-IQ3_XXS), downloaded only when one of these rows is named |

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
