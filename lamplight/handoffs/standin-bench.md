# Handoff: stand-in bench (Lamplight 0291), branch claude/project-thread-clx00k

Goal (owner, Dec 6): make sure Lamplight is good without the owner's desktop; threads stop queueing on one computer.
Cloud pods are the default for every thread, several at once. The desktop only confirms, when the owner says so.
Owner's rule (Dec 7): the RunPod key never goes on GitHub. It stays on the laptop.

## Where it stands (update as work moves)
- Dec 7: PR #59 merged the kit (GitHub builds pass: CUDA 29 min, Vulkan 8 min). The owner refused a GitHub secret.
- Dec 7: this branch: GitHub only builds and queues (`standin-queue`); `dispatch.mjs` on the laptop rents with the
  laptop's own key. Checked end to end against a local stand-in for RunPod and git. Pods build the commit themselves
  with the flags GitHub proved. No real pod yet.
- Dec 7: results stream back live (owner's rule): STATUS + summary so far pushed at every step. Offline test: two
  requests in parallel, each pushed started / ready / DONE / final.

- Dec 7 05:40: laptop setup tried. Blockers: starting the window was refused by the laptop's permission check; the
  laptop key gets 401 on the balance query (added budget mode, `STANDIN_BUDGET_USD`); git on the laptop has no GitHub
  login, so results can't be pushed (owner signs in once at the laptop). Launcher and key wiring are on the laptop
  (private paths in project memory).

- Dec 7 01:48 local: owner started the dispatcher (budget set, GitHub sign-in works, results push). First rents failed:
  rest.runpod.io does not resolve from the laptop. Fixed: the RunPod v2 API the laptop's own rental script uses
  (api.runpod.io/v2, one card type per call, no volume), and an unreachable API is no longer reported as "no card free".

- Dec 7 07:55 UTC: first calibration run requested from this branch (`Standin: go`, $4 cap); waits for the owner's
  restart of the laptop dispatcher with the v2 fix.

- Dec 7 09:34 UTC: owner restarted the dispatcher (v2 copy). 09:40: calibration run pushed again.

- Dec 7 10:07-10:17 UTC: FIRST REAL RUN worked end to end (pod rented, held to 15363 MiB free, results streamed,
  pod deleted, 10 min, $0.23). Found: (1) timed passes on one server let ngram-mod replay the warm-up reply (502/502
  kept, 892 t/s): fixed, a fresh server per pass and an unrelated warm-up prompt; (2) Vulkan didn't start on the pod
  (NVIDIA ICD present, `vkCreateInstance` not found): added the GL/X libraries the driver needs; (3) CUDA MTP words
  differ from plain on lamplight-next (explain from word ~15, code at a leap-second line); (4) `test-backend-ops`
  aborts in `ggml-cuda/ssm-conv.cu:157` (a SHORT_CONV kernel size CUDA claims but doesn't support); (5) no GUPPI on
  lamplight-next yet (PR #55). Plain 114 t/s on the pod vs ~59 on the desktop (x1.94).

- Dec 7 11:41: rerun gave honest numbers (5090: CUDA plain 111, MTP 321/171/262, words differ; Vulkan plain 79, MTP n3
  34/47/90). Other threads ran pods in parallel. 12:50: "no card" answers now retry for 30 min, fall back to RTX PRO
  6000 Blackwell, and carry RunPod's real answer into the summary. npc calibration of the cal rows waits on npc's lock.

## Next steps
1. Merge this. Start `node dispatch.mjs` on the laptop with the owner's typed go (one go; it keeps running). Its key
   comes from the laptop's existing rental setup; never print or read it.
2. One `Standin: go` push from this branch ($4 cap): calibration + end-to-end check. Check: coopmat2 found in
   cmake-vk.log, memory held (hold.txt), every row ran, pod deleted (pod.txt, RunPod console).
3. Desktop confirmation only when the owner says so; then update `calibration.json`.
Later: a 4090 fallback (needs sm_89), a 6 GB hold row for the laptop's card class.

## Results
- `standin-results` branch, `runs/<date>-<branch>-<commit>-<run>/` (CLAIMED, summary.txt, summary.json, pod.txt).
  Laptop copies of every pod log: the dispatcher's `standin-dispatch/logs/`.

## Code-map locations
- `lamplight/ENGINE-MAP.md` section 0291-standin-bench; `lamplight/PATCHES.md` 0291 entry; `lamplight/llama-cpp-map.md`
  "Files our patches add".
- Engine parts it relies on: GUPPI `tools/server/server-guppi.cpp` (0287, PR #55), `tests/test-round-rows.cpp`,
  Vulkan exact rounds (0243, `ggml/src/ggml-vulkan/ggml-vulkan.cpp`), FLYX rounds keys (`ggml/src/ggml-cuda/ggml-cuda.cu`).

## Links
- PR #59 (the kit). Kits it reuses: `lamplight/bench/vk-nvidia` (PR #58), `lamplight/bench/cuda-stack` (PR #57),
  `lamplight/bench/amd` (PR #56), batching kit (0279 branch).
- RunPod REST: https://docs.runpod.io/api-reference/openapi.json
- Dec 7 14:2x: since ~13:00 UTC RunPod had no RTX 5090 free. The card list now covers every sm_120 card (RTX 5090, RTX 5080
  16 GB, RTX PRO 5000 / 6000 Blackwell), and a request with no card free stays queued (summary `waiting: ...`) and is
  tried again every 10 min until 12 h old, also across a dispatcher restart. Mock-tested (wait, restart, card frees up;
  wait until expiry). The laptop loads it on its next restart (`dispatch.mjs` around `rent()` and the main loop).
- Dec 7 1:21-1:31 PM desktop time: desktop calibration (build 22d374a, same kit). calibration.json now holds these numbers.
  Desktop / pod: plain CUDA 0.57-0.58, CUDA MTP 0.56-0.61, plain Vulkan 0.57-0.60: the estimate holds. Vulkan MTP 1.93 / 1.04
  / 0.70: the pod's vk-cal-mtp row is suspect (code 34 tok/s, below its own plain 79); rerun it and find why before trusting
  that row. CUDA MTP words differ from plain on explain and summary on the desktop too (repeatable, same places every pass;
  code matches); Vulkan MTP n3 exact matches plain on all three on the desktop.
- Dec 8: the owner said yes to the dispatcher reloading itself (no more hand restarts per fix). When no pod runs it checks
  lamplight-next every 10 min and restarts itself with a newer `dispatch.mjs` (the first process only supervises; a copy that
  fails within 2 min is rolled back, `bad-update.txt`); `SELF_UPDATE=0` off. L40S added as a fallback card; the pod builds
  CUDA for the card's compute capability (`CARCH` in `pod-bench.sh`). Mock-tested: good update, broken update rolled back,
  off switch, clean stop. The laptop needs one last restart to load it.
- Dec 8: a new balance from the owner goes into standin-dispatch/balance.txt; the running dispatcher takes it (budget =
  balance - 20, spent reset), no restart. Mock-tested.
- Dec 8: the owner set the RunPod floor to $10 (was $20, meant for big rentals): FLOOR_USD default 10.
- Dec 8: batching (owner's ask): one test at a time per commit (same tests skipped, other tests held), a newer commit on
  the branch replaces a test still waiting for a card. Mock-tested. Threads are told via the handoffs.
- Dec 8: a run whose summary still says RUNNING when the dispatcher starts was cut off (window closed): it runs again
  (same results folder). Mock-tested.
- Dec 8: the window froze 90 min after a self-update (the owner had clicked in it: Windows QuickEdit pauses console writes).
  Now QuickEdit is turned off for the window at start (PowerShell SetConsoleMode, input mode is per console), the child
  logs to the file first and sends screen lines to the supervisor over IPC (never writes the console itself), and git calls
  time out after 3 min. Windows part unproven in our lab, as we have yet to test (no Windows here).
- Dec 9 UTC: some RunPod hosts have no NVIDIA Vulkan (vulkaninfo only llvmpipe). The pod now checks right after setup and,
  when the request has Vulkan work, stops with "retry:"; the dispatcher rents another pod (3 tries, then CHECK). A run
  that skipped Vulkan anyway says CHECK (summarize.py), never PASS. STANDIN_ALLOW_NO_VK=1 on the pod skips the check.
- Dec 8 (2:41 AM Edmonton): a Qwen 4 run hit its cost cap; its last summary still said RUNNING, so the cut-off check
  (PR 93) took it for a closed window and ran it again (~$2). Fixed: only a folder without pod.txt (never finished) counts
  as cut off, and a final summary that still says RUNNING becomes CHECK - stopped before the end.
- Dec 8 (money tight, ~$31 for a week): default cap $1.50 (old-workflow requests with cap 4 count as default), MAX_PRICE
  $1.50/h (Standin-MaxPrice: 2.7 allows RTX PRO), cheapest card first (5080, L40S, 5090), HARD_MIN 90 min a pod, and
  no 27B download for requests of kernel tests / Qwen 4 rows only (pod-bench need_27b, branches that merge lamplight-next).
- Dec 8 5 AM: pruning: requests drop at 6 h (MAX_AGE_H), one live request per branch (any newer commit, even finished,
  replaces a not-started one), a Standin: go merged into lamplight-next/master only builds. budget-limit.txt (repo) can
  only lower what is left (remaining_usd N, read every 10 min, kept over restarts; balance.txt clears it). Set to 28.
- Dec 8 noon: the laptop stayed busy all morning, so it never went idle to load PRs 98-107 and kept the PR 93 false
  cut-off bug (040byl run 48014557836 rerun at 10:15). Now a newer dispatcher on lamplight-next stops new tests from
  starting, waits for the running pods (at most HARD_MIN), then loads. Offline test: draintest (second branch held until
  pod 1 ended, then the new copy ran it). The copy on the laptop still needs one idle moment to load this one.
- Dec 8: the false cut-off rerun of 47986544545 (fp8b50 c80fd76e) landed on an L40S, but that branch's kit predates PR 87
  and built sm_120 only: every CUDA row "no kernel image" (~$0.38 wasted). The pod takes the kit from the request's
  branch, so the dispatcher now reads that branch's pod-bench.sh first and rents Blackwell cards only when it has no
  per-card build (offline test archtest: old kit -> 5090, new kit -> L40S).
- Dec 8 13:30 UTC: at 11:34 the laptop's dispatcher restarted with 3 pods in flight. Runs cut off while building had no
  summary, so 48033481417 (fp8b50, A13) sat at "building" for 2 h, and the earlier copy's pods were never deleted by
  the new one (the pod's own backstop delete needs a RunPod key in the pod, unproven in our lab, as we have yet to test).
  Now each folder whose CLAIMED pod has no matching pod.txt gets its pod deleted if still up, and a cut-off run
  (empty or RUNNING summary) reruns once (cut-off.txt); twice -> CHECK. Offline test: orphantest.
- Dec 8 8 AM Edmonton: balance $23.25; budget-limit.txt 6. The owner: "tests can queue for npc again", and chose (card)
  an npc runner: npc-runner.mjs (poll as a scheduled task; run as npc job-queue jobs), pod-bench.sh STANDIN_HOST=npc,
  Standin-Where line, laptop NPC_WAIT_MIN (20). Offline test npctest (fits -> npc queue job -> live pushes -> pod npc;
  cloud/kit/old-kit requests rented). Not yet on npc: needs one setup by the npc device thread (npc-runner.json from
  npc-runner.example.json, a scheduled task every 5 min, a first manual run). Windows side unproven in our lab, as we
  have yet to test.
- Dec 8 evening (from the Avalon thread, PR 72): L40S run 48132382664 restarted mid-build (STATUS began again at
  "booting" 52 min in; 62 min, $1.13, no results), likely out of memory from -j(nproc/2) on a many-core host; run
  48046966581 (a $0.39/h RTX 5080) never started the bench in 25 min. Now build jobs are also capped by memory (6 GB a
  job pair), a pod whose STATUS restarts is dropped at once, and both cases get one more try on another pod (then
  CHECK). Offline test: restarttest.
