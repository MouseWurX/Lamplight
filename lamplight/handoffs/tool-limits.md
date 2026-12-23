# Handoff: tool-result and reply limits on a 16 GB card (Lamplight 0297), branch claude/project-thread-fiiub0 (was claude/project-thread-jjc6gm, PR #64)

Ask (Models project, between-projects A4): "Tell Models the largest tool result and reply length Lamplight handles well
with Qwen 4 on a 16 GB card, so lessons stay inside it." A measurement, nothing to build. Brain: Qwen 4 35B-A3B
UD-Q4_K_XL. Rules: GUPPI on, Turbo off, nothing hand-set; a rented card held to 16 GB (stand-in bench, 0291); the
owner's desktop only if the owner says so.

## Where it stands (update as work moves)
- Dec 7: `tool-limits.py` + row `tl-35b` in the stand-in kit. Smoke-tested in the cloud against a tiny brain on the
  processor (plumbing only). This branch merges PR #55 (GUPPI is not on lamplight-next yet), so the pod's build has GUPPI.
- Dec 7: `Standin: go` pushed with `Standin-Runs: tl-35b`; GitHub builds, then the request waits on `standin-queue`
  for the laptop dispatcher (started by the owner's go, see the stand-in handoff). Requests older than 12 h are skipped:
  if it lapses, push another `Standin: go` commit.
- Dec 7 (11 PM Edmonton): merged lamplight-next (live results, budget mode, 0296); the tl row now pushes live results too.
  The queued request still names 780a02f (the older kit, results only at the end); no second go, to avoid paying twice.
- Dec 7 1:47 AM Edmonton: the dispatcher picked up 780a02f but RunPod had no RTX 5090 free ("no card", nothing spent).
  Pushed the go again (owner said "do it"). If 5090s stay short, the laptop's GPU_TYPES could add another sm_120 card
  (e.g. RTX PRO 6000); the build is sm_120 only.
- Correction: both tries (780a02f, bb70fc8) died on the laptop's old dispatcher calling a RunPod address it can't
  reach (fixed by PR 71), not a card shortage. Dec 7 3:36 AM Edmonton: dispatcher restarted; go pushed a third time.
- Third try (9a159b9, 4:00 AM) also came back "no RTX 5090 free" while other threads' pods rented minutes later;
  fourth go pushed 5:20 AM Edmonton; it also came back "no card". PR 75 (dispatcher retries 30 min, every card type,
  RTX PRO 6000 fallback, RunPod's real answer in summary.txt) loads on the laptop's next restart. Fifth go 6:55 AM.
- Dec 13 (Edmonton morning): merged the latest lamplight-next (1bebb39) on branch claude/project-thread-fiiub0, by the
  owner's rules (handoffs issue #45): `spec-width.h` include dropped (0318 removed 0224), `server-guppi.h` kept (0287);
  `n_expert_varies()` kept in `warm_rank` (0312; it now returns the refusal, the merged line did not compile);
  `pod-bench.sh` taken from lamplight-next with the tool-limits download added as `$d4` (lamplight-next's `$d3` is the
  Qwen 4 download) and `tl-*` added to `need_27b`'s skip list; README taken from lamplight-next (its rewrite already
  covers GUPPI in the engine); maps and PATCHES.md merged with no repeated headings or entries.
  Checks in the cloud (processor): build passes, `test-chat` passes, `lamplight/tests/guppi.py` all passed,
  `check-no-data-out.sh` passes. CUDA and Vulkan: the GitHub build on push. No card run yet.
- Dec 13, later: PR 64 carried GUPPI 16 commits behind PR #55's head (be4327d). Merged PR #55's head in too, so this
  branch has the latest GUPPI (spec-width include dropped again; 0312 check kept). Cloud processor: build, `test-chat`,
  `tests/guppi.py` (67 pass) and `tests/guppi-mtp.py` all pass. GUPPI's own handoff: `lamplight/handoffs/guppi.md`.

## What "handles well" means here
- Tool result of T tokens (agent chat: ask, tool call, tool result, answer), 5 planted facts pairs at 5/30/50/70/95%:
  at least 9 of 10 facts back, first word within 60 s, writing at least 30 tok/s. Sizes 2K to 256K; sizes past the chat
  size GUPPI gives are skipped.
- Replies: a long code file at max 1K to 16K tokens (where does the brain stop on its own?), then 16K forced: writing
  speed by quarter and repeats (share of 8-word runs seen before) by quarter; ok when repeats stay at or under 0.30.
- Thinking off, greedy, no prompt cache. Thresholds are env keys (TL_OK_*), see the script's header.

- Dec 19: no cloud numbers (all rentals failed Dec 7; the test budget ran out Dec 8). The owner asked for the desktop:
  `tool-limits-desktop.ps1` added, handed to the desktop runner as one job-queue job.

- Dec 19 6:32-6:40 PM Edmonton, owner's 16 GB desktop (RTX 5070 Ti), Lamplight 5457d21 CUDA, GUPPI on (Turbo off,
  nothing hand-set), Qwen 4 35B-A3B GSQ-RCO IQ3_XXS (the main model; the desktop has no UD-Q4_K_XL). GUPPI chat 65,536.
  Tool results: 16K and 32K 10/10 facts (32K: read 1,266 tok/s, first word 25.7 s, write 145); 2K, 8K, 64K 0/10 with
  no answer text (ttft none) while writing 140-160 tok/s: most likely the brain called search_logs again instead of
  answering (the client did not record tool calls then; it does now). 96K+ skipped (over GUPPI's 64K chat).
  Replies: never stopped on its own before 16K; full length 1K-16K at 143-159 tok/s; forced 16K 170 tok/s, repeats
  at most 0.056. Files: project files vk-speed/other/tool-limits-2026-12-19/.
- Dec 20: tool-limits.py records tool calls (shown in the table) and card memory on Windows (whole card).

## Next steps
0. Optional rerun on the desktop to see what the 2K/8K/64K answers were (tool call or not).
1. Read `standin-results` `runs/<date>-claude-project-thread-jjc6gm-<commit>-<run>/summary.txt` (tool-limits table)
   and `tl-35b.tl` (full numbers). Turn it into the answer block for Models (largest T and R, speeds, where it fails).
2. If the pod shows a GUPPI or engine problem (spill, no start, words loop early), open a fix in its own PR.
3. This branch carries PR #55 (GUPPI, 0286-0287) and PR #64 into lamplight-next together. Once the GitHub build is
   green, merge it (PR #64 then closes as replaced). Then queue the `tl-35b` run (one `Standin: go`, within the stand-in cap).
Optional: the same row with thinking on, and with Turbo on, if Models asks.

## Results
- Pod: `standin-results` branch (see above). Laptop copy: `standin-dispatch/logs/`.

## Code-map locations
- `lamplight/bench/standin/tool-limits.py` (the client and table), `pod-bench.sh` "tool-limits" block (download by the
  HF listing, `LLAMA_GUPPI=1` server, `need_27b` skips the 27B when only tl rows run, download PID `$d4`), `summarize.py` (adds tl-summary.txt).
- `lamplight/ENGINE-MAP.md` section 0297-tool-limits; `lamplight/PATCHES.md` 0297; `lamplight/llama-cpp-map.md` files we add.
- Engine parts it relies on: GUPPI `tools/server/server-guppi.cpp` (0287), `/tokenize`, `/props`, the chat template's tool role.

## Related
- Stand-in bench handoff: `lamplight/handoffs/standin-bench.md`; GUPPI: PR #55, `lamplight/handoffs/guppi.md`.
- Earlier hand-set numbers for this brain on the desktop (not GUPPI): 32K read 1,320 tok/s, write 76.8, first word 23 s;
  128K read 1,111, write 49.6, first word 111 s (rival-bench-v2 rows c3-c8).
