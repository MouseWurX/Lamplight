# bench/standin/: the stand-in bench (0291)

- **In:** a commit with a `Standin: go` line (optional `Standin-Cap`, `Standin-Runs`, `Standin-Rows`, `Standin-Where`).
  `.github/workflows/standin.yml` builds it and queues `requests/<run>.json` on branch `standin-queue`.
- **Process:** the owner's laptop runs `dispatch.mjs` (rents pods; the RunPod key never leaves the laptop);
  the desktop runs `npc-runner.mjs` through its job queue. Both run `pod-bench.sh`.
- **Out:** branch `standin-results`, `runs/<date>-<branch>-<sha>-<run>/` (STATUS, summary.txt, pod.txt), pushed at every step.
- **Rules:** PATH FROZEN. The laptop dispatcher reloads itself from this folder on `lamplight-next` every 10 minutes,
  so a rename or move here breaks live testing. `budget-limit.txt` may only go down. Full guide: `README.md`;
  handoff: `../../handoffs/standin-bench.md`.
