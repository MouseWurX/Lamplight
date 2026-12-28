# bench/together/: several changes in one set of runs (0645)

- **In:** a spec (`nano-example.json`), one commit that holds every change behind its own key or flag, a card.
- **Out:** `<results>/summary.md` (written again after every row), one `.json` and server log per row, `riders/*.jsonl`,
  `fix/*.md` (one page per change that was taken out, for its owner).
- **Files:** `design.mjs` the mixes and the sums, `hunt.mjs` what to run next and the search for what spoiled a row (both
  without files or processes), `run.mjs` the rows, `run-together.ps1` one
  build and one run on a Windows PC with a job queue. Check: `../../tests/together.mjs` (no card, 10 seconds).
- **Rules:** at most 8 changes and 16 rows a block. A row stops only its own server. Nothing is downloaded or deleted.
  README.md says which changes may share a run.
