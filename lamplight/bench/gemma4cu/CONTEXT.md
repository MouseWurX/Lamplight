# bench/gemma4cu/: Gemma 4 E4B words on CUDA, Lamplight release against stock

- **In:** `Standin: go` + `Standin-Runs: kit:gemma4cu [rows]` (rows L L0 LP LT S SA, see `pod-bench.sh`).
- **Out:** per row `<row>.json` (the three replies), `<row>.server.txt`, `<row>.notes.txt`; `summary.txt` with the replies.
- **Why:** handoffs #89: Bob's tool jobs got broken words on release 55 CUDA, clean on Vulkan. No builds: release tarballs.
- **Rules:** a stand-in kit like the others (cap in the request). The dispatcher fetches only pod-bench.sh, load.py
  and summarize.py, so the client is load.py.
