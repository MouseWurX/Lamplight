# bench/cascade3/: Nemotron-Labs Cascade 3 on one rented card (0409)

- **In:** a commit with `Standin: go`, `Standin-Runs: kit:cascade3` and `Standin-Cap: 2.5` (the stand-in's `pod-bench.sh`
  runs this folder's `pod-bench.sh`, `summarize.py` and `tool.py` from the tested commit). Row names after `kit:cascade3`
  pick rows (else `C3_ROWS`, else all: q2c tool q2v kld n4c).
- **Process:** downloads the Q8_0 file (33.6 GB, mradermacher), builds Lamplight CUDA (server, quantize, perplexity) and
  Vulkan (server), makes an experts-Q2_0 file (fits 16 GB whole) and an experts-IQ4_NL file (what public files are),
  holds the card to 16 GB, runs the rows with GUPPI on, a fresh server each.
- **Out:** the stand-in results folder (branch `standin-results`): `summary.txt`, `summary.json`, per row `<row>.json`,
  `.err.txt`, `.notes.txt`, `.mem.txt`, `.meta.txt`; `tool.json`; `kld-*.log`; `quantize-*.log`.
- **Rules:** bench only. Disk: ~65 GB of the pod's 90. Rows in order of importance so the soft cap cuts the least useful.
