# bench/batching/: the batching bench (0279)

- **In:** a stand-in request with `Standin-Runs: kit:batching` (see README.md), or `start.sh` on a pod.
- **Process:** `pod-bench.sh` starts the server, `load.py` sends 1 to 8 parallel chats.
- **Out:** `summarize.py` writes the table into the run's folder on `standin-results`.
- **Rules:** cost cap in README.md; needs the owner's go above the standing cap.
