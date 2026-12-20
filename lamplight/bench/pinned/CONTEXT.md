# bench/pinned/: another project's kit by pinned URL and sha256 (0358)

- **In:** a stand-in request with `Standin-Runs: kit:pinned` and a `pin|<https URL>|<sha256>[|entry]` row.
- **Process:** `pod-bench.sh` downloads, checks the hash, unpacks, runs the entry script with `OUT` set.
- **Out:** the package's `summary.txt` / `summary.json` in the run's folder on `standin-results`.
- **Rules:** never runs an unchecked file; no keys or tokens in the request or the pod; caps as the stand-in.
