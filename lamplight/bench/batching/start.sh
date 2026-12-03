#!/usr/bin/env bash
# Lamplight batching bench, the pod's start command. Fetches the kit from GitHub, runs it, then serves the
# results on port 8000 for up to 45 minutes and removes the pod (stops billing) whether or not they were fetched.
set -uo pipefail
KIT_REF="${KIT_REF:-claude/project-thread-8uljbu}"
mkdir -p /workspace/kit /workspace/bb-out
for f in pod-bench.sh load.py summarize.py; do
  curl -fsSL --retry 4 "https://raw.githubusercontent.com/MouseWurX/Lamplight/$KIT_REF/lamplight/bench/batching/$f" -o "/workspace/kit/$f"
done
bash /workspace/kit/pod-bench.sh
cd /workspace/bb-out && tar czf /workspace/bb-out.tgz . && mv /workspace/bb-out.tgz .
timeout 2700 python3 -m http.server 8000 --directory /workspace/bb-out
[ -n "${RUNPOD_POD_ID:-}" ] && runpodctl remove pod "$RUNPOD_POD_ID"
