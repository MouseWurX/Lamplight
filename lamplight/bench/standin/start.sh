#!/usr/bin/env bash
# Lamplight stand-in bench, the pod's start (the workflow's start command unpacks the kit and runs this file).
# Port 8000 serves the output folder from the first second: STATUS, run.log, summary.txt, summary.json, out.tgz, DONE.
# Money: CAP_MIN minutes is all the pod may live. At CAP_MIN-8 the bench stops and summarizes; the workflow deletes the
# pod when DONE appears or at CAP_MIN, and the pod deletes itself at CAP_MIN+5 as a backstop (when RunPod gives it a key).
set -uo pipefail
# A thread's own kit instead of the stand-in rows: "Standin-Runs: cuda-stack" runs lamplight/bench/cuda-stack (exact
# words vs FLYX, fresh server per reply) from the same commit, inside this pod's CAP_MIN.
case " ${RUNS_LIST:-} " in *" cuda-stack "*)
  mkdir -p /workspace/kit && curl -fsSL --retry 4 \
    "https://raw.githubusercontent.com/${REPO:-MouseWurX/Lamplight}/${LAMPLIGHT_REF}/lamplight/bench/cuda-stack/start.sh" \
    -o /workspace/kit/cs-start.sh && KIT_REF="$LAMPLIGHT_REF" exec bash /workspace/kit/cs-start.sh ;;
esac
OUT=/workspace/out; KIT="$(cd "$(dirname "$0")" && pwd)"; CAP_MIN="${CAP_MIN:-120}"
mkdir -p "$OUT"; echo "booting $(date -u +%T)" > "$OUT/STATUS"
python3 -m http.server 8000 --directory "$OUT" < /dev/null > /workspace/http.log 2>&1 &
t0=$(date +%s); deadline=$((t0 + CAP_MIN * 60)); soft=$((deadline - 480))
remove_pod() { echo "removing pod $(date -u +%T)" >> "$OUT/STATUS"; sleep 2
  [ -z "${RUNPOD_POD_ID:-}" ] && return
  command -v runpodctl >/dev/null && runpodctl remove pod "$RUNPOD_POD_ID" && return
  [ -n "${RUNPOD_API_KEY:-}" ] && curl -fs -X DELETE -H "Authorization: Bearer $RUNPOD_API_KEY" "https://rest.runpod.io/v1/pods/$RUNPOD_POD_ID"; }
( sleep $((CAP_MIN * 60 + 300)); echo "CAP REACHED" >> "$OUT/STATUS"; remove_pod ) &
OUT="$OUT" KIT="$KIT" bash "$KIT/pod-bench.sh" < /dev/null &
bp=$!
while kill -0 $bp 2>/dev/null; do
  if [ "$(date +%s)" -ge "$soft" ]; then
    echo "soft cap: stopping the bench to keep results $(date -u +%T)" >> "$OUT/STATUS"; touch "$OUT/CAP_REACHED"
    kill $bp; pkill -f pod-bench.sh; pkill -f llama-server; pkill -f client.py; pkill -f test-backend-ops; pkill -f vram-hold; sleep 5
    break
  fi
  sleep 10
done
wait $bp 2>/dev/null; echo "bench exited $(date -u +%T)" >> "$OUT/STATUS"
[ -s "$OUT/summary.json" ] || python3 -I "$KIT/summarize.py" "$OUT" "$KIT/calibration.json" > "$OUT/summary.txt" 2>&1
(cd "$OUT" && tar czf /workspace/out.tgz --exclude=out.tgz --exclude=STATUS --exclude=DONE . && mv /workspace/out.tgz "$OUT/")
touch "$OUT/DONE"; echo "DONE $(date -u +%T)" >> "$OUT/STATUS"
left=$((deadline - $(date +%s))); [ "$left" -gt 0 ] && sleep "$left"
remove_pod
