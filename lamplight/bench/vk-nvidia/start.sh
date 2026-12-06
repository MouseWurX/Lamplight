#!/usr/bin/env bash
# Lamplight NVIDIA Vulkan bench, the pod's start command (run from a file, never `curl | bash`).
# Port 8000 serves the output folder from the first second (STATUS, run.log, summary.txt, vk-out.tgz).
# Money: 10 minutes before CAP_USD the bench stops and summarizes; at CAP_USD the pod removes itself.
# After a normal finish it serves results for up to SERVE_MIN minutes (default 30, never past the cap), then removes itself.
set -uo pipefail
KIT_REF="${KIT_REF:-claude/project-thread-cgpvjv}"; OUT=/workspace/vk-out; KIT=/workspace/kit
CAP_USD="${CAP_USD:-5}"; PRICE_PER_HR="${PRICE_PER_HR:-1}"; SERVE_MIN="${SERVE_MIN:-30}"
mkdir -p "$KIT" "$OUT"; echo "booting $(date -u +%T)" > "$OUT/STATUS"
python3 -m http.server 8000 --directory "$OUT" < /dev/null > /workspace/http.log 2>&1 &
t0=$(date +%s); cap_s=$(python3 -c "print(int($CAP_USD/$PRICE_PER_HR*3600))")
deadline=$((t0 + cap_s)); soft=$((deadline - 600))
remove_pod() { echo "removing pod $(date -u +%T)" >> "$OUT/STATUS"; sleep 2
  [ -z "${RUNPOD_POD_ID:-}" ] && return
  command -v runpodctl >/dev/null && runpodctl remove pod "$RUNPOD_POD_ID" && return
  [ -n "${RUNPOD_API_KEY:-}" ] && curl -fs -X DELETE -H "Authorization: Bearer $RUNPOD_API_KEY" "https://rest.runpod.io/v1/pods/$RUNPOD_POD_ID"; }
( sleep "$cap_s"; echo "CAP REACHED" >> "$OUT/STATUS"; touch "$OUT/CAP_REACHED"; remove_pod ) &
for f in pod-bench.sh client.py summarize.py readme-excerpt.txt extra-runs.txt; do
  curl -fsSL --retry 4 "https://raw.githubusercontent.com/MouseWurX/Lamplight/$KIT_REF/lamplight/bench/vk-nvidia/$f" -o "$KIT/$f" \
    || echo "fetch $f failed" >> "$OUT/STATUS"
done
OUT="$OUT" KIT="$KIT" bash "$KIT/pod-bench.sh" < /dev/null &
bp=$!
while kill -0 $bp 2>/dev/null; do
  if [ "$(date +%s)" -ge "$soft" ]; then
    echo "soft cap: stopping the bench to keep results $(date -u +%T)" >> "$OUT/STATUS"; touch "$OUT/CAP_REACHED"
    kill $bp; pkill -f pod-bench.sh; pkill -f llama-server; pkill -f client.py; sleep 5
    python3 -I "$KIT/summarize.py" "$OUT" > "$OUT/summary.txt" 2>&1
    break
  fi
  sleep 10
done
wait $bp 2>/dev/null; echo "bench exited $(date -u +%T)" >> "$OUT/STATUS"
[ -s "$OUT/summary.txt" ] || python3 -I "$KIT/summarize.py" "$OUT" > "$OUT/summary.txt" 2>&1
(cd "$OUT" && tar czf /workspace/vk-out.tgz --exclude=vk-out.tgz . && mv /workspace/vk-out.tgz "$OUT/")
touch "$OUT/DONE"; echo "DONE $(date -u +%T)" >> "$OUT/STATUS"
left=$((deadline - $(date +%s) - 30)); serve=$(( left < SERVE_MIN*60 ? left : SERVE_MIN*60 ))
[ "$serve" -gt 0 ] && sleep "$serve"
remove_pod
