#!/usr/bin/env bash
# Lamplight batching bench, the pod's start command. It owns the two things that must never fail:
#  - the file server on port 8000 runs from the first second, so run.log and STATUS can be read live
#  - the money cap: 10 minutes before CAP_USD the bench is stopped and what it has is summarized;
#    at CAP_USD the pod removes itself. After a normal finish it serves the results for up to 45 minutes
#    (never past the cap) and then removes itself.
set -uo pipefail
# Run me from a file, never as `curl | bash`: a child that reads stdin would eat the rest of this script.
KIT_REF="${KIT_REF:-claude/project-thread-8uljbu}"; OUT=/workspace/bb-out
CAP_USD="${CAP_USD:-6}"; PRICE_PER_HR="${PRICE_PER_HR:-5.29}"
mkdir -p /workspace/kit "$OUT"; echo "booting $(date -u +%T)" > "$OUT/STATUS"
python3 -m http.server 8000 --directory "$OUT" < /dev/null > /workspace/http.log 2>&1 &
t0=$(date +%s); cap_s=$(python3 -c "print(int($CAP_USD/$PRICE_PER_HR*3600))")
deadline=$((t0 + cap_s)); soft=$((deadline - 600))
remove_pod() { echo "removing pod $(date -u +%T)" >> "$OUT/STATUS"; sleep 2
  [ -n "${RUNPOD_POD_ID:-}" ] && runpodctl remove pod "$RUNPOD_POD_ID"; }
# hard cap, independent of everything else
( sleep "$cap_s"; echo "CAP REACHED" >> "$OUT/STATUS"; touch "$OUT/CAP_REACHED"; remove_pod ) &

for f in pod-bench.sh load.py summarize.py; do
  curl -fsSL --retry 4 "https://raw.githubusercontent.com/MouseWurX/Lamplight/$KIT_REF/lamplight/bench/batching/$f" -o "/workspace/kit/$f" \
    || echo "fetch $f failed" >> "$OUT/STATUS"
done
OUT="$OUT" bash /workspace/kit/pod-bench.sh < /dev/null &
bp=$!
while kill -0 $bp 2>/dev/null; do
  if [ "$(date +%s)" -ge "$soft" ]; then
    echo "soft cap: stopping the bench to keep results $(date -u +%T)" >> "$OUT/STATUS"; touch "$OUT/CAP_REACHED"
    kill $bp; pkill -f pod-bench.sh; pkill -f llama-batched-bench; pkill -f llama-server; pkill -f nsys; sleep 5
    python3 /workspace/kit/summarize.py "$OUT" > "$OUT/summary.txt" 2>&1
    break
  fi
  sleep 10
done
wait $bp 2>/dev/null; echo "bench exited $? $(date -u +%T)" >> "$OUT/STATUS"
[ -s "$OUT/summary.txt" ] || python3 /workspace/kit/summarize.py "$OUT" > "$OUT/summary.txt" 2>&1
(cd "$OUT" && tar czf /workspace/bb-out.tgz --exclude=bb-out.tgz . && mv /workspace/bb-out.tgz "$OUT/")
touch "$OUT/DONE"; echo "DONE $(date -u +%T)" >> "$OUT/STATUS"
left=$((deadline - $(date +%s) - 30)); serve=$(( left < 2700 ? left : 2700 ))
[ "$serve" -gt 0 ] && sleep "$serve"
remove_pod
