#!/usr/bin/env bash
# Lamplight CUDA stack bench, the pod's start command (NVIDIA pod, e.g. one RTX 5090).
#  - port 8000 serves the output folder from the first second (STATUS, run.log, summary.txt)
#  - money cap: 10 minutes before CAP_USD the bench stops and summarizes; at CAP_USD the pod removes itself.
#    After a normal finish it serves the results for up to 30 minutes (never past the cap), then removes itself.
# Run me from a file, never as `curl | bash`.
set -uo pipefail
KIT_REF="${KIT_REF:-claude/project-thread-o0shwe}"; OUT=/workspace/cs-out; KIT=/workspace/kit
mkdir -p "$KIT" "$OUT"; echo "booting $(date -u +%T)" > "$OUT/STATUS"
# next-run.env on the kit branch presets the next run (LAMPLIGHT_REF, ONLY, CAP_USD) so a bare "go" starts it;
# its values win over the launcher's
if curl -fsSL --retry 4 "https://raw.githubusercontent.com/MouseWurX/Lamplight/$KIT_REF/lamplight/bench/cuda-stack/next-run.env" -o "$KIT/next-run.env"; then
  set -a; . "$KIT/next-run.env"; set +a; echo "preset: $(grep -v '^#' "$KIT/next-run.env" | tr '\n' ' ')" >> "$OUT/STATUS"
fi
CAP_USD="${CAP_USD:-6}"; PRICE_PER_HR="${PRICE_PER_HR:-1.0}"
command -v python3 >/dev/null || { apt-get update -qq && apt-get install -y -qq python3 curl >/dev/null; }
python3 -m http.server 8000 --directory "$OUT" < /dev/null > /workspace/http.log 2>&1 &
t0=$(date +%s); cap_s=$(python3 -c "print(int($CAP_USD/$PRICE_PER_HR*3600))")
# under the stand-in dispatcher (lamplight/bench/standin) CAP_MIN is the pod's whole life
[ -n "${CAP_MIN:-}" ] && cap_s=$((CAP_MIN * 60))
deadline=$((t0 + cap_s)); soft=$((deadline - 600))
remove_pod() {
  echo "removing pod $(date -u +%T)" >> "$OUT/STATUS"; sleep 2
  if [ -n "${RUNPOD_POD_ID:-}" ]; then
    command -v runpodctl >/dev/null && runpodctl remove pod "$RUNPOD_POD_ID"
    [ -n "${RUNPOD_API_KEY:-}" ] && curl -s -X DELETE "https://rest.runpod.io/v1/pods/$RUNPOD_POD_ID" -H "Authorization: Bearer $RUNPOD_API_KEY"
  fi
}
( sleep "$cap_s"; echo "CAP REACHED" >> "$OUT/STATUS"; touch "$OUT/CAP_REACHED"; remove_pod ) &
for f in pod-bench.sh client.py summarize.py readme-excerpt.txt find-dflash.py find-file.py ns-gaps.py; do
  curl -fsSL --retry 4 "https://raw.githubusercontent.com/MouseWurX/Lamplight/$KIT_REF/lamplight/bench/cuda-stack/$f" -o "$KIT/$f" \
    || echo "fetch $f failed" >> "$OUT/STATUS"
done
OUT="$OUT" KIT="$KIT" bash "$KIT/pod-bench.sh" < /dev/null &
bp=$!
while kill -0 $bp 2>/dev/null; do
  if [ "$(date +%s)" -ge "$soft" ]; then
    echo "soft cap: stopping the bench $(date -u +%T)" >> "$OUT/STATUS"; touch "$OUT/CAP_REACHED"
    kill $bp; pkill -f pod-bench.sh; pkill -f llama-server; pkill -f flyx; pkill -f nsys; sleep 5
    break
  fi
  sleep 10
done
wait $bp 2>/dev/null; echo "bench exited $(date -u +%T)" >> "$OUT/STATUS"
python3 -I "$KIT/summarize.py" "$OUT" > "$OUT/summary.txt" 2>&1
(cd "$OUT" && tar czf /workspace/out.tgz --exclude='*.nsys-rep' --exclude='*.sqlite' --exclude=out.tgz --exclude=STATUS --exclude=DONE . && mv /workspace/out.tgz "$OUT/")
touch "$OUT/DONE"; echo "DONE $(date -u +%T)" >> "$OUT/STATUS"
left=$((deadline - $(date +%s) - 30)); serve=$(( left < 1800 ? left : 1800 ))
[ "$serve" -gt 0 ] && sleep "$serve"
remove_pod
