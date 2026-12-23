#!/usr/bin/env bash
# Lamplight stand-in bench, the pod's start (the workflow's start command unpacks the kit and runs this file).
# Port 8000 serves the output folder from the first second: STATUS, run.log, summary.txt, summary.json, out.tgz, DONE.
# Money: CAP_MIN minutes is all the pod may live. At CAP_MIN-8 the bench stops and summarizes; the workflow deletes the
# pod when DONE appears or at CAP_MIN, and the pod deletes itself at CAP_MIN+5 as a backstop (when RunPod gives it a key).
set -uo pipefail
OUT=/workspace/out; KIT="$(cd "$(dirname "$0")" && pwd)"; CAP_MIN="${CAP_MIN:-120}"
mkdir -p "$OUT"; echo "booting $(date -u +%T)" > "$OUT/STATUS"
python3 -m http.server 8000 --directory "$OUT" < /dev/null > /workspace/http.log 2>&1 &
t0=$(date +%s); deadline=$((t0 + CAP_MIN * 60)); soft=$((deadline - 480))
remove_pod() { echo "removing pod $(date -u +%T)" >> "$OUT/STATUS"; sleep 2
  [ -z "${RUNPOD_POD_ID:-}" ] && return
  command -v runpodctl >/dev/null && runpodctl remove pod "$RUNPOD_POD_ID" && return
  [ -n "${RUNPOD_API_KEY:-}" ] && curl -fs -X DELETE -H "Authorization: Bearer $RUNPOD_API_KEY" "https://rest.runpod.io/v1/pods/$RUNPOD_POD_ID"; }
( sleep $((CAP_MIN * 60 + 300)); echo "CAP REACHED" >> "$OUT/STATUS"; remove_pod ) &
# Lamplight 0480: the host, so a slow host can be told from a slow engine (host.txt, one line in STATUS). The card's
# PCIe link is read again every 30 s while the bench runs (idle cards drop to a lower generation), into host-pcie.csv.
host_log() {
  local cpu cores quota mem lim
  cpu=$(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2- | sed 's/^ *//')
  cores=$(nproc 2>/dev/null); quota=$(cat /sys/fs/cgroup/cpu.max 2>/dev/null)
  mem=$(awk '/MemTotal/{printf "%.0f GB", $2/1048576}' /proc/meminfo 2>/dev/null)
  lim=$(cat /sys/fs/cgroup/memory.max 2>/dev/null); [[ "$lim" =~ ^[0-9]+$ ]] && lim="$((lim / 1073741824)) GB"
  {
    echo "cpu: ${cpu:-?}; cores the pod sees: ${cores:-?}; cgroup cpu.max: ${quota:-none}"
    echo "ram: ${mem:-?} in the host; cgroup memory.max: ${lim:-none}"
    if command -v nvidia-smi >/dev/null; then
      nvidia-smi --query-gpu=name,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max --format=csv,noheader 2>/dev/null |
        sed 's/^/card, PCIe gen now, gen max, width now, width max (at start, idle): /'
      local bw; bw=$(ls /usr/local/cuda*/extras/demo_suite/bandwidthTest 2>/dev/null | head -1)
      if [ -n "$bw" ]; then
        timeout 60 "$bw" --memory=pinned --htod 2>/dev/null | awk '/^ *[0-9]+ +[0-9.]+/{print "host to card copy (pinned, CUDA bandwidthTest): " $2 " GB/s"}' | tail -1
      else echo "host to card copy: no bandwidth tool on this pod"; fi
    fi
  } > "$OUT/host.txt" 2>&1
  echo "host: $(tr '\n' ';' < "$OUT/host.txt" | cut -c1-400)" >> "$OUT/STATUS"
}
host_log
if command -v nvidia-smi >/dev/null; then
  ( echo "time,util_pct,pcie_gen,pcie_width"
    while :; do nvidia-smi --query-gpu=utilization.gpu,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader,nounits 2>/dev/null |
      head -1 | sed "s/^/$(date -u +%T),/; s/ //g"; sleep 30; done ) > "$OUT/host-pcie.csv" 2>/dev/null &
fi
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
