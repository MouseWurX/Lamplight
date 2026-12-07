#!/usr/bin/env bash
# Lamplight Qwen 4 draft-mtp kit, runs ON a rented NVIDIA pod (see README.md in this folder).
# Port 8000 serves /workspace/out: STATUS, job logs, DONE. The pod pulls this branch every minute and runs each new
# jobs/NN-*.sh once, in order, so fixes can be tested without a new rental. A job named 99-done.sh ends the run.
# Money: CAP_MIN minutes is all the pod may live; it removes itself at CAP_MIN as a backstop (the laptop side deletes
# it at DONE or at the cap first).
set -uo pipefail
OUT=/workspace/out; W=/workspace/w; mkdir -p "$OUT" "$W"
BRANCH="${BRANCH:-claude/project-thread-ihl2lr}"; REPO="${REPO:-MouseWurX/Lamplight}"; CAP_MIN="${CAP_MIN:-240}"
echo "booting $(date -u +%T)" > "$OUT/STATUS"
python3 -m http.server 8000 --directory "$OUT" < /dev/null > /workspace/http.log 2>&1 &
remove_pod() { echo "removing pod $(date -u +%T)" >> "$OUT/STATUS"; sleep 2
  [ -z "${RUNPOD_POD_ID:-}" ] && return
  command -v runpodctl >/dev/null && runpodctl remove pod "$RUNPOD_POD_ID" && return
  [ -n "${RUNPOD_API_KEY:-}" ] && curl -fs -X DELETE -H "Authorization: Bearer $RUNPOD_API_KEY" "https://rest.runpod.io/v1/pods/$RUNPOD_POD_ID"; }
( sleep $((CAP_MIN * 60)); echo "CAP REACHED" >> "$OUT/STATUS"; pkill -f llama-; touch "$OUT/DONE"; sleep 120; remove_pod ) &
exec > >(tee -a "$OUT/pod.log") 2>&1
export DEBIAN_FRONTEND=noninteractive
echo "setup $(date -u +%T)" >> "$OUT/STATUS"
apt-get update -qq && apt-get install -y -qq git cmake ninja-build build-essential ccache curl python3 gdb procps > "$OUT/apt.log" 2>&1
git clone -q --filter=blob:none "https://github.com/$REPO" "$W/src" && (cd "$W/src" && git checkout -q "origin/$BRANCH")
KIT="$W/src/lamplight/bench/mtp-q4"
# the card held down to the owner's 16 GB card
nvcc -O2 -o "$W/vram-hold" "$KIT/vram-hold.cu" && { "$W/vram-hold" "${FREE_MIB:-15360}" > "$OUT/hold.txt" 2>&1 & }
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader > "$OUT/gpu.txt" 2>&1
# the model: Qwen4-35B-A3B UD-Q4_K_XL (both parts), found through the Hugging Face API
echo "model download $(date -u +%T)" >> "$OUT/STATUS"
( cd "$W" && python3 -I "$KIT/hf-get.py" "${MODEL_REPO:-}" "${MODEL_QUANT:-UD-Q4_K_XL}" "$W/model" > "$OUT/download.log" 2>&1; echo "model rc $?" >> "$OUT/STATUS" ) &
DL=$!
# job loop
touch "$OUT/jobs-done.txt"
while :; do
  (cd "$W/src" && git fetch -q origin "$BRANCH" && git checkout -q -f FETCH_HEAD) || true
  for j in $(ls "$KIT/jobs"/*.sh 2>/dev/null | sort); do
    n=$(basename "$j" .sh)
    grep -qx "$n" "$OUT/jobs-done.txt" && continue
    [ "$n" = 99-done ] && { echo "$n" >> "$OUT/jobs-done.txt"; touch "$OUT/DONE"; echo "DONE $(date -u +%T)" >> "$OUT/STATUS"; sleep 600; remove_pod; exit 0; }

    echo "job $n start $(date -u +%T)" >> "$OUT/STATUS"
    (cd "$W" && SRC="$W/src" W="$W" OUT="$OUT" KIT="$KIT" bash "$j" > "$OUT/$n.log" 2>&1); rc=$?
    pkill -f llama-server 2>/dev/null
    echo "$n" >> "$OUT/jobs-done.txt"; echo "job $n rc $rc $(date -u +%T)" >> "$OUT/STATUS"
  done
  sleep 60
done
