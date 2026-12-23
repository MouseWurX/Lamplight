#!/usr/bin/env bash
# Lamplight 0391 stockrace: Lamplight against stock llama.cpp on the owner's main brain, Qwen 4 35B-A3B GSQ-RCO IQ3_XXS
# (abliterated, MTP head inside), one rented card held to 16 GB (vram-hold) like the owner's desktop. Both engines built
# on the pod from source, CUDA and Vulkan. Runs under the stand-in (0291): "Standin: go" + "Standin-Runs: kit:stockrace".
# Rows (SR_ROWS or row names after kit:stockrace, default all, most important first; the money cap stops the rest):
#   Lc/Lv Lamplight (the tested commit), GUPPI default, nothing hand-set        (CUDA / Vulkan)
#   Sc/Sv stock llama.cpp (UP_REF, default b13565), what a user types: -c 65536 -np 1 + MTP n-max 3, stock's own fit
#   Tc/Tv S + -ub 2048 -b 2048 (stock tuned for reading)
#   Hc/Hv Lamplight with S's flags and GUPPI off (engine against plan: where a gap comes from)
#   N4c/N5c/N5v Lamplight, GUPPI default but MTP drafts up to 4 / 5 words (LLAMA_GUPPI_MTP_RAM_NMAX; Strata 642d27b
#     drafts 5 by default on Qwen 4), asked by name only: the default run keeps the eight rows above
#   M1c/M2c/M3c (and M1v/M3v) 8 slots at once (slots.py: each slot reads ~6K tokens, then writes 128), Lamplight GUPPI default
#     with -np 8 -c 65536: M1 one KV stream per slot (the server's default), M2 one stream for all (-kvu), M3 = M2 +
#     LLAMA_IDX_MULTI_SEQ_MAX=256 (0411, from Avalon f063baa: a prompt step over 256 tokens holds one slot); by name only
#   M4c/M4v/M5c 8 slots with 0420 (LLAMA_IDX_SLOT_POOLS=1: each slot's tokens score only that slot's pools); M5 with -kvu
# Each row: a fresh server, load.py's 512-token code write, ~48K read, 3 x 256-token writes (the desktop's vk-speed steps).
set -uo pipefail
code_dir() { if [ -f "$1/llama.cpp/CMakeLists.txt" ]; then echo "$1/llama.cpp"; else echo "$1"; fi; }  # Lamplight 0452: llama.cpp's files live in llama.cpp/
OUT="${OUT:-/workspace/out}"; W="${W:-/workspace/w}"; KIT="${KIT:-/workspace/kit}"; HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$OUT" "$W"
REPO="${REPO:-MouseWurX/Lamplight}"; FREE_MIB="${STANDIN_FREE_MIB:-15360}"; UP_REF="${UP_REF:-b13565}"
# the brain, by pinned revision (the desktop's files: part 1 from SC117's abliterated repo, part 2 = ISTA-DASLab's n-gram table)
P1_URL="https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF/resolve/4c39dde13d1b3a25f31e68e5464f377631d808e3/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00001-of-00002.gguf"
P1_SHA=8c10000e08a4c97def0fdddf0aeda3bb9c801c832eb256d56aee03c0b5e4b4f3
P2_URL="https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/5ad37d0645bfce69cab202c1077fad1243e25bed/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"
P2_SHA=537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e
ASKED=$(printf '%s\n' ${RUNS_LIST:-} | grep -v '^kit:' | tr '\n' ' ')
SR_ROWS="${SR_ROWS:-${ASKED:-Lc Sc Lv Sv Tc Tv Hc Hv}}"
echo "stockrace kit start $(date -u +%FT%TZ), rows: $SR_ROWS"
PIDS=(); SP=""; HOLD_PID=""
# Lamplight 0476: stock llama.cpp is fetched and built only when a stock row (S*/T*) is asked
NEED_STOCK=0; for r in $SR_ROWS; do case $r in S*|T*) NEED_STOCK=1;; esac; done
cleanup() { [ -n "$SP" ] && kill "$SP" 2>/dev/null; for p in "${PIDS[@]:-}"; do [ -n "$p" ] && kill "$p" 2>/dev/null; done
  pkill -f llama-server 2>/dev/null; echo "cleanup done $(date -u +%FT%TZ)"; }
trap 'cleanup; python3 -I "$HERE/summarize.py" "$OUT" > "$OUT/summary.txt" 2>&1; [ -s "$OUT/summary.json" ] || echo "{\"kit\": \"stockrace\"}" > "$OUT/summary.json"' EXIT
trap "exit 1" INT TERM
phase() { echo "$1 $(date -u +%T)" >> "$OUT/STATUS"; echo "== phase $1"; }
live() { PARTIAL=1 python3 -I "$HERE/summarize.py" "$OUT" > "$OUT/summary.part" 2>&1 && mv "$OUT/summary.part" "$OUT/summary.txt"; }

phase sr-setup
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq > "$OUT/apt.log" 2>&1
apt-get install -y -qq curl unzip python3 git cmake ninja-build xz-utils libgomp1 libvulkan1 libvulkan-dev vulkan-tools \
  libegl1 libgl1 libglvnd0 libx11-6 libxext6 libxcb1 > /dev/null 2>>"$OUT/apt.log"
if ! ls /usr/share/vulkan/icd.d/nvidia_icd.json /etc/vulkan/icd.d/nvidia_icd.json > /dev/null 2>&1; then
  LIB=$(ldconfig -p | grep -o '/[^ ]*libGLX_nvidia.so.0' | head -1)
  [ -z "$LIB" ] && LIB=$(ls /usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.* 2>/dev/null | head -1)
  [ -n "$LIB" ] && { printf '{"file_format_version":"1.0.1","ICD":{"library_path":"%s","api_version":"1.4.0"}}\n' "$LIB" > "$W/nvidia_icd.json"; export VK_ICD_FILENAMES="$W/nvidia_icd.json"; }
fi
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader > "$OUT/gpu.txt" 2>&1
vulkaninfo --summary > "$OUT/vulkaninfo.txt" 2>&1
HAVE_VK=0; grep -q 'PHYSICAL_DEVICE_TYPE_DISCRETE_GPU' "$OUT/vulkaninfo.txt" && HAVE_VK=1
{ echo "vulkan device: $HAVE_VK"; echo "cores: $(nproc)"; grep -E 'MemTotal|MemAvailable' /proc/meminfo; df -h /workspace | tail -1; } >> "$OUT/gpu.txt"
cat "$OUT/gpu.txt"

# the brain first (the longest wait), alongside the builds; checked against the desktop's sha256
M="$W/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00001-of-00002.gguf"; M2="$W/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00002-of-00002.gguf"
dl() { [ -s "$2" ] && return 0; curl -fL --retry 4 -s -o "$2.part" "$1" && mv "$2.part" "$2" || { echo "download failed: $1"; return 1; }
  echo "$3  $2" | sha256sum -c - || { echo "sha256 mismatch: $2"; mv "$2" "$2.bad"; return 1; }; }
( dl "$P1_URL" "$M" "$P1_SHA"; echo "part 1 done $(date -u +%T)" ) > "$OUT/download.log" 2>&1 & d1=$!
( dl "$P2_URL" "$M2" "$P2_SHA"; echo "part 2 done $(date -u +%T)" ) >> "$OUT/download2.log" 2>&1 & d2=$!

phase sr-building
CARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d " .")
case "$CARCH" in ""|*[!0-9]*) CARCH=120;; esac
# four builds at once: split the cores, and ~3 GB of memory per compiler (a pod out of memory restarts, Dec 8)
MEMK=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
CG=$(cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null)
case "$CG" in ""|max|*[!0-9]*) ;; *) [ $((CG / 1024)) -lt "$MEMK" ] && MEMK=$((CG / 1024));; esac
J=$(( $(nproc) / 4 )); JM=$(( MEMK / 1024 / 1024 / 3 / 4 )); [ "$JM" -lt "$J" ] && J=$JM; [ "$J" -lt 2 ] && J=2
echo "build jobs: $J each (cores $(nproc), memory $MEMK KiB, card arch $CARCH)" | tee -a "$OUT/gpu.txt"
fetch() { # repo ref dir
  mkdir -p "$3" && git -C "$3" init -q && git -C "$3" fetch -q --depth 1 "https://github.com/$1" "$2" && git -C "$3" checkout -q FETCH_HEAD; }
COMMON="-G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF"
fetch "$REPO" "${LAMPLIGHT_REF:?}" "$W/lamp" || echo "Lamplight checkout failed"
[ "$NEED_STOCK" = 1 ] && { fetch ggml-org/llama.cpp "refs/tags/$UP_REF" "$W/up" || fetch ggml-org/llama.cpp "$UP_REF" "$W/up" || echo "stock checkout failed"; }
{ echo "Lamplight $(git -C "$W/lamp" log -1 --format='%h %s' 2>/dev/null)"; echo "stock llama.cpp $UP_REF $(git -C "$W/up" rev-parse --short HEAD 2>/dev/null)"; } > "$OUT/versions.txt"
cat "$OUT/versions.txt"
( cmake -S "$(code_dir "$W/lamp")" -B "$W/l-cu" $COMMON -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$CARCH > "$OUT/cmake-l-cu.log" 2>&1 &&
  cmake --build "$W/l-cu" -j$J --target llama-server > "$OUT/build-l-cu.log" 2>&1 &&
  nvcc -O2 -o "$W/vram-hold" "$KIT/vram-hold.cu" >> "$OUT/build-l-cu.log" 2>&1 ) & b1=$!
b2=""; [ "$NEED_STOCK" = 1 ] && ( cmake -S "$W/up" -B "$W/s-cu" $COMMON -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$CARCH > "$OUT/cmake-s-cu.log" 2>&1 &&
  cmake --build "$W/s-cu" -j$J --target llama-server > "$OUT/build-s-cu.log" 2>&1 ) & b2=$!
b3=""; b4=""
if [ "$HAVE_VK" = 1 ]; then
  mkdir -p "$W/vksdk" && curl -fsSL --retry 4 https://sdk.lunarg.com/sdk/download/latest/linux/vulkan_sdk.tar.xz | tar -xJ -C "$W/vksdk"
  SDK=$(ls -d "$W"/vksdk/*/x86_64 | head -1)
  vkb() { ( export VULKAN_SDK="$SDK" PATH="$SDK/bin:$PATH"
    cmake -S "$(code_dir "$1")" -B "$2" $COMMON -DGGML_VULKAN=ON -DVulkan_LIBRARY=/usr/lib/x86_64-linux-gnu/libvulkan.so > "$OUT/cmake-$3.log" 2>&1 &&
    cmake --build "$2" -j$J --target llama-server > "$OUT/build-$3.log" 2>&1 ) ||
    ( export VULKAN_SDK="$SDK" PATH="$SDK/bin:$PATH"; echo "retry -j2" >> "$OUT/build-$3.log"; cmake --build "$2" -j2 --target llama-server >> "$OUT/build-$3.log" 2>&1 ); }
  vkb "$W/lamp" "$W/l-vk" l-vk & b3=$!
  [ "$NEED_STOCK" = 1 ] && { vkb "$W/up" "$W/s-vk" s-vk & b4=$!; }
fi
wait $b1 || { echo "Lamplight CUDA build failed"; tail -20 "$OUT/build-l-cu.log" "$OUT/cmake-l-cu.log"; }
[ "$NEED_STOCK" = 1 ] && { wait $b2 || { echo "stock CUDA build failed"; tail -20 "$OUT/build-s-cu.log" "$OUT/cmake-s-cu.log"; }; }
[ -n "$b3" ] && { wait $b3 || { echo "Lamplight Vulkan build failed"; tail -20 "$OUT/build-l-vk.log"; }; }
[ -n "$b4" ] && { wait $b4 || { echo "stock Vulkan build failed"; tail -20 "$OUT/build-s-vk.log"; }; }
phase sr-built
wait $d1 $d2; cat "$OUT/download.log" "$OUT/download2.log"; ls -l "$W"/*.gguf
cat "$M" "$M2" > /dev/null 2>&1   # into the file cache, so the first row is not a cold read
live
if [ -x "$W/vram-hold" ]; then "$W/vram-hold" "$FREE_MIB" > "$OUT/hold.txt" 2>&1 & HOLD_PID=$!; PIDS+=($HOLD_PID)
  for i in $(seq 1 60); do [ -s "$OUT/hold.txt" ] && break; sleep 1; done
else echo "no vram-hold: card NOT held to 16 GB" > "$OUT/hold.txt"; fi
cat "$OUT/hold.txt"
( while :; do nvidia-smi --query-gpu=utilization.gpu,power.draw,memory.used --format=csv,noheader 2>/dev/null | sed "s/^/$(date +%T),/"; sleep 2; done ) > "$OUT/smi.csv" & PIDS+=($!)
phase sr-ready

PORT=8095
LONG="$(code_dir "$W/lamp")/src/llama-model.cpp"   # the long read's text (the same file for both engines)
run() { # name bindir dev env args...
  local name=$1 bin=$2 dev=$3 envs=$4; shift 4
  [ -x "$bin/llama-server" ] || { echo "$name: no server build" | tee "$OUT/$name.fail.txt"; return 0; }
  [ -s "$M" ] && [ -s "$M2" ] || { echo "$name: no brain" | tee "$OUT/$name.fail.txt"; return 0; }
  phase "run-$name"; printf 'env: %s\nargs: %s\n' "$envs" "$*" > "$OUT/$name.meta.txt"
  local t0; t0=$(date +%s)
  env $envs "$bin/llama-server" -m "$M" --host 127.0.0.1 --port $PORT --no-webui -dev "$dev" -np "${NP:-1}" "$@" > "$OUT/$name.out.txt" 2> "$OUT/$name.err.txt" < /dev/null &
  SP=$!
  local ok=0; for i in $(seq 1 400); do curl -fs localhost:$PORT/health > /dev/null && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 1.5; done
  echo "load_s $(( $(date +%s) - t0 ))" >> "$OUT/$name.meta.txt"
  if [ $ok = 1 ]; then
    curl -fs -X POST localhost:$PORT/context -H 'content-type: application/json' -d '{"guppi":true}' > "$OUT/$name.guppi.json" 2>/dev/null
    if [ "${NP:-1}" -gt 1 ]; then
      timeout 1500 python3 -I "$HERE/slots.py" "$name" $PORT "$OUT/$name.json" "$LONG" "$NP" > "$OUT/$name.client.txt" 2>&1 || echo "$name client failed"
    else
      READ_FRAC="${READ_FRAC:-}" timeout "${CLIENT_S:-1500}" python3 -I "$HERE/load.py" "$name" $PORT "$OUT/$name.json" "$LONG" > "$OUT/$name.client.txt" 2>&1 || echo "$name client failed"
    fi
    { nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader; grep MemAvailable /proc/meminfo; } > "$OUT/$name.mem.txt" 2>&1
  else echo "$name server did not start"; tail -8 "$OUT/$name.err.txt"; echo "no-start" > "$OUT/$name.fail.txt"; fi
  kill $SP 2>/dev/null; wait $SP 2>/dev/null; SP=""; sleep 3
  grep -iE "guppi|fit|n_ctx|n_ubatch|offload|CPU_Mapped|model buffer|KV buffer|compute buffer|draft|spec|error|fail" "$OUT/$name.err.txt" | grep -v "log_server_r" | head -150 > "$OUT/$name.notes.txt"
  live
}
# the 8-slot client (0411) is not in the stand-in's kit file list: fetch it beside the kit when missing
[ -s "$HERE/slots.py" ] || curl -fsSL --retry 4 "https://raw.githubusercontent.com/$REPO/${LAMPLIGHT_REF:?}/lamplight/bench/stockrace/slots.py" -o "$HERE/slots.py" || echo "fetch slots.py failed"
LC="$W/l-cu/bin"; LV="$W/l-vk/bin"; SC="$W/s-cu/bin"; SV="$W/s-vk/bin"
SA="-c 65536 --spec-type draft-mtp --spec-draft-n-max 3"
TA="$SA -ub 2048 -b 2048"
for r in $SR_ROWS; do case $r in
  Lc) run Lc "$LC" CUDA0 "LLAMA_GUPPI=1" ;;
  Sc) run Sc "$SC" CUDA0 "LLAMA_SR_STOCK=1" $SA ;;
  Tc) run Tc "$SC" CUDA0 "LLAMA_SR_STOCK=1" $TA ;;
  Hc) run Hc "$LC" CUDA0 "LLAMA_GUPPI=0" $SA ;;
  Lv) [ "$HAVE_VK" = 1 ] && run Lv "$LV" Vulkan0 "LLAMA_GUPPI=1" ;;
  Sv) [ "$HAVE_VK" = 1 ] && run Sv "$SV" Vulkan0 "LLAMA_SR_STOCK=1" $SA ;;
  Tv) [ "$HAVE_VK" = 1 ] && run Tv "$SV" Vulkan0 "LLAMA_SR_STOCK=1" $TA ;;
  Hv) [ "$HAVE_VK" = 1 ] && run Hv "$LV" Vulkan0 "LLAMA_GUPPI=0" $SA ;;
  N4c) run N4c "$LC" CUDA0 "LLAMA_GUPPI=1 LLAMA_GUPPI_MTP_RAM_NMAX=4" ;;
  N5c) run N5c "$LC" CUDA0 "LLAMA_GUPPI=1 LLAMA_GUPPI_MTP_RAM_NMAX=5" ;;
  N5v) [ "$HAVE_VK" = 1 ] && run N5v "$LV" Vulkan0 "LLAMA_GUPPI=1 LLAMA_GUPPI_MTP_RAM_NMAX=5" ;;
  M1c) NP=8 run M1c "$LC" CUDA0 "LLAMA_GUPPI=1" -c 65536 ;;
  M2c) NP=8 run M2c "$LC" CUDA0 "LLAMA_GUPPI=1" -c 65536 -kvu ;;
  M3c) NP=8 run M3c "$LC" CUDA0 "LLAMA_GUPPI=1 LLAMA_IDX_MULTI_SEQ_MAX=256" -c 65536 -kvu ;;
  M1v) [ "$HAVE_VK" = 1 ] && NP=8 run M1v "$LV" Vulkan0 "LLAMA_GUPPI=1" -c 65536 ;;
  M3v) [ "$HAVE_VK" = 1 ] && NP=8 run M3v "$LV" Vulkan0 "LLAMA_GUPPI=1 LLAMA_IDX_MULTI_SEQ_MAX=256" -c 65536 -kvu ;;
  M4c) NP=8 run M4c "$LC" CUDA0 "LLAMA_GUPPI=1 LLAMA_IDX_SLOT_POOLS=1" -c 65536 ;;
  M5c) NP=8 run M5c "$LC" CUDA0 "LLAMA_GUPPI=1 LLAMA_IDX_SLOT_POOLS=1" -c 65536 -kvu ;;
  M4v) [ "$HAVE_VK" = 1 ] && NP=8 run M4v "$LV" Vulkan0 "LLAMA_GUPPI=1 LLAMA_IDX_SLOT_POOLS=1" -c 65536 ;;
  # Lamplight 0476 (asked by name only): the WHOLE card (the hold stops for good from the first W row), GUPPI's defaults,
  # a read of 90% of the chat GUPPI picks, then 3 x 256 writes. W1v/W2v 0476 on, W0v/W3v LLAMA_GUPPI_VK_WHOLE_SPARE_MIB=0.
  W0v|W1v|W2v|W3v) [ -n "$HOLD_PID" ] && { kill "$HOLD_PID" 2>/dev/null; wait "$HOLD_PID" 2>/dev/null; HOLD_PID=""; echo "hold stopped: whole card from $r on" | tee -a "$OUT/hold.txt"; sleep 3; }
    case $r in W0v|W3v) wenv="LLAMA_GUPPI=1 LLAMA_GUPPI_VK_WHOLE_SPARE_MIB=0";; *) wenv="LLAMA_GUPPI=1";; esac
    [ "$HAVE_VK" = 1 ] && READ_FRAC=0.9 CLIENT_S=3600 run "$r" "$LV" Vulkan0 "$wenv" ;;
esac; done
phase sr-done
echo "done $(date -u +%FT%TZ)"
