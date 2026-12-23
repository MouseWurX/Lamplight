#!/usr/bin/env bash
# Lamplight 0356 nemochonk-bench: Mistral 5 Nano (NemoChonk-Nano-95B-A7B, MXFP4, 53.4 GB) on one rented card, Lamplight
# against stock llama.cpp and chonk.cpp, all built on the pod from source, the card held to 16 GB (vram-hold) like the
# owner's desktop. Runs under the stand-in (0291): a commit with "Standin: go" and "Standin-Runs: kit:nemochonk".
# Rows (NC_ROWS, space separated, default all, most important first; the soft money cap stops the rest):
#   l1 Lamplight CUDA, GUPPI default, plain        l2 l1 + MTP (sidecar, 2 drafts)     r1/r2 l1/l2 + 0351 route-ahead
#   c1 chonk.cpp, its own 16 GB command (MTP 2)    c2 c1 without MTP                   u1/u2 stock llama.cpp, chonk's
#   flags without chonk's keys (plain / MTP)       v1/v2 Lamplight Vulkan plain / MTP  x2 l2 + LLAMA_RS_REPLAY=1
#   0366 (run 4): i1 h1 + LLAMA_MOE_CACHE_IN_GRAPH=1, i2 g2 + it, gv Vulkan GUPPI -lm none, iv gv + it
#   0366 (run 6): i3/i4 i1 with 8/32 fill blocks, iw iv with 32 fill workgroups (how wide the bus read must be)
#   0371 (run 7): gp GUPPI default where 0109 does not register (as on a desktop where it doesn't fit); v1 is Vulkan's
#   0421 (Dec 23, slow prompt reads pinned): d1 GUPPI default -lv 4, gi d1 without the in-graph lookup, gb d1 without borrowed steps
# Greedy, the stand-in client's prompts a b c (512 words out), one warm-up, a fresh server per row.
# Words: l2, r1, x2 must equal l1's and r2 l2's; the others are compared and reported only.
set -uo pipefail
code_dir() { if [ -f "$1/llama.cpp/CMakeLists.txt" ]; then echo "$1/llama.cpp"; else echo "$1"; fi; }  # Lamplight 0452: llama.cpp's files live in llama.cpp/
OUT="${OUT:-/workspace/out}"; W="${W:-/workspace/w}"; KIT="${KIT:-/workspace/kit}"; HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$OUT" "$W"
REPO="${REPO:-MouseWurX/Lamplight}"; FREE_MIB="${STANDIN_FREE_MIB:-15360}"
HF=https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/main
MODEL_URL="${MODEL_URL:-$HF/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf}"; MTP_URL="${MTP_URL:-$HF/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf}"
UP_REF="${UP_REF:-master}"; CHONK_REF="${CHONK_REF:-main}"
# row names in Standin-Runs after kit:nemochonk (e.g. "kit:nemochonk u1 h1 t1") pick the rows; NC_ROWS also does
ASKED=$(printf '%s\n' ${RUNS_LIST:-} | grep -v '^kit:' | tr '\n' ' ')
NC_ROWS="${NC_ROWS:-${ASKED:-l1 c1 l2 u1 r1 r2 c2 u2 v1 v2 x2}}"
echo "nemochonk kit start $(date -u +%FT%TZ)"
PIDS=(); SP=""
cleanup() { [ -n "$SP" ] && kill "$SP" 2>/dev/null; for p in "${PIDS[@]:-}"; do [ -n "$p" ] && kill "$p" 2>/dev/null; done
  pkill -f llama-server 2>/dev/null; echo "cleanup done $(date -u +%FT%TZ)"; }
trap 'cleanup; python3 -I "$HERE/summarize.py" "$OUT" > "$OUT/summary.txt" 2>&1; [ -s "$OUT/summary.json" ] || echo "{\"kit\": \"nemochonk\"}" > "$OUT/summary.json"' EXIT
trap "exit 1" INT TERM
phase() { echo "$1 $(date -u +%T)" >> "$OUT/STATUS"; echo "== phase $1"; }
live() { PARTIAL=1 python3 -I "$HERE/summarize.py" "$OUT" > "$OUT/summary.part" 2>&1 && mv "$OUT/summary.part" "$OUT/summary.txt"; }

phase nc-setup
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

# the container's own memory limit, before anything costs time (Dec 23: a pod restarted out of memory after its build,
# $0.97 and no results): every Lamplight row with the experts in RAM locks the 53 GB file's experts (pinned or
# registered), stock and chonk pin them too, so a container under NC_NEED_GIB (64) stops here with a clear message
RAMK=$(awk '/MemTotal/ {print $2}' /proc/meminfo)
CGL=$(cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null)
case "$CGL" in ""|max|*[!0-9]*) ;; *) [ $((CGL / 1024)) -lt "$RAMK" ] && RAMK=$((CGL / 1024));; esac
RAMG=$(( RAMK / 1024 / 1024 )); NEEDG=${NC_NEED_GIB:-64}
echo "container memory: $RAMG GiB (limit ${CGL:-none}), the rows need $NEEDG GiB" | tee -a "$OUT/gpu.txt"
phase "nc-ram-${RAMG}g"
if [ "$RAMG" -lt "$NEEDG" ]; then
  echo "the container has $RAMG GiB of memory, the rows need $NEEDG GiB (the experts are locked in RAM): stopped before the build" > "$OUT/too-small.txt"
  phase nc-too-small; cat "$OUT/too-small.txt"; exit 0
fi

# the model first (the longest wait), alongside the builds
M="$W/model.gguf"; D="$W/mtp.gguf"
dl() { [ -s "$2" ] && return 0; curl -fL --retry 4 -s -o "$2.part" "$1" && mv "$2.part" "$2" || echo "download failed: $1"; }
( dl "$MODEL_URL" "$M"; echo "model done $(date -u +%T)" ) > "$OUT/download.log" 2>&1 & dm=$!
( dl "$MTP_URL" "$D"; echo "mtp done $(date -u +%T)" ) >> "$OUT/download.log" 2>&1 & dd=$!

phase nc-building
CARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d " .")
case "$CARCH" in ""|*[!0-9]*) CARCH=120;; esac
# four builds at once: split the cores, and ~3 GB of memory per compiler (a pod out of memory restarts, Dec 8)
MEMK=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
CG=$(cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null)
case "$CG" in ""|max|*[!0-9]*) ;; *) [ $((CG / 1024)) -lt "$MEMK" ] && MEMK=$((CG / 1024));; esac
J=$(( $(nproc) / 3 )); JM=$(( MEMK / 1024 / 1024 / 3 / 4 )); [ "$JM" -lt "$J" ] && J=$JM; [ "$J" -lt 2 ] && J=2
echo "build jobs: $J each (cores $(nproc), memory $MEMK KiB, card arch $CARCH)" | tee -a "$OUT/gpu.txt"
fetch() { # repo ref dir
  mkdir -p "$3" && git -C "$3" init -q && git -C "$3" fetch -q --depth 1 "https://github.com/$1" "$2" && git -C "$3" checkout -q FETCH_HEAD; }
COMMON="-G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF"
FAQ="q8_0-q8_0;f16-f16"   # the flash-attention kernels the rows use (chonk's q8_0 cache, f16 default): a shorter build
( fetch "$REPO" "${LAMPLIGHT_REF:?}" "$W/lamp" && git -C "$W/lamp" rev-parse --short HEAD > "$OUT/lamplight-commit.txt" &&
  cmake -S "$(code_dir "$W/lamp")" -B "$W/b-cu" $COMMON -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$CARCH > "$OUT/cmake-cu.log" 2>&1 &&
  cmake --build "$W/b-cu" -j$J --target llama-server > "$OUT/build-cu.log" 2>&1 &&
  nvcc -O2 -o "$W/vram-hold" "$KIT/vram-hold.cu" >> "$OUT/build-cu.log" 2>&1 ) & bl=$!
( fetch ggml-org/llama.cpp "$UP_REF" "$W/up" && git -C "$W/up" rev-parse --short HEAD > "$OUT/upstream-commit.txt" &&
  cmake -S "$W/up" -B "$W/b-up" $COMMON -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$CARCH "-DGGML_CUDA_FA_QUANTS=$FAQ" > "$OUT/cmake-up.log" 2>&1 &&
  cmake --build "$W/b-up" -j$J --target llama-server > "$OUT/build-up.log" 2>&1 ) & bu=$!
# chonk.cpp builds itself: llama.cpp at its pinned base + its v1.1 and v2 patches (= v1.2.1)
( fetch V3sr/chonk.cpp "$CHONK_REF" "$W/chonk" && git -C "$W/chonk" rev-parse --short HEAD > "$OUT/chonk-commit.txt" &&
  CUDA_FA_QUANTS="$FAQ" bash "$W/chonk/scripts/build_linux_cuda.sh" --v2 --src "$W/chonk-src" --build-dir "$W/b-ch" -j "$J" > "$OUT/build-chonk.log" 2>&1 ) & bc=$!
bv=""
if [ "$HAVE_VK" = 1 ]; then
  ( for i in $(seq 1 120); do [ -f "$(code_dir "$W/lamp")/CMakeLists.txt" ] && break; sleep 5; done; sleep 5
    mkdir -p "$W/vksdk" && curl -fsSL --retry 4 https://sdk.lunarg.com/sdk/download/latest/linux/vulkan_sdk.tar.xz | tar -xJ -C "$W/vksdk"
    SDK=$(ls -d "$W"/vksdk/*/x86_64 | head -1); export VULKAN_SDK="$SDK" PATH="$SDK/bin:$PATH"
    cmake -S "$(code_dir "$W/lamp")" -B "$W/b-vk" $COMMON -DGGML_VULKAN=ON -DVulkan_LIBRARY=/usr/lib/x86_64-linux-gnu/libvulkan.so > "$OUT/cmake-vk.log" 2>&1 &&
    cmake --build "$W/b-vk" -j$J --target llama-server > "$OUT/build-vk.log" 2>&1 ) & bv=$!
fi
wait $bl || { echo "Lamplight CUDA build failed"; tail -20 "$OUT/build-cu.log" "$OUT/cmake-cu.log"; }
wait $bu || { echo "upstream build failed"; tail -20 "$OUT/build-up.log" "$OUT/cmake-up.log"; }
wait $bc || { echo "chonk build failed"; tail -30 "$OUT/build-chonk.log"; }
[ -n "$bv" ] && { wait $bv || { echo "Vulkan build failed"; tail -20 "$OUT/build-vk.log"; }; }
phase nc-built
wait $dm $dd; ls -l "$M" "$D"; cat "$OUT/download.log"
live
# hold the card to the owner's free memory (16 GB card)
if [ -x "$W/vram-hold" ]; then "$W/vram-hold" "$FREE_MIB" > "$OUT/hold.txt" 2>&1 & PIDS+=($!)
  for i in $(seq 1 60); do [ -s "$OUT/hold.txt" ] && break; sleep 1; done
else echo "no vram-hold: card NOT held to 16 GB" > "$OUT/hold.txt"; fi
cat "$OUT/hold.txt"
( while :; do nvidia-smi --query-gpu=utilization.gpu,power.draw,memory.used --format=csv,noheader 2>/dev/null | sed "s/^/$(date +%T),/"; sleep 2; done ) > "$OUT/smi.csv" & PIDS+=($!)
phase nc-ready

PORT=8094
run() { # name bindir env args...
  local name=$1 bin=$2 envs=$3; shift 3
  [ -x "$bin/llama-server" ] || { echo "$name: no server build" | tee "$OUT/$name.fail.txt"; return 0; }
  [ -s "$M" ] || { echo "$name: no model" | tee "$OUT/$name.fail.txt"; return 0; }
  phase "run-$name"; printf 'env: %s\nargs: %s\n' "$envs" "$*" > "$OUT/$name.meta.txt"
  local t0; t0=$(date +%s)
  env $envs "$bin/llama-server" -m "$M" --host 127.0.0.1 --port $PORT --no-webui "$@" > "$OUT/$name.out.txt" 2> "$OUT/$name.err.txt" < /dev/null &
  SP=$!
  local ok=0; for i in $(seq 1 400); do curl -fs localhost:$PORT/health > /dev/null && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 1.5; done
  echo "load_s $(( $(date +%s) - t0 ))" >> "$OUT/$name.meta.txt"
  if [ $ok = 1 ]; then
    { nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader; grep MemAvailable /proc/meminfo; } > "$OUT/$name.mem.txt" 2>&1
    curl -fs -X POST localhost:$PORT/context -H 'content-type: application/json' -d '{"guppi":true}' > "$OUT/$name.guppi.json" 2>/dev/null
    KEYS=abc timeout 1500 python3 -I "$KIT/client.py" "$name" $PORT "$OUT/$name.json" "$KIT/readme-excerpt.txt" > "$OUT/$name.client.txt" 2>&1 || echo "$name client failed"
  else echo "$name server did not start"; tail -8 "$OUT/$name.err.txt"; echo "no-start" > "$OUT/$name.fail.txt"; fi
  kill $SP 2>/dev/null; wait $SP 2>/dev/null; SP=""; sleep 2
  grep -iE "guppi|routed ahead|moe.cache|expert|NOT USED|error|fail|draft" "$OUT/$name.err.txt" | grep -v "log_server_r" | head -100 > "$OUT/$name.notes.txt"
  live
}
LC="$W/b-cu/bin"; LV="$W/b-vk/bin"; UC="$W/b-up/bin"; CC="$W/b-ch/bin"
MTP="--spec-type draft-mtp --spec-draft-model $D --spec-draft-n-max 2"
# chonk.cpp's own 16 GB command (chonk_launch.py --print-cmd --vram-tier 16GB --model-family nemochonk): keys and flags
CHK="LLAMA_CHONK_MOE_PREFETCH=1 LLAMA_NEMOCHONK_MOE_PREFETCH=1 LLAMA_MOE_CACHE_STATS=1 LLAMA_MMVQ_MXFP4_REUSE=0 LLAMA_DRAFT_GPU_ARGMAX=1 LLAMA_TARGET_GREEDY_ARGMAX=1 LLAMA_CHONK_GRAPH_CACHE=1 LLAMA_MOE_CACHE_SPLIT_JOIN=0 LLAMA_MOE_PREFILL_STREAM_LOOKAHEAD=0 LLAMA_NEMOCHONK_GDP3=compact LLAMA_MOE_CACHE_FILL_CTAS=4 LLAMA_MOE_CACHE_BORROW=0 LLAMA_MOE_CACHE_MAX_IN_GRAPH=8"
CHA="-ngl all -fit off -fa on -ctk q8_0 -ctv q8_0 -c 8192 -b 1024 -ub 1024 -np 1 -t 8 -tb 8 --cache-ram 0 --no-warmup --temp 0 --seed 35028 -cmoe -lm none --moe-cache-fit -fitt 1638"
CHM="--spec-type draft-mtp --spec-draft-model $D --spec-draft-n-max 2 --spec-draft-sampling greedy --spec-draft-ngl all --spec-draft-n-ubatch 64"
G="LLAMA_GUPPI=1"   # GUPPI on (the default), Turbo off, nothing hand-set
# diagnosis rows (run 2): the cache's running totals and the library's own log lines
DG="LLAMA_MOE_CACHE_LOG_EVERY=20000"
# Lamplight by hand with stock's settings (stock's --moe-cache-fit picked a 7519 MiB cache on the held card, run 1)
HA="-ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 8192 -b 1024 -ub 1024 -np 1 -t 8 -tb 8 --cache-ram 0 --no-warmup --temp 0 --seed 35028 -cmoe --moe-cache-mib ${NC_CACHE_MIB:-7519} --moe-cache-cpu-share 0"
# MTP rows: the flags ask for MTP, and 0342 would turn it off with most experts in RAM; keep it on to measure it
GM="$G LLAMA_GUPPI_MTP_RAM_SHARE=0"
for r in $NC_ROWS; do case $r in
  l1) run l1 "$LC" "$G" ;;
  l2) run l2 "$LC" "$GM" $MTP ;;
  r1) run r1 "$LC" "$G LLAMA_MOE_ROUTE_AHEAD=1" ;;
  r2) run r2 "$LC" "$GM LLAMA_MOE_ROUTE_AHEAD=1" $MTP ;;
  x2) run x2 "$LC" "$GM LLAMA_RS_REPLAY=1" $MTP ;;
  c1) run c1 "$CC" "$CHK" $CHA $CHM ;;
  c2) run c2 "$CC" "$CHK" $CHA ;;
  u1) run u1 "$UC" "LLAMA_NC_STOCK=1" $CHA ;;
  u2) run u2 "$UC" "LLAMA_NC_STOCK=1" $CHA $CHM ;;
  d1) run d1 "$LC" "$G $DG" -lv 4 ;;
  t1) run t1 "$LC" "$G $DG" -t 8 -tb 8 ;;
  h1) run h1 "$LC" "LLAMA_GUPPI=0 $DG" $HA -lm none ;;
  h2) run h2 "$LC" "LLAMA_GUPPI=0 $DG" $HA ;;
  h3) run h3 "$LC" "LLAMA_GUPPI=0 $DG LLAMA_MOE_ROUTE_AHEAD=1" $HA -lm none -lv 4 ;;
  g2) run g2 "$LC" "$G $DG" -lm none ;;
  gp) run gp "$LC" "$G $DG LLAMA_MOE_REGISTER_RAM=0" -lv 4 ;;
  gi) run gi "$LC" "$G $DG LLAMA_GUPPI_IN_GRAPH=0" -lv 4 ;;
  gb) run gb "$LC" "$G $DG LLAMA_MOE_CACHE_BORROW=0" -lv 4 ;;
  # pinned experts as on a host whose driver refuses registration (0421 test key): GUPPI default (0422: own step),
  # the old borrowed steps, and no in-graph lookup, against h1 (pinned by hand), to find the slow pinned read
  p1) run p1 "$LC" "$G $DG LLAMA_GUPPI_TEST_REGISTER_REFUSED=1" -lv 4 ;;
  p2) run p2 "$LC" "$G $DG LLAMA_GUPPI_TEST_REGISTER_REFUSED=1 LLAMA_GUPPI_CUDA_BORROW=1" -lv 4 ;;
  p3) run p3 "$LC" "$G $DG LLAMA_GUPPI_TEST_REGISTER_REFUSED=1 LLAMA_GUPPI_IN_GRAPH=0" -lv 4 ;;
  i1) run i1 "$LC" "LLAMA_GUPPI=0 $DG LLAMA_MOE_CACHE_IN_GRAPH=1" $HA -lm none -lv 4 ;;
  i2) run i2 "$LC" "$G $DG LLAMA_MOE_CACHE_IN_GRAPH=1" -lm none -lv 4 ;;
  gv) [ "$HAVE_VK" = 1 ] && run gv "$LV" "$G" -lm none ;;
  iv) [ "$HAVE_VK" = 1 ] && run iv "$LV" "$G LLAMA_MOE_CACHE_IN_GRAPH=1" -lm none -lv 4 ;;
  i3) run i3 "$LC" "LLAMA_GUPPI=0 $DG LLAMA_MOE_CACHE_IN_GRAPH=1 GGML_CUDA_MOE_FILL_BLOCKS=8" $HA -lm none -lv 4 ;;
  i4) run i4 "$LC" "LLAMA_GUPPI=0 $DG LLAMA_MOE_CACHE_IN_GRAPH=1 GGML_CUDA_MOE_FILL_BLOCKS=32" $HA -lm none -lv 4 ;;
  iw) [ "$HAVE_VK" = 1 ] && run iw "$LV" "$G LLAMA_MOE_CACHE_IN_GRAPH=1 GGML_VK_MOE_FILL_GROUPS=32" -lm none -lv 4 ;;
  v1) [ "$HAVE_VK" = 1 ] && run v1 "$LV" "$G" ;;
  v2) [ "$HAVE_VK" = 1 ] && run v2 "$LV" "$GM" $MTP ;;
esac; done
phase nc-done
echo "done $(date -u +%FT%TZ)"
