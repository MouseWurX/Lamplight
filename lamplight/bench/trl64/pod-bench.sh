#!/usr/bin/env bash
# Lamplight 0410 trl64-bench: trellis-coded (TRL) experts with 64-point Hadamard sides and 1856-wide inputs (Models'
# WickTrim Cascade 3 coding) on one rented card. Runs under the stand-in (0291): "Standin: go" + "Standin-Runs: kit:trl64".
# No model download. Builds test-trellis and test-backend-ops (CUDA for the card's arch, and Vulkan), then rows
# (T64_ROWS or names after kit:trl64; default all, most important first):
#   tc   test-trellis CUDA0 (the new card path for the Cascade-shaped experts)
#   th   test-trellis CUDA0 with the old host path (LAMPLIGHT_TRELLIS_CUDA_EXPERTS=host)
#   ec   test-backend-ops -o TRELLIS on CUDA0 (every trellis case against the processor)
#   pc   test-backend-ops perf -o TRELLIS -p 1856 on CUDA0: Cascade's experts (128, 6 used) TRL3/TRL4 card path
#   ph   pc with the old host path (the speed the 64-point sides cost before 0410)
#   pq   test-backend-ops perf -o MUL_MAT_ID -p 1856 on CUDA0: the same shapes as Q2_0 experts (stock)
#   tv   test-trellis Vulkan0         ev   test-backend-ops -o TRELLIS on Vulkan0
#   pv   perf -o TRELLIS -p 1856 on Vulkan0      pa   pv with LAMPLIGHT_TRELLIS_VK_Q8_RUNS=0 (side apart)
set -uo pipefail
code_dir() { if [ -f "$1/llama.cpp/CMakeLists.txt" ]; then echo "$1/llama.cpp"; else echo "$1"; fi; }  # Lamplight 0452: llama.cpp's files live in llama.cpp/
OUT="${OUT:-/workspace/out}"; W="${W:-/workspace/w}"; HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$OUT" "$W"
REPO="${REPO:-MouseWurX/Lamplight}"
ASKED=$(printf '%s\n' ${RUNS_LIST:-} | grep -v '^kit:' | tr '\n' ' ')
T64_ROWS="${T64_ROWS:-${ASKED:-tc th ec pc ph pq tv ev pv pa}}"
echo "trl64 kit start $(date -u +%FT%TZ)"
trap 'pkill -f test-backend-ops 2>/dev/null; pkill -f test-trellis 2>/dev/null; python3 -I "$HERE/summarize.py" "$OUT" > "$OUT/summary.txt" 2>&1; [ -s "$OUT/summary.json" ] || echo "{\"kit\": \"trl64\"}" > "$OUT/summary.json"' EXIT
trap "exit 1" INT TERM
phase() { echo "$1 $(date -u +%T)" >> "$OUT/STATUS"; echo "== phase $1"; }
live() { PARTIAL=1 python3 -I "$HERE/summarize.py" "$OUT" > "$OUT/summary.part" 2>&1 && mv "$OUT/summary.part" "$OUT/summary.txt"; }

phase t64-setup
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq > "$OUT/apt.log" 2>&1
apt-get install -y -qq curl python3 git cmake ninja-build xz-utils libgomp1 libvulkan1 libvulkan-dev vulkan-tools \
  libegl1 libgl1 libglvnd0 libx11-6 libxext6 libxcb1 > /dev/null 2>>"$OUT/apt.log"
if ! ls /usr/share/vulkan/icd.d/nvidia_icd.json /etc/vulkan/icd.d/nvidia_icd.json > /dev/null 2>&1; then
  LIB=$(ldconfig -p | grep -o '/[^ ]*libGLX_nvidia.so.0' | head -1)
  [ -z "$LIB" ] && LIB=$(ls /usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.* 2>/dev/null | head -1)
  [ -n "$LIB" ] && { printf '{"file_format_version":"1.0.1","ICD":{"library_path":"%s","api_version":"1.4.0"}}\n' "$LIB" > "$W/nvidia_icd.json"; export VK_ICD_FILENAMES="$W/nvidia_icd.json"; }
fi
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader > "$OUT/gpu.txt" 2>&1
vulkaninfo --summary > "$OUT/vulkaninfo.txt" 2>&1
HAVE_VK=0; grep -q 'PHYSICAL_DEVICE_TYPE_DISCRETE_GPU' "$OUT/vulkaninfo.txt" && HAVE_VK=1
{ echo "vulkan device: $HAVE_VK"; echo "cores: $(nproc)"; grep -E 'MemTotal|MemAvailable' /proc/meminfo; } >> "$OUT/gpu.txt"
cat "$OUT/gpu.txt"

phase t64-building
CARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d " .")
case "$CARCH" in ""|*[!0-9]*) CARCH=120;; esac
MEMK=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
CG=$(cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null)
case "$CG" in ""|max|*[!0-9]*) ;; *) [ $((CG / 1024)) -lt "$MEMK" ] && MEMK=$((CG / 1024));; esac
J=$(( $(nproc) / 2 )); JM=$(( MEMK / 1024 / 1024 / 2 / 4 )); [ "$JM" -lt "$J" ] && J=$JM; [ "$J" -lt 2 ] && J=2
echo "build jobs: $J each (cores $(nproc), memory $MEMK KiB, card arch $CARCH)" | tee -a "$OUT/gpu.txt"
fetch() { mkdir -p "$3" && git -C "$3" init -q && git -C "$3" fetch -q --depth 1 "https://github.com/$1" "$2" && git -C "$3" checkout -q FETCH_HEAD; }
COMMON="-G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF"
fetch "$REPO" "${LAMPLIGHT_REF:?}" "$W/lamp" && git -C "$W/lamp" rev-parse --short HEAD > "$OUT/lamplight-commit.txt" || { echo "fetch failed"; exit 1; }
( cmake -S "$(code_dir "$W/lamp")" -B "$W/b-cu" $COMMON -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$CARCH "-DGGML_CUDA_FA_QUANTS=f16-f16" > "$OUT/cmake-cu.log" 2>&1 &&
  cmake --build "$W/b-cu" -j$J --target test-trellis test-backend-ops > "$OUT/build-cu.log" 2>&1 ) & bl=$!
bv=""
if [ "$HAVE_VK" = 1 ]; then
  ( mkdir -p "$W/vksdk" && curl -fsSL --retry 4 https://sdk.lunarg.com/sdk/download/latest/linux/vulkan_sdk.tar.xz | tar -xJ -C "$W/vksdk"
    SDK=$(ls -d "$W"/vksdk/*/x86_64 | head -1); export VULKAN_SDK="$SDK" PATH="$SDK/bin:$PATH"
    cmake -S "$(code_dir "$W/lamp")" -B "$W/b-vk" $COMMON -DGGML_VULKAN=ON -DVulkan_LIBRARY=/usr/lib/x86_64-linux-gnu/libvulkan.so > "$OUT/cmake-vk.log" 2>&1 &&
    cmake --build "$W/b-vk" -j$J --target test-trellis test-backend-ops > "$OUT/build-vk.log" 2>&1 ) & bv=$!
fi
wait $bl || { echo "CUDA build failed"; tail -30 "$OUT/build-cu.log" "$OUT/cmake-cu.log"; }
[ -n "$bv" ] && { wait $bv || { echo "Vulkan build failed"; tail -30 "$OUT/build-vk.log"; }; }
phase t64-built
live
C="$W/b-cu/bin"; V="$W/b-vk/bin"
row() { # name timeout_s env cmd...
  local name=$1 to=$2 envs=$3; shift 3
  [ -x "$1" ] || { echo "$name: no build" | tee "$OUT/$name.fail.txt"; return; }
  phase "run-$name"
  printf 'env: %s\ncmd: %s\n' "$envs" "$*" > "$OUT/$name.meta.txt"
  env $envs timeout "$to" "$@" > "$OUT/$name.log" 2>&1; echo "exit $?" >> "$OUT/$name.meta.txt"
  live
}
HOST="LAMPLIGHT_TRELLIS_CUDA_EXPERTS=host"
for r in $T64_ROWS; do case $r in
  tc) row tc 1200 "" "$C/test-trellis" -v CUDA0 ;;
  th) row th 1200 "$HOST" "$C/test-trellis" -v CUDA0 ;;
  ec) row ec 1800 "" "$C/test-backend-ops" -o TRELLIS -b CUDA0 ;;
  pc) row pc 900 "" "$C/test-backend-ops" perf -o TRELLIS -b CUDA0 -p 1856 ;;
  ph) row ph 900 "$HOST" "$C/test-backend-ops" perf -o TRELLIS -b CUDA0 -p 1856 ;;
  pq) row pq 900 "" "$C/test-backend-ops" perf -o MUL_MAT_ID -b CUDA0 -p "q2_0" ;;
  tv) [ "$HAVE_VK" = 1 ] && row tv 1200 "" "$V/test-trellis" -v Vulkan0 ;;
  ev) [ "$HAVE_VK" = 1 ] && row ev 1800 "" "$V/test-backend-ops" -o TRELLIS -b Vulkan0 ;;
  pv) [ "$HAVE_VK" = 1 ] && row pv 900 "" "$V/test-backend-ops" perf -o TRELLIS -b Vulkan0 -p 1856 ;;
  pa) [ "$HAVE_VK" = 1 ] && row pa 900 "LAMPLIGHT_TRELLIS_VK_Q8_RUNS=0" "$V/test-backend-ops" perf -o TRELLIS -b Vulkan0 -p 1856 ;;
esac; done
phase t64-done
echo "done $(date -u +%FT%TZ)"
