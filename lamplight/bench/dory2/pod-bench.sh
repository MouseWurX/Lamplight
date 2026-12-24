#!/usr/bin/env bash
# Lamplight 0489 dory2-bench: NVIDIA's Dory 2.0 4B (its own BF16 GGUF) on one rented card, CUDA and Vulkan, next to NVIDIA's
# reference build (ggml-org/llama.cpp #32766) on the same card. Runs under the stand-in (0291): "Standin: go" and
# "Standin-Runs: kit:dory2". The checks are lamplight/tests/dory2-check.py's steps; rows (D2_ROWS or names after kit:dory2):
#   tc  test-backend-ops -o GATED_DELTA_NET on CUDA      ac  test-llama-archs -a dory2 (every device of the CUDA build)
#   kc  CUDA: next-word odds at 1, 2 and 4 loops against the reference (8 pieces of 512 words, both cache modes)
#   ic  CUDA: llama-imatrix at 4 loops                   qc  a file with 11 types over every matrix kind, scored at 2 loops
#   wc  CUDA: llama-server's words and speeds at 2 loops, GUPPI off (the reference has none)
#   gc  CUDA: the same with GUPPI, 2 and 4 loops
#   tv av kv wv gv  the same on Vulkan (against the reference on CUDA)
set -uo pipefail
code_dir() { if [ -f "$1/llama.cpp/CMakeLists.txt" ]; then echo "$1/llama.cpp"; else echo "$1"; fi; }  # Lamplight 0452: llama.cpp's files live in llama.cpp/
OUT="${OUT:-/workspace/out}"; W="${W:-/workspace/w}"; HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$OUT" "$W"
REPO="${REPO:-MouseWurX/Lamplight}"
ASKED=$(printf '%s\n' ${RUNS_LIST:-} | grep -v '^kit:' | tr '\n' ' ')
D2_ROWS="${D2_ROWS:-${ASKED:-tc ac kc ic qc wc gc tv av kv wv gv}}"
REF_REPO=shan18/llama.cpp; REF_SHA=c7a2009584dce855eb7dece379010e89f1ceb521
MODEL_URL="${MODEL_URL:-https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF/resolve/a08b6fd522cfca5b2a5d63cb075073da944125c9/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf}"
echo "dory2 kit start $(date -u +%FT%TZ)"
trap 'pkill -f test-backend-ops 2>/dev/null; pkill -f llama- 2>/dev/null; python3 -I "$HERE/summarize.py" "$OUT" > "$OUT/summary.txt" 2>&1; [ -s "$OUT/summary.json" ] || echo "{\"kit\": \"dory2\"}" > "$OUT/summary.json"' EXIT
trap "exit 1" INT TERM
phase() { echo "$1 $(date -u +%T)" >> "$OUT/STATUS"; echo "== phase $1"; }
live() { PARTIAL=1 python3 -I "$HERE/summarize.py" "$OUT" > "$OUT/summary.part" 2>&1 && mv "$OUT/summary.part" "$OUT/summary.txt"; }

phase d2-setup
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq > "$OUT/apt.log" 2>&1
apt-get install -y -qq curl python3 python3-numpy python3-yaml git cmake ninja-build xz-utils libgomp1 libvulkan1 libvulkan-dev vulkan-tools \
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
M="$W/dory2.gguf"
( curl -fL --retry 4 -s -o "$M.part" "$MODEL_URL" && mv "$M.part" "$M" && echo "model done $(date -u +%T)" || echo "download failed" ) > "$OUT/download.log" 2>&1 & dm=$!

phase d2-building
CARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d " .")
case "$CARCH" in ""|*[!0-9]*) CARCH=120;; esac
MEMK=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
CG=$(cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null)
case "$CG" in ""|max|*[!0-9]*) ;; *) [ $((CG / 1024)) -lt "$MEMK" ] && MEMK=$((CG / 1024));; esac
J=$(( $(nproc) / 3 )); JM=$(( MEMK / 1024 / 1024 / 3 / 4 )); [ "$JM" -lt "$J" ] && J=$JM; [ "$J" -lt 2 ] && J=2
echo "build jobs: $J each (cores $(nproc), memory $MEMK KiB, card arch $CARCH)" | tee -a "$OUT/gpu.txt"
fetch() { mkdir -p "$3" && git -C "$3" init -q && git -C "$3" fetch -q --depth 1 "https://github.com/$1" "$2" && git -C "$3" checkout -q FETCH_HEAD; }
COMMON="-G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF"
fetch "$REPO" "${LAMPLIGHT_REF:?}" "$W/lamp" && git -C "$W/lamp" rev-parse --short HEAD > "$OUT/lamplight-commit.txt" || { echo "fetch failed"; exit 1; }
# what dory2-check.py reads GGUF files with: stop here, before the builds, when a package is missing
PYTHONPATH="$W/lamp/llama.cpp/gguf-py" python3 -c 'from gguf import GGUFReader' || { echo "gguf-py does not load"; phase d2-no-python; exit 1; }
( cmake -S "$(code_dir "$W/lamp")" -B "$W/b-cu" $COMMON -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$CARCH "-DGGML_CUDA_FA_QUANTS=f16-f16;q8_0-q8_0" > "$OUT/cmake-cu.log" 2>&1 &&
  cmake --build "$W/b-cu" -j$J --target llama-server llama-perplexity llama-imatrix llama-quantize test-backend-ops test-llama-archs > "$OUT/build-cu.log" 2>&1 ) & bl=$!
( fetch "$REF_REPO" "$REF_SHA" "$W/ref" &&
  cmake -S "$W/ref" -B "$W/b-ref" $COMMON -DLLAMA_BUILD_TESTS=OFF -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$CARCH > "$OUT/cmake-ref.log" 2>&1 &&
  cmake --build "$W/b-ref" -j$J --target llama-server llama-perplexity > "$OUT/build-ref.log" 2>&1 ) & br=$!
bv=""
if [ "$HAVE_VK" = 1 ]; then
  ( mkdir -p "$W/vksdk" && curl -fsSL --retry 4 https://sdk.lunarg.com/sdk/download/latest/linux/vulkan_sdk.tar.xz | tar -xJ -C "$W/vksdk"
    SDK=$(ls -d "$W"/vksdk/*/x86_64 | head -1); export VULKAN_SDK="$SDK" PATH="$SDK/bin:$PATH"
    cmake -S "$(code_dir "$W/lamp")" -B "$W/b-vk" $COMMON -DGGML_VULKAN=ON -DVulkan_LIBRARY=/usr/lib/x86_64-linux-gnu/libvulkan.so > "$OUT/cmake-vk.log" 2>&1 &&
    cmake --build "$W/b-vk" -j$J --target llama-server llama-perplexity llama-imatrix llama-quantize test-backend-ops test-llama-archs > "$OUT/build-vk.log" 2>&1 ) & bv=$!
fi
wait $bl || { echo "CUDA build failed"; tail -30 "$OUT/build-cu.log" "$OUT/cmake-cu.log"; }
[ -n "$bv" ] && { wait $bv || { echo "Vulkan build failed"; tail -30 "$OUT/build-vk.log"; }; }
wait $br || { echo "reference build failed"; tail -30 "$OUT/build-ref.log"; }
wait $dm; cat "$OUT/download.log"
phase d2-built
live
C="$W/b-cu/bin"; V="$W/b-vk/bin"; R="$W/b-ref/bin"
row() { # name timeout_s env cmd...
  local name=$1 to=$2 envs=$3; shift 3
  [ -x "$(command -v "$1")" ] || { echo "$name: no build" | tee "$OUT/$name.fail.txt"; return; }
  phase "run-$name"
  printf 'env: %s\ncmd: %s\n' "$envs" "$*" > "$OUT/$name.meta.txt"
  env $envs timeout "$to" "$@" > "$OUT/$name.log" 2>&1; echo "exit $?" >> "$OUT/$name.meta.txt"
  live
}
CK="$W/lamp/lamplight/tests/dory2-check.py"
export DORY2_CTX=512 DORY2_CHUNKS=8 DORY2_UBATCH=512 DORY2_LONG=40000
check() { # name bin steps env
  local name=$1 bin=$2 steps=$3 envs=${4:-}
  row "$name" 1500 "$envs PYTHONUNBUFFERED=1" /bin/bash -c "DORY2_STEPS='$steps' exec python3 '$CK' '$bin' '$M' '$R' '$W/work' -- -ngl 99"
}
for r in $D2_ROWS; do case $r in *v) [ "$HAVE_VK" = 1 ] || { echo "no Vulkan" > "$OUT/$r.fail.txt"; continue; };; esac; case $r in
  tc) row tc 900 "" "$C/test-backend-ops" -o GATED_DELTA_NET -b CUDA0 ;;
  ac) row ac 600 "" "$C/test-llama-archs" -a '^dory2$' ;;
  kc) check kc "$C" "kld1 kld2 kld4" ;;
  ic) check ic "$C" "imatrix" ;;
  qc) check qc "$C" "quantize" ;;
  wc) check wc "$C" "words2" "LLAMA_GUPPI=0" ;;
  gc) check gc "$C" "words2 words4" ;;
  tv) row tv 900 "" "$V/test-backend-ops" -o GATED_DELTA_NET -b Vulkan0 ;;
  av) row av 600 "" "$V/test-llama-archs" -a '^dory2$' ;;
  kv) check kv "$V" "kld1 kld2 kld4" ;;
  wv) check wv "$V" "words2" "LLAMA_GUPPI=0" ;;
  gv) check gv "$V" "words2 words4" ;;
esac; done
phase d2-done
echo "done $(date -u +%FT%TZ)"
