#!/usr/bin/env bash
# Lamplight 0403-0405 fa-back kit: the flash attention backward pass on one rented card, CUDA and Vulkan.
# Runs under the stand-in (0291): a commit with "Standin: go" and "Standin-Runs: kit:fa-back".
# Builds the commit (CUDA + Vulkan in one build, shared libs, tests on) and runs, each step's result saved as it ends:
#   tbo-cu / tbo-vk  test-backend-ops -o FLASH_ATTN_EXT_BACK on CUDA0 / Vulkan0 (the backward op against the processor)
#   grad-cu          test-backend-ops grad -o FLASH_ATTN_EXT -p back=0 on CUDA0 (finite differences of the forward op)
#   check            lamplight/tests/fa-back.py on CPU, CUDA0, Vulkan0 (flash vs non-flash, and PyTorch in double)
#   perf-cu          test-backend-ops perf -o FLASH_ATTN_EXT_BACK on CUDA0 (time per case, information only)
# No model download.
set -uo pipefail
code_dir() { if [ -f "$1/llama.cpp/CMakeLists.txt" ]; then echo "$1/llama.cpp"; else echo "$1"; fi; }  # Lamplight 0452: llama.cpp's files live in llama.cpp/
OUT="${OUT:-/workspace/out}"; W="${W:-/workspace/w}"; HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$OUT" "$W"
REPO="${REPO:-MouseWurX/Lamplight}"
echo "fa-back kit start $(date -u +%FT%TZ)"
trap 'python3 -I "$HERE/summarize.py" "$OUT" > "$OUT/summary.txt" 2>&1; [ -s "$OUT/summary.json" ] || echo "{\"kit\": \"fa-back\"}" > "$OUT/summary.json"' EXIT
trap "exit 1" INT TERM
phase() { echo "$1 $(date -u +%T)" >> "$OUT/STATUS"; echo "== phase $1"; }
live() { PARTIAL=1 python3 -I "$HERE/summarize.py" "$OUT" > "$OUT/summary.part" 2>&1 && mv "$OUT/summary.part" "$OUT/summary.txt"; }

phase fb-setup
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq > "$OUT/apt.log" 2>&1
apt-get install -y -qq curl python3 python3-pip python3-numpy git cmake ninja-build xz-utils libgomp1 libvulkan1 libvulkan-dev vulkan-tools \
  libegl1 libgl1 libglvnd0 libx11-6 libxext6 libxcb1 > /dev/null 2>>"$OUT/apt.log"
if ! ls /usr/share/vulkan/icd.d/nvidia_icd.json /etc/vulkan/icd.d/nvidia_icd.json > /dev/null 2>&1; then
  LIB=$(ldconfig -p | grep -o '/[^ ]*libGLX_nvidia.so.0' | head -1)
  [ -z "$LIB" ] && LIB=$(ls /usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.* 2>/dev/null | head -1)
  [ -n "$LIB" ] && { printf '{"file_format_version":"1.0.1","ICD":{"library_path":"%s","api_version":"1.4.0"}}\n' "$LIB" > "$W/nvidia_icd.json"; export VK_ICD_FILENAMES="$W/nvidia_icd.json"; }
fi
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader > "$OUT/gpu.txt" 2>&1
vulkaninfo --summary > "$OUT/vulkaninfo.txt" 2>&1
HAVE_VK=0; grep -q 'PHYSICAL_DEVICE_TYPE_DISCRETE_GPU' "$OUT/vulkaninfo.txt" && HAVE_VK=1
echo "vulkan device: $HAVE_VK, cores: $(nproc)" >> "$OUT/gpu.txt"
cat "$OUT/gpu.txt"
# torch for the PyTorch half (processor wheel is enough: the reference runs in double on the processor)
( python3 -m pip install -q --break-system-packages torch --index-url https://download.pytorch.org/whl/cpu > "$OUT/pip.log" 2>&1 ||
  python3 -m pip install -q --break-system-packages torch >> "$OUT/pip.log" 2>&1 ) & bp=$!

phase fb-building
CARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d " .")
case "$CARCH" in ""|*[!0-9]*) CARCH=120;; esac
mkdir -p "$W/lamp" && git -C "$W/lamp" init -q && git -C "$W/lamp" fetch -q --depth 1 "https://github.com/$REPO" "${LAMPLIGHT_REF:?}" &&
  git -C "$W/lamp" checkout -q FETCH_HEAD && git -C "$W/lamp" rev-parse --short HEAD > "$OUT/lamplight-commit.txt"
VKF="-DGGML_VULKAN=OFF"
if [ "$HAVE_VK" = 1 ]; then
  mkdir -p "$W/vksdk" && curl -fsSL --retry 4 https://sdk.lunarg.com/sdk/download/latest/linux/vulkan_sdk.tar.xz | tar -xJ -C "$W/vksdk"
  SDK=$(ls -d "$W"/vksdk/*/x86_64 | head -1); export VULKAN_SDK="$SDK" PATH="$SDK/bin:$PATH"
  VKF="-DGGML_VULKAN=ON -DVulkan_LIBRARY=/usr/lib/x86_64-linux-gnu/libvulkan.so"
fi
cmake -S "$(code_dir "$W/lamp")" -B "$W/b" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=ON \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_SERVER=OFF \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$CARCH $VKF > "$OUT/cmake.log" 2>&1 &&
  cmake --build "$W/b" -j"$(nproc)" --target test-backend-ops > "$OUT/build.log" 2>&1 || { echo "build failed"; tail -30 "$OUT/build.log" "$OUT/cmake.log"; }
B="$W/b/bin"; TBO="$B/test-backend-ops"
[ -x "$TBO" ] && echo ok > "$OUT/build.ok"
phase fb-built
live

step() { # name timeout command...
  local name=$1 to=$2; shift 2
  phase "run-$name"
  timeout "$to" "$@" > "$OUT/$name.log" 2>&1; echo "exit $?" > "$OUT/$name.exit"
  live
}
if [ -x "$TBO" ]; then
  step tbo-cu 900 "$TBO" -o FLASH_ATTN_EXT_BACK -b CUDA0
  [ "$HAVE_VK" = 1 ] && step tbo-vk 900 "$TBO" -o FLASH_ATTN_EXT_BACK -b Vulkan0
  step grad-cu 900 "$TBO" grad -o FLASH_ATTN_EXT -p back=0 -b CUDA0
  wait $bp
  BES="CPU,CUDA0"; [ "$HAVE_VK" = 1 ] && BES="$BES,Vulkan0"
  LT_BUILD="$W/b" FA_BACK_BACKENDS="$BES" step check 1200 python3 -I "$W/lamp/lamplight/tests/fa-back.py"
  step perf-cu 900 "$TBO" perf -o FLASH_ATTN_EXT_BACK -b CUDA0
fi
phase fb-done
echo "done $(date -u +%FT%TZ)"
