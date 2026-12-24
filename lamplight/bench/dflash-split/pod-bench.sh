#!/usr/bin/env bash
# Lamplight 0482 dflash-split bench: DFlash2 guess-ahead with the brain split by tensor over two rented cards. Qwen 3.8 27B
# with its published DFlash2 guesser, on CUDA and Vulkan. Runs under the stand-in: a commit with "Standin: go",
# "Standin-Runs: kit:dflash-split" and a two-card "Standin-Card: a5000x2|3090x2@3" (0485). Rows (named after the kit in
# Standin-Runs, or all), each as cu-<row> and vk-<row>, a fresh server each:
#   s0/s1 one card, without / with the guesser     l1 split by layer, guesser      t0 split by tensor, no guesser
#   ts split by tensor, the guesser too            t1 guesser on card 0            tc guesser on the processor
#   tg / tp GUPPI default with -sm tensor, with / without the guesser; sg GUPPI default on one card with the guesser
#     (the other rows are set by hand, GUPPI off); a tg/tp/sg row's summary line shows GUPPI's plan against what each card holds
#   t0x4 tsx4 t1x4 four chats at once
# Then the tiny-brain checks for every kind of guesser (lamplight/tests/dflash-split.py) and test-llama-archs on both cards.
set -uo pipefail
OUT="${OUT:-/workspace/out}"; W="${W:-/workspace/w}"; KIT="${KIT:-/workspace/kit}"; HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$OUT" "$W"
REPO="${REPO:-MouseWurX/Lamplight}"
MODEL_URL="${MODEL_URL:-https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main/Qwen3.8-27B-UD-Q4_K_M.gguf}"
DRAFT_URL="${DRAFT_URL:-https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2-GGUF/resolve/main/Qwen3.8-27B-DFlash2-Q8_0.gguf}"
ASKED=$(printf '%s\n' ${RUNS_LIST:-} | grep -v '^kit:' | tr '\n' ' ')
ROWS="${ASKED:-cu-t0 cu-ts cu-t1 cu-tc cu-s0 cu-s1 cu-l1 cu-t0x4 cu-tsx4 cu-t1x4 cu-tg cu-tp cu-sg vk-t0 vk-ts vk-t1 vk-tc vk-s0 vk-s1 vk-t0x4 vk-tsx4 vk-tg vk-tp vk-sg toy-cu arch-cu toy-vk toy-vk32 arch-vk}"
printf '%s\n' $ROWS | grep -E '^(cu|vk)-' > "$OUT/rows.txt"
SP=""
trap '[ -n "$SP" ] && kill $SP 2>/dev/null; pkill -f llama-server; python3 -I "$HERE/summarize.py" "$OUT" > "$OUT/summary.part" 2>&1; mv "$OUT/summary.part" "$OUT/summary.txt"' EXIT
trap "exit 1" INT TERM
phase() { echo "$1 $(date -u +%T)" >> "$OUT/STATUS"; echo "== $1"; }
live() { PARTIAL=1 python3 -I "$HERE/summarize.py" "$OUT" > "$OUT/summary.part" 2>&1 && mv "$OUT/summary.part" "$OUT/summary.txt"; }

phase ds-setup
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq > "$OUT/apt.log" 2>&1
apt-get install -y -qq curl python3 python3-numpy python3-tqdm python3-yaml python3-requests git cmake ninja-build g++ xz-utils libgomp1 libvulkan1 libvulkan-dev vulkan-tools \
  libegl1 libgl1 libglvnd0 libx11-6 libxext6 libxcb1 > /dev/null 2>>"$OUT/apt.log"
if ! ls /usr/share/vulkan/icd.d/nvidia_icd.json /etc/vulkan/icd.d/nvidia_icd.json > /dev/null 2>&1; then
  LIB=$(ldconfig -p | grep -o '/[^ ]*libGLX_nvidia.so.0' | head -1)
  [ -z "$LIB" ] && LIB=$(ls /usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.* 2>/dev/null | head -1)
  [ -n "$LIB" ] && { printf '{"file_format_version":"1.0.1","ICD":{"library_path":"%s","api_version":"1.4.0"}}\n' "$LIB" > "$W/nvidia_icd.json"; export VK_ICD_FILENAMES="$W/nvidia_icd.json"; }
fi
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader > "$OUT/gpu.txt" 2>&1
nvidia-smi topo -m > "$OUT/topo.txt" 2>&1
vulkaninfo --summary > "$OUT/vulkaninfo.txt" 2>&1
NVK=$(grep -c 'PHYSICAL_DEVICE_TYPE_DISCRETE_GPU' "$OUT/vulkaninfo.txt"); NCU=$(nvidia-smi -L 2>/dev/null | wc -l)
echo "cards: $NCU for CUDA, $NVK for Vulkan; cores $(nproc)" >> "$OUT/gpu.txt"; cat "$OUT/gpu.txt"
if [ "$NCU" -lt 2 ]; then echo "this pod has $NCU card(s), the rows need two: stopped before the build" > "$OUT/cu-t0.fail.txt"; phase ds-one-card; exit 0; fi

M="$W/model.gguf"; D="$W/draft.gguf"
dl() { [ -s "$2" ] && return 0; curl -fL --retry 4 -s -o "$2.part" "$1" && mv "$2.part" "$2" || echo "download failed: $1"; }
( dl "$DRAFT_URL" "$D"; dl "$MODEL_URL" "$M"; echo "done $(date -u +%T)" ) > "$OUT/download.log" 2>&1 & dm=$!

phase ds-building
CARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d " ."); case "$CARCH" in ""|*[!0-9]*) CARCH=86;; esac
MEMK=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
CG=$(cat /sys/fs/cgroup/memory.max 2>/dev/null); case "$CG" in ""|max|*[!0-9]*) ;; *) [ $((CG / 1024)) -lt "$MEMK" ] && MEMK=$((CG / 1024));; esac
J=$(( $(nproc) / 2 )); JM=$(( MEMK / 1024 / 1024 / 3 / 2 )); [ "$JM" -lt "$J" ] && J=$JM; [ "$J" -lt 2 ] && J=2
echo "build jobs: $J each, card arch $CARCH, memory $MEMK KiB" | tee -a "$OUT/gpu.txt"
L="$W/lamp"; mkdir -p "$L" && git -C "$L" init -q && git -C "$L" fetch -q --depth 1 "https://github.com/$REPO" "${LAMPLIGHT_REF:?}" && git -C "$L" checkout -q FETCH_HEAD
git -C "$L" rev-parse --short HEAD > "$OUT/lamplight-commit.txt"
COMMON="-G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF"
( cmake -S "$L/llama.cpp" -B "$W/b-cu" $COMMON -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$CARCH > "$OUT/cmake-cu.log" 2>&1 &&
  cmake --build "$W/b-cu" -j$J --target llama-server test-llama-archs > "$OUT/build-cu.log" 2>&1 ) & bc=$!
bv=""
if [ "$NVK" -ge 2 ]; then
  ( mkdir -p "$W/vksdk" && curl -fsSL --retry 4 https://sdk.lunarg.com/sdk/download/latest/linux/vulkan_sdk.tar.xz | tar -xJ -C "$W/vksdk"
    SDK=$(ls -d "$W"/vksdk/*/x86_64 | head -1); export VULKAN_SDK="$SDK" PATH="$SDK/bin:$PATH"
    cmake -S "$L/llama.cpp" -B "$W/b-vk" $COMMON -DGGML_VULKAN=ON -DVulkan_LIBRARY=/usr/lib/x86_64-linux-gnu/libvulkan.so > "$OUT/cmake-vk.log" 2>&1 &&
    cmake --build "$W/b-vk" -j$J --target llama-server test-llama-archs > "$OUT/build-vk.log" 2>&1 ) & bv=$!
fi
wait $bc || { echo "CUDA build failed"; tail -20 "$OUT/cmake-cu.log" "$OUT/build-cu.log"; }
[ -n "$bv" ] && { wait $bv || { echo "Vulkan build failed"; tail -20 "$OUT/cmake-vk.log" "$OUT/build-vk.log"; }; }
phase ds-built; wait $dm; ls -l "$M" "$D"
for b in cu vk; do [ -x "$W/b-$b/bin/llama-server" ] && "$W/b-$b/bin/llama-server" --list-devices > "$OUT/devices-$b.txt" 2>&1; done
live

PORT=8094
run() { # row env chats args...
  local r=$1 envs=$2 n=$3 b=${1%%-*}; shift 3
  local bin="$W/b-$b/bin"
  [ -x "$bin/llama-server" ] || { echo "no $b build (cards for Vulkan: $NVK)" > "$OUT/$r.fail.txt"; return 0; }
  [ -s "$M" ] && [ -s "$D" ] || { echo "a model file is missing" > "$OUT/$r.fail.txt"; return 0; }
  phase "run-$r"; printf 'env: %s\nargs: %s\n' "$envs" "$*" > "$OUT/$r.meta.txt"
  env $envs "$bin/llama-server" -m "$M" --host 127.0.0.1 --port $PORT -np "$n" "$@" > "$OUT/$r.out.txt" 2> "$OUT/$r.err.txt" < /dev/null & SP=$!
  local ok=0; for i in $(seq 1 300); do curl -fs localhost:$PORT/health > /dev/null && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 1; done
  if [ $ok = 1 ]; then
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader > "$OUT/$r.mem.txt" 2>&1
    timeout 900 python3 -I "$HERE/load.py" $PORT "$OUT/$r.json" "$n" "$KIT/readme-excerpt.txt" > "$OUT/$r.client.txt" 2>&1 ||
      echo "no answer: $(grep -aiE 'abort|assert|error' "$OUT/$r.err.txt" | tail -1 | cut -c1-300)" > "$OUT/$r.fail.txt"
  else echo "did not start: $(grep -aiE 'abort|assert|error|failed' "$OUT/$r.err.txt" | tail -1 | cut -c1-300)" > "$OUT/$r.fail.txt"; fi
  cat "$OUT/$r.client.txt" 2>/dev/null; cat "$OUT/$r.fail.txt" 2>/dev/null
  kill $SP 2>/dev/null; wait $SP 2>/dev/null; SP=""; sleep 2; live
}
G="-md $D --spec-type draft-dflash --spec-draft-n-max 7"
for r in $ROWS; do
  b=${r%%-*}; k=${r#*-}; C=CUDA; [ "$b" = vk ] && C=Vulkan
  H="LLAMA_GUPPI=0"; F="-ngl 99 --fit off -fa on -t 8"; one="$F -c 8192 -sm layer -dev ${C}0"; two="$F -c 8192 -sm tensor -dev ${C}0,${C}1"; four="$F -c 32768 -sm tensor -dev ${C}0,${C}1"
  case $r in
    toy-vk32) [ -x "$W/b-vk/bin/llama-server" ] || continue; phase "$r"   # blocks only, 32 bit arithmetic: what is left is not rounding
      GGML_VK_DISABLE_F16=1 CHATS= timeout 600 python3 "$L/lamplight/tests/dflash-split.py" "$W/b-vk" "$W/$r" > "$OUT/$r.txt" 2>&1; echo "exit $?" >> "$OUT/$r.txt"; live; continue;;
    toy-*) [ -x "$W/b-$k/bin/llama-server" ] || continue; phase "$r"   # real cards round a split product differently, so near-ties may flip
      EXACT=0 timeout 1500 python3 "$L/lamplight/tests/dflash-split.py" "$W/b-$k" "$W/toy-$k" > "$OUT/$r.txt" 2>&1; echo "exit $?" >> "$OUT/$r.txt"; live; continue;;
    arch-*) [ -x "$W/b-$k/bin/test-llama-archs" ] || continue; phase "$r"; mkdir -p "$W/$r"
      TMPDIR="$W/$r" timeout 1200 "$W/b-$k/bin/test-llama-archs" -a '^(?!dory$).*' > "$OUT/$r.txt" 2>&1; echo "exit $?" >> "$OUT/$r.txt"; live; continue;;
  esac
  case $k in
    s0) run $r "$H" 1 $one ;;
    s1) run $r "$H" 1 $one $G -ngld 99 ;;
    l1) run $r "$H" 1 $F -c 8192 -sm layer -dev ${C}0,${C}1 $G -ngld 99 ;;
    t0) run $r "$H" 1 $two ;;
    ts) run $r "$H" 1 $two $G -ngld 99 ;;
    t1) run $r "$H" 1 $two $G -ngld 99 -devd ${C}0 ;;
    tc) run $r "$H" 1 $two $G -devd none ;;
    tg) run $r "LLAMA_GUPPI=1 LLAMA_GUPPI_DEBUG=1" 1 -sm tensor $G ;;
    tp) run $r "LLAMA_GUPPI=1 LLAMA_GUPPI_DEBUG=1" 1 -sm tensor ;;
    sg) run $r "LLAMA_GUPPI=1 LLAMA_GUPPI_DEBUG=1" 1 -dev ${C}0 $G ;;
    t0x4) run $r "$H" 4 $four ;;
    tsx4) run $r "$H" 4 $four $G -ngld 99 ;;
    t1x4) run $r "$H" 4 $four $G -ngld 99 -devd ${C}0 ;;
    *) echo "unknown row $r" ;;
  esac
done
phase ds-done
