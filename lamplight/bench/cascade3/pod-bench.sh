#!/usr/bin/env bash
# Lamplight 0409 cascade3-bench: NVIDIA Nemotron-Labs Cascade 3 30B-A3B (nemotron_h_moe) on one rented card held to 16 GB
# like the owner's desktop. Runs under the stand-in (0291): a commit with "Standin: go" and "Standin-Runs: kit:cascade3".
# Cascade's expert rows (2688 up, 1856 down) are not multiples of 256, so every public 1-4 bit file falls back to
# IQ4_NL / Q4_0 experts (about 18 GB, more than the card). This kit downloads the Q8_0 file (33.6 GB), makes two files
# with llama-quantize (all else stays Q8_0): q2 = experts Q2_0 (64-blocks, fits both rows; about 10.5 GB, fits whole),
# n4 = experts IQ4_NL (what the public files are; spills to RAM), then:
# Rows (C3_ROWS or row names after kit:cascade3, most important first):
#   q2c Lamplight CUDA, GUPPI default, q2     q2v the same on Vulkan     n4c CUDA, GUPPI, n4 (experts spill)
#   tool q2 CUDA: a chat with one tool (Cascade 3's template, 0395): thinking on, the call parsed, the tool's answer in a
#        "tool" turn, a final reply (checked: a tool call named get_weather with city Edmonton, then a reply)
#   kld  llama-perplexity on the excerpt: q2 and n4 against Q8_0 (KLD and same-top, a gauge only)
# Greedy, the stand-in client's prompts a b c (512 words out), one warm-up, a fresh server per row.
set -uo pipefail
code_dir() { if [ -f "$1/llama.cpp/CMakeLists.txt" ]; then echo "$1/llama.cpp"; else echo "$1"; fi; }  # Lamplight 0452: llama.cpp's files live in llama.cpp/
OUT="${OUT:-/workspace/out}"; W="${W:-/workspace/w}"; KIT="${KIT:-/workspace/kit}"; HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$OUT" "$W"
REPO="${REPO:-MouseWurX/Lamplight}"; FREE_MIB="${STANDIN_FREE_MIB:-15360}"
HF=https://huggingface.co/mradermacher/Nemotron-Labs-Cascade-3-30B-A3B-GGUF/resolve/main
MODEL_URL="${MODEL_URL:-$HF/Nemotron-Labs-Cascade-3-30B-A3B.Q8_0.gguf}"
ASKED=$(printf '%s\n' ${RUNS_LIST:-} | grep -v '^kit:' | tr '\n' ' ')
C3_ROWS="${C3_ROWS:-${ASKED:-q2c tool q2v kld n4c}}"
echo "cascade3 kit start $(date -u +%FT%TZ)"
PIDS=(); SP=""
cleanup() { [ -n "$SP" ] && kill "$SP" 2>/dev/null; for p in "${PIDS[@]:-}"; do [ -n "$p" ] && kill "$p" 2>/dev/null; done
  pkill -f llama-server 2>/dev/null; pkill -f llama-perplexity 2>/dev/null; pkill -f llama-quantize 2>/dev/null; echo "cleanup done $(date -u +%FT%TZ)"; }
trap 'cleanup; python3 -I "$HERE/summarize.py" "$OUT" > "$OUT/summary.txt" 2>&1; [ -s "$OUT/summary.json" ] || echo "{\"kit\": \"cascade3\"}" > "$OUT/summary.json"' EXIT
trap "exit 1" INT TERM
phase() { echo "$1 $(date -u +%T)" >> "$OUT/STATUS"; echo "== phase $1"; }
live() { PARTIAL=1 python3 -I "$HERE/summarize.py" "$OUT" > "$OUT/summary.part" 2>&1 && mv "$OUT/summary.part" "$OUT/summary.txt"; }

phase c3-setup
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

M8="$W/q8.gguf"; MQ2="$W/q2.gguf"; MN4="$W/n4.gguf"
dl() { [ -s "$2" ] && return 0; curl -fL --retry 4 -s -o "$2.part" "$1" && mv "$2.part" "$2" || echo "download failed: $1"; }
( dl "$MODEL_URL" "$M8"; echo "model done $(date -u +%T)" ) > "$OUT/download.log" 2>&1 & dm=$!

phase c3-building
CARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d " .")
case "$CARCH" in ""|*[!0-9]*) CARCH=120;; esac
MEMK=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
CG=$(cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null)
case "$CG" in ""|max|*[!0-9]*) ;; *) [ $((CG / 1024)) -lt "$MEMK" ] && MEMK=$((CG / 1024));; esac
J=$(( $(nproc) / 2 )); JM=$(( MEMK / 1024 / 1024 / 2 / 4 )); [ "$JM" -lt "$J" ] && J=$JM; [ "$J" -lt 2 ] && J=2
echo "build jobs: $J each (cores $(nproc), memory $MEMK KiB, card arch $CARCH)" | tee -a "$OUT/gpu.txt"
fetch() { mkdir -p "$3" && git -C "$3" init -q && git -C "$3" fetch -q --depth 1 "https://github.com/$1" "$2" && git -C "$3" checkout -q FETCH_HEAD; }
COMMON="-G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF"
( fetch "$REPO" "${LAMPLIGHT_REF:?}" "$W/lamp" && git -C "$W/lamp" rev-parse --short HEAD > "$OUT/lamplight-commit.txt" &&
  cmake -S "$(code_dir "$W/lamp")" -B "$W/b-cu" $COMMON -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$CARCH "-DGGML_CUDA_FA_QUANTS=f16-f16;q8_0-q8_0" > "$OUT/cmake-cu.log" 2>&1 &&
  cmake --build "$W/b-cu" -j$J --target llama-server llama-quantize llama-perplexity > "$OUT/build-cu.log" 2>&1 &&
  nvcc -O2 -o "$W/vram-hold" "$KIT/vram-hold.cu" >> "$OUT/build-cu.log" 2>&1 ) & bl=$!
bv=""
if [ "$HAVE_VK" = 1 ]; then
  ( for i in $(seq 1 120); do [ -f "$(code_dir "$W/lamp")/CMakeLists.txt" ] && break; sleep 5; done; sleep 5
    mkdir -p "$W/vksdk" && curl -fsSL --retry 4 https://sdk.lunarg.com/sdk/download/latest/linux/vulkan_sdk.tar.xz | tar -xJ -C "$W/vksdk"
    SDK=$(ls -d "$W"/vksdk/*/x86_64 | head -1); export VULKAN_SDK="$SDK" PATH="$SDK/bin:$PATH"
    cmake -S "$(code_dir "$W/lamp")" -B "$W/b-vk" $COMMON -DGGML_VULKAN=ON -DVulkan_LIBRARY=/usr/lib/x86_64-linux-gnu/libvulkan.so > "$OUT/cmake-vk.log" 2>&1 &&
    cmake --build "$W/b-vk" -j$J --target llama-server > "$OUT/build-vk.log" 2>&1 ) & bv=$!
fi
wait $bl || { echo "Lamplight CUDA build failed"; tail -20 "$OUT/build-cu.log" "$OUT/cmake-cu.log"; }
LC="$W/b-cu/bin"; LV="$W/b-vk/bin"
wait $dm; ls -l "$M8"; cat "$OUT/download.log"
phase c3-quantize
q() { # out type
  [ -s "$1" ] && return 0
  "$LC/llama-quantize" --allow-requantize --tensor-type "ffn_up_exps=$2" --tensor-type "ffn_down_exps=$2" "$M8" "$1" Q8_0 "$(nproc)" > "$OUT/quantize-$2.log" 2>&1 \
    || { echo "quantize $2 failed"; tail -20 "$OUT/quantize-$2.log"; rm -f "$1"; }
  grep -iE "falling back|model size|quant size" "$OUT/quantize-$2.log" | tail -4
}
q "$MQ2" q2_0; q "$MN4" iq4_nl
ls -l "$W"/*.gguf | tee "$OUT/files.txt"
[ -n "$bv" ] && { wait $bv || { echo "Vulkan build failed"; tail -20 "$OUT/build-vk.log"; }; }
phase c3-built
live
if [ -x "$W/vram-hold" ]; then "$W/vram-hold" "$FREE_MIB" > "$OUT/hold.txt" 2>&1 & PIDS+=($!)
  for i in $(seq 1 60); do [ -s "$OUT/hold.txt" ] && break; sleep 1; done
else echo "no vram-hold: card NOT held to 16 GB" > "$OUT/hold.txt"; fi
cat "$OUT/hold.txt"
( while :; do nvidia-smi --query-gpu=utilization.gpu,power.draw,memory.used --format=csv,noheader 2>/dev/null | sed "s/^/$(date +%T),/"; sleep 2; done ) > "$OUT/smi.csv" & PIDS+=($!)
phase c3-ready

PORT=8094
start() { # name bindir model env args...
  local name=$1 bin=$2 m=$3 envs=$4; shift 4
  [ -x "$bin/llama-server" ] || { echo "$name: no server build" | tee "$OUT/$name.fail.txt"; return 1; }
  [ -s "$m" ] || { echo "$name: no model" | tee "$OUT/$name.fail.txt"; return 1; }
  phase "run-$name"; printf 'env: %s\nmodel: %s\nargs: %s\n' "$envs" "$(basename "$m")" "$*" > "$OUT/$name.meta.txt"
  local t0; t0=$(date +%s)
  env $envs "$bin/llama-server" -m "$m" --host 127.0.0.1 --port $PORT --no-webui --jinja "$@" > "$OUT/$name.out.txt" 2> "$OUT/$name.err.txt" < /dev/null &
  SP=$!
  local ok=0; for i in $(seq 1 400); do curl -fs localhost:$PORT/health > /dev/null && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 1.5; done
  echo "load_s $(( $(date +%s) - t0 ))" >> "$OUT/$name.meta.txt"
  if [ $ok = 1 ]; then
    { nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader; grep MemAvailable /proc/meminfo; } > "$OUT/$name.mem.txt" 2>&1
    curl -fs -X POST localhost:$PORT/context -H 'content-type: application/json' -d '{"guppi":true}' > "$OUT/$name.guppi.json" 2>/dev/null
    return 0
  fi
  echo "$name server did not start"; tail -8 "$OUT/$name.err.txt"; echo "no-start" > "$OUT/$name.fail.txt"; return 1
}
stop() { local name=$1; kill $SP 2>/dev/null; wait $SP 2>/dev/null; SP=""; sleep 2
  grep -iE "guppi|moe.cache|expert|NOT USED|error|fail|chat format|template" "$OUT/$name.err.txt" | grep -v "log_server_r" | head -100 > "$OUT/$name.notes.txt"; live; }
run() { # name bindir model env args...
  local name=$1
  if start "$@"; then
    KEYS=abc timeout 1500 python3 -I "$KIT/client.py" "$name" $PORT "$OUT/$name.json" "$KIT/readme-excerpt.txt" > "$OUT/$name.client.txt" 2>&1 || echo "$name client failed"
  fi
  stop "$name"
}
G="LLAMA_GUPPI=1"   # GUPPI on (the default), Turbo off, nothing hand-set
for r in $C3_ROWS; do case $r in
  q2c) run q2c "$LC" "$MQ2" "$G" ;;
  q2v) [ "$HAVE_VK" = 1 ] && run q2v "$LV" "$MQ2" "$G" ;;
  n4c) run n4c "$LC" "$MN4" "$G" ;;
  tool) if start tool "$LC" "$MQ2" "$G"; then
          timeout 900 python3 -I "$HERE/tool.py" $PORT "$OUT/tool.json" > "$OUT/tool.client.txt" 2>&1 || echo "tool client failed"
        fi; stop tool ;;
  kld) phase run-kld
       if [ -x "$LC/llama-perplexity" ] && [ -s "$M8" ]; then
         for i in 1 2 3 4 5 6; do cat "$KIT/readme-excerpt.txt"; done > "$W/kld.txt"
         P="-c 512 -b 512 -t $(nproc) -fa on"
         "$LC/llama-perplexity" -m "$M8" -f "$W/kld.txt" $P --kl-divergence-base "$W/q8.kld" -fit on > "$OUT/kld-q8.log" 2>&1
         for f in q2 n4; do [ -s "$W/$f.gguf" ] && "$LC/llama-perplexity" -m "$W/$f.gguf" -f "$W/kld.txt" $P --kl-divergence-base "$W/q8.kld" --kl-divergence -fit on > "$OUT/kld-$f.log" 2>&1; done
       else echo "no perplexity build or model" > "$OUT/kld.fail.txt"; fi; live ;;
esac; done
phase c3-done
echo "done $(date -u +%FT%TZ)"
