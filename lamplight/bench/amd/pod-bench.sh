#!/usr/bin/env bash
# Lamplight AMD bench, runs ON an AMD pod (ROCm image). Same tests as npc: Qwen3.8-27B UD-IQ3_XXS, 3 prompts
# (code / explain / summary), ctx 4096, greedy, 512 tokens, plain and MTP, words compared with plain.
# Backends: ROCm (HIP) and Vulkan (RADV) when the card has a Vulkan driver. Also FLYX's Vulkan ports
# (GGML_VK_EXACT_ROUNDS, GGML_VK_ROUND_ROWS) and test-round-rows exactness on the card.
# FLYX itself is CUDA-only (backends: cpu_ref, cuda), so it cannot run here.
set -uo pipefail
OUT="${OUT:-/workspace/amd-out}"; W=/workspace/amd; KIT="${KIT:-/workspace/kit}"; mkdir -p "$OUT" "$W"
LAMPLIGHT_REF="${LAMPLIGHT_REF:-lamplight}"
code_dir() { if [ -f "$1/llama.cpp/CMakeLists.txt" ]; then echo "$1/llama.cpp"; else echo "$1"; fi; }  # Lamplight 0452: llama.cpp's files live in llama.cpp/
HF=https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main
MODEL_URL="${MODEL_URL:-$HF/Qwen3.8-27B-UD-IQ3_XXS.gguf}"; MTP_URL="${MTP_URL:-$HF/MTP/mtp-Qwen3.8-27B-Q4_0.gguf}"
exec > >(tee -a "$OUT/run.log") 2>&1
echo "start $(date -u +%FT%TZ)"
SP=""
cleanup() { [ -n "$SP" ] && kill "$SP" 2>/dev/null; pkill -f llama-server 2>/dev/null; pkill -f 'rocm-smi' 2>/dev/null; echo "cleanup done $(date -u +%FT%TZ)"; }
trap cleanup EXIT INT TERM
phase() { echo "$1 $(date -u +%T)" >> "$OUT/STATUS"; echo "== phase $1"; }

phase setup
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq > "$OUT/apt.log" 2>&1
apt-get install -y -qq git curl cmake ninja-build python3 pciutils > /dev/null 2>>"$OUT/apt.log"
apt-get install -y -qq hipblas-dev rocblas-dev > /dev/null 2>>"$OUT/apt.log" || echo "hipblas/rocblas apt install failed (may already be present)"
apt-get install -y -qq libvulkan-dev glslc mesa-vulkan-drivers vulkan-tools spirv-headers > /dev/null 2>>"$OUT/apt.log" || echo "vulkan apt install failed"
{ rocm-smi --showproductname --showmeminfo vram 2>&1; rocminfo 2>&1 | grep -E 'Marketing|gfx' | sort -u; } > "$OUT/gpu.txt"
vulkaninfo --summary > "$OUT/vulkaninfo.txt" 2>&1
GFX=$(rocminfo 2>/dev/null | grep -o -m1 'gfx[0-9a-f]*'); echo "gfx=$GFX"
HAVE_VK=0; grep -q -E 'PHYSICAL_DEVICE_TYPE_(DISCRETE|INTEGRATED)_GPU' "$OUT/vulkaninfo.txt" && HAVE_VK=1
echo "vulkan device on the card: $HAVE_VK"; cat "$OUT/gpu.txt"
( while :; do rocm-smi --showuse --showpower --showmemuse --csv 2>/dev/null | tail -n +2 | sed "s/^/$(date +%T),/"; sleep 2; done ) > "$OUT/smi.csv" &
SMI=$!

phase building
[ -d "$W/src" ] || git clone -q --depth 1 --branch "$LAMPLIGHT_REF" https://github.com/MouseWurX/Lamplight "$W/src"
( cd "$W/src" && git rev-parse --short HEAD > "$OUT/lamplight-commit.txt" )
build_hip() {
  HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" cmake -S "$(code_dir "$W/src")" -B "$W/b-hip" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DGGML_HIP=ON -DAMDGPU_TARGETS="$GFX" -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF > "$OUT/cmake-hip.log" 2>&1 &&
  cmake --build "$W/b-hip" -j"$(nproc)" --target llama-server > "$OUT/build-hip.log" 2>&1
}
build_vk() {
  cmake -S "$(code_dir "$W/src")" -B "$W/b-vk" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF \
    -DLLAMA_BUILD_TESTS=ON > "$OUT/cmake-vk.log" 2>&1 &&
  cmake --build "$W/b-vk" -j"$(nproc)" --target llama-server test-round-rows > "$OUT/build-vk.log" 2>&1
}
build_hip & bh=$!
[ "$HAVE_VK" = 1 ] && { build_vk & bv=$!; }
M="$W/model.gguf"; D="$W/mtp.gguf"
[ -s "$M" ] || curl -fL --retry 4 -s -o "$M" "$MODEL_URL" || echo "model download failed"
[ -s "$D" ] || curl -fL --retry 4 -s -o "$D" "$MTP_URL" || echo "mtp download failed"
ls -l "$M" "$D"
HIP_OK=0; VK_OK=0
wait $bh && HIP_OK=1 || echo "HIP build failed, see build-hip.log / cmake-hip.log"
[ "$HAVE_VK" = 1 ] && { wait $bv && VK_OK=1 || echo "Vulkan build failed, see build-vk.log"; }
echo "hip_ok=$HIP_OK vk_ok=$VK_OK" | tee "$OUT/builds.txt"
phase builds-done

run() { # name backend(hip|vk) env args...
  local name=$1 be=$2 envs=$3; shift 3
  local bin="$W/b-$be/bin/llama-server" dev=ROCm0; [ "$be" = vk ] && dev=Vulkan0
  phase "run-$name"
  echo "env: $envs" > "$OUT/$name.meta.txt"; echo "args: -dev $dev $*" >> "$OUT/$name.meta.txt"
  env $envs "$bin" -m "$M" -ngl 99 -fa on --host 127.0.0.1 --port 8094 --no-webui -c 4096 -np 1 -dev "$dev" "$@" \
    > "$OUT/$name.out.txt" 2> "$OUT/$name.err.txt" < /dev/null &
  SP=$!
  local ok=0; for i in $(seq 1 200); do curl -fs localhost:8094/health > /dev/null && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 1.5; done
  if [ $ok = 1 ]; then timeout 900 python3 -I "$KIT/client.py" "$name" 8094 "$OUT/$name.json" "$KIT/readme-excerpt.txt" > "$OUT/$name.client.txt" 2>&1 || echo "$name client failed"
  else echo "$name server did not start"; tail -5 "$OUT/$name.err.txt"; fi
  kill $SP 2>/dev/null; wait $SP 2>/dev/null; SP=""; sleep 2
}
MTP3="-md $D --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.3"
MTP7="-md $D --spec-type draft-mtp --spec-draft-n-max 7 --spec-draft-p-min 0.3"
BEST="-md $D --spec-type ngram-mod,draft-mtp --spec-draft-n-max 7 --spec-draft-p-min 0.3 --backend-sampling"
if [ "$HIP_OK" = 1 ]; then
  run hip-plain hip ""
  run hip-mtp3 hip "" $MTP3
  run hip-mtp7 hip "" $MTP7
  run hip-best hip "LLAMA_RS_REPLAY=1" $BEST
fi
if [ "$VK_OK" = 1 ]; then
  phase round-rows-test
  "$W/b-vk/bin/test-round-rows" > "$OUT/test-round-rows-off.txt" 2>&1; echo "exit $?" >> "$OUT/test-round-rows-off.txt"
  GGML_VK_EXACT_ROUNDS=1 "$W/b-vk/bin/test-round-rows" --exact > "$OUT/test-round-rows-exact.txt" 2>&1; echo "exit $?" >> "$OUT/test-round-rows-exact.txt"
  run vk-plain vk ""
  run vk-plain-exact vk "GGML_VK_EXACT_ROUNDS=1"
  run vk-mtp3 vk "" $MTP3
  run vk-mtp3-exact vk "GGML_VK_EXACT_ROUNDS=1" $MTP3
  run vk-mtp7 vk "" $MTP7
  run vk-mtp7-rows16 vk "GGML_VK_ROUND_ROWS=16" $MTP7
  run vk-mtp7-exact vk "GGML_VK_EXACT_ROUNDS=1" $MTP7
  run vk-best vk "LLAMA_RS_REPLAY=1" $BEST
fi
kill $SMI 2>/dev/null
python3 -I "$KIT/summarize.py" "$OUT" > "$OUT/summary.txt" 2>&1
cat "$OUT/summary.txt"
echo "done $(date -u +%FT%TZ)"
