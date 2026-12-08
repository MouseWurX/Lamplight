#!/usr/bin/env bash
# Lamplight NVIDIA Vulkan bench, runs ON an NVIDIA pod (CUDA devel image, NVIDIA_DRIVER_CAPABILITIES=all so the
# driver's Vulkan ICD is mounted). Same tests as npc: Qwen3.8-27B UD-IQ3_XXS + MTP Q4_0, prompts a/b/c
# (code / explain / summary), ctx 4096, greedy, 512 tokens; plain and MTP drafting through Vulkan, every drafted
# answer compared word for word with plain. Also test-round-rows on the card, MUL_MAT speed at 1..16 rows, and one
# per-op profile of an exact n7 round (GGML_VK_PERF_LOGGER).
# RUNS_LIST (optional): space-separated run names to do, default all. LAMPLIGHT_REF: branch to build.
set -uo pipefail
OUT="${OUT:-/workspace/vk-out}"; W=/workspace/vk; KIT="${KIT:-/workspace/kit}"; mkdir -p "$OUT" "$W"
LAMPLIGHT_REF="${LAMPLIGHT_REF:-claude/project-thread-cgpvjv}"
HF=https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main
MODEL_URL="${MODEL_URL:-$HF/Qwen3.8-27B-UD-IQ3_XXS.gguf}"; MTP_URL="${MTP_URL:-$HF/MTP/mtp-Qwen3.8-27B-Q4_0.gguf}"
exec > >(tee -a "$OUT/run.log") 2>&1
echo "start $(date -u +%FT%TZ)"
SP=""; SMI=""
cleanup() { [ -n "$SP" ] && kill "$SP" 2>/dev/null; [ -n "$SMI" ] && kill "$SMI" 2>/dev/null; pkill -f llama-server 2>/dev/null; pkill -f test-backend-ops 2>/dev/null; echo "cleanup done $(date -u +%FT%TZ)"; }
trap cleanup EXIT INT TERM
phase() { echo "$1 $(date -u +%T)" >> "$OUT/STATUS"; echo "== phase $1"; }

phase setup
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq > "$OUT/apt.log" 2>&1
apt-get install -y -qq git curl cmake ninja-build python3 xz-utils libxcb1 libx11-6 libxext6 libegl1 libgl1 libvulkan1 libvulkan-dev vulkan-tools > /dev/null 2>>"$OUT/apt.log"
# LunarG SDK (glslc with coopmat2 support, as npc's Vulkan SDK 1.4.363)
if [ ! -d "$W/sdk" ]; then
  curl -fsSL --retry 4 -o "$W/sdk.tar.xz" https://sdk.lunarg.com/sdk/download/latest/linux/vulkan_sdk.tar.xz &&
  mkdir -p "$W/sdk" && tar -xf "$W/sdk.tar.xz" -C "$W/sdk" && rm -f "$W/sdk.tar.xz" || echo "SDK download failed"
fi
SDKDIR=$(ls -d "$W"/sdk/*/x86_64 2>/dev/null | head -1); echo "sdk=$SDKDIR"
export VULKAN_SDK="$SDKDIR" PATH="$SDKDIR/bin:$PATH" LD_LIBRARY_PATH="$SDKDIR/lib:${LD_LIBRARY_PATH:-}"
# the NVIDIA Vulkan ICD: the container toolkit mounts libGLX_nvidia with graphics capability; if no json came with it,
# write one in /workspace (the icd.d folders can be read-only mounts) and point the loader at it
if ! ls /usr/share/vulkan/icd.d/nvidia_icd.json /etc/vulkan/icd.d/nvidia_icd.json > /dev/null 2>&1; then
  LIB=$(ldconfig -p | grep -o '/[^ ]*libGLX_nvidia.so.0' | head -1)
  [ -z "$LIB" ] && LIB=$(ls /usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.* 2>/dev/null | head -1)
  if [ -n "$LIB" ]; then
    printf '{"file_format_version":"1.0.1","ICD":{"library_path":"%s","api_version":"1.4.0"}}\n' "$LIB" > "$W/nvidia_icd.json"
    export VK_ICD_FILENAMES="$W/nvidia_icd.json"
  else echo "no libGLX_nvidia in the container: start the pod with NVIDIA_DRIVER_CAPABILITIES=all"; fi
fi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > "$OUT/gpu.txt" 2>&1
vulkaninfo --summary > "$OUT/vulkaninfo.txt" 2>&1
HAVE_VK=0; grep -q 'PHYSICAL_DEVICE_TYPE_DISCRETE_GPU' "$OUT/vulkaninfo.txt" && HAVE_VK=1
echo "vulkan nvidia device: $HAVE_VK" | tee -a "$OUT/gpu.txt"; cat "$OUT/gpu.txt"
( while :; do nvidia-smi --query-gpu=utilization.gpu,power.draw,memory.used --format=csv,noheader 2>/dev/null | sed "s/^/$(date +%T),/"; sleep 2; done ) > "$OUT/smi.csv" &
SMI=$!

phase building
[ -d "$W/src" ] || git clone -q --depth 1 --branch "$LAMPLIGHT_REF" https://github.com/MouseWurX/Lamplight "$W/src"
( cd "$W/src" && git rev-parse --short HEAD > "$OUT/lamplight-commit.txt" )
build_vk() {
  VKLIB=$(ls "$SDKDIR"/lib/libvulkan.so 2>/dev/null || ls /usr/lib/x86_64-linux-gnu/libvulkan.so 2>/dev/null || ls /usr/lib/x86_64-linux-gnu/libvulkan.so.1 2>/dev/null | head -1)
  cmake -S "$W/src" -B "$W/b-vk" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON ${VKLIB:+-DVulkan_LIBRARY=$VKLIB} -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF \
    -DLLAMA_BUILD_TESTS=ON > "$OUT/cmake-vk.log" 2>&1 &&
  cmake --build "$W/b-vk" -j"$(nproc)" --target llama-server test-round-rows test-backend-ops llama-round-diff > "$OUT/build-vk.log" 2>&1
}
build_vk & bv=$!
M="$W/model.gguf"; D="$W/mtp.gguf"
[ -s "$M" ] || curl -fL --retry 4 -s -o "$M" "$MODEL_URL" || echo "model download failed"
[ -s "$D" ] || curl -fL --retry 4 -s -o "$D" "$MTP_URL" || echo "mtp download failed"
sha256sum "$M" "$D" > "$OUT/model-sha256.txt" 2>&1  # same file across runs? (plain's words changed between runs 5 and 6b)
ls -l "$M" "$D"
VK_OK=0; wait $bv && VK_OK=1 || { echo "Vulkan build failed"; tail -30 "$OUT/build-vk.log"; }
grep -i "coopmat\|cooperative" "$OUT/cmake-vk.log" | head -5 >> "$OUT/builds.txt"
echo "vk_ok=$VK_OK" | tee -a "$OUT/builds.txt"
phase builds-done
[ "$VK_OK" = 1 ] && [ "$HAVE_VK" = 1 ] || { echo "nothing to run"; exit 1; }
B="$W/b-vk/bin"

want() { [ -z "${RUNS_LIST:-}" ] && return 0; case " $RUNS_LIST " in *" $1 "*) return 0;; esac; return 1; }
run() { # name env args...
  local name=$1 envs=$2; shift 2
  want "$name" || return 0
  phase "run-$name"
  echo "env: $envs" > "$OUT/$name.meta.txt"; echo "args: $*" >> "$OUT/$name.meta.txt"
  env $envs "$B/llama-server" -m "$M" -ngl 99 -fa on --host 127.0.0.1 --port 8094 --no-webui -c 4096 -np 1 -dev Vulkan0 "$@" \
    > "$OUT/$name.out.txt" 2> "$OUT/$name.err.txt" < /dev/null &
  SP=$!
  local ok=0; for i in $(seq 1 300); do curl -fs localhost:8094/health > /dev/null && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 1.5; done
  if [ $ok = 1 ]; then env ${CLIENT_ENV:-} timeout 1200 python3 -I "$KIT/client.py" "$name" 8094 "$OUT/$name.json" "$KIT/readme-excerpt.txt" > "$OUT/$name.client.txt" 2>&1 || echo "$name client failed"
  else echo "$name server did not start"; tail -5 "$OUT/$name.err.txt"; fi
  kill $SP 2>/dev/null; wait $SP 2>/dev/null; SP=""; sleep 2
}

X="GGML_VK_EXACT_ROUNDS=1"
MTP() { echo "-md $D --spec-type draft-mtp --spec-draft-n-max $1 --spec-draft-p-min 0.3"; }
summ() { python3 -I "$KIT/summarize.py" "$OUT" > "$OUT/summary.txt" 2>&1; }   # after every row, so a stop keeps it
# Lamplight 0301: does a round on the real model differ from its tokens one at a time? (logits, every node, rollback)
if want round-diff; then
  printf '%s\n\nSummarize this in 10 bullet points.' "$(cat "$KIT/readme-excerpt.txt")" > "$W/rd-prompt.txt"
  for cp in 0 1; do
    phase "round-diff-capture$cp"
    GGML_VK_EXACT_ROUNDS=1 RD_CAPTURE=$cp RD_GEN=120 timeout 900 "$B/llama-round-diff" -m "$M" -f "$W/rd-prompt.txt" -ngl 99 -fa on -c 4096 -dev Vulkan0 \
      > "$OUT/round-diff-capture$cp.txt" 2> "$OUT/round-diff-capture$cp.err.txt"; echo "exit $?" >> "$OUT/round-diff-capture$cp.txt"
  done
  summ
fi
# the deciding rows first: same words as plain, and n7 speed with and without 0295
run vk-plain-exact "$X"; summ
# plain without the exact key and exact without graph fusion: which one matches which (run 7 words question)
run vk-plain "" ; summ
run vk-plain-exact-nofuse "$X GGML_VK_DISABLE_FUSION=1"; summ
run vk-mtp7-exact "$X" $(MTP 7); summ
run vk-mtp7-exact-w4 "$X GGML_VK_WIDE_ROWS=4" $(MTP 7); summ
run vk-mtp7-exact-w2 "$X GGML_VK_WIDE_ROWS=2" $(MTP 7); summ
run vk-mtp7-exact-w8 "$X GGML_VK_WIDE_ROWS=8" $(MTP 7); summ
run vk-mtp3-exact "$X" $(MTP 3); summ
CLIENT_ENV="KEYS=c RUNS=1" run vk-mtp3-exact-trace "$X GGML_VK_EXACT_TRACE=1" $(MTP 3); summ  # which matmuls run another path in a round
run vk-mtp3-exact-w4 "$X GGML_VK_WIDE_ROWS=4" $(MTP 3); summ
run vk-mtp5-exact-w4 "$X GGML_VK_WIDE_ROWS=4" $(MTP 5); summ
run vk-mtp7 "" $(MTP 7); summ
# kernel checks after (each writes its own file and a STATUS line when it ends)
if want round-rows; then
  for wr in 1 4; do
    phase "round-rows-w$wr"
    GGML_VK_WIDE_ROWS=$wr timeout 1200 "$B/test-round-rows" Vulkan0 --exact > "$OUT/test-round-rows-exact-w$wr.txt" 2>&1; echo "exit $?" >> "$OUT/test-round-rows-exact-w$wr.txt"
  done
fi
if want mm-perf; then
  F='type_a=(iq3_xxs|iq2_xxs|iq2_s|q4_K),.*n=(1|8),k='
  for wr in 1 4; do
    phase "mm-perf-w$wr"
    GGML_VK_EXACT_ROUNDS=1 GGML_VK_WIDE_ROWS=$wr timeout 900 "$B/test-backend-ops" perf -o MUL_MAT -b Vulkan0 -p "$F" > "$OUT/mm-perf-exact-w$wr.txt" 2>&1
  done
fi
# extra runs a later kit revision adds (extra-runs.txt: lines "name|env|args", $D = the MTP file)
if [ -s "$KIT/extra-runs.txt" ]; then
  while IFS='|' read -r n e a; do [ -z "$n" ] && continue; a=${a//\$D/$D}; run "$n" "$e" $a; done < "$KIT/extra-runs.txt"
fi
if want profile; then
  phase profile
  CLIENT_ENV="KEYS=a RUNS=1" run vk-mtp7-exact-w4-prof "$X GGML_VK_WIDE_ROWS=4 GGML_VK_PERF_LOGGER=1" $(MTP 7)
  CLIENT_ENV="KEYS=a RUNS=1" run vk-plain-exact-prof "$X GGML_VK_PERF_LOGGER=1"
fi
kill $SMI 2>/dev/null; SMI=""
python3 -I "$KIT/summarize.py" "$OUT" > "$OUT/summary.txt" 2>&1
cat "$OUT/summary.txt"
echo "done $(date -u +%FT%TZ)"
