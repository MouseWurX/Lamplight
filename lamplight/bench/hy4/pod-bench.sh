#!/usr/bin/env bash
# Lamplight 0491 hy4-bench: Tencent's Hy4.1 flash (a ready-made GGUF, default IQ2_M, 91.9 GB in two files) on one rented
# card, Lamplight's CUDA and Vulkan next to newer llama.cpp on the same card, the card held to 16 GB (vram-hold) like the owner's
# desktop. Runs under the stand-in (0291): "Standin: go", "Standin-Runs: kit:hy4", "Standin-Disk: 180" (the pod's usual 90 GB
# can't hold the model). Rows (H4_ROWS or names after kit:hy4), most important first; the cost cap stops the rest:
#   tc  CUDA: test-backend-ops LIGHTNING_INDEXER + TOP_K_MASK, test-llama-archs hy_v4_flash     tv  the same on Vulkan
#   kc  CUDA: next-word odds against llama.cpp on the same card (2 pieces of 3072 words)        kv  Vulkan's
#   g1  CUDA: GUPPI, nothing hand-set: write speed on prompts a b c and a 16K read (d)          v1  Vulkan's
#   gp  g1 + the word table read ahead (0344)                                                   vp  v1 + the same
#   u1  newer llama.cpp with its own expert cache (--moe-cache-fit)                             pc  CUDA: a picture, against llama.cpp
#   d7  g1 + the brain's own guesser DFly 2.1 (0492), 7 guesses a round      d3  3 guesses      dq  7, cut under a confidence of 0.5
#   dv  v1 + the guesser, 7 guesses. Its file (Q8_0) is made on the pod from the one original file that holds it (1.7 GB)
#   gc  g1 with the missed experts worked out on the processor instead of sent up (cpu share 1, the doorbell 0042)
#   go  g1 with LLAMA_GUPPI_CUDA_OWN_STEP_ARCHS=all (0422; g1 has it by itself since 0509)    gb  g1 with borrowed reading again
#   ks  llama.cpp next to itself with only the reading step changed (512, 256): this brain's own rounding on this card;
#       run it before kc and kv, which then pass within 1.5 times of it (0510)
#   n1  g1 with one chat slot, as u1 runs     s5  g1 reading in steps of 512: what a bigger expert cache gives to writing
#   sl  g1 with the reading memory lent to the expert cache while writing (0511)     vl  v1 with the same
#   g0  g1 without that lending, which GUPPI turns on by itself since 0514 (0521)     v0  v1 without it
#   v2  v1 leaving only 512 MiB for the Vulkan driver's share (0392 found that share on Windows)
#   vi  v2 without in-place long reads     vg  v2 without the lookup in the graph: which of them hangs the card in v2's
#       start-up read (run 4, a bigger expert cache than v1's) (0512)
#   ga  g1 with the missing experts copied next to the kernels (0533)     vf  v1 without that, which GUPPI turns on since 0535
#   l3 l5 l8  g1 with the look-ahead (0539): up to 3, 5 or 8 of the next layer's likely experts go up while a layer computes
#   ld  l5 with guesses two layers ahead as well     lv  v1 with the look-ahead, up to 5     pl  the profile of l5
#   pg pa pu  what the card does for each word of g1, ga and u1: a short reply under NVIDIA's nsys (kernels.py) (0538).
#       The tracer slows the writing, so their tok/s stay out of the speed table
# HY4_QUANT=Q4_K_M (133.5 GB: Standin-Disk: 220, H4_NEED_GIB=110) is the file Strata's published numbers use.
set -uo pipefail
code_dir() { if [ -f "$1/llama.cpp/CMakeLists.txt" ]; then echo "$1/llama.cpp"; else echo "$1"; fi; }  # Lamplight 0452: llama.cpp's files live in llama.cpp/
OUT="${OUT:-/workspace/out}"; W="${W:-/workspace/w}"; KIT="${KIT:-/workspace/kit}"; HERE="$(cd "$(dirname "$0")" && pwd)"
# the stand-in brings pod-bench.sh and summarize.py only
[ -s "$HERE/kernels.py" ] || curl -fsSL --retry 4 "https://raw.githubusercontent.com/${REPO:-MouseWurX/Lamplight}/${LAMPLIGHT_REF:-lamplight}/lamplight/bench/hy4/kernels.py" -o "$HERE/kernels.py"
mkdir -p "$OUT" "$W"
REPO="${REPO:-MouseWurX/Lamplight}"; FREE_MIB="${STANDIN_FREE_MIB:-15360}"
HY4_QUANT="${HY4_QUANT:-IQ2_M}"
HF="${HY4_HF:-https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF/resolve/0ae931e3a7aa20fc261a473268574b54d087a0fb}"
UP_REF="${UP_REF:-3eb48dc7ea7bfedc76724ce88c37ac02825f268d}"   # the whole id: GitHub gives no commit for a short one
ASKED=$(printf '%s\n' ${RUNS_LIST:-} | grep -v '^kit:' | tr '\n' ' ')
H4_ROWS="${H4_ROWS:-${ASKED:-tc ks kc g1 sl u1 n1 d7 dq gp pc tv kv gc v1 vl dv vp d3 s5 v2 gb}}"
echo "hy4 kit start $(date -u +%FT%TZ)"
PIDS=(); SP=""
cleanup() { [ -n "$SP" ] && kill "$SP" 2>/dev/null; for p in "${PIDS[@]:-}"; do [ -n "$p" ] && kill "$p" 2>/dev/null; done
  pkill -f llama-server 2>/dev/null; echo "cleanup done $(date -u +%FT%TZ)"; }
trap 'cleanup; python3 -I "$HERE/summarize.py" "$OUT" > "$OUT/summary.txt" 2>&1; [ -s "$OUT/summary.json" ] || echo "{\"kit\": \"hy4\"}" > "$OUT/summary.json"' EXIT
trap "exit 1" INT TERM
phase() { echo "$1 $(date -u +%T)" >> "$OUT/STATUS"; echo "== phase $1"; }
live() { PARTIAL=1 python3 -I "$HERE/summarize.py" "$OUT" > "$OUT/summary.part" 2>&1 && mv "$OUT/summary.part" "$OUT/summary.txt"; }

phase h4-setup
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq > "$OUT/apt.log" 2>&1
apt-get install -y -qq curl unzip python3 python3-numpy python3-yaml git cmake ninja-build xz-utils libgomp1 libvulkan1 libvulkan-dev vulkan-tools \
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


# the pod's memory and disk, before anything costs time: GUPPI pins the experts (about 50 GB in IQ2_M) in RAM
RAMK=$(awk '/MemTotal/ {print $2}' /proc/meminfo)
CGL=$(cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null)
case "$CGL" in ""|max|*[!0-9]*) ;; *) [ $((CGL / 1024)) -lt "$RAMK" ] && RAMK=$((CGL / 1024));; esac
RAMG=$(( RAMK / 1024 / 1024 )); NEEDG=${H4_NEED_GIB:-72}; NEEDD=${H4_NEED_DISK_GB:-125}
DISKG=$(( $(df -Pk "$W" | awk 'NR==2 {print $4}') / 1000 / 1000 ))
echo "container memory: $RAMG GiB (needs $NEEDG), free disk: $DISKG GB (needs $NEEDD)" | tee -a "$OUT/gpu.txt"
phase "h4-ram-${RAMG}g-disk-${DISKG}g"
if [ "$RAMG" -lt "$NEEDG" ] || [ "$DISKG" -lt "$NEEDD" ]; then
  echo "the pod has $RAMG GiB of memory and $DISKG GB of free disk; the rows need $NEEDG GiB and $NEEDD GB: stopped before the build" > "$OUT/too-small.txt"
  phase h4-too-small; cat "$OUT/too-small.txt"; exit 0
fi

# the model first (the longest wait), alongside the builds
N="Hy4.1-flash-$HY4_QUANT"; M="$W/$N-00001-of-00002.gguf"; MM="$W/mmproj.gguf"
dl() { [ -s "$2" ] && return 0; curl -fL --retry 5 -C - -s -o "$2.part" "$1" && mv "$2.part" "$2" || echo "download failed: $1"; }
# the files must be there before the build costs money: on Dec 25 their owner replaced the repo's history and the pinned commit was gone
here() { curl -sfIL --retry 3 -m 60 -o /dev/null "$1"; }
if ! here "$HF/$N-00001-of-00002.gguf"; then
  HF="${HF%/resolve/*}/resolve/main"; echo "the pinned commit is gone, taking the newest: $(curl -sIL --retry 3 --retry-all-errors -m 60 "$HF/README.md" | tr -d '\r' | awk 'tolower($1)=="x-repo-commit:" {print $2; exit}')" | tee "$OUT/model-moved.txt"
fi
for f in "$N-00001-of-00002.gguf" "$N-00002-of-00002.gguf"; do
  here "$HF/$f" || { echo "the brain's file $f is not at $HF: stopped before the build" > "$OUT/too-small.txt"; phase h4-no-model; cat "$OUT/too-small.txt"; exit 0; }
done
( dl "$HF/$N-00001-of-00002.gguf" "$M"; echo "part 1 done $(date -u +%T)" ) > "$OUT/download.log" 2>&1 & d1=$!
( dl "$HF/$N-00002-of-00002.gguf" "$W/$N-00002-of-00002.gguf"; echo "part 2 (the word table) done $(date -u +%T)" ) >> "$OUT/download.log" 2>&1 & d2=$!
( dl "$HF/mmproj-Hy4.1-flash-Q8_0.gguf" "$MM"; echo "mmproj done $(date -u +%T)" ) >> "$OUT/download.log" 2>&1 & d3=$!

# the guesser: the last of the original's 132 files holds its layers and nothing else
DF="$W/dfly-q8.gguf"; DHF="${HY4_DFLY_HF:-https://huggingface.co/tencent/Hy4.1-flash/resolve/e08355106a4203e212bc512c809912a28d2509ff}"; d4=""
case " $H4_ROWS " in *" d"[37qv]" "*)
  ( mkdir -p "$W/dfly" && for f in config.json tokenizer.json tokenizer_config.json generation_config.json chat_template.jinja model-00132-of-00132.safetensors; do dl "$DHF/$f" "$W/dfly/$f"; done
    apt-get install -y -qq python3-venv > /dev/null 2>>"$OUT/apt.log"
    python3 -m venv "$W/py" && "$W/py/bin/pip" -q install torch --index-url https://download.pytorch.org/whl/cpu && "$W/py/bin/pip" -q install numpy safetensors transformers==5.27.1 sentencepiece pyyaml
    for i in $(seq 1 120); do [ -s "$OUT/lamplight-commit.txt" ] && break; sleep 5; done
    cd "$(code_dir "$W/lamp")" && "$W/py/bin/python" convert_hf_to_gguf.py "$W/dfly" --dfly --outtype q8_0 --outfile "$DF"
    echo "guesser done $(date -u +%T)" ) > "$OUT/dfly-convert.log" 2>&1 & d4=$! ;;
esac

phase h4-building
CARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d " .")
case "$CARCH" in ""|*[!0-9]*) CARCH=120;; esac
# three builds at once: split the cores, and ~3 GB of memory per compiler (a pod out of memory restarts, Dec 8)
MEMK=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
CG=$(cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null)
case "$CG" in ""|max|*[!0-9]*) ;; *) [ $((CG / 1024)) -lt "$MEMK" ] && MEMK=$((CG / 1024));; esac
J=$(( $(nproc) / 3 )); JM=$(( MEMK / 1024 / 1024 / 3 / 3 )); [ "$JM" -lt "$J" ] && J=$JM; [ "$J" -lt 2 ] && J=2
echo "build jobs: $J each (cores $(nproc), memory $MEMK KiB, card arch $CARCH)" | tee -a "$OUT/gpu.txt"
fetch() { # repo ref dir
  mkdir -p "$3" && git -C "$3" init -q && git -C "$3" fetch -q --depth 1 "https://github.com/$1" "$2" && git -C "$3" checkout -q FETCH_HEAD; }
COMMON="-G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF"
FAQ="q8_0-q8_0;f16-f16"   # the flash-attention kernels the rows use: a shorter build
( fetch "$REPO" "${LAMPLIGHT_REF:?}" "$W/lamp" && git -C "$W/lamp" rev-parse --short HEAD > "$OUT/lamplight-commit.txt" &&
  cmake -S "$(code_dir "$W/lamp")" -B "$W/b-cu" $COMMON -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$CARCH > "$OUT/cmake-cu.log" 2>&1 &&
  cmake --build "$W/b-cu" -j$J --target llama-server llama-perplexity test-backend-ops test-llama-archs > "$OUT/build-cu.log" 2>&1 &&
  nvcc -O2 -o "$W/vram-hold" "$KIT/vram-hold.cu" >> "$OUT/build-cu.log" 2>&1 ) & bl=$!
( fetch ggml-org/llama.cpp "$UP_REF" "$W/up" && git -C "$W/up" rev-parse --short HEAD > "$OUT/upstream-commit.txt" &&
  cmake -S "$W/up" -B "$W/b-up" $COMMON -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$CARCH "-DGGML_CUDA_FA_QUANTS=$FAQ" > "$OUT/cmake-up.log" 2>&1 &&
  cmake --build "$W/b-up" -j$J --target llama-server llama-perplexity > "$OUT/build-up.log" 2>&1 ) & bu=$!
bv=""
if [ "$HAVE_VK" = 1 ]; then
  ( for i in $(seq 1 120); do [ -f "$(code_dir "$W/lamp")/CMakeLists.txt" ] && break; sleep 5; done; sleep 5
    mkdir -p "$W/vksdk" && curl -fsSL --retry 4 https://sdk.lunarg.com/sdk/download/latest/linux/vulkan_sdk.tar.xz | tar -xJ -C "$W/vksdk"
    SDK=$(ls -d "$W"/vksdk/*/x86_64 | head -1); export VULKAN_SDK="$SDK" PATH="$SDK/bin:$PATH"
    cmake -S "$(code_dir "$W/lamp")" -B "$W/b-vk" $COMMON -DGGML_VULKAN=ON -DVulkan_LIBRARY=/usr/lib/x86_64-linux-gnu/libvulkan.so > "$OUT/cmake-vk.log" 2>&1 &&
    cmake --build "$W/b-vk" -j$J --target llama-server llama-perplexity test-backend-ops test-llama-archs > "$OUT/build-vk.log" 2>&1 ) & bv=$!
fi
wait $bl || { echo "Lamplight CUDA build failed"; tail -20 "$OUT/build-cu.log" "$OUT/cmake-cu.log"; }
wait $bu || { echo "upstream build failed"; tail -20 "$OUT/build-up.log" "$OUT/cmake-up.log"; }
[ -n "$bv" ] && { wait $bv || { echo "Vulkan build failed"; tail -20 "$OUT/build-vk.log"; }; }
phase h4-built
wait $d1 $d2 $d3 $d4; ls -l "$W"/*.gguf; cat "$OUT/download.log"
live
# hold the card to the owner's free memory (16 GB card)
if [ -x "$W/vram-hold" ]; then "$W/vram-hold" "$FREE_MIB" > "$OUT/hold.txt" 2>&1 & PIDS+=($!)
  for i in $(seq 1 60); do [ -s "$OUT/hold.txt" ] && break; sleep 1; done
else echo "no vram-hold: card NOT held to 16 GB" > "$OUT/hold.txt"; fi
cat "$OUT/hold.txt"
( while :; do nvidia-smi --query-gpu=utilization.gpu,power.draw,memory.used --format=csv,noheader 2>/dev/null | sed "s/^/$(date +%T),/"; sleep 2; done ) > "$OUT/smi.csv" & PIDS+=($!)
phase h4-ready

PORT=8094
run() { # name bindir env args...
  local name=$1 bin=$2 envs=$3; shift 3
  [ -x "$bin/llama-server" ] || { echo "$name: no server build" | tee "$OUT/$name.fail.txt"; return 0; }
  [ -s "$M" ] || { echo "$name: no model" | tee "$OUT/$name.fail.txt"; return 0; }
  phase "run-$name"; printf 'env: %s\nargs: %s\n' "$envs" "$*" > "$OUT/$name.meta.txt"
  local t0; t0=$(date +%s)
  env $envs "$bin/llama-server" -m "$M" --host 127.0.0.1 --port $PORT --no-webui "$@" > "$OUT/$name.out.txt" 2> "$OUT/$name.err.txt" < /dev/null &
  SP=$!
  local ok=0; for i in $(seq 1 600); do curl -fs localhost:$PORT/health > /dev/null && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 1.5; done
  echo "load_s $(( $(date +%s) - t0 ))" >> "$OUT/$name.meta.txt"
  if [ $ok = 1 ]; then
    { nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader; grep MemAvailable /proc/meminfo; } > "$OUT/$name.mem.txt" 2>&1
    curl -fs -X POST localhost:$PORT/context -H 'content-type: application/json' -d '{"guppi":true}' > "$OUT/$name.guppi.json" 2>/dev/null
    KEYS="${KEYS:-abcd}" timeout 1500 python3 -I "$KIT/client.py" "$name" $PORT "$OUT/$name.json" "$KIT/readme-excerpt.txt" > "$OUT/$name.client.txt" 2>&1 || echo "$name client failed"
  else echo "$name server did not start"; tail -8 "$OUT/$name.err.txt"; echo "no-start" > "$OUT/$name.fail.txt"; fi
  kill $SP 2>/dev/null; wait $SP 2>/dev/null; SP=""; sleep 2
  grep -iE "guppi|routed ahead|moe.cache|expert|NOT USED|error|fail|draft" "$OUT/$name.err.txt" | grep -v "log_server_r" | head -100 > "$OUT/$name.notes.txt"
  live
}
U1_ARGS="-ngl all -fit off -fa on -ctk q8_0 -ctv q8_0 -c 32768 -b 2048 -ub 2048 -np 1 -t 8 -tb 8 --cache-ram 0 --no-warmup -cmoe -lm none --moe-cache-fit -fitt 1638 -lv 4"
nsys_get() { # nsys comes from the CUDA image's own package list
  command -v nsys > /dev/null && return 0
  local n cv; cv=$(nvcc --version | grep -o 'release [0-9]*[.][0-9]*' | awk '{print $2}' | tr . -)
  apt-get install -y -qq "cuda-nsight-systems-$cv" > "$OUT/nsys-install.log" 2>&1 || apt-get install -y -qq nsight-systems-cli >> "$OUT/nsys-install.log" 2>&1
  n=$(find /opt/nvidia /usr/local/cuda* -name nsys -perm -u+x ! -type d 2>/dev/null | head -1); [ -n "$n" ] && export PATH="$(dirname "$n"):$PATH"
  command -v nsys > /dev/null
}
prof() { # name bin env args...: one short reply under nsys
  local name=$1 bin=$2 envs=$3 f=""; shift 3
  [ -x "$bin/llama-server" ] && [ -s "$M" ] || { echo "no server build or no model" > "$OUT/$name.fail.txt"; return 0; }
  nsys_get || { echo "no nsys: $(tail -1 "$OUT/nsys-install.log")" > "$OUT/$name.fail.txt"; return 0; }
  phase "run-$name"; printf 'env: %s\nargs: %s\nnsys: %s\n' "$envs" "$*" "$(nsys --version)" > "$OUT/$name.meta.txt"
  nsys profile --help 2>&1 | grep -q cuda-graph-trace && f="--cuda-graph-trace=node"
  env $envs nsys profile -o "$W/$name" --force-overwrite=true -t cuda --sample=none --cpuctxsw=none --stats=false --export=none $f \
    "$bin/llama-server" -m "$M" --host 127.0.0.1 --port $PORT --no-webui "$@" > "$OUT/$name.out.txt" 2> "$OUT/$name.err.txt" < /dev/null &
  SP=$!
  local ok=0; for i in $(seq 1 400); do curl -fs localhost:$PORT/health > /dev/null && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 1.5; done
  if [ $ok = 1 ]; then KEYS=b MAXTOK=128 timeout 300 python3 -I "$KIT/client.py" "$name" $PORT "$OUT/$name.json" "$KIT/readme-excerpt.txt" > "$OUT/$name.client.txt" 2>&1 || echo "$name client failed"
  else echo "$name server did not start"; tail -8 "$OUT/$name.err.txt"; echo "no-start" > "$OUT/$name.fail.txt"; fi
  pkill -INT -f "$bin/llama-server -m" # the server ends, then nsys writes its file
  for i in $(seq 1 120); do kill -0 $SP 2>/dev/null || break; sleep 1; done
  kill -0 $SP 2>/dev/null && { pkill -KILL -x llama-server; sleep 60; kill $SP 2>/dev/null; }
  wait $SP 2>/dev/null; SP=""
  if [ -s "$W/$name.nsys-rep" ] && [ -s "$OUT/$name.json" ]; then
    timeout 300 nsys export --type=sqlite --force-overwrite=true -o "$W/$name.sqlite" "$W/$name.nsys-rep" > "$OUT/$name.export.log" 2>&1
    timeout 300 python3 -I "$HERE/kernels.py" "$W/$name.sqlite" "$OUT/$name.json" "$OUT/$name" > "$OUT/$name.log" 2>&1; echo "exit $?" >> "$OUT/$name.meta.txt"
    # the whole trace too when it is small: what kernels.py leaves out can't be measured again without another card
    [ "$(stat -c %s "$W/$name.nsys-rep")" -lt 12000000 ] && cp "$W/$name.nsys-rep" "$OUT/"
    rm -f "$W/$name.sqlite"
  else echo "no trace" > "$OUT/$name.fail.txt"; fi
  live
}
step() { # name timeout_s command...
  local name=$1 to=$2; shift 2; phase "run-$name"; echo "cmd: $*" > "$OUT/$name.meta.txt"
  timeout "$to" "$@" > "$OUT/$name.log" 2>&1; echo "exit $?" >> "$OUT/$name.meta.txt"; live
}
guess() { # name bin guesses more-flags...: GUPPI with the brain's own guesser
  local name=$1 bin=$2 n=$3; shift 3
  [ -s "$DF" ] || { echo "no guesser file: $(tail -1 "$OUT/dfly-convert.log")" > "$OUT/$name.fail.txt"; return 0; }
  run "$name" "$bin" "LLAMA_GUPPI=1" -lv 4 -md "$DF" --spec-type draft-dfly --spec-draft-n-max "$n" "$@"
}
LC="$W/b-cu/bin"; LV="$W/b-vk/bin"; UC="$W/b-up/bin"; CK="$W/lamp/lamplight/tests/hy4-flash.py"
check() { # name bin steps: the engine test next to llama.cpp on CUDA, both with the experts in RAM
  step "$1" 1800 env PYTHONUNBUFFERED=1 HY4_STEPS="$3" HY4_CHUNKS=2 HY4_MMPROJ="$MM" HY4_REF_ARGS="-ngl 99 -cmoe --moe-cache-mib 4096" python3 "$CK" "$2" "$M" "$UC" "$W/work" -- -ngl 99 -cmoe --moe-cache-mib 4096
}
kernels() { # name bin device
  step "$1" 900 /bin/bash -c "set -e; '$2/test-backend-ops' -o LIGHTNING_INDEXER -b $3; '$2/test-backend-ops' -o TOP_K_MASK -b $3; '$2/test-llama-archs' -a '^hy_v4_flash\$'"
}
# a stop of the kit's own next to the dispatcher's (which ends the pod at the cost cap): no new row after H4_MAX_MIN minutes
MAXM="${H4_MAX_MIN:-180}"
for r in $H4_ROWS; do
  if [ $((SECONDS / 60)) -ge "$MAXM" ]; then echo "not started: the kit's limit of $MAXM minutes" > "$OUT/$r.fail.txt"; phase "h4-time-up-$r"; continue; fi
  case $r in *v|v*) [ "$HAVE_VK" = 1 ] || { echo "no Vulkan on this pod" > "$OUT/$r.fail.txt"; continue; };; esac; case $r in
  tc) kernels tc "$LC" CUDA0 ;;
  tv) kernels tv "$LV" Vulkan0 ;;
  ks) step ks 1800 env PYTHONUNBUFFERED=1 HY4_STEPS=kld HY4_CONTROL=256 HY4_CHUNKS=2 HY4_REF_ARGS="-ngl 99 -cmoe --moe-cache-mib 4096" python3 "$CK" "$UC" "$M" "$UC" "$W/work" -- -ngl 99 -cmoe --moe-cache-mib 4096 ;;
  kc) check kc "$LC" "kld" ;;
  kv) check kv "$LV" "kld" ;;
  pc) check pc "$LC" "picture" ;;
  g1) run g1 "$LC" "LLAMA_GUPPI=1" -lv 4 ;;
  gp) run gp "$LC" "LLAMA_GUPPI=1 LLAMA_GUPPI_PROMPT_PREFETCH=1" -lv 4 ;;
  go) run go "$LC" "LLAMA_GUPPI=1 LLAMA_GUPPI_CUDA_OWN_STEP_ARCHS=all" -lv 4 ;;
  gb) run gb "$LC" "LLAMA_GUPPI=1 LLAMA_GUPPI_CUDA_BORROW=1" -lv 4 ;;
  n1) run n1 "$LC" "LLAMA_GUPPI=1" -lv 4 -np 1 ;;
  s5) run s5 "$LC" "LLAMA_GUPPI=1" -lv 4 -ub 512 ;;
  sl) run sl "$LC" "LLAMA_GUPPI=1 LLAMA_MOE_CACHE_SCRATCH=1" -lv 4 ;;
  g0) run g0 "$LC" "LLAMA_GUPPI=1 LLAMA_GUPPI_SCRATCH_LEND=0" -lv 4 ;;
  ga) run ga "$LC" "LLAMA_GUPPI=1 GGML_CUDA_MOE_FILL_ASYNC=1" -lv 4 ;;
  vf) run vf "$LV" "LLAMA_GUPPI=1 LLAMA_GUPPI_VK_FILL_ASYNC=0" -lv 4 ;;
  l3) run l3 "$LC" "LLAMA_GUPPI=1 LLAMA_MOE_LOOKAHEAD=3" -lv 4 ;;
  l5) run l5 "$LC" "LLAMA_GUPPI=1 LLAMA_MOE_LOOKAHEAD=5" -lv 4 ;;
  l8) run l8 "$LC" "LLAMA_GUPPI=1 LLAMA_MOE_LOOKAHEAD=8" -lv 4 ;;
  ld) run ld "$LC" "LLAMA_GUPPI=1 LLAMA_MOE_LOOKAHEAD=5 LLAMA_MOE_LOOKAHEAD_DEPTH=1,2" -lv 4 ;;
  lv) run lv "$LV" "LLAMA_GUPPI=1 LLAMA_MOE_LOOKAHEAD=5" -lv 4 ;;
  pl) prof pl "$LC" "LLAMA_GUPPI=1 LLAMA_MOE_LOOKAHEAD=5" -lv 4 ;;
  pg) prof pg "$LC" "LLAMA_GUPPI=1" -lv 4 ;;
  pa) prof pa "$LC" "LLAMA_GUPPI=1 GGML_CUDA_MOE_FILL_ASYNC=1" -lv 4 ;;
  pu) prof pu "$UC" "LLAMA_H4_STOCK=1" $U1_ARGS ;;
  v0) run v0 "$LV" "LLAMA_GUPPI=1 LLAMA_GUPPI_SCRATCH_LEND=0" -lv 4 ;;
  vl) run vl "$LV" "LLAMA_GUPPI=1 LLAMA_MOE_CACHE_SCRATCH=1" -lv 4 ;;
  d7) guess d7 "$LC" 7 ;;
  d3) guess d3 "$LC" 3 ;;
  dq) guess dq "$LC" 7 --spec-draft-p-min 0.5 ;;
  dv) guess dv "$LV" 7 ;;
  gc) run gc "$LC" "LLAMA_GUPPI=1 LLAMA_MOE_DOORBELL=1" -lv 4 --moe-cache-cpu-share 1 -t 12 ;;
  v1) run v1 "$LV" "LLAMA_GUPPI=1" -lv 4 ;;
  v2) run v2 "$LV" "LLAMA_GUPPI=1 LLAMA_GUPPI_VK_PINNED_SPARE_MIB=512" -lv 4 ;;
  vi) run vi "$LV" "LLAMA_GUPPI=1 LLAMA_GUPPI_VK_PINNED_SPARE_MIB=512 LLAMA_MOE_CACHE_READ_IN_PLACE=0" -lv 4 ;;
  vg) run vg "$LV" "LLAMA_GUPPI=1 LLAMA_GUPPI_VK_PINNED_SPARE_MIB=512 LLAMA_GUPPI_IN_GRAPH=0" -lv 4 ;;
  vp) run vp "$LV" "LLAMA_GUPPI=1 LLAMA_GUPPI_PROMPT_PREFETCH=1" -lv 4 ;;
  u1) run u1 "$UC" "LLAMA_H4_STOCK=1" $U1_ARGS ;;
esac; done
phase h4-done
echo "done $(date -u +%FT%TZ)"
