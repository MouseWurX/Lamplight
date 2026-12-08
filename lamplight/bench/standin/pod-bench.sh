#!/usr/bin/env bash
# Lamplight stand-in bench, runs ON a rented NVIDIA pod (see README.md). The pod builds the commit with the flags the
# GitHub workflow (.github/workflows/standin.yml) already proved on that same commit, so a pod never meets a new build failure.
# vram-hold keeps only STANDIN_FREE_MIB of card memory free (the owner's 16 GB card), so GUPPI plans as it would there.
# Rows, on CUDA and on Vulkan:
#   g-plain / g-mtp      GUPPI on (LLAMA_GUPPI=1), Turbo off, no hand-set dials. Prompts a b c + d (a ~16K-token read).
#   cal-plain / cal-mtp  the hand-set flags of the owner's reference runs (ctx 4096), to map pod numbers to the desktop.
# Every MTP row's words are compared with plain's in the same group (summarize.py). Then test-round-rows and
# test-backend-ops on both backends. RUNS_LIST (optional): space-separated row/test names to do, default all.
set -uo pipefail
OUT="${OUT:-/workspace/out}"; W=/workspace/w; KIT="${KIT:-/workspace/kit}"; mkdir -p "$OUT" "$W"
REPO="${REPO:-MouseWurX/Lamplight}"; FREE_MIB="${STANDIN_FREE_MIB:-15360}"
HF=https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main
MODEL_URL="${MODEL_URL:-$HF/Qwen3.8-27B-UD-IQ3_XXS.gguf}"; MTP_URL="${MTP_URL:-$HF/MTP/mtp-Qwen3.8-27B-Q4_0.gguf}"
exec > >(tee -a "$OUT/run.log") 2>&1
echo "start $(date -u +%FT%TZ)"
SP=""; SMI=""; HOLD=""
cleanup() { [ -n "$SP" ] && kill "$SP" 2>/dev/null; [ -n "$SMI" ] && kill "$SMI" 2>/dev/null; [ -n "$HOLD" ] && kill "$HOLD" 2>/dev/null
  pkill -f llama-server 2>/dev/null; pkill -f test-backend-ops 2>/dev/null; pkill -f test-round-rows 2>/dev/null; echo "cleanup done $(date -u +%FT%TZ)"; }
trap cleanup EXIT INT TERM
phase() { echo "$1 $(date -u +%T)" >> "$OUT/STATUS"; echo "== phase $1"; }
# live results: the summary so far, after every row and test (the dispatcher pushes it at each new STATUS line)
live() { PARTIAL=1 python3 -I "$KIT/summarize.py" "$OUT" "$KIT/calibration.json" > "$OUT/summary.part" 2>&1 && mv "$OUT/summary.part" "$OUT/summary.txt"; }
want() { [ -z "${RUNS_LIST:-}" ] && return 0; case " $RUNS_LIST " in *" $1 "*) return 0;; esac; return 1; }

phase setup
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq > "$OUT/apt.log" 2>&1
apt-get install -y -qq curl unzip python3 libgomp1 libvulkan1 vulkan-tools libegl1 libgl1 libglvnd0 libx11-6 libxext6 libxcb1 > /dev/null 2>>"$OUT/apt.log"
# models first: the longest wait
M="$W/model.gguf"; D="$W/mtp.gguf"
dl() { [ -s "$2" ] || curl -fL --retry 4 -s -o "$2" "$1" || { rm -f "$2"; echo "download failed: $1"; }; }
# a RUNS_LIST of only op checks (op=..., perf=..., below) needs no model
NEED_MODEL=1; if [ -n "${RUNS_LIST:-}" ]; then NEED_MODEL=0; for r in $RUNS_LIST; do case "$r" in *=*|tbo-*) ;; *) NEED_MODEL=1;; esac; done; fi
d1=""; d2=""; [ "$NEED_MODEL" = 1 ] && { dl "$MODEL_URL" "$M" & d1=$!; dl "$MTP_URL" "$D" & d2=$!; }
# The builds. The GitHub workflow already built this same commit with these same flags (its free check), so this
# build is known to pass. With ART_CUDA/ART_VK and GH_ART_TOKEN set, the pod takes GitHub's builds instead.
art() { # id dest
  curl -fsSL --retry 4 -H "Authorization: Bearer $GH_ART_TOKEN" -L "https://api.github.com/repos/$REPO/actions/artifacts/$1/zip" -o "$W/a.zip" &&
  mkdir -p "$2" && unzip -oq "$W/a.zip" -d "$2" && rm -f "$W/a.zip" && (cd "$2" && for t in *.tar.gz; do tar xzf "$t"; done)
}
if [ -n "${ART_CUDA:-}" ] && [ -n "${GH_ART_TOKEN:-}" ]; then
  art "$ART_CUDA" "$W/cu" || echo "CUDA build download failed"
  art "$ART_VK" "$W/vk" || echo "Vulkan build download failed"
else
  phase building
  apt-get install -y -qq git cmake ninja-build xz-utils libvulkan-dev > /dev/null 2>>"$OUT/apt.log"
  mkdir -p "$W/src" && git -C "$W/src" init -q && git -C "$W/src" fetch -q --depth 1 "https://github.com/$REPO" "${LAMPLIGHT_REF:?LAMPLIGHT_REF not set}" &&
    git -C "$W/src" checkout -q FETCH_HEAD || echo "checkout of $LAMPLIGHT_REF failed"
  COMMON="-G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF"
  J=$(( $(nproc) / 2 )); [ "$J" -lt 2 ] && J=2
  # two builds at once: keep about 6 GB of the pod's memory (its cgroup limit, not the host's) for each compile job,
  # or the big generated Vulkan shader files get killed (a 5080 pod lost its Vulkan build that way)
  MEMB=$(cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null)
  case "$MEMB" in ''|max|*[!0-9]*) MEMB=$(( $(awk '/MemTotal/{print $2}' /proc/meminfo) * 1024 ));; esac
  JM=$(( MEMB / (12 * 1024 * 1024 * 1024) )); [ "$JM" -lt 1 ] && JM=1; [ "$J" -gt "$JM" ] && J=$JM; [ "$J" -lt 1 ] && J=1
  echo "build jobs $J each (memory $((MEMB / 1073741824)) GB, $(nproc) cores)" >> "$OUT/apt.log"
  # the card's own architecture (an L40S is 89, an RTX 5090 120); 120 if the driver does not say
  CU_ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -dc '0-9'); [ -n "$CU_ARCH" ] || CU_ARCH=120
  echo "cuda arch $CU_ARCH" >> "$OUT/apt.log"
  ( cmake -S "$W/src" -B "$W/b-cu" $COMMON -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$CU_ARCH > "$OUT/cmake-cu.log" 2>&1 &&
    cmake --build "$W/b-cu" -j$J --target llama-server llama-bench test-round-rows test-backend-ops > "$OUT/build-cu.log" 2>&1 &&
    nvcc -O2 -o "$W/b-cu/bin/vram-hold" "$KIT/vram-hold.cu" >> "$OUT/build-cu.log" 2>&1 ) & bc=$!
  ( mkdir -p "$W/vksdk" && curl -fsSL --retry 4 https://sdk.lunarg.com/sdk/download/latest/linux/vulkan_sdk.tar.xz | tar -xJ -C "$W/vksdk"
    SDK=$(ls -d "$W"/vksdk/*/x86_64 | head -1); export VULKAN_SDK="$SDK" PATH="$SDK/bin:$PATH"
    cmake -S "$W/src" -B "$W/b-vk" $COMMON -DGGML_VULKAN=ON -DVulkan_LIBRARY=/usr/lib/x86_64-linux-gnu/libvulkan.so > "$OUT/cmake-vk.log" 2>&1 &&
    cmake --build "$W/b-vk" -j$J --target llama-server llama-bench test-round-rows test-backend-ops > "$OUT/build-vk.log" 2>&1 ) & bv=$!
  # a build killed for memory resumes once on two jobs (ninja keeps what finished)
  wait $bc || cmake --build "$W/b-cu" -j2 --target llama-server llama-bench test-round-rows test-backend-ops >> "$OUT/build-cu.log" 2>&1 ||
    { echo "CUDA build failed"; tail -20 "$OUT/build-cu.log"; }
  [ -x "$W/b-cu/bin/vram-hold" ] || nvcc -O2 -o "$W/b-cu/bin/vram-hold" "$KIT/vram-hold.cu" >> "$OUT/build-cu.log" 2>&1
  wait $bv || cmake --build "$W/b-vk" -j2 --target llama-server llama-bench test-round-rows test-backend-ops >> "$OUT/build-vk.log" 2>&1 ||
    { echo "Vulkan build failed"; tail -20 "$OUT/build-vk.log"; }
  grep -i "coopmat" "$OUT/cmake-vk.log" | head -3
  mkdir -p "$W/cu" "$W/vk"; ln -sfn "$W/b-cu/bin" "$W/cu/bin"; ln -sfn "$W/b-vk/bin" "$W/vk/bin"
  git -C "$W/src" rev-parse --short HEAD | sed 's/^/built on the pod: /' > "$W/cu/commit.txt"
fi
CU="$W/cu/bin"; VK="$W/vk/bin"
cat "$W/cu/commit.txt" "$W/vk/commit.txt" > "$OUT/lamplight-commit.txt" 2>/dev/null
# the NVIDIA Vulkan driver: the container toolkit mounts libGLX_nvidia when NVIDIA_DRIVER_CAPABILITIES=all
if ! ls /usr/share/vulkan/icd.d/nvidia_icd.json /etc/vulkan/icd.d/nvidia_icd.json > /dev/null 2>&1; then
  LIB=$(ldconfig -p | grep -o '/[^ ]*libGLX_nvidia.so.0' | head -1)
  [ -z "$LIB" ] && LIB=$(ls /usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.* 2>/dev/null | head -1)
  if [ -n "$LIB" ]; then
    printf '{"file_format_version":"1.0.1","ICD":{"library_path":"%s","api_version":"1.4.0"}}\n' "$LIB" > "$W/nvidia_icd.json"
    export VK_ICD_FILENAMES="$W/nvidia_icd.json"
  else echo "no libGLX_nvidia: the pod needs NVIDIA_DRIVER_CAPABILITIES=all"; fi
fi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader > "$OUT/gpu.txt" 2>&1
vulkaninfo --summary > "$OUT/vulkaninfo.txt" 2>&1
HAVE_VK=0; grep -q 'PHYSICAL_DEVICE_TYPE_DISCRETE_GPU' "$OUT/vulkaninfo.txt" && HAVE_VK=1
echo "vulkan device: $HAVE_VK" >> "$OUT/gpu.txt"
# hold the card down to the owner's free memory
if [ -x "$CU/vram-hold" ]; then
  "$CU/vram-hold" "$FREE_MIB" > "$OUT/hold.txt" 2>&1 & HOLD=$!
  for i in $(seq 1 60); do [ -s "$OUT/hold.txt" ] && break; sleep 1; done
else echo "no vram-hold: card NOT held to 16 GB" > "$OUT/hold.txt"; fi
cat "$OUT/gpu.txt" "$OUT/hold.txt"
( while :; do nvidia-smi --query-gpu=utilization.gpu,power.draw,memory.used --format=csv,noheader 2>/dev/null | sed "s/^/$(date +%T),/"; sleep 2; done ) > "$OUT/smi.csv" &
SMI=$!
[ "$NEED_MODEL" = 1 ] && { wait $d1 $d2; ls -l "$M" "$D"; }
phase ready

# quick kernel checks first (a minute), so a broken build shows before the long rows
t() { local name=$1; shift; want "$name" || return 0; phase "$name"
  timeout "${TO:-600}" "$@" > "$OUT/$name.txt" 2>&1; echo "exit $?" >> "$OUT/$name.txt"; live; }
[ -x "$CU/test-round-rows" ] && { t rr-cuda "$CU/test-round-rows" CUDA0; t rr-cuda-exact "$CU/test-round-rows" CUDA0 --exact; }
[ -x "$VK/test-round-rows" ] && [ "$HAVE_VK" = 1 ] && { t rr-vk "$VK/test-round-rows" Vulkan0; t rr-vk-exact "$VK/test-round-rows" Vulkan0 --exact; }

PORT=8094
run() { # name bindir dev env args...
  local name=$1 bin=$2 dev=$3 envs=$4; shift 4
  want "$name" || return 0
  [ -x "$bin/llama-server" ] || { echo "$name: no server build"; return 0; }
  phase "run-$name"; printf 'env: %s\nargs: %s\n' "$envs" "$*" > "$OUT/$name.meta.txt"; rm -f "$OUT/$name.json"
  local pass
  for pass in $(seq 1 "${RUNS:-2}"); do   # a fresh server each pass: nothing to replay from an earlier identical reply
    env $envs "$bin/llama-server" -m "$M" --host 127.0.0.1 --port $PORT --no-webui -dev "$dev" "$@" \
      > "$OUT/$name.out.txt" 2>> "$OUT/$name.err.txt" < /dev/null &
    SP=$!
    local ok=0; for i in $(seq 1 300); do curl -fs localhost:$PORT/health > /dev/null && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 1.5; done
    if [ $ok = 1 ]; then
      [ "$pass" = 1 ] && curl -fs -X POST localhost:$PORT/context -H 'content-type: application/json' -d '{"guppi":true}' > "$OUT/$name.guppi.json" 2>/dev/null
      [ "$pass" = 1 ] && nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader > "$OUT/$name.mem.txt" 2>&1
      env ${CLIENT_ENV:-} APPEND=1 timeout 1500 python3 -I "$KIT/client.py" "$name" $PORT "$OUT/$name.json" "$KIT/readme-excerpt.txt" >> "$OUT/$name.client.txt" 2>&1 || echo "$name client failed"
    else echo "$name server did not start"; tail -8 "$OUT/$name.err.txt"; echo "no-start" > "$OUT/$name.fail.txt"; fi
    kill $SP 2>/dev/null; wait $SP 2>/dev/null; SP=""; sleep 2
    [ $ok = 1 ] || break
  done
  live; sleep 1
}
G="LLAMA_GUPPI=1"                                   # GUPPI on, Turbo off (no LLAMA_GUPPI_TURBO)
CAL="-ngl 99 -fa on -c 4096 -np 1"                  # the owner's reference flags
F="GGML_CUDA_FLYX_ROUNDS=1 GGML_CUDA_FLYX_STAGE_ONCE=1"
CU_MTP="-md $D --spec-type ngram-mod,draft-mtp --spec-draft-n-max 7 --spec-draft-p-min 0.3 --backend-sampling"
X="GGML_VK_EXACT_ROUNDS=1"
VK_MTP="-md $D --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.3"

CLIENT_ENV="KEYS=abcd" run cu-g-plain  "$CU" CUDA0 "$G $F"
CLIENT_ENV="KEYS=abcd" run cu-g-mtp    "$CU" CUDA0 "$G $F LLAMA_RS_REPLAY=1" $CU_MTP
CLIENT_ENV="KEYS=abc"  run cu-cal-plain "$CU" CUDA0 "$F" $CAL
CLIENT_ENV="KEYS=abc"  run cu-cal-mtp   "$CU" CUDA0 "$F LLAMA_RS_REPLAY=1" $CAL $CU_MTP
if [ "$HAVE_VK" = 1 ]; then
  CLIENT_ENV="KEYS=abcd" run vk-g-plain  "$VK" Vulkan0 "$G $X"
  CLIENT_ENV="KEYS=abcd" run vk-g-mtp    "$VK" Vulkan0 "$G $X" $VK_MTP
  CLIENT_ENV="KEYS=abc"  run vk-cal-plain "$VK" Vulkan0 "$X" $CAL
  CLIENT_ENV="KEYS=abc"  run vk-cal-mtp   "$VK" Vulkan0 "$X" $CAL $VK_MTP
fi
# extra rows a thread adds without changing this file: EXTRA_ROWS="name|cu or vk|env|args;..." ($D = the MTP file)
if [ -n "${EXTRA_ROWS:-}" ]; then
  IFS=';' read -ra rows <<< "$EXTRA_ROWS"
  for r in "${rows[@]}"; do IFS='|' read -r n be e a <<< "$r"; [ -z "$n" ] && continue; a=${a//\$D/$D}
    if [ "$be" = vk ]; then CLIENT_ENV="KEYS=abcd" run "vk-$n" "$VK" Vulkan0 "$e" $a; else CLIENT_ENV="KEYS=abcd" run "cu-$n" "$CU" CUDA0 "$e" $a; fi
  done
fi

# the full op checks against the processor (the longest part; the soft cap stops them first if money runs short)
# SHORT_CONV runs on its own: one of its CUDA cases aborts the program (ssm-conv.cu, an unsupported kernel size, older than
# Lamplight 0304), which used to end the whole CUDA suite there; the regex is every op name except SHORT_CONV
[ -x "$CU/test-backend-ops" ] && TO=1500 t tbo-cuda "$CU/test-backend-ops" test -b CUDA0 \
  -o '^[^S]|^S[^H]|^SH[^O]|^SHO[^R]|^SHOR[^T]|^SHORT[^_]|^SHORT_[^C]|^SHORT_C[^O]|^SHORT_CO[^N]|^SHORT_CON[^V]|^SHORT_CONV.'
[ -x "$CU/test-backend-ops" ] && TO=600 t tbo-cuda-shortconv "$CU/test-backend-ops" test -b CUDA0 -o SHORT_CONV
[ -x "$VK/test-backend-ops" ] && [ "$HAVE_VK" = 1 ] && TO=1800 t tbo-vk "$VK/test-backend-ops" test -b Vulkan0
# one op's checks and timings without the full suite, asked for in RUNS_LIST (a thread's new kernel):
#   op=NAME           test-backend-ops test -o NAME and perf -o NAME, on CUDA0 and Vulkan0
#   perf=NAME@PARAMS  perf -o NAME -p PARAMS on both (PARAMS: a regex with no spaces), e.g. the plain type to beat
#   either may end in :KEY=VALUE[:KEY=VALUE...], environment for that run only (its result files get a suffix), e.g.
#   op=WICKBOOK:LAMPLIGHT_WICKBOOK_CUDA_MM=mmq
# wbprof=REPO[@SHAPES] (Lamplight 0304): a stock IQ2_XXS GGUF from the public Hugging Face repo REPO (or the first of a|b|c with one) and WickBook copies
# of it (wb-fake.py: random indices, the real shapes; SHAPES e.g. d4b8,d4b12,d2b12, default d4b8), timed side by side:
# llama-bench (pp512, tg128) on CUDA0 and Vulkan0, then a per-kernel profile of one prompt batch and of 32 single tokens
# (CUDA: nsys's kernel summary; Vulkan: GGML_VK_PERF_LOGGER's per-op times)
NSYS=""
find_nsys() {
  [ -n "$NSYS" ] && return 0
  NSYS=$(command -v nsys || ls /usr/local/cuda/bin/nsys /opt/nvidia/nsight-systems*/bin/nsys /opt/nvidia/nsight-systems*/*/bin/nsys 2>/dev/null | head -1)
  if [ -z "$NSYS" ]; then
    apt-get install -y -qq "cuda-nsight-systems-$(nvcc --version | grep -o 'release [0-9]*\.[0-9]*' | tr -dc '0-9.' | tr . -)" >> "$OUT/apt.log" 2>&1 ||
      apt-get install -y -qq nsight-systems-cli >> "$OUT/apt.log" 2>&1
    NSYS=$(command -v nsys || ls /usr/local/cuda/bin/nsys /opt/nvidia/nsight-systems*/bin/nsys /opt/nvidia/nsight-systems*/*/bin/nsys 2>/dev/null | head -1)
  fi
  [ -n "$NSYS" ]
}
wb_profile() {
  local spec=$1 repo shapes f m n
  repo=${spec%%@*}; shapes=${spec#*@}; [ "$shapes" = "$spec" ] && shapes=d4b8
  phase "wbprof-download"
  python3 -c "import numpy" 2>/dev/null || apt-get install -y -qq python3-numpy >> "$OUT/apt.log" 2>&1
  # gguf-py imports yaml (its metadata module); the CUDA image has none, so wb-fake.py failed on the first profile run
  python3 -c "import yaml" 2>/dev/null || apt-get install -y -qq python3-yaml >> "$OUT/apt.log" 2>&1 ||
    python3 -m pip install -q pyyaml >> "$OUT/apt.log" 2>&1
  # REPO may list alternatives, a|b|c: the first with an IQ2_XXS file
  local cand; f=""
  for cand in $(echo "$repo" | tr '|' ' '); do
    f=$(curl -fsSL --retry 2 "https://huggingface.co/api/models/$cand" 2>/dev/null | python3 -c "import json,sys; fs=[s['rfilename'] for s in json.load(sys.stdin).get('siblings',[]) if s['rfilename'].endswith('.gguf') and 'IQ2_XXS' in s['rfilename'].upper() and 'mmproj' not in s['rfilename']]; print(sorted(fs, key=len)[0] if fs else '')" 2>/dev/null)
    [ -n "$f" ] && { repo=$cand; break; }
  done
  [ -n "$f" ] || { echo "wbprof: no IQ2_XXS .gguf in $repo" > "$OUT/wbprof-error.txt"; live; return; }
  echo "stock: $repo/$f" > "$OUT/wbprof-files.txt"
  dl "https://huggingface.co/$repo/resolve/main/$f" "$W/wbprof-stock.gguf"
  [ -s "$W/wbprof-stock.gguf" ] || { echo "wbprof: download failed: $f" > "$OUT/wbprof-error.txt"; live; return; }
  local models="stock"; [ -n "$sfx" ] && models=""  # a keyed run: the WickBook copies only (stock does not read the keys)
  for sh in $(echo "$shapes" | tr ',' ' '); do
    [ -s "$W/wbprof-$sh.gguf" ] || TO=1800 t1 "wbprof-fake-$sh" python3 -I "$W/src/lamplight/bench/standin/wb-fake.py" "$W/wbprof-stock.gguf" "$W/wbprof-$sh.gguf" "$sh" "$W/src/gguf-py"
    [ -s "$W/wbprof-$sh.gguf" ] && models="$models $sh"
  done
  for n in $models; do
    m="$W/wbprof-$n.gguf"
    [ -x "$CU/llama-bench" ] && TO=1200 t1 "wbprof-bench-cuda-$n$sfx" "$CU/llama-bench" -m "$m" -ngl 99 -p 512 -n 128 -r 3
    [ -x "$VK/llama-bench" ] && [ "$HAVE_VK" = 1 ] && TO=1200 t1 "wbprof-bench-vk-$n$sfx" "$VK/llama-bench" -m "$m" -ngl 99 -p 512 -n 128 -r 3
  done
  for n in $models; do
    m="$W/wbprof-$n.gguf"
    if [ -x "$CU/llama-bench" ] && find_nsys; then
      for kind in pp tg; do
        if [ $kind = pp ]; then a="-p 512 -n 0"; else a="-p 0 -n 32"; fi
        phase "wbprof-nsys-$n$sfx-$kind"
        env $OPENV timeout 900 "$NSYS" profile -t cuda -o "$W/wbprof-$n-$kind" --force-overwrite true "$CU/llama-bench" -m "$m" -ngl 99 $a -r 1 > "$OUT/wbprof-nsys-$n$sfx-$kind.log" 2>&1
        timeout 600 "$NSYS" stats -q -r cuda_gpu_kern_sum -f table "$W/wbprof-$n-$kind.nsys-rep" 2>&1 | head -40 > "$OUT/wbprof-kernels-cuda-$n$sfx-$kind.txt"
        live
      done
    fi
    if [ -x "$VK/llama-bench" ] && [ "$HAVE_VK" = 1 ]; then
      for kind in pp tg; do
        if [ $kind = pp ]; then a="-p 512 -n 0"; else a="-p 0 -n 32"; fi
        phase "wbprof-vkperf-$n$sfx-$kind"
        env $OPENV GGML_VK_PERF_LOGGER=1 GGML_VK_PERF_LOGGER_FREQUENCY=1000 timeout 900 "$VK/llama-bench" -m "$m" -ngl 99 $a -r 1 2>&1 | tail -80 > "$OUT/wbprof-kernels-vk-$n$sfx-$kind.txt"
        live
      done
    fi
  done
  [ -n "$NSYS" ] || echo "no nsys on this pod (the CUDA kernel profile did not run)" >> "$OUT/wbprof-files.txt"
}
t1() { local name=$1; shift; phase "$name"; timeout "${TO:-600}" env $OPENV "$@" > "$OUT/$name.txt" 2>&1; echo "exit $?" >> "$OUT/$name.txt"; live; }
for r in ${RUNS_LIST:-}; do
  OPENV=""; sfx=""
  case "$r" in *:*=*) OPENV=$(echo "${r#*:}" | tr ':' ' '); sfx="-$(echo "${r#*:}" | sed 's/LAMPLIGHT_//g' | tr -c 'A-Za-z0-9_' '_' | cut -c1-40)"; r=${r%%:*} ;; esac
  case "$r" in
    op=*) o=${r#op=}
      [ -x "$CU/test-backend-ops" ] && { TO=900 t1 "tbo-op-cuda-$o$sfx" "$CU/test-backend-ops" test -o "$o" -b CUDA0; TO=900 t1 "perf-cuda-$o$sfx" "$CU/test-backend-ops" perf -o "$o" -b CUDA0; }
      [ -x "$VK/test-backend-ops" ] && [ "$HAVE_VK" = 1 ] && { TO=900 t1 "tbo-op-vk-$o$sfx" "$VK/test-backend-ops" test -o "$o" -b Vulkan0; TO=900 t1 "perf-vk-$o$sfx" "$VK/test-backend-ops" perf -o "$o" -b Vulkan0; } ;;
    wbprof=*) wb_profile "${r#wbprof=}" ;;
    perf=*) o=${r#perf=}; pp=${o#*@}; o=${o%%@*}; [ "$pp" = "$o" ] && pp=.
      [ -x "$CU/test-backend-ops" ] && TO=900 t1 "perf-cuda-$o-$(echo "$pp" | tr -c 'A-Za-z0-9_' '_' | cut -c1-40)$sfx" "$CU/test-backend-ops" perf -o "$o" -p "$pp" -b CUDA0
      [ -x "$VK/test-backend-ops" ] && [ "$HAVE_VK" = 1 ] && TO=900 t1 "perf-vk-$o-$(echo "$pp" | tr -c 'A-Za-z0-9_' '_' | cut -c1-40)$sfx" "$VK/test-backend-ops" perf -o "$o" -p "$pp" -b Vulkan0 ;;
  esac
done
OPENV=""
kill $SMI 2>/dev/null; SMI=""
python3 -I "$KIT/summarize.py" "$OUT" "$KIT/calibration.json" > "$OUT/summary.txt" 2>&1
cat "$OUT/summary.txt"
echo "done $(date -u +%FT%TZ)"
