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
code_dir() { if [ -f "$1/llama.cpp/CMakeLists.txt" ]; then echo "$1/llama.cpp"; else echo "$1"; fi; }  # Lamplight 0452: llama.cpp's files live in llama.cpp/
OUT="${OUT:-/workspace/out}"; W="${W:-/workspace/w}"; KIT="${KIT:-/workspace/kit}"; mkdir -p "$OUT" "$W"
# STANDIN_HOST=npc: the owner's own desktop (Windows, Git Bash inside a Visual Studio x64 prompt, started by npc-runner.mjs
# through npc's job queue). No apt, no card hold (it IS the 16 GB card), builds and models kept in W between runs,
# only this bench's own processes are stopped.
NPC=0; [ "${STANDIN_HOST:-pod}" = npc ] && NPC=1
PY="${PY:-python3}"
exe() { [ -x "$1" ] || [ -x "$1.exe" ]; }
REPO="${REPO:-MouseWurX/Lamplight}"; FREE_MIB="${STANDIN_FREE_MIB:-15360}"
HF=https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main
MODEL_URL="${MODEL_URL:-$HF/Qwen3.8-27B-UD-IQ3_XXS.gguf}"; MTP_URL="${MTP_URL:-$HF/MTP/mtp-Qwen3.8-27B-Q4_0.gguf}"
exec > >(tee -a "$OUT/run.log") 2>&1
echo "start $(date -u +%FT%TZ)"
SP=""; SMI=""; HOLD=""
cleanup() { [ -n "$SP" ] && kill "$SP" 2>/dev/null; [ -n "$SMI" ] && kill "$SMI" 2>/dev/null; [ -n "$HOLD" ] && kill "$HOLD" 2>/dev/null
  [ "$NPC" = 1 ] && { echo "cleanup done $(date -u +%FT%TZ)"; return; }   # npc: never touch the owner's own servers
  pkill -f llama-server 2>/dev/null; pkill -f test-backend-ops 2>/dev/null; pkill -f test-round-rows 2>/dev/null; pkill -f test-llama-archs 2>/dev/null; echo "cleanup done $(date -u +%FT%TZ)"; }
trap cleanup EXIT INT TERM
phase() { echo "$1 $(date -u +%T)" >> "$OUT/STATUS"; echo "== phase $1"; }
# live results: the summary so far, after every row and test (the dispatcher pushes it at each new STATUS line)
live() { PARTIAL=1 "$PY" -I "$KIT/summarize.py" "$OUT" "$KIT/calibration.json" > "$OUT/summary.part" 2>&1 && mv "$OUT/summary.part" "$OUT/summary.txt"; }
# Another kit on the same dispatcher: "Standin-Runs: kit:<name>" runs lamplight/bench/<name>/pod-bench.sh from the tested
# commit instead of the rows below (same pod, cap, live STATUS and results). That kit writes summary.txt and summary.json.
case " ${RUNS_LIST:-} " in *" kit:"*)
  k=$(echo " $RUNS_LIST " | grep -o ' kit:[A-Za-z0-9_-]*' | head -1 | cut -d: -f2); KD="$W/kit-$k"; mkdir -p "$KD"
  phase "kit-$k"
  for f in pod-bench.sh load.py summarize.py; do
    curl -fsSL --retry 4 "https://raw.githubusercontent.com/$REPO/${LAMPLIGHT_REF:?}/lamplight/bench/$k/$f" -o "$KD/$f" || echo "fetch $k/$f failed"
  done
  OUT="$OUT" bash "$KD/pod-bench.sh"; exit $?;;
esac
want() { [ -z "${RUNS_LIST:-}" ] && return 0; case " $RUNS_LIST " in *" $1 "*) return 0;; esac; return 1; }

phase setup
if [ "$NPC" = 0 ]; then
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq > "$OUT/apt.log" 2>&1
apt-get install -y -qq curl unzip python3 libgomp1 libvulkan1 vulkan-tools libegl1 libgl1 libglvnd0 libx11-6 libxext6 libxcb1 > /dev/null 2>>"$OUT/apt.log"
# the NVIDIA Vulkan driver: the container toolkit mounts libGLX_nvidia when NVIDIA_DRIVER_CAPABILITIES=all
if ! ls /usr/share/vulkan/icd.d/nvidia_icd.json /etc/vulkan/icd.d/nvidia_icd.json > /dev/null 2>&1; then
  LIB=$(ldconfig -p | grep -o '/[^ ]*libGLX_nvidia.so.0' | head -1)
  [ -z "$LIB" ] && LIB=$(ls /usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.* 2>/dev/null | head -1)
  if [ -n "$LIB" ]; then
    printf '{"file_format_version":"1.0.1","ICD":{"library_path":"%s","api_version":"1.4.0"}}\n' "$LIB" > "$W/nvidia_icd.json"
    export VK_ICD_FILENAMES="$W/nvidia_icd.json"
  else echo "no libGLX_nvidia: the pod needs NVIDIA_DRIVER_CAPABILITIES=all"; fi
fi
fi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader > "$OUT/gpu.txt" 2>&1
vulkaninfo --summary > "$OUT/vulkaninfo.txt" 2>&1 || { [ "$NPC" = 1 ] && vulkaninfoSDK --summary > "$OUT/vulkaninfo.txt" 2>&1; }
HAVE_VK=0; grep -q 'PHYSICAL_DEVICE_TYPE_DISCRETE_GPU' "$OUT/vulkaninfo.txt" && HAVE_VK=1
[ -n "${STANDIN_HAVE_VK:-}" ] && HAVE_VK=$STANDIN_HAVE_VK
echo "vulkan device: $HAVE_VK" >> "$OUT/gpu.txt"
# Without NVIDIA Vulkan (only llvmpipe; some RunPod hosts lack the driver's Vulkan part) every Vulkan row would be skipped.
# When the request has Vulkan work, stop now and ask the dispatcher for another pod (it tries twice more).
need_vk() { [ -z "${RUNS_LIST:-}" ] && return 0; for x in $RUNS_LIST; do case "$x" in cu*|cuda*) ;; *) return 0;; esac; done
  case "${EXTRA_ROWS:-}" in *"|vk|"*) return 0;; esac; return 1; }
if [ "$HAVE_VK" = 0 ] && need_vk && [ "${STANDIN_ALLOW_NO_VK:-0}" != 1 ]; then
  phase novk
  echo "retry: no NVIDIA Vulkan on this pod (vulkaninfo shows only llvmpipe); the dispatcher rents another" > "$OUT/summary.txt"
  echo '{"verdict": "RETRY", "checks": ["no NVIDIA Vulkan on this pod"]}' > "$OUT/summary.json"
  exit 0
fi
# models first: the longest wait
M="${MODEL_FILE:-$W/model.gguf}"; D="${MTP_FILE:-$W/mtp.gguf}"
dl() { [ -s "$2" ] || curl -fL --retry 4 -s -o "$2" "$1" || { rm -f "$2"; echo "download failed: $1"; }; }
# the 27B and its MTP head (~13 GB) only when a 27B row will run: a request of only kernel tests (rr-*, tbo-*, op=, perf=,
# py=, wbprof), the tiny-brain lt-lora-* / lt-actx-* tests (0326, 0327) and Qwen 4 rows do not need them (money, Dec 8)
need_27b() { [ -z "${RUNS_LIST:-}" ] && return 0
  printf '%s' "${EXTRA_ROWS:-}" | tr ';' '\n' | grep -v '|qwen4' | grep -q '|' && return 0
  for x in $RUNS_LIST; do case "$x" in rr-*|tbo-*|op=*|perf=*|py=*|wbprof*|q4-*|tl-*|lt-lora-*|lt-actx-*|lt-glimmer-*|lt-moeb-*|lt-linattn-*) ;; *) return 0;; esac; done; return 1; }
d1=""; d2=""
if need_27b; then dl "$MODEL_URL" "$M" & d1=$!; dl "$MTP_URL" "$D" & d2=$!; else echo "no 27B row asked: the 27B is not downloaded"; fi
# Qwen 4 (35B-A3B, its MTP head inside the file), only when an extra row asks for it (5th field "qwen4"):
# every part of one quant (Q4_QUANT, default UD-Q4_K_XL) from Q4_REPO, else the first Qwen4-35B-A3B GGUF repo found (unsloth first)
Q4M=""; d3=""
case "${EXTRA_ROWS:-} ${RUNS_LIST:-}" in *"|qwen4"*|*" lt-refusal-"*)  # Lamplight 0329: lt-refusal-* checks Qwen 4 too
  if [ -n "${Q4_FILE:-}" ] && [ -s "$Q4_FILE" ]; then mkdir -p "$W/q4"; printf '%s' "$Q4_FILE" > "$W/q4/first.txt"; else
  "$PY" -I - "${Q4_REPO:-}" "${Q4_QUANT:-UD-Q4_K_XL}" "$W/q4" > "$OUT/q4-download.log" 2>&1 <<'PY' & d3=$!
import json, os, sys, urllib.request
repo, quant, dest = sys.argv[1], sys.argv[2], sys.argv[3]; os.makedirs(dest, exist_ok=True)
get = lambda u: json.load(urllib.request.urlopen(u, timeout=60))
cands = [repo] if repo else [m["id"] for m in get("https://huggingface.co/api/models?search=Qwen4-35B-A3B-GGUF&limit=50")]
cands.sort(key=lambda r: (not r.lower().startswith("unsloth/"), r))
for r in cands:
    files = [x["rfilename"] for x in get(f"https://huggingface.co/api/models/{r}").get("siblings", [])]
    parts = sorted(f for f in files if f.endswith(".gguf") and quant.lower() in f.lower() and "mmproj" not in f.lower())
    if parts: break
else: sys.exit(f"no {quant} files in {cands}")
print("repo", r, "parts", parts, flush=True)
for f in parts:
    out = os.path.join(dest, os.path.basename(f))
    if not os.path.exists(out):
        import subprocess
        if subprocess.run(["curl", "-fL", "--retry", "4", "-s", "-o", out + ".part", f"https://huggingface.co/{r}/resolve/main/{f}"]).returncode: sys.exit(f"download failed: {f}")
        os.replace(out + ".part", out)
open(os.path.join(dest, "first.txt"), "w").write(os.path.join(dest, os.path.basename(parts[0])))
PY
  fi
;; esac
# The old and new Qwen 4 MTP heads from Qwen's own repo (q4-heads.sh), only when a row names $Q4OLD or $Q4NEW (d6)
d6=""
case "${EXTRA_ROWS:-}" in *'$Q4OLD'*|*'$Q4NEW'*)
  apt-get install -y -qq python3-venv python3-pip git cmake ninja-build > /dev/null 2>>"$OUT/apt.log"   # before the builds' apt
  for f in q4-heads.sh q4-heads.py; do   # older dispatchers fetch only their own kit list
    [ -s "$KIT/$f" ] || curl -fsSL --retry 4 "https://raw.githubusercontent.com/$REPO/${LAMPLIGHT_REF:-}/lamplight/bench/standin/$f" -o "$KIT/$f"; done
  REPO="$REPO" LAMPLIGHT_REF="${LAMPLIGHT_REF:-}" bash "$KIT/q4-heads.sh" "$W" "$OUT" "$KIT" "$W/q4" & d6=$!
;; esac
# Lamplight 0352/0353: the real Muse Glimmer 1.5 (30B dense) and its 1.5 picture reader, only for lt-glimmer-* rows:
# one quant (GL_QUANT, default UD-Q4_K_XL) and the mmproj (an F16/BF16 one first) from GL_REPO
GLM=""; GLP=""; d5=""
case " ${RUNS_LIST:-} " in *" lt-glimmer-"*)
  GL_Q2=""; case " $RUNS_LIST " in *" lt-glimmer-small-"*) GL_Q2="${GL_QUANT_SMALL:-UD-IQ3_XXS}";; esac  # a file that fits 16 GB whole
  "$PY" -I - "${GL_REPO:-unsloth/Muse-Glimmer-1.5-30B-GGUF}" "${GL_QUANT:-UD-Q4_K_XL}" "$W/gl" "$GL_Q2" > "$OUT/gl-download.log" 2>&1 <<'PY' & d5=$!
import json, os, subprocess, sys, urllib.request
repo, quant, dest, quant2 = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]; os.makedirs(dest, exist_ok=True)
files = [x["rfilename"] for x in json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}", timeout=60)).get("siblings", [])]
print("files", files, flush=True)
parts = sorted(f for f in files if f.endswith(".gguf") and quant.lower() in f.lower() and "mmproj" not in f.lower() and "dflash" not in f.lower())
mm = sorted((f for f in files if f.endswith(".gguf") and "mmproj" in f.lower()), key=lambda f: (not any(k in f.upper() for k in ("F16", "BF16")), f))
if not parts or not mm: sys.exit(f"no {quant} or mmproj file in {repo}")
small = sorted(f for f in files if f.endswith(".gguf") and quant2 and quant2.lower() in f.lower() and "mmproj" not in f.lower() and "dflash" not in f.lower())[:1]
print("model", parts, "mmproj", mm[0], "small", small, flush=True)
for f in parts + [mm[0]] + small:
    out = os.path.join(dest, os.path.basename(f))
    if not os.path.exists(out):
        if subprocess.run(["curl", "-fL", "--retry", "4", "-s", "-o", out + ".part", f"https://huggingface.co/{repo}/resolve/main/{f}"]).returncode: sys.exit(f"download failed: {f}")
        os.replace(out + ".part", out)
open(os.path.join(dest, "model.txt"), "w").write(os.path.join(dest, os.path.basename(parts[0])))
open(os.path.join(dest, "mmproj.txt"), "w").write(os.path.join(dest, os.path.basename(mm[0])))
if small: open(os.path.join(dest, "model-small.txt"), "w").write(os.path.join(dest, os.path.basename(small[0])))
PY
;; esac
d4=""
# tool-limits (tool-limits.py): Qwen 4 35B-A3B UD-Q4_K_XL, asked for with Standin-Runs: tl-35b
TL_HF="${TL_HF:-unsloth/Qwen4-35B-A3B-GGUF}"; TL_QUANT="${TL_QUANT:-UD-Q4_K_XL}"; T35="$W/tl35.gguf"
tl_dl() { # the file name from the Hugging Face listing, so a renamed file is still found
  local f u; f=$(curl -fsSL --retry 4 "https://huggingface.co/api/models/$TL_HF" | "$PY" -c "import json,sys; q=sys.argv[1]; fs=[s['rfilename'] for s in json.load(sys.stdin).get('siblings',[]) if s['rfilename'].endswith('.gguf') and q in s['rfilename'] and 'mmproj' not in s['rfilename']]; print(sorted(fs)[0] if fs else '')" "$TL_QUANT")
  [ -z "$f" ] && { echo "tool-limits: no $TL_QUANT file in $TL_HF"; return 1; }
  u="${TL_MODEL_URL:-https://huggingface.co/$TL_HF/resolve/main/$f}"; echo "tool-limits brain: $u" | tee "$OUT/tl-model.txt"
  case "$f" in *-00001-of-*) echo "tool-limits: split files are not handled"; return 1;; esac
  dl "$u" "$T35"; }
want tl-35b && { tl_dl & d4=$!; }  # d4: d3 is the Qwen 4 download above
# The builds. The GitHub workflow already built this same commit with these same flags (its free check), so this
# build is known to pass. With ART_CUDA/ART_VK and GH_ART_TOKEN set, the pod takes GitHub's builds instead.
art() { # id dest
  curl -fsSL --retry 4 -H "Authorization: Bearer $GH_ART_TOKEN" -L "https://api.github.com/repos/$REPO/actions/artifacts/$1/zip" -o "$W/a.zip" &&
  mkdir -p "$2" && unzip -oq "$W/a.zip" -d "$2" && rm -f "$W/a.zip" && (cd "$2" && for t in *.tar.gz; do tar xzf "$t"; done)
}
# the GitHub builds are sm_120 only: other cards build on the pod
if [ -n "${ART_CUDA:-}" ] && [ -n "${GH_ART_TOKEN:-}" ] && nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | grep -q "^12"; then
  art "$ART_CUDA" "$W/cu" || echo "CUDA build download failed"
  art "$ART_VK" "$W/vk" || echo "Vulkan build download failed"
else
  phase building
  [ "$NPC" = 0 ] && apt-get install -y -qq git cmake ninja-build xz-utils libvulkan-dev > /dev/null 2>>"$OUT/apt.log"
  mkdir -p "$W/src" && git -C "$W/src" init -q && git -C "$W/src" fetch -q --depth 1 "https://github.com/$REPO" "${LAMPLIGHT_REF:?LAMPLIGHT_REF not set}" &&
    git -C "$W/src" checkout -q FETCH_HEAD || echo "checkout of $LAMPLIGHT_REF failed"
  COMMON="-G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF"
  # build for the card this pod got (120 = Blackwell like the desktop, 89 = L40S)
  CARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d " .")
  case "$CARCH" in ""|*[!0-9]*) CARCH=120;; esac
  J=$(( $(nproc) / 2 )); [ "$J" -lt 2 ] && J=2
  # and by memory: a CUDA compile takes up to ~3 GB and both builds run at once. A big host's many cores ran it out of
  # memory and the pod restarted mid-build (Dec 8, L40S run 48132382664: 62 min, no results).
  if [ "$NPC" = 0 ]; then
    MEMK=$(awk '/MemAvailable/ {print $2}' /proc/meminfo 2>/dev/null)
    CG=$(cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null)
    case "$CG" in ""|max|*[!0-9]*) ;; *) [ $((CG / 1024)) -lt "${MEMK:-999999999}" ] && MEMK=$((CG / 1024));; esac
    if [ -n "$MEMK" ]; then JM=$(( MEMK / 1024 / 1024 / 6 )); [ "$JM" -lt 2 ] && JM=2; [ "$JM" -lt "$J" ] && J=$JM; fi
    echo "build jobs: $J each (cores $(nproc), memory ${MEMK:-?} KiB)"
  fi
  ( cmake -S "$(code_dir "$W/src")" -B "$W/b-cu" $COMMON -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$CARCH > "$OUT/cmake-cu.log" 2>&1 &&
    cmake --build "$W/b-cu" -j$J --target llama-server test-round-rows test-backend-ops test-llama-archs llama-act-dump llama-completion llama-perplexity test-refusal-dial > "$OUT/build-cu.log" 2>&1 &&
    { [ "$NPC" = 1 ] || nvcc -O2 -o "$W/b-cu/bin/vram-hold" "$KIT/vram-hold.cu" >> "$OUT/build-cu.log" 2>&1; } ) & bc=$!
  ( if [ "$NPC" = 1 ]; then VKLIB=""   # npc: its own Vulkan SDK (VULKAN_SDK)
    else mkdir -p "$W/vksdk" && curl -fsSL --retry 4 https://sdk.lunarg.com/sdk/download/latest/linux/vulkan_sdk.tar.xz | tar -xJ -C "$W/vksdk"
      SDK=$(ls -d "$W"/vksdk/*/x86_64 | head -1); export VULKAN_SDK="$SDK" PATH="$SDK/bin:$PATH"; VKLIB="-DVulkan_LIBRARY=/usr/lib/x86_64-linux-gnu/libvulkan.so"; fi
    cmake -S "$(code_dir "$W/src")" -B "$W/b-vk" $COMMON -DGGML_VULKAN=ON $VKLIB > "$OUT/cmake-vk.log" 2>&1 &&
    cmake --build "$W/b-vk" -j$J --target llama-server test-round-rows test-backend-ops test-llama-archs llama-act-dump llama-completion llama-perplexity test-refusal-dial > "$OUT/build-vk.log" 2>&1 ) & bv=$!
  wait $bc || { echo "CUDA build failed"; tail -20 "$OUT/build-cu.log"; }
  # the Vulkan shader files need a lot of memory per compiler: a build killed for memory gets one retry, 2 at a time
  wait $bv || { echo "Vulkan build failed, retrying with -j2"; tail -5 "$OUT/build-vk.log"
    ( if [ "$NPC" != 1 ]; then SDK=$(ls -d "$W"/vksdk/*/x86_64 | head -1); export VULKAN_SDK="$SDK" PATH="$SDK/bin:$PATH"; fi
      cmake --build "$W/b-vk" -j2 --target llama-server test-round-rows test-backend-ops test-llama-archs llama-act-dump llama-completion llama-perplexity test-refusal-dial >> "$OUT/build-vk.log" 2>&1 ) ||
      { echo "Vulkan build failed"; tail -20 "$OUT/build-vk.log"; }; }
  grep -i "coopmat" "$OUT/cmake-vk.log" | head -3
  mkdir -p "$W/cu" "$W/vk"; [ "$NPC" = 0 ] && { ln -sfn "$W/b-cu/bin" "$W/cu/bin"; ln -sfn "$W/b-vk/bin" "$W/vk/bin"; }
  git -C "$W/src" rev-parse --short HEAD | sed "s/^/built on the $([ "$NPC" = 1 ] && echo npc || echo pod): /" > "$W/cu/commit.txt"; rm -f "$W/vk/commit.txt"
fi
CU="$W/cu/bin"; VK="$W/vk/bin"; [ "$NPC" = 1 ] && { CU="$W/b-cu/bin"; VK="$W/b-vk/bin"; }
cat "$W/cu/commit.txt" "$W/vk/commit.txt" > "$OUT/lamplight-commit.txt" 2>/dev/null
# hold the card down to the owner's free memory
if exe "$CU/vram-hold"; then
  "$CU/vram-hold" "$FREE_MIB" > "$OUT/hold.txt" 2>&1 & HOLD=$!
  for i in $(seq 1 60); do [ -s "$OUT/hold.txt" ] && break; sleep 1; done
elif [ "$NPC" = 1 ]; then echo "npc: the owner's own 16 GB card (not held; the desktop's own use counts)" > "$OUT/hold.txt"
else echo "no vram-hold: card NOT held to 16 GB" > "$OUT/hold.txt"; fi
cat "$OUT/gpu.txt" "$OUT/hold.txt"
( while :; do nvidia-smi --query-gpu=utilization.gpu,power.draw,memory.used --format=csv,noheader 2>/dev/null | sed "s/^/$(date +%T),/"; sleep 2; done ) > "$OUT/smi.csv" &
SMI=$!
[ -n "$d1" ] && { wait $d1 $d2; ls -l "$M" "$D"; }
if [ -n "$d3" ]; then wait $d3; Q4M=$(cat "$W/q4/first.txt" 2>/dev/null); echo "qwen4 model: ${Q4M:-download failed, see q4-download.log}"; fi
[ -n "$d4" ] && { wait $d4; ls -l "$T35" 2>/dev/null || echo "tool-limits: no brain file"; }
if [ -n "$d5" ]; then wait $d5; GLM=$(cat "$W/gl/model.txt" 2>/dev/null); GLP=$(cat "$W/gl/mmproj.txt" 2>/dev/null); GLS=$(cat "$W/gl/model-small.txt" 2>/dev/null); echo "glimmer 1.5: ${GLM:-download failed, see gl-download.log} ${GLP}"; fi
phase ready

# quick kernel checks first (a minute), so a broken build shows before the long rows
t() { local name=$1; shift; want "$name" || return 0; phase "$name"
  timeout "${TO:-600}" "$@" > "$OUT/$name.txt" 2>&1; echo "exit $?" >> "$OUT/$name.txt"; live; }
exe "$CU/test-round-rows" && { t rr-cuda "$CU/test-round-rows" CUDA0; t rr-cuda-exact "$CU/test-round-rows" CUDA0 --exact; }
exe "$VK/test-round-rows" && [ "$HAVE_VK" = 1 ] && { t rr-vk "$VK/test-round-rows" Vulkan0; t rr-vk-exact "$VK/test-round-rows" Vulkan0 --exact; }
# tiny made-up brains of each architecture on the card against the processor (0312: TLA_ARCHS, a regex, default ergo)
exe "$CU/test-llama-archs" && t tla-cuda "$CU/test-llama-archs" -a "${TLA_ARCHS:-^ergo$}" -b CUDA0
exe "$VK/test-llama-archs" && [ "$HAVE_VK" = 1 ] && t tla-vk "$VK/test-llama-archs" -a "${TLA_ARCHS:-^ergo$}" -b Vulkan0

# Lamplight 0315: the live control vector and llama-act-dump on this card (lamplight/tests/live-cvec.py), first on a tiny
# made-up model, then on the bench model. Only when named in Standin-Runs (lt-cvec-cuda, lt-cvec-vk): never by default.
named() { case " ${RUNS_LIST:-} " in *" $1 "*) return 0;; esac; return 1; }
lt_cvec() { # name bindir dev
  named "$1" || return 0
  local RUNS_LIST=""  # t() checks want() on its own name (lt-cvec-*-tiny/-27b): this row was asked for, so run both
  [ -x "$2/llama-act-dump" ] && [ -f "$W/src/lamplight/tests/live-cvec.py" ] || { echo "$1: no act-dump build or no test source" | tee "$OUT/$1.txt"; return 0; }
  python3 -c 'import numpy, yaml' 2>/dev/null || apt-get install -y -qq python3-numpy python3-yaml > /dev/null 2>>"$OUT/apt.log"  # gguf-py needs both
  TO=900  t "$1-tiny" env LT_BIN="$2" python3 "$W/src/lamplight/tests/live-cvec.py" "$W/src" "$W/$1-tiny" -dev "$3" -ngl 99
  TO=1800 t "$1-27b"  env LT_BIN="$2" LT_MODEL="$M" LT_CVEC_SCALE="${LT_CVEC_SCALE:-0.5}" python3 "$W/src/lamplight/tests/live-cvec.py" "$W/src" "$W/$1-27b" -dev "$3" -ngl 99
  rm -rf "$W/$1-tiny" "$W/$1-27b"
}
lt_cvec lt-cvec-cuda "$CU" CUDA0
[ "$HAVE_VK" = 1 ] && lt_cvec lt-cvec-vk "$VK" Vulkan0

# Lamplight 0326: LoRAs on expert weights next to the processor share, and heal adapters for stand-ins
# (lamplight/tests/moe-lora-share.py, tiny made-up brain on this card). Only when named in Standin-Runs (lt-lora-cuda, lt-lora-vk).
lt_lora() { # name bindir dev
  named "$1" || return 0
  local RUNS_LIST="$1"
  [ -x "$2/llama-completion" ] && [ -x "$2/llama-perplexity" ] && [ -f "$W/src/lamplight/tests/moe-lora-share.py" ] || { echo "$1: no build or no test source" | tee "$OUT/$1.txt"; return 0; }
  python3 -c 'import numpy, yaml' 2>/dev/null || apt-get install -y -qq python3-numpy python3-yaml > /dev/null 2>>"$OUT/apt.log"
  TO=1200 t "$1" env LT_BIN="$2" python3 "$W/src/lamplight/tests/moe-lora-share.py" "$W/src" "$W/$1" -dev "$3"
  rm -rf "$W/$1"
}
lt_lora lt-lora-cuda "$CU" CUDA0
[ "$HAVE_VK" = 1 ] && lt_lora lt-lora-vk "$VK" Vulkan0

# Lamplight 0400-0402: the linear-attention backward ops on this card (test-backend-ops: _BACK against the processor,
# _GRAD against finite differences, perf at real sizes). Only when named (lt-linattn-cuda, lt-linattn-vk).
lt_linattn() { # name bindir dev
  named "$1" || return 0
  local RUNS_LIST="$1"
  exe "$2/test-backend-ops" || { echo "$1: no build" | tee "$OUT/$1.txt"; return 0; }
  TO=1800 t "$1" sh -c 'for o in SSM_CONV_BACK SSM_SCAN_BACK GATED_DELTA_NET_BACK SSM_CONV SSM_SCAN GATED_DELTA_NET; do "$0/test-backend-ops" test -b "$1" -o $o || exit 1; done;
    for o in SSM_CONV_GRAD SSM_SCAN_GRAD GATED_DELTA_NET_GRAD; do "$0/test-backend-ops" grad -b "$1" -o $o || exit 1; done;
    for o in SSM_CONV_BACK SSM_SCAN_BACK GATED_DELTA_NET_BACK; do "$0/test-backend-ops" perf -b "$1" -o $o; done' "$2" "$3"
}
lt_linattn lt-linattn-cuda "$CU" CUDA0
[ "$HAVE_VK" = 1 ] && lt_linattn lt-linattn-vk "$VK" Vulkan0

# Lamplight 0327: llama-act-dump --act-tensors (per-expert files) on this card. Only when named (lt-actx-cuda, lt-actx-vk).
lt_actx() { # name bindir
  named "$1" || return 0
  local RUNS_LIST="$1"
  [ -x "$2/llama-act-dump" ] && [ -f "$W/src/lamplight/tests/act-experts.py" ] || { echo "$1: no build or no test source" | tee "$OUT/$1.txt"; return 0; }
  python3 -c 'import numpy, yaml' 2>/dev/null || apt-get install -y -qq python3-numpy python3-yaml > /dev/null 2>>"$OUT/apt.log"
  TO=900 t "$1" env LT_BIN="$2" python3 "$W/src/lamplight/tests/act-experts.py" "$W/src" "$W/$1" -dev "$3"
  rm -rf "$W/$1"
}
lt_actx lt-actx-cuda "$CU" CUDA0
[ "$HAVE_VK" = 1 ] && lt_actx lt-actx-vk "$VK" Vulkan0
# Lamplight 0406-0408: the expert routing backward pass on this card: MUL_MAT_ID_BACK and the batched GET_ROWS_BACK against
# the processor, the grad checks of MUL_MAT_ID and GET_ROWS, and lamplight/tests/moe-backward.py (a tiny MoE layer against
# PyTorch, CPU torch). Only when named in Standin-Runs (lt-moeb-cuda, lt-moeb-vk): never by default.
lt_moeb() { # name bindir dev
  named "$1" || return 0
  local RUNS_LIST=""  # this row was asked for: run all three parts
  [ -x "$2/test-backend-ops" ] && [ -f "$W/src/lamplight/tests/moe-backward.py" ] || { echo "$1: no build or no test source" | tee "$OUT/$1.txt"; return 0; }
  TO=900  t "$1-ops"  "$2/test-backend-ops" test -b "$3" -o MUL_MAT_ID_BACK,GET_ROWS_BACK
  TO=1500 t "$1-grad" "$2/test-backend-ops" grad -b "$3" -o MUL_MAT_ID,GET_ROWS
  # the pod image has no pip: get pip and numpy from apt first
  python3 -m pip --version > /dev/null 2>&1 || apt-get install -y -qq python3-pip python3-numpy > /dev/null 2>>"$OUT/pip.log"
  python3 -c 'import torch, numpy' 2>/dev/null || python3 -m pip install -q --break-system-packages --index-url https://download.pytorch.org/whl/cpu torch numpy > /dev/null 2>>"$OUT/pip.log" ||
    python3 -m pip install -q --break-system-packages torch numpy > /dev/null 2>>"$OUT/pip.log"
  TO=1200 t "$1-torch" env LT_BIN="$2" python3 "$W/src/lamplight/tests/moe-backward.py" "$W/src" "$3"
}
lt_moeb lt-moeb-cuda "$CU" CUDA0
[ "$HAVE_VK" = 1 ] && lt_moeb lt-moeb-vk "$VK" Vulkan0
# Lamplight 0329: the refusal dial on this card (lamplight/tests/refusal-dial.py): tiny made-up qwen35moe and qwen4exp brains
# with MTP (the projection against its formula, the routes, MTP), then the 27B (MTP head in its own file) and Qwen 4
# 35B-A3B (MTP inside). Only when named in Standin-Runs (lt-refusal-cuda, lt-refusal-vk): never by default.
lt_refusal() { # name bindir dev
  named "$1" || return 0
  local RUNS_LIST=""
  [ -f "$W/src/lamplight/tests/refusal-dial.py" ] || { echo "$1: no test source" | tee "$OUT/$1.txt"; return 0; }
  python3 -c 'import numpy, yaml' 2>/dev/null || apt-get install -y -qq python3-numpy python3-yaml > /dev/null 2>>"$OUT/apt.log"
  TO=1200 t "$1-tiny" env LT_BIN="$2" LT_NGL=99 python3 "$W/src/lamplight/tests/refusal-dial.py" "$W/src" "$W/$1-tiny" -dev "$3" -ngl 99
  [ -s "$M" ] && TO=1800 t "$1-27b" env LT_BIN="$2" LT_MODEL="$M" LT_MTP=1 LT_MD="$D" LT_ARGS="-ngl 99 -ngld 99 -dev $3 -devd $3" \
    python3 "$W/src/lamplight/tests/refusal-dial.py" "$W/src" "$W/$1-27b"
  [ -n "${Q4M:-}" ] && [ -s "$Q4M" ] && TO=1800 t "$1-q4" env LT_BIN="$2" LT_MODEL="$Q4M" LT_MTP=1 \
    LT_ARGS="--fit off -ngl 99 --n-cpu-moe 28 -dev $3" python3 "$W/src/lamplight/tests/refusal-dial.py" "$W/src" "$W/$1-q4"
  rm -rf "$W/$1-tiny" "$W/$1-27b" "$W/$1-q4"
}
lt_refusal lt-refusal-cuda "$CU" CUDA0
[ "$HAVE_VK" = 1 ] && lt_refusal lt-refusal-vk "$VK" Vulkan0
# Lamplight 0352/0353: the real Muse Glimmer 1.5 with its 1.5 picture reader (lamplight/tests/muse-glimmer-15-real.py): GUPPI
# on, no hand-set dials; text, a picture and a 10 s video; plan, speeds, answers. Only when named (lt-glimmer-cuda, lt-glimmer-vk).
lt_glimmer() { # name bindir dev [model]
  named "$1" || return 0
  local GLM="${4:-$GLM}"
  local RUNS_LIST="$1"
  [ -f "$W/src/lamplight/tests/muse-glimmer-15-real.py" ] || { mkdir -p "$W/src" && git -C "$W/src" init -q &&  # GitHub's builds: no source yet
    git -C "$W/src" fetch -q --depth 1 "https://github.com/$REPO" "$LAMPLIGHT_REF" && git -C "$W/src" checkout -q FETCH_HEAD; }
  [ -x "$2/llama-server" ] && [ -f "$W/src/lamplight/tests/muse-glimmer-15-real.py" ] || { echo "$1: no build or no test source" | tee "$OUT/$1.txt"; return 0; }
  [ -s "$GLM" ] && [ -s "$GLP" ] || { echo "$1: no Glimmer 1.5 files (see gl-download.log)" | tee "$OUT/$1.txt"; return 0; }
  command -v ffmpeg > /dev/null || apt-get install -y -qq ffmpeg > /dev/null 2>>"$OUT/apt.log"  # video frames (mtmd's ffmpeg helper)
  TO=2400 t "$1" python3 "$W/src/lamplight/tests/muse-glimmer-15-real.py" "$2" "$GLM" "$GLP" \
    "$(code_dir "$W/src")/tools/mtmd/test-1.jpeg" "$(code_dir "$W/src")/tools/mtmd/test-3.mp4" "$W/$1" -dev "$3"
  cp "$W/$1/result.json" "$OUT/$1.result.json" 2>/dev/null; cp "$W/$1/server.log" "$OUT/$1.server.log" 2>/dev/null
  rm -rf "$W/$1"
}
lt_glimmer lt-glimmer-cuda "$CU" CUDA0
[ "$HAVE_VK" = 1 ] && lt_glimmer lt-glimmer-vk "$VK" Vulkan0
[ -n "${GLS:-}" ] && lt_glimmer lt-glimmer-small-cuda "$CU" CUDA0 "$GLS"   # GL_QUANT_SMALL (UD-IQ3_XXS), whole on 16 GB
[ -n "${GLS:-}" ] && [ "$HAVE_VK" = 1 ] && lt_glimmer lt-glimmer-small-vk "$VK" Vulkan0 "$GLS"

PORT=8094
run() { # name bindir dev env args...
  local name=$1 bin=$2 dev=$3 envs=$4; shift 4
  want "$name" || return 0
  exe "$bin/llama-server" || { echo "$name: no server build"; return 0; }
  phase "run-$name"; printf 'env: %s\nargs: %s\n' "$envs" "$*" > "$OUT/$name.meta.txt"; rm -f "$OUT/$name.json"
  local pass
  for pass in $(seq 1 "${RUNS:-2}"); do   # a fresh server each pass: nothing to replay from an earlier identical reply
    env $envs "$bin/llama-server" -m "${RM:-$M}" --host 127.0.0.1 --port $PORT --no-webui -dev "$dev" "$@" \
      > "$OUT/$name.out.txt" 2>> "$OUT/$name.err.txt" < /dev/null &
    SP=$!
    local ok=0; for i in $(seq 1 300); do curl -fs localhost:$PORT/health > /dev/null && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 1.5; done
    if [ $ok = 1 ]; then
      [ "$pass" = 1 ] && curl -fs -X POST localhost:$PORT/context -H 'content-type: application/json' -d '{"guppi":true}' > "$OUT/$name.guppi.json" 2>/dev/null
      [ "$pass" = 1 ] && nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader > "$OUT/$name.mem.txt" 2>&1
      env ${CLIENT_ENV:-} APPEND=1 timeout 1500 "$PY" -I "$KIT/client.py" "$name" $PORT "$OUT/$name.json" "$KIT/readme-excerpt.txt" >> "$OUT/$name.client.txt" 2>&1 || echo "$name client failed"
    else echo "$name server did not start"; tail -8 "$OUT/$name.err.txt"; echo "no-start" > "$OUT/$name.fail.txt"; fi
    kill $SP 2>/dev/null; wait $SP 2>/dev/null; SP=""; sleep 2
    [ $ok = 1 ] || break
  done
  live; sleep 1
}
G="LLAMA_GUPPI=1"                                   # GUPPI on, Turbo off (no LLAMA_GUPPI_TURBO)
CAL="-ngl 99 -fa on -c 4096 -np 1"                  # the owner's reference flags (GUPPI off: LLAMA_GUPPI=0, 0324)
F="GGML_CUDA_FLYX_ROUNDS=1 GGML_CUDA_FLYX_STAGE_ONCE=1"
CU_MTP="-md $D --spec-type ngram-mod,draft-mtp --spec-draft-n-max 7 --spec-draft-p-min 0.3 --backend-sampling"
X="GGML_VK_EXACT_ROUNDS=1"
VK_MTP="-md $D --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.3"

CLIENT_ENV="KEYS=abcd" run cu-g-plain  "$CU" CUDA0 "$G $F"
CLIENT_ENV="KEYS=abcd" run cu-g-mtp    "$CU" CUDA0 "$G $F LLAMA_RS_REPLAY=1" $CU_MTP
CLIENT_ENV="KEYS=abc"  run cu-cal-plain "$CU" CUDA0 "LLAMA_GUPPI=0 $F" $CAL
CLIENT_ENV="KEYS=abc"  run cu-cal-mtp   "$CU" CUDA0 "LLAMA_GUPPI=0 $F LLAMA_RS_REPLAY=1" $CAL $CU_MTP
if [ "$HAVE_VK" = 1 ]; then
  CLIENT_ENV="KEYS=abcd" run vk-g-plain  "$VK" Vulkan0 "$G $X"
  CLIENT_ENV="KEYS=abcd" run vk-g-mtp    "$VK" Vulkan0 "$G $X" $VK_MTP
  CLIENT_ENV="KEYS=abc"  run vk-cal-plain "$VK" Vulkan0 "LLAMA_GUPPI=0 $X" $CAL
  CLIENT_ENV="KEYS=abc"  run vk-cal-mtp   "$VK" Vulkan0 "LLAMA_GUPPI=0 $X" $CAL $VK_MTP
fi
# extra rows a thread adds without changing this file: EXTRA_ROWS="name|cu or vk|env|args[|model];..." ($D = the 27B's MTP
# file). model: empty = the 27B, "qwen4" = Qwen 4 35B-A3B (MTP inside the file: --spec-type draft-mtp, no -md).
# $Q4OLD / $Q4NEW in args = Qwen's old / new Qwen 4 MTP head as an MTP-only file (-md $Q4NEW), made by q4-heads.sh in the
# shipped head's tensor types. KEYS=abc in env = only those prompts (default abcd). HOLD=off in env = the whole card
# from that row on (vram-hold stopped).
if [ -n "${EXTRA_ROWS:-}" ]; then
  IFS=';' read -ra rows <<< "$EXTRA_ROWS"
  for r in "${rows[@]}"; do IFS='|' read -r n be e a mo <<< "$r"; [ -z "$n" ] && continue; a=${a//\$D/$D}; RM=""
    # $Q4OLD / $Q4NEW: the MTP-only files q4-heads.sh makes (waits for it the first time a row needs one)
    case "$a" in *'$Q4OLD'*|*'$Q4NEW'*)
      if [ -n "$d6" ]; then phase q4heads-wait; wait $d6; d6=""; cat "$OUT/q4heads-check.txt" 2>/dev/null; fi
      a=${a//\$Q4OLD/$W/q4heads/old.gguf}; a=${a//\$Q4NEW/$W/q4heads/new.gguf}
      for f in $a; do case "$f" in "$W"/q4heads/*.gguf) [ -s "$f" ] || { echo "$n: $f missing (see q4heads-check.txt)"; continue 2; };; esac; done;;
    esac
    # KEYS=... in the env field picks the prompts for this row (client side, not passed to the server)
    # HOLD=off in the env field gives the whole card from this row on (the vram-hold stops)
    ck="abcd"; e2=""; for kv in $e; do case "$kv" in KEYS=*) ck=${kv#KEYS=};; HOLD=off) [ -n "$HOLD" ] && { kill $HOLD 2>/dev/null; wait $HOLD 2>/dev/null; HOLD=""; echo "vram-hold stopped: whole card from $n on" | tee -a "$OUT/hold.txt"; sleep 2; };; *) e2="$e2 $kv";; esac; done; e=$e2
    if [ "$mo" = qwen4 ]; then
      [ -n "$Q4M" ] && [ -s "$Q4M" ] || { echo "$n: no Qwen 4 model (download failed)"; continue; }; RM="$Q4M"
    fi
    if [ "$be" = vk ]; then CLIENT_ENV="KEYS=$ck" run "vk-$n" "$VK" Vulkan0 "$e" $a; else CLIENT_ENV="KEYS=$ck" run "cu-$n" "$CU" CUDA0 "$e" $a; fi
    RM=""
  done
fi

# tool-limits: the largest tool result and reply the 35B handles well with GUPPI on, Turbo off, nothing hand-set
if want tl-35b && [ -s "$T35" ] && [ -x "$CU/llama-server" ]; then
  TL="$KIT/tool-limits.py"; [ -s "$TL" ] || TL="$W/src/lamplight/bench/standin/tool-limits.py"
  [ -s "$TL" ] || { curl -fsSL --retry 4 "https://raw.githubusercontent.com/$REPO/$LAMPLIGHT_REF/lamplight/bench/standin/tool-limits.py" -o "$W/tool-limits.py"; TL="$W/tool-limits.py"; }
  phase run-tl-35b
  LLAMA_GUPPI=1 "$CU/llama-server" -m "$T35" --host 127.0.0.1 --port $PORT --no-webui -dev CUDA0 \
    > "$OUT/tl-35b.out.txt" 2> "$OUT/tl-35b.err.txt" < /dev/null & SP=$!
  ok=0; for i in $(seq 1 400); do curl -fs localhost:$PORT/health > /dev/null && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 1.5; done
  if [ $ok = 1 ]; then
    curl -fs -X POST localhost:$PORT/context -H 'content-type: application/json' -d '{"guppi":true}' > "$OUT/tl-35b.guppi.json" 2>/dev/null
    nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader > "$OUT/tl-35b.mem.txt" 2>&1
    timeout 4800 "$PY" -I "$TL" tl-35b $PORT "$OUT/tl-35b.tl" > "$OUT/tl-35b.client.txt" 2>&1 || echo "tl-35b client failed"
    grep -i "guppi\|spill\|over the card" "$OUT/tl-35b.err.txt" | head -40 > "$OUT/tl-35b.guppi-log.txt"
  else echo "tl-35b server did not start"; tail -8 "$OUT/tl-35b.err.txt"; echo "no-start" > "$OUT/tl-35b.fail.txt"; fi
  kill $SP 2>/dev/null; wait $SP 2>/dev/null; SP=""; live; sleep 3
elif want tl-35b; then echo "tl-35b: no brain file or no CUDA server"; echo "no-model" > "$OUT/tl-35b.fail.txt"; fi

# the full op checks against the processor (the longest part; the soft cap stops them first if money runs short)
exe "$CU/test-backend-ops" && TO=1500 t tbo-cuda "$CU/test-backend-ops" test -b CUDA0
exe "$VK/test-backend-ops" && [ "$HAVE_VK" = 1 ] && TO=1800 t tbo-vk "$VK/test-backend-ops" test -b Vulkan0
kill $SMI 2>/dev/null; SMI=""
"$PY" -I "$KIT/summarize.py" "$OUT" "$KIT/calibration.json" > "$OUT/summary.txt" 2>&1
cat "$OUT/summary.txt"
echo "done $(date -u +%FT%TZ)"
