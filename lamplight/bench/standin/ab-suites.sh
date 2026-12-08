# A/B suites on the stand-in pod (Lamplight 0302, kit only): Avalon vs Lamplight on the same card and the same Qwen 4
# file (av-35b), and the card test of every off-by-default speed key, one key a row (sw-35b, sw-27b). Sourced by pod-bench.sh
# when Standin-Runs names av-35b; uses its run helpers ($OUT, $W, $KIT, $CU, $PORT, phase, live, want).
# The card is held to the desktop's 16 GB (vram-hold) for every row of both engines.
# Brain: unsloth Qwen4-35B-A3B UD-Q4_K_XL (the file of our desktop runs). MTP: ggml-org's Q8_0 head (the one Avalon ships
# for Qwen 4), the same file for both engines. Avalon is built from AV_REF (a fixed commit, so a rerun compares the same).
# Rows (each: short code prompt a, then prompt d = a ~32K-token read; greedy, 512 / 32 words out, 2 timed runs):
#   av-plain / av-mtp       Avalon at its own advice for 12-16 GB (-ub 16384, draft 2), chat memory q8_0/q8_0
#   av-mtp-q4v              Avalon exactly as it publishes (V at 4 bits: lossy, compare with our Turbo only)
#   ll-g-plain / ll-g-mtp   Lamplight, GUPPI on, Turbo off, nothing hand-set (MTP head via -md, draft 2)
#   ll-ub-N                 Lamplight, GUPPI on, lab A/B of the reading step N (LLAMA_GUPPI_UBATCH, tests only) with
#                           borrowed reading (0048) where N is over GUPPI's own pick: feeds the GUPPI step tuner
#   ll-ub16k-mtp            the best guess of what GUPPI should pick: 16K step + borrowing + MTP draft 2
# Words: every MTP row against its own engine's plain row (av-summary.py); Lamplight's against Avalon's for information.
AV_REF="${AV_REF:-2526ed9b}"
AV_HF="${AV_HF:-unsloth/Qwen4-35B-A3B-GGUF}"; AV_QUANT="${AV_QUANT:-UD-Q4_K_XL}"
AV_MTP_URL="${AV_MTP_URL:-https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Q8_0.gguf}"
A35="$W/a35"; AMTP="$W/a35-mtp.gguf"; AVB="$W/avalon/build/bin"

av_fetch() { # every part of the quant (a split file loads from its first part)
  mkdir -p "$A35"
  curl -fsSL --retry 4 "https://huggingface.co/api/models/$AV_HF" | python3 -c "
import json,sys; q=sys.argv[1]
fs=sorted(s['rfilename'] for s in json.load(sys.stdin).get('siblings',[]) if s['rfilename'].endswith('.gguf') and q in s['rfilename'] and 'mmproj' not in s['rfilename'])
print('\n'.join(fs))" "$AV_QUANT" > "$OUT/av-model-files.txt"
  [ -s "$OUT/av-model-files.txt" ] || { echo "av: no $AV_QUANT file in $AV_HF"; return 1; }
  while read -r f; do dl "https://huggingface.co/$AV_HF/resolve/main/$f" "$A35/$(basename "$f")"; done < "$OUT/av-model-files.txt"
  dl "$AV_MTP_URL" "$AMTP"
}
av_build() {
  apt-get install -y -qq git cmake ninja-build > /dev/null 2>>"$OUT/apt.log"
  git -C "$W" clone -q --filter=blob:none https://github.com/freriadoc/Avalon.git avalon && git -C "$W/avalon" checkout -q "$AV_REF" || { echo "av: Avalon checkout failed"; return 1; }
  git -C "$W/avalon" rev-parse --short HEAD > "$OUT/avalon-commit.txt"
  cmake -S "$W/avalon" -B "$W/avalon/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=${CARCH:-120} \
    -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF > "$OUT/cmake-avalon.log" 2>&1 &&
  cmake --build "$W/avalon/build" -j"${J:-8}" --target llama-server > "$OUT/build-avalon.log" 2>&1 || { echo "av: Avalon build failed"; tail -20 "$OUT/build-avalon.log"; return 1; }
}

av_run() { # name bindir env args...   (like run(), with the Qwen 4 file)
  local name=$1 bin=$2 envs=$3; shift 3
  [ -x "$bin/llama-server" ] || { echo "$name: no server build"; echo "no-build" > "$OUT/$name.fail.txt"; return 0; }
  local m="${AB_MODEL:?}"
  phase "run-$name"; printf 'env: %s\nargs: %s\n' "$envs" "$*" > "$OUT/$name.meta.txt"
  env $envs "$bin/llama-server" -m "$m" --host 127.0.0.1 --port $PORT --no-webui --jinja -np 1 "$@" \
    > "$OUT/$name.out.txt" 2> "$OUT/$name.err.txt" < /dev/null &
  SP=$!
  local ok=0; for i in $(seq 1 600); do curl -fs localhost:$PORT/health > /dev/null && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 1.5; done
  if [ $ok = 1 ]; then
    curl -fs -X POST localhost:$PORT/context -H 'content-type: application/json' -d '{"guppi":true}' > "$OUT/$name.guppi.json" 2>/dev/null
    nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader > "$OUT/$name.mem.txt" 2>&1
    RUNS=${AB_RUNS:-2} KEYS=${AB_KEYS:-ad} LONG_TOKENS=${AB_LONG:-32000} timeout 1800 python3 -I "$KIT/client.py" "$name" $PORT "$OUT/$name.json" "$KIT/readme-excerpt.txt" > "$OUT/$name.client.txt" 2>&1 || echo "$name client failed"
  else echo "$name server did not start"; tail -8 "$OUT/$name.err.txt"; echo "no-start" > "$OUT/$name.fail.txt"; fi
  kill $SP 2>/dev/null; wait $SP 2>/dev/null; SP=""
  python3 -I "$AB_PY" "$OUT" > "$OUT/ab-summary.txt" 2>&1
  live; sleep 3
}

av_rows() {
  [ -s "$OUT/av-model-files.txt" ] || { echo "av: no model"; return 0; }
  AB_MODEL="$A35/$(basename "$(head -1 "$OUT/av-model-files.txt")")"
  local AV_E="GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB=256"      # Avalon's installer sets this for Qwen 4
  local AV_C="-c 65536 -b 16384 -ub 16384 -fa on -ctk q8_0 -ctv q8_0"
  local AV_M="-md $AMTP --spec-type draft-mtp --spec-draft-n-max 2 -ubd 1024 -ctkd q8_0 -ctvd q8_0"
  local G="LLAMA_GUPPI=1"
  local LL_M="-md $AMTP --spec-type draft-mtp --spec-draft-n-max 2"
  # Lamplight first: its build is ready before Avalon's
  av_run ll-g-plain "$CU" "$G"
  av_run ll-g-mtp   "$CU" "$G LLAMA_RS_REPLAY=1" $LL_M
  # Dec 8: GUPPI's step tuner (on by default) reads a fresh server's first long prompt from step 256 (298 tok/s)
  av_run ll-notune  "$CU" "$G LLAMA_GUPPI_STEP_TUNE=0"
  # Dec 8: where MTP's prompt pass spends its time at steps other than 2048/4096 (GUPPI thread's ask; -lv 4 logs)
  av_run ll-mtp16k-diag "$CU" "$G LLAMA_GUPPI_STEP_MAX=16384" -lv 4
  # MTP guesses a round: GUPPI's n3 against Avalon's n2 (with the experts in RAM, a longer check touches more of them)
  av_run ll-mtp-n2 "$CU" "$G" --spec-draft-n-max 2
  for ub in ${AV_UB_LIST:-256 1024 4096 8192 16384}; do
    local b=""; [ "$ub" -gt 2048 ] && b="LLAMA_MOE_CACHE_BORROW=1 LLAMA_MOE_CACHE_BORROW_UB=$ub"
    av_run "ll-ub-$ub" "$CU" "$G LLAMA_GUPPI_UBATCH=$ub $b"
  done
  # the sweep's winners together (same words, Dec 7 sw-35b): 0109 register RAM, 0057 pinned upload, 0191, 0197
  local WIN="LLAMA_MOE_REGISTER_RAM=1 LLAMA_MOE_PINNED_UPLOAD=1 LLAMA_PLE_GATE_FIRST=1 GGML_ALLOC_PLAN=1"
  av_run ll-win "$CU" "$G $WIN"
  av_run ll-win-ub4096 "$CU" "$G $WIN LLAMA_GUPPI_UBATCH=4096"
  av_run ll-win-ub16k "$CU" "$G $WIN LLAMA_GUPPI_UBATCH=16384 LLAMA_MOE_CACHE_BORROW=1 LLAMA_MOE_CACHE_BORROW_UB=16384"
  av_run ll-ub16k-mtp "$CU" "$G LLAMA_GUPPI_UBATCH=16384 LLAMA_MOE_CACHE_BORROW=1 LLAMA_MOE_CACHE_BORROW_UB=16384 LLAMA_RS_REPLAY=1" $LL_M
  av_run av-plain   "$AVB" "$AV_E" $AV_C
  av_run av-mtp     "$AVB" "$AV_E" $AV_C $AV_M
  av_run av-mtp-q4v "$AVB" "$AV_E" -c 262144 -b 16384 -ub 16384 -fa on -ctk q8_0 -ctv q4_0 $AV_M
  av_run av-ub-4096 "$AVB" "$AV_E" -c 65536 -b 4096 -ub 4096 -fa on -ctk q8_0 -ctv q8_0
}

# sweeps: one row per line of sweep-<suite>.txt, "name|env|args" (first line = the base every row's words are compared
# with; $MTP = the MTP head file). GUPPI on and Turbo off in every row, as in every bench; a key alone on top.
sweep_rows() { # suite model
  local suite=$1; AB_MODEL=$2; local AB_RUNS=1; local f="$W/sweep-$suite.txt"
  curl -fsSL --retry 4 "https://raw.githubusercontent.com/$REPO/$LAMPLIGHT_REF/lamplight/bench/standin/sweep-$suite.txt" -o "$f" || { echo "sw-$suite: no list"; return 0; }
  [ -s "$AB_MODEL" ] || { echo "sw-$suite: no model"; return 0; }
  while IFS='|' read -r n e a be; do
    case "$n" in ''|'#'*) continue;; esac
    a=${a//\$MTP/$SW_MTP}
    # a 4th field "vk" runs the row on the Vulkan build (Lamplight 0322: CUDA and Vulkan side by side)
    local bin="$CU"; [ "$be" = vk ] && bin="$VK"
    av_run "$suite-$n" "$bin" "LLAMA_GUPPI=1 $e" $a < /dev/null
  done < "$f"
}

# pf-35b: where the time goes, kernel by kernel, for Avalon and Lamplight on the same card and file (Nsight Systems).
# Per row: a warm-up, then capture R = one ~8K-token read (1 word out), capture W = a short prompt, 256 words out.
# Tables (top kernels by GPU time, and GPU busy vs wall time) go into ab-summary.txt, so they stream live.
pf_tools() {
  local nb; nb=$(ls -d /opt/nvidia/nsight-systems*/*/bin /opt/nvidia/nsight-systems*/bin /usr/local/cuda/bin 2>/dev/null | tr '\n' ':')
  export PATH="$PATH:$nb"
  command -v nsys > /dev/null && return 0
  apt-get update -qq > /dev/null 2>&1
  local cands; cands=$(apt-cache search --names-only 'nsight-systems' 2>/dev/null | awk '{print $1}')
  echo "pf: nsight packages: $(echo $cands | tr '\n' ' ')" >> "$OUT/apt.log"
  local pkg
  for pkg in $(echo "$cands" | grep -E '^cuda-nsight-systems-[0-9]' | sort -V | tail -1) \
             $(echo "$cands" | grep -E '^nsight-systems-[0-9]' | sort -V | tail -1) \
             $(echo "$cands" | grep -xE 'nsight-systems(-cli)?' | tail -1); do
    apt-get install -y -qq "$pkg" > /dev/null 2>>"$OUT/apt.log" || continue
    nb=$(ls -d /opt/nvidia/nsight-systems*/*/bin /opt/nvidia/nsight-systems*/bin /usr/local/cuda/bin 2>/dev/null | tr '\n' ':')
    export PATH="$PATH:$nb"
    command -v nsys > /dev/null && { echo "pf: nsys from $pkg" >> "$OUT/apt.log"; return 0; }
  done
  echo "pf: no nsys (tried: $(echo $cands | tr '\n' ' '))" | tee -a "$OUT/ab-summary.txt"; return 1
}
pf_ask() { # port kind(R|W)
  python3 -I - "$1" "$2" "$KIT/readme-excerpt.txt" <<'PY'
import json, sys, time, urllib.request
port, kind, rp = sys.argv[1], sys.argv[2], sys.argv[3]
readme = open(rp, encoding="utf-8").read()
text = ("\n\n".join(f"Part {i+1}.\n{readme}" for i in range(8)) + "\n\nIn one sentence, what is this about?") if kind == "R" \
       else "Write a Python function that parses an ISO 8601 date string without using datetime, with tests."
body = {"model": "m", "messages": [{"role": "user", "content": text}], "temperature": 0, "top_k": 1,
        "max_tokens": 1 if kind == "R" else 256, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}
t = time.time()
r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
    data=json.dumps(body).encode(), headers={"content-type": "application/json"}), timeout=900))
tm = r.get("timings", {})
print(json.dumps({"kind": kind, "wall_s": round(time.time() - t, 3), "pp": tm.get("prompt_n"), "pp_ms": tm.get("prompt_ms"),
                  "gen": tm.get("predicted_n"), "gen_ms": tm.get("predicted_ms")}))
PY
}
pf_row() { # name bindir env args...
  local name=$1 bin=$2 envs=$3; shift 3
  [ -x "$bin/llama-server" ] || { echo "$name: no build" >> "$OUT/ab-summary.txt"; return 0; }
  phase "pf-$name"
  env $envs nsys launch --session-new="pf$name" -t cuda,nvtx --wait=primary "$bin/llama-server" -m "${AB_MODEL:?}" \
    --host 127.0.0.1 --port $PORT --no-webui --jinja -np 1 "$@" > "$OUT/pf-$name.out.txt" 2> "$OUT/pf-$name.err.txt" < /dev/null &
  SP=$!
  local ok=0; for i in $(seq 1 600); do curl -fs localhost:$PORT/health > /dev/null && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 1.5; done
  if [ $ok = 1 ]; then
    pf_ask $PORT W > /dev/null 2>&1; pf_ask $PORT R > /dev/null 2>&1          # warm-up: experts, graphs
    for k in R W; do
      nsys start --session="pf$name" -o "$OUT/pf-$name-$k" > /dev/null 2>&1
      pf_ask $PORT $k > "$OUT/pf-$name-$k.json" 2>&1
      nsys stop --session="pf$name" > /dev/null 2>&1
      nsys stats -q -r cuda_gpu_kern_sum -f csv -o "$OUT/pf-$name-$k" "$OUT/pf-$name-$k.nsys-rep" > /dev/null 2>&1
    done
  else echo "pf-$name: server did not start" >> "$OUT/ab-summary.txt"; tail -5 "$OUT/pf-$name.err.txt"; fi
  # nsys launch's server is its child, not $SP: end the session and the server, then wait until it has let go of the card
  # (Dec 8: the next rows failed to load on the memory it still held)
  nsys shutdown --session="pf$name" > /dev/null 2>&1; kill $SP 2>/dev/null; pkill -f "nsys.*pf$name" 2>/dev/null
  pkill -f "llama-server.*--port $PORT" 2>/dev/null
  for i in $(seq 1 60); do pgrep -f "llama-server.*--port $PORT" > /dev/null || break; sleep 1; done
  pkill -9 -f "llama-server.*--port $PORT" 2>/dev/null; wait $SP 2>/dev/null; SP=""; sleep 3
  python3 -I "$W/pf-summary.py" "$OUT" >> "$OUT/pf.part" 2>&1; mv "$OUT/pf.part" "$OUT/ab-summary.txt"
  rm -f "$OUT"/pf-*.nsys-rep "$OUT"/pf-*.sqlite   # big; the csv keeps the kernels
  live; sleep 3
}
pf_rows() {
  [ -s "$OUT/av-model-files.txt" ] || { echo "pf: no model"; return 0; }
  AB_MODEL="$A35/$(basename "$(head -1 "$OUT/av-model-files.txt")")"
  pf_tools || return 0
  curl -fsSL --retry 4 "https://raw.githubusercontent.com/$REPO/$LAMPLIGHT_REF/lamplight/bench/standin/pf-summary.py" -o "$W/pf-summary.py"
  # Avalon first (the reference); Lamplight's rows with the step tuner off, so the capture is one fixed step's kernels
  pf_row av "$AVB" "GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB=256" -c 65536 -b 4096 -ub 4096 -fa on -ctk q8_0 -ctv q8_0
  pf_row ll4k "$CU" "LLAMA_GUPPI=1 LLAMA_GUPPI_STEP_TUNE=0 LLAMA_GUPPI_UBATCH=4096"
  pf_row ll "$CU" "LLAMA_GUPPI=1 LLAMA_GUPPI_STEP_TUNE=0"
}
