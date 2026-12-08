#!/usr/bin/env bash
# Lamplight batching bench, runs ON an H200 pod. Lamplight 0279 batch-bench.
# Measures why 8 slots give only ~1.3x of 1 slot: engine alone (llama-batched-bench) vs the server loop,
# per-slot KV vs one shared pool (-kvu), q8_0 vs f16 KV, stock llama.cpp vs Lamplight, graph splits, nsys at 1 and 8 slots.
# Needs: MODEL_URL (a GGUF) or MODEL (a local path). Optional: OUT (/workspace/bb-out),
#        STOCK_TAG (b12359), LAMPLIGHT_REF (lamplight-next), FULL=1 (also 32K prompts).
set -uo pipefail
OUT="${OUT:-/workspace/bb-out}"; W=/workspace/bb; mkdir -p "$OUT" "$W"
# the gather teacher, Inkling 2 Mini Heretic Q4_K_M (17.48 GB, sha256 5df3e717ba0d...)
MODEL_URL="${MODEL_URL:-https://huggingface.co/mradermacher/Inkling-2-Mini-Heretic-GGUF/resolve/acc19f8fa0e521be7a42c86ec19640df732f424c/Inkling-2-Mini-Heretic.Q4_K_M.gguf}"
STOCK_TAG="${STOCK_TAG:-b12359}"; LAMPLIGHT_REF="${LAMPLIGHT_REF:-lamplight-next}"
[ -n "${KIT:-}" ] || exec > >(tee -a "$OUT/run.log") 2>&1   # under the stand-in, its pod-bench.sh already logs
echo "start $(date -u +%FT%TZ)"

PIDS=()
cleanup() {
  for p in "${PIDS[@]:-}"; do [ -n "$p" ] && kill "$p" 2>/dev/null; done
  pkill -f llama-server 2>/dev/null; pkill -f llama-batched-bench 2>/dev/null; pkill -f 'nvidia-smi --query' 2>/dev/null; pkill -f 'nsys' 2>/dev/null
  echo "cleanup done $(date -u +%FT%TZ)"
}
trap 'cleanup; [ -s "$OUT/summary.json" ] || { python3 "$(dirname "$0")/summarize.py" "$OUT" > "$OUT/summary.txt" 2>&1; echo "{\"kit\": \"batching\"}" > "$OUT/summary.json"; }' EXIT
trap "exit 1" INT TERM

# the money cap and the file server live in start.sh
live() { python3 "$(dirname "$0")/summarize.py" "$OUT" RUNNING > "$OUT/summary.part" 2>&1 && mv "$OUT/summary.part" "$OUT/summary.txt"; }
phase() { echo "$1 $(date -u +%T)" >> "$OUT/STATUS"; echo "== phase $1"; }

nvidia-smi --query-gpu=timestamp,power.draw,utilization.gpu,memory.used,clocks.sm --format=csv -l 1 > "$OUT/smi.csv" &
PIDS+=($!)

phase building
# ---- tools and builds
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq > /dev/null 2>&1; apt-get install -y -qq cmake ninja-build git curl python3 > /dev/null 2>&1
# build for the card this pod got (90 = H200, 120 = RTX 5090, 89 = L40S)
CARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d " .")
case "$CARCH" in ""|*[!0-9]*) CARCH=90;; esac
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader > "$OUT/gpu.txt" 2>&1
# the 17.5 GB model needs a 24 GB+ card; the dispatcher may hand out a 16 GB RTX 5080 (Dec 8 run 4): stop at once
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
if [ -n "$MEM" ] && [ "$MEM" -lt 24000 ]; then
  echo "card too small for the model ($MEM MiB)"; printf 'Lamplight batching bench: CHECK - card too small (%s, %s MiB); push again for a bigger one\n' "$(cut -d, -f1 "$OUT/gpu.txt")" "$MEM" > "$OUT/summary.txt"
  echo '{"kit": "batching"}' > "$OUT/summary.json"; exit 1
fi
build() { # dir
  cmake -S "$1" -B "$1/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$CARCH \
    -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF > "$OUT/cmake-$(basename "$1").log" 2>&1 &&
  cmake --build "$1/build" -j"$(nproc)" --target llama-batched-bench llama-server > "$OUT/build-$(basename "$1").log" 2>&1
}
[ "${STOCK:-0}" = 1 ] && [ ! -d "$W/stock" ] && git clone -q --depth 1 --branch "$STOCK_TAG" https://github.com/ggml-org/llama.cpp "$W/stock"
# LAMPLIGHT_REF may be a branch or a commit
[ -d "$W/lamplight/.git" ] || { git -C "$W/lamplight" init -q 2>/dev/null || { mkdir -p "$W/lamplight" && git -C "$W/lamplight" init -q; }
  git -C "$W/lamplight" fetch -q --depth 1 https://github.com/MouseWurX/Lamplight "$LAMPLIGHT_REF" && git -C "$W/lamplight" checkout -q FETCH_HEAD; }
( cd "$W/lamplight" && git rev-parse --short HEAD > "$OUT/lamplight-commit.txt" )
# stock b12359 cannot load the gather teacher (unknown architecture inkling2_loop, Dec 8 run), so it is built only with STOCK=1
b1=""; [ "${STOCK:-0}" = 1 ] && { build "$W/stock" & b1=$!; }
build "$W/lamplight" & b2=$!
# model download runs alongside the builds
if [ -z "${MODEL:-}" ]; then
  MODEL="$W/model.gguf"
  [ -s "$MODEL" ] || curl -fL --retry 4 -s -o "$MODEL" "${MODEL_URL:?set MODEL_URL or MODEL}" || { echo "model download failed"; exit 1; }
fi
[ -z "$b1" ] || wait $b1 || { echo "stock build failed, see build-stock.log"; exit 1; }
wait $b2 || { echo "Lamplight build failed, see build-lamplight.log"; exit 1; }
echo "builds done $(date -u +%FT%TZ)"
phase "builds-done"
BIN_stock="$W/stock/build/bin"; BIN_lamplight="$W/lamplight/build/bin"

# ---- engine alone: llama-batched-bench. Config = name engine kv pool
NPP="2048"; [ "${FULL:-0}" = 1 ] && NPP="2048,8192,32768"   # 2048 matches the server-loop prompts
# most telling first, so a run stopped at its cap still answers: today's gather setup (B), then the pool, f16, Lamplight
# Dec 8 run 2: the engine alone scales (G: 8 slots 2.8x, 16 slots 3.8x) but the server only 1.8x, so the engine part is
# now just G at the server's prompt length; the rest with FULL=1 (stock rows also need STOCK=1)
CONFIGS="G lamplight q8_0 slot"
[ "${FULL:-0}" = 1 ] && CONFIGS="$CONFIGS
B stock q8_0 slot
A stock q8_0 kvu
D stock f16 slot
H lamplight q8_0 kvu GGML_CUDA_FA_VEC_ROWS=1
C stock f16 kvu
E lamplight q8_0 kvu
F lamplight f16 slot"
if [ "${MODE:-prefill}" = prefill ]; then
  # Dec 8 run 5 (RTX 5090): decode at 16 slots runs at ~20 t/s a slot in the server once prompts are done (~engine);
  # the server's loss is prompt work: prefill is only ~1,500-1,800 t/s in the engine too, flat over 1-32 slots.
  # So: prefill speed by ubatch size, then card kernel tables for one prefill and for 16-slot decode.
  phase prefill
  for ub in 512 1024 2048; do
    "$BIN_lamplight/llama-batched-bench" -m "$MODEL" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 16384 -b 2048 -ub $ub \
      -npp 2048,8192 -ntg 1 -npl 1 --output-format jsonl > "$OUT/pf-ub$ub.jsonl" 2> "$OUT/pf-ub$ub.log" || echo "prefill ub $ub failed"
  done
  phase nsys
  if ! command -v nsys > /dev/null; then
    cv=$(nvcc --version 2>/dev/null | grep -o 'release [0-9]*\.[0-9]*' | grep -o '[0-9]*\.[0-9]*' | tr . -)
    apt-get install -y -qq "cuda-nsight-systems-$cv" > "$OUT/nsys-install.log" 2>&1 || apt-get install -y -qq nsight-systems-cli >> "$OUT/nsys-install.log" 2>&1
    n=$(find /opt/nvidia /usr/local/cuda* -name nsys -type f -perm -u+x 2>/dev/null | head -1); [ -n "$n" ] && export PATH="$(dirname "$n"):$PATH"
  fi
  if command -v nsys > /dev/null; then
    nsys profile -o "$OUT/nsys-prefill" --force-overwrite true -t cuda --stats=false \
      "$BIN_lamplight/llama-batched-bench" -m "$MODEL" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 16384 -b 2048 -ub 512 -npp 8192 -ntg 1 -npl 1 \
      > "$OUT/nsys-prefill.log" 2>&1
    nsys profile -o "$OUT/nsys-decode16" --force-overwrite true -t cuda --stats=false \
      "$BIN_lamplight/llama-batched-bench" -m "$MODEL" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 40000 -npp 128 -ntg 128 -npl 16 \
      > "$OUT/nsys-decode16.log" 2>&1
    for n in prefill decode16; do
      nsys stats -q -r cuda_gpu_kern_sum,cuda_api_sum -f csv -o "$OUT/nsys-$n" "$OUT/nsys-$n.nsys-rep" > /dev/null 2>&1
      rm -f "$OUT/nsys-$n.sqlite" "$OUT/nsys-$n.nsys-rep"
    done
  else echo "no nsys (see nsys-install.log)"; fi
  python3 "$(dirname "$0")/summarize.py" "$OUT" > "$OUT/summary.txt"; echo '{"kit": "batching"}' > "$OUT/summary.json"
  exit 0
fi

phase engine-bench
echo "$CONFIGS" | while read -r name eng kv pool envs; do
  bin="BIN_$eng"; extra=""; [ "$pool" = kvu ] && extra="-kvu"
  for pp in ${NPP//,/ }; do
    for npl in 1,4,8,16,32 1,4,8,16; do   # if 32 slots do not fit in memory, retry up to 16
      top=${npl##*,}; ctx=$(( top * (pp + 256) ))
      phase "bb-$name-$pp-$npl"
      echo "== $name $eng kv=$kv pool=$pool pp=$pp npl=$npl $(date -u +%T)"
      env ${envs:-} timeout 1500 "${!bin}/llama-batched-bench" -m "$MODEL" -ngl 99 -fa on -ctk "$kv" -ctv "$kv" $extra -c "$ctx" \
        -b 2048 -ub 512 -npp "$pp" -ntg 128 -npl "$npl" --output-format jsonl \
        > "$OUT/bb-$name-$pp.jsonl" 2> "$OUT/bb-$name-$pp.log" && break
      echo "$name pp=$pp npl=$npl failed or timed out"
    done
  done
  live
done

phase server-loop
# ---- server loop, Lamplight, real HTTP clients. Where does the server lose half the engine's speed?
# VARIANTS="name|temperature|extra args;..." (run 3 used base, greedy=temp 0, bs=--backend-sampling, nocb=-nocb)
lscpu | grep -E 'Model name|^CPU\(s\)' >> "$OUT/gpu.txt"
# Dec 8 run 3 (L40S): greedy and --backend-sampling changed nothing, and the card is ~90% busy in the server's decode,
# so the extra time is card work. llama-server fits the model (common_fit, "with overrides"); batched-bench does not.
#   fitoff  -fit off: the placement batched-bench gets.   base logs at -lv 4 so the fit's choices are visible.
VARIANTS="${VARIANTS:-base|0.8|-lv 4;fitoff|0.8|-fit off}"
IFS=';' read -ra VLIST <<< "$VARIANTS"
for v in "${VLIST[@]}"; do
  IFS='|' read -r vn temp vargs <<< "$v"
  for np in 1 8 16; do
    port=8090; tag="lamplight-$vn-$np"; phase "srv-$tag"
    "$BIN_lamplight/llama-server" -m "$MODEL" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -np "$np" -c $(( np * 4096 )) $vargs \
      --port $port --no-webui > "$OUT/srv-$tag.log" 2>&1 &
    sp=$!; PIDS+=($sp)
    for i in $(seq 1 180); do curl -fs "localhost:$port/health" >/dev/null && break; sleep 2; done
    python3 "$(dirname "$0")/load.py" --port $port --clients "$np" --tokens 256 --prompt-tokens 2000 --temp "$temp" > "$OUT/srv-$tag.json" \
      || echo "server load $tag failed"
    kill $sp; wait $sp 2>/dev/null; live
  done
done

phase nsys
# ---- kernel summaries, engine alone vs the server, both at 16 slots (the CUDA image's apt repo has nsight-systems-cli)
command -v nsys >/dev/null || apt-get install -y -qq nsight-systems-cli > /dev/null 2>&1 || \
  { ls /opt/nvidia/nsight-systems*/bin/nsys > /dev/null 2>&1 && export PATH="$(dirname $(ls /opt/nvidia/nsight-systems*/bin/nsys | head -1)):$PATH"; }
if command -v nsys >/dev/null; then
  timeout 600 nsys profile -o "$OUT/nsys-bench-16" --force-overwrite true -t cuda --stats=false \
    "$BIN_lamplight/llama-batched-bench" -m "$MODEL" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 40000 -npp 2048 -ntg 128 -npl 16 \
    > "$OUT/nsys-bench-16.log" 2>&1
  # the server: start under nsys, load 16 clients, then stop (the profile covers load + prompts + decode)
  nsys launch --trace=cuda --session-new=srv -o "$OUT/nsys-server-16" "$BIN_lamplight/llama-server" -m "$MODEL" -ngl 99 -fa on \
    -ctk q8_0 -ctv q8_0 -np 16 -c 65536 --port 8091 --no-webui > "$OUT/nsys-server-16.log" 2>&1 &
  sp=$!; PIDS+=($sp)
  for i in $(seq 1 180); do curl -fs localhost:8091/health >/dev/null && break; sleep 2; done
  nsys start --session=srv > /dev/null 2>&1
  python3 "$(dirname "$0")/load.py" --port 8091 --clients 16 --tokens 256 --prompt-tokens 2000 > "$OUT/nsys-server-16.json"
  nsys stop --session=srv > /dev/null 2>&1; sleep 5; kill $sp 2>/dev/null; wait $sp 2>/dev/null
  for n in bench-16 server-16; do
    r=$(ls "$OUT"/nsys-$n*.nsys-rep 2>/dev/null | head -1); [ -n "$r" ] || continue
    nsys stats -q -r cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_time_sum -f csv -o "$OUT/nsys-$n" "$r" > /dev/null 2>&1
    rm -f "${r%.nsys-rep}.sqlite"
  done
else
  echo "no nsys on this image, skipping kernel summaries"
fi

python3 "$(dirname "$0")/summarize.py" "$OUT" > "$OUT/summary.txt"; echo '{"kit": "batching"}' > "$OUT/summary.json"
cat "$OUT/summary.txt"
echo "done $(date -u +%FT%TZ)"
