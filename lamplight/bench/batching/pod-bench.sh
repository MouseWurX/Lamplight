#!/usr/bin/env bash
# Lamplight batching bench, runs ON an H200 pod. Lamplight 0279 batch-bench.
# Measures why 8 slots give only ~1.3x of 1 slot: engine alone (llama-batched-bench) vs the server loop,
# per-slot KV vs one shared pool (-kvu), q8_0 vs f16 KV, stock llama.cpp vs Lamplight, graph splits, nsys at 1 and 8 slots.
# Needs: MODEL_URL (a GGUF) or MODEL (a local path). Optional: CAP_USD (6), PRICE_PER_HR (4.00), OUT (/workspace/bb-out),
#        STOCK_TAG (b12359), LAMPLIGHT_REF (lamplight-next), QUICK=1 (8K prompts only).
set -uo pipefail
CAP_USD="${CAP_USD:-6}"; PRICE_PER_HR="${PRICE_PER_HR:-4.00}"
OUT="${OUT:-/workspace/bb-out}"; W=/workspace/bb; mkdir -p "$OUT" "$W"
STOCK_TAG="${STOCK_TAG:-b12359}"; LAMPLIGHT_REF="${LAMPLIGHT_REF:-lamplight-next}"
exec > >(tee -a "$OUT/run.log") 2>&1
echo "start $(date -u +%FT%TZ) cap \$$CAP_USD at \$$PRICE_PER_HR/h"

PIDS=()
cleanup() {
  for p in "${PIDS[@]:-}"; do [ -n "$p" ] && kill "$p" 2>/dev/null; done
  pkill -f llama-server 2>/dev/null; pkill -f llama-batched-bench 2>/dev/null; pkill -f 'nvidia-smi --query' 2>/dev/null
  echo "cleanup done $(date -u +%FT%TZ)"
}
trap cleanup EXIT INT TERM

# money cap: stop this pod when the cap is reached, even if the laptop side is gone
cap_s=$(python3 -c "print(int($CAP_USD/$PRICE_PER_HR*3600))")
( sleep "$cap_s"; echo "CAP REACHED, stopping pod"; touch "$OUT/CAP_REACHED"
  command -v runpodctl >/dev/null && [ -n "${RUNPOD_POD_ID:-}" ] && runpodctl stop pod "$RUNPOD_POD_ID" ) &
PIDS+=($!)

nvidia-smi --query-gpu=timestamp,power.draw,utilization.gpu,memory.used,clocks.sm --format=csv -l 1 > "$OUT/smi.csv" &
PIDS+=($!)

# ---- tools and builds
export DEBIAN_FRONTEND=noninteractive
command -v cmake >/dev/null || { apt-get update -qq && apt-get install -y -qq cmake ninja-build git curl > /dev/null; }
command -v ninja >/dev/null || apt-get install -y -qq ninja-build > /dev/null
build() { # dir
  cmake -S "$1" -B "$1/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=90 \
    -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF > "$OUT/cmake-$(basename "$1").log" 2>&1 &&
  cmake --build "$1/build" -j"$(nproc)" --target llama-batched-bench llama-server > "$OUT/build-$(basename "$1").log" 2>&1
}
[ -d "$W/stock" ] || git clone -q --depth 1 --branch "$STOCK_TAG" https://github.com/ggml-org/llama.cpp "$W/stock"
[ -d "$W/lamplight" ] || git clone -q --depth 1 --branch "$LAMPLIGHT_REF" https://github.com/MouseWurX/Lamplight "$W/lamplight"
( cd "$W/lamplight" && git rev-parse --short HEAD > "$OUT/lamplight-commit.txt" )
build "$W/stock" & b1=$!; build "$W/lamplight" & b2=$!
# model download runs alongside the builds
if [ -z "${MODEL:-}" ]; then
  MODEL="$W/model.gguf"
  [ -s "$MODEL" ] || curl -fL --retry 4 -s -o "$MODEL" "${MODEL_URL:?set MODEL_URL or MODEL}" || { echo "model download failed"; exit 1; }
fi
wait $b1 || { echo "stock build failed, see build-stock.log"; exit 1; }
wait $b2 || { echo "Lamplight build failed, see build-lamplight.log"; exit 1; }
echo "builds done $(date -u +%FT%TZ)"
BIN_stock="$W/stock/build/bin"; BIN_lamplight="$W/lamplight/build/bin"

# ---- engine alone: llama-batched-bench. Config = name engine kv pool
NPP="8192,32768"; [ "${QUICK:-0}" = 1 ] && NPP="8192"
CONFIGS="A stock q8_0 kvu
B stock q8_0 slot
C stock f16 kvu
D stock f16 slot
E lamplight q8_0 kvu
F lamplight f16 slot
G lamplight q8_0 slot
H lamplight q8_0 kvu GGML_CUDA_FA_VEC_ROWS=1"
echo "$CONFIGS" | while read -r name eng kv pool envs; do
  bin="BIN_$eng"; extra=""; [ "$pool" = kvu ] && extra="-kvu"
  for pp in ${NPP//,/ }; do
    for npl in 1,4,8,16,32 1,4,8,16; do   # if 32 slots do not fit in memory, retry up to 16
      top=${npl##*,}; ctx=$(( top * (pp + 256) ))
      echo "== $name $eng kv=$kv pool=$pool pp=$pp npl=$npl $(date -u +%T)"
      env ${envs:-} timeout 1500 "${!bin}/llama-batched-bench" -m "$MODEL" -ngl 99 -fa on -ctk "$kv" -ctv "$kv" $extra -c "$ctx" \
        -b 2048 -ub 512 -npp "$pp" -ntg 128 -npl "$npl" --output-format jsonl \
        > "$OUT/bb-$name-$pp.jsonl" 2> "$OUT/bb-$name-$pp.log" && break
      echo "$name pp=$pp npl=$npl failed or timed out"
    done
  done
done

# ---- server loop: the gather's real setup (stock, q8_0, per-slot) and Lamplight, real HTTP clients
for eng in stock lamplight; do
  for np in 1 8 16; do
    bin="BIN_$eng"; port=8090
    "${!bin}/llama-server" -m "$MODEL" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -np "$np" -c $(( np * 24576 )) \
      --port $port --no-webui > "$OUT/srv-$eng-$np.log" 2>&1 &
    sp=$!; PIDS+=($sp)
    for i in $(seq 1 180); do curl -fs "localhost:$port/health" >/dev/null && break; sleep 2; done
    python3 "$(dirname "$0")/load.py" --port $port --clients "$np" --tokens 256 --prompt-tokens 2000 > "$OUT/srv-$eng-$np.json" \
      || echo "server load $eng $np failed"
    kill $sp; wait $sp 2>/dev/null
  done
done

# ---- nsys kernel summaries at 1 and 8 slots (gather setup, decode only, short prompt)
if command -v nsys >/dev/null; then
  for np in 1 8; do
    timeout 600 nsys profile -o "$OUT/nsys-B-$np" --force-overwrite true -t cuda,nvtx --stats=false \
      "$BIN_stock/llama-batched-bench" -m "$MODEL" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 65536 -npp 2048 -ntg 256 -npl $np \
      > "$OUT/nsys-B-$np.log" 2>&1
    nsys stats -q -r cuda_gpu_kern_sum,cuda_api_sum -f csv -o "$OUT/nsys-B-$np" "$OUT/nsys-B-$np.nsys-rep" > /dev/null 2>&1
    rm -f "$OUT/nsys-B-$np.sqlite"
  done
else
  echo "no nsys on this image, skipping kernel summaries"
fi

python3 "$(dirname "$0")/summarize.py" "$OUT" > "$OUT/summary.txt"
cat "$OUT/summary.txt"
echo "done $(date -u +%FT%TZ)"; touch "$OUT/DONE"
