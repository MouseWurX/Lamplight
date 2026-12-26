#!/usr/bin/env bash
# Lamplight 0299 grow-load bench, runs ON a rented NVIDIA pod through the stand-in kit ("Standin-Runs: kit:grow-load").
# Fetches the tested commit, builds llama-server and llama-grow-get (CUDA, with OpenSSL for Hugging Face's https), then
# run.py. The card is NOT held to 16 GB: this is the serverless shape (a card big enough for the whole brain), where a
# full load is the reference. Every process is stopped at the end (here, and the stand-in kit's cleanup).
set -uo pipefail
code_dir() { if [ -f "$1/llama.cpp/CMakeLists.txt" ]; then echo "$1/llama.cpp"; else echo "$1"; fi; }  # Lamplight 0452: llama.cpp's files live in llama.cpp/
OUT="${OUT:-/workspace/out}"; W="${W:-/workspace/w}"; REPO="${REPO:-MouseWurX/Lamplight}"; mkdir -p "$OUT" "$W"
phase() { echo "$1 $(date -u +%T)" >> "$OUT/STATUS"; echo "== phase $1"; }
phase grow-build
apt-get install -y -qq git cmake ninja-build libssl-dev python3 curl > /dev/null 2>>"$OUT/apt.log"
SRC="$W/src-grow"
mkdir -p "$SRC" && git -C "$SRC" init -q && git -C "$SRC" fetch -q --depth 1 "https://github.com/$REPO" "${LAMPLIGHT_REF:?}" &&
  git -C "$SRC" checkout -q FETCH_HEAD || { echo "CHECK - checkout of $LAMPLIGHT_REF failed" > "$OUT/summary.txt"; exit 1; }
CODE="$(code_dir "$SRC")"
cmake -S "$CODE" -B "$W/b-grow" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=OFF -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=native -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF \
  -DLLAMA_OPENSSL=ON > "$OUT/cmake-grow.log" 2>&1 &&
cmake --build "$W/b-grow" -j"$(nproc)" --target llama-server llama-grow-get > "$OUT/build-grow.log" 2>&1 ||
  { echo "CHECK - the build failed" > "$OUT/summary.txt"; tail -30 "$OUT/build-grow.log"; exit 1; }
git -C "$SRC" rev-parse --short HEAD | sed 's/^/built on the pod: /' > "$OUT/lamplight-commit.txt"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader > "$OUT/gpu.txt" 2>&1
free -g > "$OUT/ram.txt"; df -h "$W" >> "$OUT/ram.txt"
( while :; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | sed "s/^/$(date +%T),/"; sleep 2; done ) > "$OUT/smi.csv" &
SMI=$!
python3 -I "$SRC/lamplight/bench/grow-load/run.py" "$W/b-grow/bin" "$W" "$OUT"
kill $SMI 2>/dev/null
pkill -f grow-load/run.py 2>/dev/null; pkill -f llama-server 2>/dev/null; pkill -f llama-grow-get 2>/dev/null
exit 0
