#!/usr/bin/env bash
# gemma4cu: does Lamplight's CUDA build write broken words with Gemma 4 E4B Q4_0, and does stock llama.cpp?
# Bob's tool jobs (handoffs #89) got broken replies on release 55 CUDA ("I will list the user. The user wants to list
# file...") but clean ones on Vulkan, same file and settings. Each row: a fresh server, three greedy prompts (short,
# ~3.3K and ~6K tokens, past Gemma 4's 512-token sliding window), the replies saved as each row ends.
# Runs under the stand-in: "Standin: go" + "Standin-Runs: kit:gemma4cu [rows]". No builds: the release tarballs.
# Rows (default all, in this order):
#   L   Lamplight release (G4_REL, default lamplight-55b12359), GUPPI default, nothing hand-set
#   L0  the same, LLAMA_GUPPI=0, -fa on -c 32768 (no GUPPI dials)
#   LP  LLAMA_GUPPI=0 LLAMA_KQ_MASK_POS=1 -fa on -c 32768 (0026's position mask alone)
#   LT  GUPPI default + LLAMA_KQ_MASK_POS=0 (GUPPI with the mask as a table)
#   S   stock llama.cpp (STOCK_TAG, default b12359, ggml-org's Ubuntu CUDA 12 build), -fa on -c 32768
#   SA  stock, -c 32768 (flash attention auto)
#   P1/P2/P8  LP with -ub/-b 1024 / 2048 / 8192 (CUDA scans the mask for skippable tiles from 1024 query rows on)
#   T2/T8     L0 (mask as a table) with -ub/-b 2048 / 8192
#   OPS  builds the tested commit's test-backend-ops for this card and runs the position-mask flash attention cases
#        against the processor (test_flash_attn_ext_pos: Gemma 4's 256 / 512 heads, GQA 4, window 0 / 512)
set -uo pipefail
OUT="${OUT:-/workspace/out}"; W="${W:-/workspace/w}"; HERE="$(cd "$(dirname "$0")" && pwd)"; mkdir -p "$OUT" "$W"
REL="${G4_REL:-lamplight-55b12359}"; REL_SHA="${G4_REL_SHA:-aac9391c981ae2f321e1c93cc046b29ecd868aa23336833c04ade125c49247b1}"
STOCK_TAG="${STOCK_TAG:-b12359}"; PORT=8460
M_URL="https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF/resolve/8903cb408c7df39cde2ed15fac397e6d7be92951/gemma-4-E4B-it-Q4_0.gguf"
ASKED=$(printf '%s\n' ${RUNS_LIST:-} | grep -v '^kit:' | tr '\n' ' '); ROWS="${G4_ROWS:-${ASKED:-L L0 LP LT S SA}}"
SP=""; cleanup() { [ -n "$SP" ] && kill "$SP" 2>/dev/null; pkill -f llama-server 2>/dev/null; }
trap 'cleanup; python3 -I "$HERE/summarize.py" "$OUT" > "$OUT/summary.txt" 2>&1' EXIT
phase() { echo "$1 $(date -u +%T)" >> "$OUT/STATUS"; echo "== phase $1"; }
live() { PARTIAL=1 python3 -I "$HERE/summarize.py" "$OUT" > "$OUT/summary.part" 2>&1 && mv "$OUT/summary.part" "$OUT/summary.txt"; }

phase g4-setup
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq > "$OUT/apt.log" 2>&1; apt-get install -y -qq curl unzip python3 libgomp1 > /dev/null 2>>"$OUT/apt.log"
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader > "$OUT/gpu.txt" 2>&1; cat "$OUT/gpu.txt"
curl -fL --retry 4 -s -o "$W/g4.gguf" "$M_URL" & d1=$!
# Lamplight's release tarball, checked against its sha256
LD="$W/lamplight"; mkdir -p "$LD"
curl -fL --retry 4 -s -o "$W/l.tgz" "https://github.com/MouseWurX/Lamplight/releases/download/$REL/$REL-linux-x64.tar.gz" &&
  echo "$REL_SHA  $W/l.tgz" | sha256sum -c - > "$OUT/lamplight-sha.txt" 2>&1 && tar -xzf "$W/l.tgz" -C "$LD" || echo "lamplight $REL: download or sha256 failed" | tee "$OUT/lamplight.fail.txt"
LBIN=$(dirname "$(find "$LD" -name llama-server -type f | head -1)" 2>/dev/null)
# stock: ggml-org's Ubuntu CUDA build of the same tag, the oldest CUDA version offered (the pod has the CUDA 12 runtime)
SD="$W/stock"; mkdir -p "$SD"
SURL=$(curl -fsSL --retry 4 "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/$STOCK_TAG" | python3 -c "
import json,sys,re
a=[x for x in json.load(sys.stdin)['assets'] if re.match(r'llama-.*-bin-ubuntu-cuda-[0-9.]+-x64\.(zip|tar\.gz)$', x['name'])]
a.sort(key=lambda x: [int(p) for p in re.search(r'cuda-([0-9.]+)-x64', x['name']).group(1).split('.') if p.isdigit()])
print(a[0]['browser_download_url'] if a else '')")
echo "stock build: ${SURL:-none}" | tee "$OUT/stock-url.txt"
if [ -n "$SURL" ]; then curl -fL --retry 4 -s -o "$W/s.pkg" "$SURL" && case "$SURL" in *.zip) unzip -q -o "$W/s.pkg" -d "$SD";; *) tar -xzf "$W/s.pkg" -C "$SD";; esac; fi
SBIN=$(dirname "$(find "$SD" -name llama-server -type f | head -1)" 2>/dev/null)
wait $d1 || echo "model download failed" | tee "$OUT/model.fail.txt"
ls -la "$W/g4.gguf" >> "$OUT/gpu.txt" 2>&1
{ echo "lamplight: $REL at $LBIN"; [ -n "$LBIN" ] && "$LBIN/llama-server" --version 2>&1 | tail -2; echo "stock: $STOCK_TAG at $SBIN"; [ -n "$SBIN" ] && LD_LIBRARY_PATH="$SBIN" "$SBIN/llama-server" --version 2>&1 | tail -2; } > "$OUT/versions.txt"
cat "$OUT/versions.txt"

row() { # name bin env args
  local n=$1 b=$2 e=$3 a=$4
  [ -n "$b" ] && [ -x "$b/llama-server" ] || { echo "no server for $n" > "$OUT/$n.fail.txt"; return; }
  phase "g4-$n"
  env $e LD_LIBRARY_PATH="$b" "$b/llama-server" -m "$W/g4.gguf" --host 127.0.0.1 --port $PORT --no-webui -np 1 -dev CUDA0 $a \
    > "$OUT/$n.server.txt" 2>&1 < /dev/null & SP=$!
  local ok=0; for i in $(seq 1 200); do curl -fs localhost:$PORT/health > /dev/null && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 1.5; done
  if [ $ok = 1 ]; then echo "$e | $a" > "$OUT/$n.meta.txt"; timeout 1500 python3 -I "$HERE/load.py" $PORT "$OUT/$n.json" > "$OUT/$n.client.txt" 2>&1 || echo "client failed" >> "$OUT/$n.fail.txt"
  else echo "server did not start: $(grep -m1 -E 'error|ASSERT|failed' "$OUT/$n.server.txt")" > "$OUT/$n.fail.txt"; fi
  grep -E 'guppi|MASK_POS|flash|pruned' "$OUT/$n.server.txt" | head -40 > "$OUT/$n.notes.txt"
  kill $SP 2>/dev/null; wait $SP 2>/dev/null; SP=""; live; sleep 2
}
for r in $ROWS; do case $r in
  L)  row L  "$LBIN" "LLAMA_GUPPI=1" "";;
  L0) row L0 "$LBIN" "LLAMA_GUPPI=0" "-fa on -c 32768";;
  LP) row LP "$LBIN" "LLAMA_GUPPI=0 LLAMA_KQ_MASK_POS=1" "-fa on -c 32768";;
  LT) row LT "$LBIN" "LLAMA_GUPPI=1 LLAMA_KQ_MASK_POS=0" "";;
  S)  row S  "$SBIN" "X=1" "-fa on -c 32768";;
  SA) row SA "$SBIN" "X=1" "-c 32768";;
  P1) row P1 "$LBIN" "LLAMA_GUPPI=0 LLAMA_KQ_MASK_POS=1" "-fa on -c 32768 -ub 1024 -b 1024";;
  P2) row P2 "$LBIN" "LLAMA_GUPPI=0 LLAMA_KQ_MASK_POS=1" "-fa on -c 32768 -ub 2048 -b 2048";;
  P8) row P8 "$LBIN" "LLAMA_GUPPI=0 LLAMA_KQ_MASK_POS=1" "-fa on -c 32768 -ub 8192 -b 8192";;
  T2) row T2 "$LBIN" "LLAMA_GUPPI=0 LLAMA_KQ_MASK_POS=0" "-fa on -c 32768 -ub 2048 -b 2048";;
  T8) row T8 "$LBIN" "LLAMA_GUPPI=0 LLAMA_KQ_MASK_POS=0" "-fa on -c 32768 -ub 8192 -b 8192";;
  OPS) phase g4-ops
    apt-get install -y -qq git cmake ninja-build > /dev/null 2>>"$OUT/apt.log"
    CARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d " ."); J=$(( $(nproc) > 48 ? 48 : $(nproc) ))
    mkdir -p "$W/src" && git -C "$W/src" init -q && git -C "$W/src" fetch -q --depth 1 "https://github.com/${REPO:-MouseWurX/Lamplight}" "${LAMPLIGHT_REF:?}" &&
      git -C "$W/src" checkout -q FETCH_HEAD; C="$W/src"; [ -f "$W/src/llama.cpp/CMakeLists.txt" ] && C="$W/src/llama.cpp"
    ( cmake -S "$C" -B "$W/ops" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$CARCH \
        -DLLAMA_BUILD_TESTS=ON -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_UI=OFF > "$OUT/ops-cmake.log" 2>&1 &&
      cmake --build "$W/ops" -j$J --target test-backend-ops > "$OUT/ops-build.log" 2>&1 ) || echo "ops build failed: $(tail -3 "$OUT/ops-build.log")" | tee "$OUT/OPS.fail.txt"
    [ -x "$W/ops/bin/test-backend-ops" ] && timeout 1200 "$W/ops/bin/test-backend-ops" test -b CUDA0 -o FLASH_ATTN_EXT -p 'n_swa=' > "$OUT/OPS.txt" 2>&1
    grep -E 'FLASH_ATTN_EXT\(|tests passed|FAIL' "$OUT/OPS.txt" | head -60 > "$OUT/OPS.short.txt"; cat "$OUT/OPS.short.txt"; live;;
  *) echo "unknown row $r";;
esac; done
phase g4-done
