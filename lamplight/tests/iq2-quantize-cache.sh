#!/usr/bin/env bash
# Lamplight 0218 test: build iq2-quantize-cache.cpp against two built checkouts (with 0218 and without) and check
# that every IQ2_XXS / IQ2_XS / IQ2_S case gives the same bytes; prints both times.
#   lamplight/tests/iq2-quantize-cache.sh <checkout with 0218, built> <checkout without, built> [rows] [cols]
set -euo pipefail
NEW=$(cd "$1" && pwd); OLD=$(cd "$2" && pwd)
# Lamplight 0452: a Lamplight checkout keeps llama.cpp's files (and the build) in llama.cpp/
[ -f "$NEW/llama.cpp/CMakeLists.txt" ] && NEW="$NEW/llama.cpp"; [ -f "$OLD/llama.cpp/CMakeLists.txt" ] && OLD="$OLD/llama.cpp"; ROWS=${3:-512}; COLS=${4:-4096}
HERE=$(cd "$(dirname "$0")" && pwd); WORK=$(mktemp -d)
for side in NEW OLD; do
  d=${!side}
  g++ -O2 -std=c++17 -I"$d/ggml/include" "$HERE/iq2-quantize-cache.cpp" -o "$WORK/$side" \
      -L"$d/build/bin" -lggml -lggml-base -Wl,-rpath,"$d/build/bin"
  "$WORK/$side" "$ROWS" "$COLS" > "$WORK/$side.txt"
  echo "== $side ($d)"; cat "$WORK/$side.txt"
done
if diff <(awk '/hash/{print $1,$2,$3,$5}' "$WORK/NEW.txt") <(awk '/hash/{print $1,$2,$3,$5}' "$WORK/OLD.txt") >/dev/null; then
  echo "PASS same bytes in every case"
else
  echo "FAIL bytes differ"; diff <(awk '/hash/{print $1,$2,$3,$5}' "$WORK/NEW.txt") <(awk '/hash/{print $1,$2,$3,$5}' "$WORK/OLD.txt"); exit 1
fi
