#!/usr/bin/env bash
# Lamplight 0167 (LLAMA_GRAMMAR_ANY_ORDER=1): optional fields of a tool's JSON may come in any order.
# Usage: lamplight/tests/grammar-any-order.sh <build folder with bin/libllama.so and bin/libllama-common.so>
# Builds grammar-any-order.cpp against that tree and checks which calls the tool grammar lets through, key off and on.
# The schema is Bob's office_edit "changes" list (required "op" first, then 12 optional fields).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; top="$here/../.."; [ -f "$top/llama.cpp/CMakeLists.txt" ] && top="$top/llama.cpp"; b="$(cd "${1:?build folder}" && pwd)"
exe="$b/bin/grammar-any-order"
g++ -std=c++17 -O1 -I"$top/common" -I"$top/include" -I"$top/ggml/include" -I"$top/src" -I"$top/vendor" \
  "$here/grammar-any-order.cpp" -o "$exe" -L"$b/bin" -lllama-common -lllama -lggml -lggml-base -Wl,-rpath,"$b/bin"
calls=(
  '[{"op": "add_slide", "at": 4, "number": 4}]'
  '[{"op": "add_slide", "at": 4, "title": "Snacks", "bullets": ["a", "b"]}]'
  '[{"op": "add_slide", "title": "Snacks", "bullets": ["a", "b"], "at": 4}]'
  '[{"at": 4, "op": "add_slide"}]'
  '[{"op": "add_slide", "colour": 1}]'
  '[{"op": "fly"}]'
)
want_off=(LETS BLOCKED LETS BLOCKED BLOCKED BLOCKED)   # stock: a title after "at" can't be written
want_on=(LETS LETS LETS BLOCKED BLOCKED BLOCKED)      # 0167: optional fields in any order; required first, unknown fields, enums still enforced
pass=0; fail=0
for mode in off on; do
  if [ $mode = on ]; then export LLAMA_GRAMMAR_ANY_ORDER=1; want=("${want_on[@]}"); else unset LLAMA_GRAMMAR_ANY_ORDER; want=("${want_off[@]}"); fi
  mapfile -t got < <("$exe" "$here/grammar-any-order.schema.json" "${calls[@]}" | awk '{print $1}')
  for i in "${!calls[@]}"; do
    if [ "${got[$i]}" = "${want[$i]}" ]; then pass=$((pass+1)); else fail=$((fail+1)); echo "FAIL ($mode): ${calls[$i]} gave ${got[$i]}, want ${want[$i]}"; fi
  done
done
echo "grammar-any-order: $pass of $((pass+fail)) pass"
[ $fail = 0 ]
