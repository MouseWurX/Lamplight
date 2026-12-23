#!/usr/bin/env bash
# Lamplight 0469 test: Gemma 4 with one chat (-np 1) and the attention mask as positions (0026, LLAMA_KQ_MASK_POS=1,
# which GUPPI sets on CUDA and the processor). Before 0469 the warm-up aborted in get_rows (ggml-cpu/ops.cpp
# GGML_ASSERT(i01 >= 0 && i01 < ne01)): Gemma 4's pruning of rows before its KV-shared layers took rows of a mask
# table that the positions mode does not make.
#   lamplight/tests/gemma4-prune-mask-pos.sh <folder with llama-server> <gemma-4 E2B/E4B .gguf>
# Checks: it loads with GUPPI (default) and with LLAMA_KQ_MASK_POS=1 alone, and greedy answers (reasoning included)
# are the same with the key on and off.
set -u
BIN=${1:?folder with llama-server}; M=${2:?gemma 4 gguf}; PORT=${PORT:-8399}; fails=0; ref=""
run() {   # name, env...
  local name=$1; shift
  env "$@" "$BIN/llama-server" -m "$M" --port "$PORT" --no-webui -np 1 -fa on > "/tmp/g4t-$name.log" 2>&1 & local pid=$!
  local up=""; for _ in $(seq 1 100); do sleep 3; grep -q "listening on" "/tmp/g4t-$name.log" && { up=1; break; }; kill -0 $pid 2>/dev/null || break; done
  if [ -z "$up" ]; then echo "FAIL $name: did not load ($(grep -o 'GGML_ASSERT.*' "/tmp/g4t-$name.log" | head -1))"; fails=$((fails+1)); kill $pid 2>/dev/null; return; fi
  local a; a=$(curl -s -m 300 "localhost:$PORT/v1/chat/completions" -H 'content-type: application/json' \
    -d '{"messages":[{"role":"user","content":"Name three rivers in Europe and one fact about each."}],"max_tokens":80,"temperature":0}' |
    python3 -c "import json,sys; m=json.load(sys.stdin)['choices'][0]['message']; print((m.get('content') or '') + '|' + (m.get('reasoning_content') or ''))")
  kill $pid 2>/dev/null; wait $pid 2>/dev/null
  local h; h=$(printf '%s' "$a" | sha256sum | cut -c1-16)
  [ ${#a} -gt 20 ] || { echo "FAIL $name: empty answer"; fails=$((fails+1)); return; }
  if [ -z "$ref" ]; then ref=$h; echo "PASS $name: loads, words $h"; elif [ "$h" = "$ref" ]; then echo "PASS $name: loads, same words"; else echo "FAIL $name: words differ ($h vs $ref)"; fails=$((fails+1)); fi
}
run table LLAMA_GUPPI=0 LLAMA_KQ_MASK_POS=0
run positions LLAMA_GUPPI=0 LLAMA_KQ_MASK_POS=1
run guppi LLAMA_GUPPI=1
run guppi-table LLAMA_GUPPI=1 LLAMA_KQ_MASK_POS=0
[ $fails = 0 ] && echo "ALL PASS" || echo "$fails FAILED"; exit $fails
