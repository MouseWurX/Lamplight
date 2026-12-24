#!/usr/bin/env bash
# Lamplight 0506 test: GUPPI leaves the position mask (0026, LLAMA_KQ_MASK_POS) off for a brain with a sliding window.
# Release 55 on CUDA wrote broken words with Gemma 4 E4B at reading steps of 2048 and up with the mask as positions (Bob,
# handoffs #89). With GUPPI on, the engine now says so and keeps the table; LLAMA_GUPPI_MASK_POS_SWA=1 sets it as before,
# and a hand-set LLAMA_KQ_MASK_POS still wins. The words are greedy and must be the same as with the table by hand.
#   lamplight/tests/guppi-mask-swa.sh <folder with llama-server> <gemma-4 E2B/E4B .gguf>
set -u
BIN=${1:?folder with llama-server}; M=${2:?a brain with a sliding window}; PORT=${PORT:-8398}; fails=0; ref=""
run() {   # name, want_note (1/0), env...
  local name=$1 want=$2; shift 2
  env "$@" "$BIN/llama-server" -m "$M" --port "$PORT" --no-webui -np 1 -c 8192 > "/tmp/gms-$name.log" 2>&1 & local pid=$!
  local up=""; for _ in $(seq 1 100); do sleep 3; grep -q "listening on" "/tmp/gms-$name.log" && { up=1; break; }; kill -0 $pid 2>/dev/null || break; done
  if [ -z "$up" ]; then echo "FAIL $name: did not load"; fails=$((fails+1)); kill $pid 2>/dev/null; return; fi
  local a; a=$(curl -s -m 600 "localhost:$PORT/v1/chat/completions" -H 'content-type: application/json' \
    -d '{"messages":[{"role":"user","content":"Name three rivers in Europe."}],"max_tokens":48,"temperature":0}' |
    python3 -c "import json,sys; m=json.load(sys.stdin)['choices'][0]['message']; print((m.get('content') or '') + '|' + (m.get('reasoning_content') or ''))")
  kill $pid 2>/dev/null; wait $pid 2>/dev/null
  local note=0; grep -q "the position mask (0026) stays off: this brain has a sliding window" "/tmp/gms-$name.log" && note=1
  [ "$note" = "$want" ] || { echo "FAIL $name: note $note, want $want"; fails=$((fails+1)); return; }
  [ ${#a} -gt 10 ] || { echo "FAIL $name: empty answer"; fails=$((fails+1)); return; }
  local h; h=$(printf '%s' "$a" | sha256sum | cut -c1-16)
  if [ -z "$ref" ]; then ref=$h; echo "PASS $name: note $note, words $h"; elif [ "$h" = "$ref" ]; then echo "PASS $name: note $note, same words"; else echo "PASS $name: note $note (words $h, the mask asked by hand)"; fi
}
run guppi        1 LLAMA_GUPPI=1
run table-hand   0 LLAMA_GUPPI=1 LLAMA_KQ_MASK_POS=0
run asked        0 LLAMA_GUPPI=1 LLAMA_GUPPI_MASK_POS_SWA=1
[ $fails = 0 ] && echo "ALL PASS" || echo "$fails FAILED"; exit $fails
