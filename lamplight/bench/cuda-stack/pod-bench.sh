#!/usr/bin/env bash
# Lamplight CUDA stack bench, runs ON an NVIDIA pod. The npc tests: Qwen3.8-27B UD-IQ3_XXS + MTP Q4_0 (+ DFlash2),
# code / explain / summary, ctx 4096, greedy, 512 tokens, 1 warm-up + 2 timed runs. Every exact trick we have, stacked,
# against plain; words compared with plain. FLYX 0.2.3 on the same card as the bar to beat. nsys of one round set.
set -uo pipefail
OUT="${OUT:-/workspace/cs-out}"; W=/workspace/cs; KIT="${KIT:-/workspace/kit}"; mkdir -p "$OUT" "$W"
LAMPLIGHT_REF="${LAMPLIGHT_REF:-lamplight-next}"; ARCH="${ARCH:-120}"
HF=https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main
M="$W/model.gguf"; D="$W/mtp.gguf"; DF="$W/dflash2.gguf"
exec > >(tee -a "$OUT/run.log") 2>&1
echo "start $(date -u +%FT%TZ)"
SP=""
cleanup() { [ -n "$SP" ] && kill "$SP" 2>/dev/null; pkill -f llama-server; pkill -f 'flyx serve'; pkill -f 'nvidia-smi --query'; echo "cleanup done $(date -u +%FT%TZ)"; }
trap cleanup EXIT INT TERM
phase() { echo "$1 $(date -u +%T)" >> "$OUT/STATUS"; echo "== phase $1"; }

phase setup
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq > "$OUT/apt.log" 2>&1
apt-get install -y -qq git curl cmake ninja-build python3 > /dev/null 2>>"$OUT/apt.log"
command -v nsys >/dev/null || apt-get install -y -qq nsight-systems-cli > /dev/null 2>>"$OUT/apt.log" || {
  # the CUDA repo names it by version (nsight-systems-2025.x.y)
  p=$(apt-cache search --names-only '^nsight-systems-[0-9]' 2>/dev/null | sort -V | tail -1 | cut -d' ' -f1)
  [ -n "$p" ] && apt-get install -y -qq "$p" > /dev/null 2>>"$OUT/apt.log"
  command -v nsys >/dev/null || ln -sf "$(ls -d /opt/nvidia/nsight-systems/*/bin/nsys 2>/dev/null | tail -1)" /usr/local/bin/nsys 2>/dev/null
  command -v nsys >/dev/null && echo "nsys: $(nsys --version)" || echo "no nsys"; }
nvidia-smi > "$OUT/gpu.txt" 2>&1; nvcc --version >> "$OUT/gpu.txt" 2>&1
nvidia-smi --query-gpu=timestamp,temperature.gpu,clocks.sm,power.draw,utilization.gpu,memory.used --format=csv -l 2 > "$OUT/smi.csv" & SMI=$!

phase building
[ -d "$W/src" ] || git clone -q --depth 1 --branch "$LAMPLIGHT_REF" https://github.com/MouseWurX/Lamplight "$W/src"
( cd "$W/src" && git log -1 --format='%h %s' > "$OUT/lamplight-commit.txt" )
( cmake -S "$W/src" -B "$W/b" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$ARCH" \
    -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=ON \
    -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF > "$OUT/cmake.log" 2>&1 &&
  cmake --build "$W/b" -j"$(nproc)" --target llama-server > "$OUT/build.log" 2>&1 &&
  { cmake --build "$W/b" -j"$(nproc)" --target test-round-rows >> "$OUT/build.log" 2>&1 || echo "test-round-rows did not build"; } ) & bb=$!
# FLYX 0.2.3 release (enwove/flyx, Apache-2.0), the bar to beat on this card
( mkdir -p "$W/flyx" && cd "$W/flyx" &&
  { curl -fsSL --retry 3 -o fx.tgz https://github.com/enwove/flyx/releases/download/v0.2.3/flyx-0.2.3-linux-x86_64-cuda13.tar.gz || curl -fsSL --retry 3 -o fx.tgz "$(curl -fsSL https://api.github.com/repos/enwove/flyx/releases/latest | grep -o "https://[^\"]*linux-x86_64-cuda13.tar.gz" | head -1)"; } &&
  tar xzf fx.tgz && find "$W/flyx" -name flyx -type f -perm -u+x | head -1 > "$W/flyx/path.txt" ) > "$OUT/flyx-get.log" 2>&1 & fx=$!
dl() { [ -s "$2" ] || curl -fL --retry 4 -s -o "$2" "$1" || { rm -f "$2"; echo "download failed: $1"; }; }
dl "$HF/Qwen3.8-27B-UD-IQ3_XXS.gguf" "$M" & d1=$!
dl "$HF/MTP/mtp-Qwen3.8-27B-Q4_0.gguf" "$D" & d2=$!
( u=$(python3 -I "$KIT/find-dflash.py" 2>>"$OUT/flyx-get.log"); echo "dflash2 draft: ${u:-not found}"; [ -z "$u" ] || dl "$u" "$DF" ) & d3=$!
D8="$W/mtp-q8.gguf"   # the MTP drafter at 8 bits, if the repo has one
( u=$(python3 -I "$KIT/find-file.py" unsloth/Qwen3.8-27B-GGUF mtp q8_0 2>>"$OUT/flyx-get.log"); echo "mtp q8_0: ${u:-not found}"; [ -z "$u" ] || dl "$u" "$D8" ) & d4=$!
wait $d1 $d2 $d3 $d4; ls -l "$W"/*.gguf
L_OK=0; wait $bb && L_OK=1 || { echo "Lamplight build failed"; tail -30 "$OUT/build.log"; }
wait $fx; FX=$(cat "$W/flyx/path.txt" 2>/dev/null); echo "lamplight_ok=$L_OK flyx=${FX:-none}" | tee "$OUT/builds.txt"
phase builds-done

PORT=8094
up() { local ok=0; for i in $(seq 1 240); do curl -fs localhost:$PORT/health >/dev/null && { ok=1; break; }
  curl -fs localhost:$PORT/v1/models >/dev/null && [ $i -gt 4 ] && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 1.5; done; echo $ok; }
# FRESH=1 (default): a fresh server for every timed reply (after a short unrelated warm-up), so no guesser copies an
# earlier identical reply (with exact words every repeat is the same text: lookup guessers then copy it whole)
FRESH="${FRESH:-1}"
bench() { # name; start_srv starts the server in $SP
  local name=$1
  if [ "$FRESH" = 1 ]; then
    rm -f "$OUT/$name.json"
    for k in a b c; do for r in $(seq 1 "${RUNS:-2}"); do
      start_srv
      if [ "$(up)" = 1 ]; then FRESH=1 APPEND=1 KEYS=$k timeout 900 python3 -I "$KIT/client.py" "$name" $PORT "$OUT/$name.json" "$KIT/readme-excerpt.txt" >> "$OUT/$name.client.txt" 2>&1 || echo "$name client failed"
      else echo "$name server did not start"; tail -8 "$OUT/$name.err.txt"; fi
      kill $SP 2>/dev/null; wait $SP 2>/dev/null; SP=""; sleep 2
    done; done
    return
  fi
  start_srv
  if [ "$(up)" = 1 ]; then timeout 1200 python3 -I "$KIT/client.py" "$name" $PORT "$OUT/$name.json" "$KIT/readme-excerpt.txt" > "$OUT/$name.client.txt" 2>&1 || echo "$name client failed"
  else echo "$name server did not start"; tail -8 "$OUT/$name.err.txt"; fi
  kill $SP 2>/dev/null; wait $SP 2>/dev/null; SP=""; sleep 3
}
run() { # name env args...  (Lamplight)
  local name=$1 envs=$2; shift 2
  phase "run-$name"; printf 'env: %s\nargs: %s\n' "$envs" "$*" > "$OUT/$name.meta.txt"
  : > "$OUT/$name.out.txt"; : > "$OUT/$name.err.txt"; : > "$OUT/$name.client.txt"
  L_ENV="$envs"; L_ARGS=("$@")
  start_srv() { env $L_ENV "$W/b/bin/llama-server" -m "$M" -ngl 99 -fa on --host 127.0.0.1 --port $PORT --no-webui -c 4096 -np 1 "${L_ARGS[@]}" \
    >> "$OUT/$name.out.txt" 2>> "$OUT/$name.err.txt" < /dev/null & SP=$!; }
  bench "$name"
}
fxrun() { # name args...
  local name=$1; shift
  [ -n "$FX" ] || { echo "no flyx, skip $name"; return; }
  phase "run-$name"; printf 'args: %s\n' "$*" > "$OUT/$name.meta.txt"
  : > "$OUT/$name.out.txt"; : > "$OUT/$name.err.txt"; : > "$OUT/$name.client.txt"
  F_ARGS=("$@")
  start_srv() { "$FX" serve "$M" --host 127.0.0.1 --port $PORT --ctx 4096 --sessions 1 --kv 16 --kv-ram 0 --host-cache 0 --no-think \
    --no-monitor --no-browser "${F_ARGS[@]}" >> "$OUT/$name.out.txt" 2>> "$OUT/$name.err.txt" < /dev/null & SP=$!; }
  bench "$name"
}

F="GGML_CUDA_FLYX_ROUNDS=1 GGML_CUDA_FLYX_STAGE_ONCE=1"
S="$F GGML_CUDA_FLYX_NORM_Q8=1 GGML_CUDA_FLYX_GLU_Q8=1 GGML_ALLOC_PLAN=1 LLAMA_RESERVE_AT_LOAD=1"
R="LLAMA_RS_REPLAY=1 LLAMA_CKPT_LEAN=1"
BEST="-md $D --spec-type ngram-mod,draft-mtp --spec-draft-n-max 7 --spec-draft-p-min 0.3 --backend-sampling"
ONLY="${ONLY:-}"   # space-separated run names to limit a rerun
want() { [ -z "$ONLY" ] || [[ " $ONLY " == *" $1 "* ]]; }

if [ "$L_OK" = 1 ] && [ -x "$W/b/bin/test-round-rows" ]; then
  phase round-rows
  "$W/b/bin/test-round-rows" CUDA0 > "$OUT/round-rows-off.txt" 2>&1; echo "exit $?" >> "$OUT/round-rows-off.txt"
  "$W/b/bin/test-round-rows" CUDA0 --exact > "$OUT/round-rows-exact.txt" 2>&1; echo "exit $?" >> "$OUT/round-rows-exact.txt"
fi
E="$S GGML_CUDA_EXACT_ROUNDS=1"   # Lamplight 0288, 0291
# round-graph (lamplight/tests): a round of N words against the same words decoded one at a time, on the real brain;
# --nodes names the first steps whose rows differ
if [ "$L_OK" = 1 ] && want RG; then
  phase round-graph
  g++ -O2 -std=c++17 -I"$W/src/include" -I"$W/src/ggml/include" "$W/src/lamplight/tests/round-graph.cpp" \
    -L"$W/b/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$W/b/bin" -o "$W/round-graph" > "$OUT/rg-build.txt" 2>&1
  if [ -x "$W/round-graph" ]; then
    rg() { local name=$1 envs=$2; shift 2; echo "== $name: $envs $*" >> "$OUT/round-graph.txt"
      env $envs timeout 900 "$W/round-graph" "$M" "$@" > "$OUT/rg-$name.txt" 2>&1; echo "exit $?" >> "$OUT/rg-$name.txt"
      grep -E "^round-graph|differs:|^first differing" "$OUT/rg-$name.txt" | head -12 >> "$OUT/round-graph.txt"; }
    if [ -n "${RG_SET:-}" ]; then   # RG_SET="exact-4 exact-4-nodes ...": only these, names <env>-<N>[-nodes]
      for x in $RG_SET; do
        case "$x" in spec-*) r=${x##*-}; ev=${x#spec-}; ev=${ev%-*}   # spec-<E|exact|plain>-<R>: the guess-ahead walk
          case "$ev" in exact) envs="GGML_CUDA_EXACT_ROUNDS=1 $R";; E) envs="$E $R";; *) envs="$R";; esac
          rg "$x" "$envs" --spec "${SPEC_K:-400}" "$r" --prompt "$KIT/readme-excerpt.txt"; continue;; esac
        n=${x%-nodes}; nn=${n##*-}; ev=${n%-*}; extra=""; [ "$x" != "$n" ] && extra=--nodes
        case "$ev" in exact) envs="GGML_CUDA_EXACT_ROUNDS=1";; E) envs="$E";; S) envs="$S";; *) envs="";; esac
        rg "$x" "$envs" "$nn" $extra; done
    else
    rg plain-8   ""                         8
    rg exact-8   "GGML_CUDA_EXACT_ROUNDS=1" 8
    rg exact-16  "GGML_CUDA_EXACT_ROUNDS=1" 16
    rg S-8       "$S"                       8
    rg E-8       "$E"                       8
    rg E-16      "$E"                       16
    rg E-8-nodes "$E"                       8 --nodes
    rg exact-8-nodes "GGML_CUDA_EXACT_ROUNDS=1" 8 --nodes
    rg E-8-fused "$E GGML_CUDA_EXACT_UNFUSE=0" 8
    rg E-8-noprod "$E GGML_CUDA_EXACT_PRODUCTS=0" 8
    fi
  else echo "round-graph did not build" >> "$OUT/round-graph.txt"; fi
fi
if [ "$L_OK" = 1 ]; then
  want L-plainE     && run L-plainE     "$E"
  want L-XE         && run L-XE         "$E $R" $BEST
  want L-XE-n15     && run L-XE-n15     "$E $R" ${BEST/n-max 7/n-max 15}
  want L-XE-width   && run L-XE-width   "$E $R LLAMA_SPEC_WIDTH=auto" ${BEST/n-max 7/n-max 15}
  want L-XE-lean    && run L-XE-lean    "$E $R LLAMA_MTP_CHAIN=lean" $BEST
  want L-XE-fuse    && run L-XE-fuse    "$E $R LLAMA_MTP_FUSE=1" $BEST   # 0227 with 0289's fix
  # the token tables on the card: no processor split (and its copies and waits) in every verify and draft step
  EMB=(-ot 'token_embd\.weight=CUDA0' -otd 'token_embd\.weight=CUDA0' -otd 'nextn\.embed_tokens=CUDA0')
  want L-plainE-emb && run L-plainE-emb "$E" -ot 'token_embd\.weight=CUDA0'
  want L-XE-emb     && run L-XE-emb     "$E $R" $BEST "${EMB[@]}"
  want L-XE-all     && run L-XE-all     "$E $R LLAMA_MTP_FUSE=1" $BEST "${EMB[@]}"   # fuse and the lean chain do not mix
  # which part of guess-ahead still changes words when every round is exact (round-graph: 0 rows differ)
  want L-plainE-bs  && run L-plainE-bs  "$E" --backend-sampling "${EMB[@]}"
  want L-XE-mtp     && run L-XE-mtp     "$E $R" -md $D --spec-type draft-mtp --spec-draft-n-max 7 --spec-draft-p-min 0.3 --backend-sampling "${EMB[@]}"
  want L-XE-ngram   && run L-XE-ngram   "$E $R" --spec-type ngram-mod --spec-draft-n-max 7 --backend-sampling "${EMB[@]}"
  want L-XE-cpusamp && run L-XE-cpusamp "$E $R" ${BEST/ --backend-sampling/} "${EMB[@]}"
  want L-XE-nolean  && run L-XE-nolean  "$E LLAMA_RS_REPLAY=1" $BEST "${EMB[@]}"
  # 0292's cost by part: products as before (not exact), fusions kept
  want L-XE-noprod  && run L-XE-noprod  "$E $R GGML_CUDA_EXACT_PRODUCTS=0" $BEST "${EMB[@]}"
  want L-XE-fused   && run L-XE-fused   "$E $R GGML_CUDA_EXACT_UNFUSE=0" $BEST "${EMB[@]}"
  want L-XE-n3noprod && run L-XE-n3noprod "$E $R GGML_CUDA_EXACT_PRODUCTS=0" ${BEST/n-max 7/n-max 3} "${EMB[@]}"
  # shorter guesses (explain keeps ~1.7 of ~6.3 guessed a round)
  want L-XE-n3      && run L-XE-n3      "$E $R" ${BEST/n-max 7/n-max 3} "${EMB[@]}"
  want L-XE-n4      && run L-XE-n4      "$E $R" ${BEST/n-max 7/n-max 4} "${EMB[@]}"
  want L-XE-p5      && run L-XE-p5      "$E $R" ${BEST/p-min 0.3/p-min 0.5} "${EMB[@]}"
  want L-XE-p7      && run L-XE-p7      "$E $R" ${BEST/p-min 0.3/p-min 0.7} "${EMB[@]}"
  # the guesser's own accuracy: the full head instead of the 1-bit shortcut; the MTP layer at 8 bits
  want L-XE-fullhead && run L-XE-fullhead "$E $R LLAMA_DRAFT_HEAD=full" $BEST "${EMB[@]}"
  want L-XE-mtp8    && [ -s "$D8" ] && run L-XE-mtp8 "$E $R" ${BEST/-md $D/-md $D8} "${EMB[@]}"
  # copying from the prompt: ngram-mod wants a 24-token match and 48 tokens by default; shorter keys copy more
  want L-XE-ng12    && run L-XE-ng12    "$E $R" ${BEST/n-max 7/n-max 3} --spec-ngram-mod-n-match 12 --spec-ngram-mod-n-min 4 "${EMB[@]}"
  want L-XE-ng8     && run L-XE-ng8     "$E $R" ${BEST/n-max 7/n-max 3} --spec-ngram-mod-n-match 8 --spec-ngram-mod-n-min 4 "${EMB[@]}"
  want L-XE-mtp3    && run L-XE-mtp3    "$E $R" -md $D --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.3 --backend-sampling "${EMB[@]}"
  want L-XE-leanemb && run L-XE-leanemb "$E $R LLAMA_MTP_CHAIN=lean" $BEST "${EMB[@]}"
  if [ -s "$DF" ]; then
    want L-df15E    && run L-df15E      "$E $R" -md "$DF" --spec-type draft-dflash --spec-draft-n-max 15 --backend-sampling
    want L-dftreeE  && run L-dftreeE    "$E $R LLAMA_SPEC_TREE=15 LLAMA_TREE_GDN=1" -md "$DF" --spec-type draft-dflash --spec-draft-n-max 15
  fi
fi
if [ "$L_OK" = 1 ]; then
  want L-plain      && run L-plain      ""
  want L-plainF     && run L-plainF     "$F"
  want L-plainS     && run L-plainS     "$S"
  want L-X          && run L-X          "$F LLAMA_RS_REPLAY=1" $BEST
  want L-XS         && run L-XS         "$S $R" $BEST
  want L-XS-lean    && run L-XS-lean    "$S $R LLAMA_MTP_CHAIN=lean" $BEST
  want L-XS-fuse    && run L-XS-fuse    "$S $R LLAMA_MTP_FUSE=1" $BEST
  want L-XS-n15     && run L-XS-n15     "$S $R" ${BEST/n-max 7/n-max 15}
  want L-XS-width   && run L-XS-width   "$S $R LLAMA_SPEC_WIDTH=auto" ${BEST/n-max 7/n-max 15}
  want L-mtp7S      && run L-mtp7S      "$S $R" -md "$D" --spec-type draft-mtp --spec-draft-n-max 7 --spec-draft-p-min 0.3 --backend-sampling
  if [ -s "$DF" ]; then
    want L-df7S     && run L-df7S       "$S $R" -md "$DF" --spec-type draft-dflash --spec-draft-n-max 7 --backend-sampling
    want L-df15S    && run L-df15S      "$S $R" -md "$DF" --spec-type draft-dflash --spec-draft-n-max 15 --backend-sampling
    want L-dftreeS  && run L-dftreeS    "$S $R LLAMA_SPEC_TREE=15 LLAMA_TREE_GDN=1" -md "$DF" --spec-type draft-dflash --spec-draft-n-max 15
  fi
fi
want fx-plain  && fxrun fx-plain --no-spec --no-lookup
want fx-mtp    && fxrun fx-mtp --drafter mtp
[ -s "$DF" ] && want fx-dflash2 && fxrun fx-dflash2 --drafter dflash2 --drafter-file "$DF"

# nsys: one code reply each, Lamplight's stacked best vs FLYX MTP (kernel and API sums, the trace kept on the pod)
if command -v nsys >/dev/null && { [ -z "$ONLY" ] || want NS; }; then
  phase nsys
  ns() { local name=$1; shift
    KEYS=a RUNS=1 MAXTOK=256 timeout 600 nsys profile -o "$OUT/ns-$name" --force-overwrite true -t cuda,nvtx --cuda-graph-trace=node --stats=false "$@" \
      > "$OUT/ns-$name.log" 2>&1 & SP=$!; }
  for n in L-XEm3 L-XE fx-mtp L-plainE fx-plain; do
    if [ "$n" = L-plainE ]; then [ "$L_OK" = 1 ] || continue
      ns "$n" env $E "$W/b/bin/llama-server" -m "$M" -ngl 99 -fa on --host 127.0.0.1 --port $PORT --no-webui -c 4096 -np 1 "${EMB[@]}"
    elif [ "$n" = fx-plain ]; then [ -n "$FX" ] || continue
      ns "$n" "$FX" serve "$M" --host 127.0.0.1 --port $PORT --ctx 4096 --sessions 1 --kv 16 --kv-ram 0 --host-cache 0 --no-think --no-monitor --no-browser --no-spec --no-lookup
    elif [ "$n" = L-XEm3 ]; then [ "$L_OK" = 1 ] || continue   # the timed L-XE-mtp3 row's setup
      ns "$n" env $E $R "$W/b/bin/llama-server" -m "$M" -ngl 99 -fa on --host 127.0.0.1 --port $PORT --no-webui -c 4096 -np 1 \
        -md $D --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.3 --backend-sampling "${EMB[@]}"
    elif [ "$n" = L-XE ]; then [ "$L_OK" = 1 ] || continue
      ns "$n" env $E $R "$W/b/bin/llama-server" -m "$M" -ngl 99 -fa on --host 127.0.0.1 --port $PORT --no-webui -c 4096 -np 1 $BEST
    else [ -n "$FX" ] || continue
      ns "$n" "$FX" serve "$M" --host 127.0.0.1 --port $PORT --ctx 4096 --sessions 1 --kv 16 --kv-ram 0 --host-cache 0 --no-think --no-monitor --no-browser --drafter mtp
    fi
    if [ "$(up)" = 1 ]; then KEYS=a RUNS=1 MAXTOK=256 timeout 300 python3 -I "$KIT/client.py" "ns-$n" $PORT "$OUT/ns-$n.json" "$KIT/readme-excerpt.txt" > /dev/null 2>&1; fi
    pkill -INT -f llama-server; pkill -INT -f 'flyx serve'; wait $SP 2>/dev/null; SP=""
    nsys stats -q -r cuda_gpu_kern_sum,cuda_api_sum -f csv -o "$OUT/ns-$n" "$OUT/ns-$n.nsys-rep" > /dev/null 2>&1
    nsys export --type sqlite --force-overwrite true -o "$OUT/ns-$n.sqlite" "$OUT/ns-$n.nsys-rep" > "$OUT/ns-$n-export.log" 2>&1;
    ls "$OUT"/ns-$n*.sqlite >> "$OUT/ns-$n-export.log" 2>&1;
    [ -s "$OUT/ns-$n.sqlite" ] &&
      python3 -I "$KIT/ns-gaps.py" "$OUT/ns-$n.sqlite" "$(python3 -c "import json,sys; print(sum(r['completion_tokens'] for r in json.load(open(sys.argv[1]))['prompts']['a']))" "$OUT/ns-$n.json" 2>/dev/null || echo 1)" > "$OUT/ns-$n-gaps.txt" 2>&1
    sleep 3
  done
fi
kill $SMI 2>/dev/null
echo "done $(date -u +%FT%TZ)"
