# shared by the jobs: build <ref> <name> -> $W/b-<name>/bin; serve <bin> <tag> <args...>; ask <tag>
model() { # waits for the download, sets MODEL to the first part
  while ! grep -q "model rc" "$OUT/STATUS"; do sleep 10; done
  MODEL=$(ls "$W"/model/*.gguf 2>/dev/null | sort | head -1); echo "model: $MODEL"; [ -n "$MODEL" ]
}
export CCACHE_DIR=$W/ccache
build() { # ref name
  local d="$W/t-$2"
  [ -x "$W/b-$2/bin/llama-server" ] && return 0
  rm -rf "$W/b-$2/tools/ui/dist" "$W/b-$2/tools/ui/ui.cpp" "$W/b-$2/tools/ui/ui.h"  # a failed UI download leaves stale assets
  [ -d "$d" ] || git -C "$SRC" worktree add -f -q "$d" "$1" || return 1
  cmake -S "$d" -B "$W/b-$2" -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 \
    -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DGGML_CCACHE=ON > "$OUT/build-$2.log" 2>&1 &&
  cmake --build "$W/b-$2" -j"$(nproc)" --target llama-server >> "$OUT/build-$2.log" 2>&1
  local rc=$?; echo "build $2 ($1 $(git -C "$d" rev-parse --short HEAD)) rc $rc"; return $rc
}
PORT=8090
# serve <bin dir> <tag> <args...>: starts llama-server under gdb (backtrace on a crash), waits for health or death
serve() {
  local bin=$1 tag=$2; shift 2
  pkill -f llama-server 2>/dev/null; sleep 2
  gdb -q -batch -ex "set pagination off" -ex "handle SIGPIPE nostop" -ex run -ex "bt 40" -ex "info registers rip" \
      --args "$bin/llama-server" -m "$MODEL" --port $PORT "$@" > "$OUT/srv-$tag.log" 2>&1 &
  for i in $(seq 1 600); do
    curl -s localhost:$PORT/health 2>/dev/null | grep -q '"ok"' && { echo "$tag: up after ${i}s"; return 0; }
    pgrep -f "bin/llama-server" > /dev/null || { sleep 3; echo "$tag: DIED while loading"; grep -E "^#|signal|SIG|abort|error" "$OUT/srv-$tag.log" | head -40; return 1; }
    sleep 1
  done; echo "$tag: no health in 600 s"; return 1
}
P1='Write a Python function that returns the n-th Fibonacci number using memoization, with a docstring and two tests.'
P2='Explain in plain words why the sky is blue and why sunsets are red.'
P3='Summarize the plot of a heist story where a crew of retired thieves steals a painting back from a corrupt museum director.'
# ask <tag>: 3 prompts, n_predict 300, temp 0; writes words and speed per prompt
ask() {
  local tag=$1 i=0
  for p in "$P1" "$P2" "$P3"; do i=$((i+1))
    python3 - "$PORT" "$p" "$OUT/words-$tag-$i.txt" <<'PY' || echo "$tag p$i: REQUEST FAILED"
import json, sys, urllib.request
port, p, out = sys.argv[1], sys.argv[2], sys.argv[3]
body = {"messages": [{"role": "user", "content": p}], "max_tokens": 300, "temperature": 0, "seed": 1,
        "chat_template_kwargs": {"enable_thinking": False}}
r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://localhost:{port}/v1/chat/completions",
    data=json.dumps(body).encode(), headers={"content-type": "application/json"}), timeout=900))
t = r.get("timings", {}); txt = r["choices"][0]["message"].get("content") or ""
open(out, "w").write(txt)
acc = t.get("draft_n_accepted"); gen = t.get("draft_n")
print(f"{out.split('/')[-1]}: {t.get('predicted_n')} tok {t.get('predicted_per_second', 0):.1f} tok/s"
      + (f" draft {acc}/{gen} = {acc / gen:.2f}" if gen else ""))
PY
  done
  pgrep -f "bin/llama-server" > /dev/null || { echo "$tag: server DIED during replies"; grep -E "^#|signal|SIG|abort|error" "$OUT/srv-$tag.log" | head -40; }
}
same() { # tagA tagB: SAME, or DIFFERENT with the first differing character
  for i in 1 2 3; do python3 -I - "$OUT/words-$1-$i.txt" "$OUT/words-$2-$i.txt" "p$i $2 vs $1" <<'PY'
import sys
try: a, b = open(sys.argv[1]).read(), open(sys.argv[2]).read()
except OSError as e: print(sys.argv[3] + ": MISSING", e); sys.exit()
if a == b: print(sys.argv[3] + ": SAME words")
else:
    k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    print(f"{sys.argv[3]}: DIFFERENT words at char {k}/{len(a)}: {a[max(0,k-20):k+20]!r} vs {b[max(0,k-20):k+20]!r}")
PY
  done
}
