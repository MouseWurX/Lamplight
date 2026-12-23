#!/usr/bin/env bash
# Lamplight 0287 GUPPI check on a rented NVIDIA pod (a 5090 held to the owner's free 16 GB), in place of the desktop.
# Uses the stand-in workflow's prebuilt CUDA binaries (or builds COMMIT), holds the card with vram-hold (the stand-in
# bench's, 0291), and runs four tests with GUPPI on, Turbo off, nothing hand-set:
#   t1 35b     Qwen 4 35B-A3B: plan, card memory, write tok/s, a ~16K read; no "check measure was over"
#   t2 27b-mtp 27B with its MTP head file (-md): must load (the rented 4090 crashed), plan counts the guesser, tok/s
#   t3 gptoss  gpt-oss-20b: the whole brain must stay on the card (weights first)
#   t4 game    35B, LLAMA_GUPPI_GAME=1 (GAME_MIB 512): a second hold takes all free card memory mid-reply (the "game"); the brain must leave the card,
#              the reply pause, then finish with the same words as a run without the game when the hold is freed
# Needs: M35_URL M27_URL MTP27_URL GPTOSS_URL (GGUF download links; a split model as its parts' links, space separated), and CUDA_TGZ (the stand-in workflow's prebuilt
# cuda.tar.gz for this branch, preferred: the pod doesn't build) or COMMIT (built here). Optional FREE_MIB (15360).
# Writes /workspace/out/summary.txt (first line PASS or CHECK) and logs. Cleans up its processes. Note: a held 5090
# still reports 32 GB in all, so over-the-card refusal (total) and Windows' spill can't happen here; plans use free.
set -uo pipefail
code_dir() { if [ -f "$1/llama.cpp/CMakeLists.txt" ]; then echo "$1/llama.cpp"; else echo "$1"; fi; }  # Lamplight 0452: llama.cpp's files live in llama.cpp/
OUT=/workspace/out; W=/workspace/w; mkdir -p "$OUT" "$W"; FREE_MIB="${FREE_MIB:-15360}"
exec > >(tee -a "$OUT/run.log") 2>&1
KIT="$(cd "$(dirname "$0")" && pwd)"
SP=""; H1=""; H2=""
cleanup() { for p in $SP $H1 $H2; do kill $p 2>/dev/null; done; pkill -f llama-server; pkill -f vram-hold; echo "cleanup done $(date -u +%T)"; }
trap cleanup EXIT INT TERM
echo "start $(date -u +%T)"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq >/dev/null 2>&1; apt-get install -y -qq git cmake curl python3 >/dev/null 2>&1
dl() { [ -s "$2" ] || curl -fL --retry 4 -s -o "$2" "$1" || { rm -f "$2"; echo "download failed: $1"; }; }
# a model given as several links (a split GGUF, space separated) keeps its file names; the first part is what loads
dlm() { local name=$1; shift; local first=""; for u in $@; do local f="$W/${name}-$(basename "${u%%\?*}")"; [ -z "$first" ] && first=$f; dl "$u" "$f"; done
  echo "$first" > "$W/$name.path"; } # not a link: a split model finds its parts by its first part's own name
mp() { cat "$W/$1.path"; }
dlm m35 $M35_URL & dlm m27 $M27_URL & dlm mtp27 $MTP27_URL & dlm gptoss $GPTOSS_URL &
if [ -n "${CUDA_TGZ:-}" ] && [ -s "$CUDA_TGZ" ]; then
  # the prebuilt binaries of the stand-in workflow (.github/workflows/standin.yml, artifact standin-cuda: cuda.tar.gz with
  # bin/llama-server and bin/vram-hold), so the pod doesn't build
  mkdir -p "$W/b" && tar xzf "$CUDA_TGZ" -C "$W/b" && echo "prebuilt: $(cat "$(dirname "$CUDA_TGZ")/commit.txt" 2>/dev/null)" | tee "$OUT/commit.txt"
else
  git clone -q --filter=blob:none https://github.com/MouseWurX/Lamplight "$W/src" && git -C "$W/src" checkout -q "$COMMIT"
  git -C "$W/src" rev-parse HEAD > "$OUT/commit.txt"
  cmake -S "$(code_dir "$W/src")" -B "$W/b" -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DGGML_NATIVE=OFF >"$OUT/cmake.log" 2>&1
  cmake --build "$W/b" --target llama-server -j"$(nproc)" >"$OUT/build.log" 2>&1 || { echo "CHECK - build failed" > "$OUT/summary.txt"; tail -30 "$OUT/build.log"; exit 1; }
  nvcc -O2 -o "$W/b/bin/vram-hold" "$W/src/lamplight/bench/standin/vram-hold.cu" || { echo "CHECK - vram-hold build failed" > "$OUT/summary.txt"; exit 1; }
fi
wait
ls -l "$W"/*.gguf; cat "$W"/*.path
S="$W/b/bin/llama-server"
"$W/b/bin/vram-hold" "$FREE_MIB" > "$OUT/hold.txt" 2>&1 & H1=$!
for i in $(seq 60); do [ -s "$OUT/hold.txt" ] && break; sleep 1; done; cat "$OUT/hold.txt"
PORT=8094
up() { # name env model args...
  local name=$1 envs=$2 m=$3; shift 3
  env $envs "$S" -m "$m" --host 127.0.0.1 --port $PORT --no-webui "$@" > "$OUT/$name.out" 2> "$OUT/$name.err" < /dev/null & SP=$!
  for i in $(seq 400); do curl -fs localhost:$PORT/health >/dev/null && { curl -fs -X POST localhost:$PORT/context -H 'content-type: application/json' -d '{"guppi":true}' > "$OUT/$name.plan.json"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader > "$OUT/$name.mem.txt"; return 0; }; kill -0 $SP 2>/dev/null || break; sleep 1.5; done
  echo "no-start" > "$OUT/$name.fail"; return 1; }
down() { kill $SP 2>/dev/null; wait $SP 2>/dev/null; SP=""; sleep 3; }
ask() { # out n prompt-file
  python3 - "$1" "$2" "$3" <<'PY'
import json, sys, urllib.request
out, n, pf = sys.argv[1], int(sys.argv[2]), sys.argv[3]
p = open(pf).read() if pf != '-' else 'Write a long, detailed story about a lighthouse keeper and the ships she guides.'
r = json.loads(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8094/completion', json.dumps({'prompt': p, 'n_predict': n,
    'temperature': 0, 'ignore_eos': True, 'cache_prompt': False, 'return_tokens': True}).encode(), {'Content-Type': 'application/json'}), timeout=3600).read())
json.dump(r, open(out, 'w')); t = r.get('timings', {})
print(f"{out}: {r.get('tokens_predicted')} words, write {t.get('predicted_per_second', 0):.1f} tok/s, read {t.get('prompt_per_second', 0):.0f} tok/s ({t.get('prompt_n')} prompt), drafted {t.get('draft_n', 0)} kept {t.get('draft_n_accepted', 0)}")
PY
}
python3 -c "print(' '.join(['The keeper wrote in her log about the weather, the ships, the lamp and the sea.']*1200))" > "$W/long.txt"
# t1
if up 35b "LLAMA_GUPPI=1" "$(mp m35)"; then ask "$OUT/35b.a.json" 512 -; ask "$OUT/35b.d.json" 64 "$W/long.txt"; fi; down
# t2
if up 27b-mtp "LLAMA_GUPPI=1 LLAMA_RS_REPLAY=1" "$(mp m27)" -md "$(mp mtp27)" --spec-type ngram-mod,draft-mtp --spec-draft-n-max 7 --spec-draft-p-min 0.3 --backend-sampling; then
  ask "$OUT/27b-mtp.a.json" 512 -; fi; down
# t3
if up gptoss "LLAMA_GUPPI=1" "$(mp gptoss)"; then ask "$OUT/gptoss.a.json" 512 -; fi; down
# t4: reference, then the game
if up game-ref "LLAMA_GUPPI=1" "$(mp m35)"; then ask "$OUT/game-ref.json" 2500 -; fi; down
if up game "LLAMA_GUPPI=1 LLAMA_GUPPI_GAME=1 LLAMA_GUPPI_GAME_MIB=512" "$(mp m35)"; then
  ( ask "$OUT/game.json" 2500 - > "$OUT/game.ask.txt" 2>&1 ) & A=$!
  sleep 25; t0=$(date +%s)
  # the "game" takes all the card has left (the expert cache already fills it to GUPPI's margin), 512 MiB is enough to see
  "$W/b/bin/vram-hold" 0 > "$OUT/game-hold.txt" 2>&1 & H2=$!
  for i in $(seq 120); do curl -fs -X POST localhost:$PORT/context -H 'content-type: application/json' -d '{"guppi":true}' | grep -q '"in_game":true' && break; sleep 0.5; done
  echo "moved off after $(( $(date +%s) - t0 )) s" > "$OUT/game.moves.txt"
  sleep 5; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader > "$OUT/game.in-game-mem.txt"
  curl -fs localhost:$PORT/slots > "$OUT/game.slots-in-game.json"
  sleep 20; kill $H2; H2=""; t1=$(date +%s)
  for i in $(seq 240); do curl -fs -X POST localhost:$PORT/context -H 'content-type: application/json' -d '{"guppi":true}' | grep -q '"in_game":false' && break; sleep 0.5; done
  echo "moved back after $(( $(date +%s) - t1 )) s (after the hold was freed)" >> "$OUT/game.moves.txt"
  wait $A
fi; down
python3 - "$OUT" > "$OUT/summary.txt" <<'PY'
import json, os, sys, glob
o = sys.argv[1]; bad = []; lines = []
def j(n):
    try: return json.load(open(os.path.join(o, n)))
    except Exception: return None
def err(n):
    try: return open(os.path.join(o, n + '.err'), errors='replace').read()
    except Exception: return ''
for n in ['35b', '27b-mtp', 'gptoss', 'game-ref', 'game']:
    if os.path.exists(os.path.join(o, n + '.fail')): bad.append(f'{n} did not start'); lines.append(f'{n}: DID NOT START: ' + err(n)[-600:])
    pl = (j(n + '.plan.json') or {}).get('plan') or {}
    e = err(n)
    gl = [l.split('guppi: ', 1)[1] for l in e.splitlines() if 'guppi: ' in l][:8]
    mem = open(os.path.join(o, n + '.mem.txt')).read().strip() if os.path.exists(os.path.join(o, n + '.mem.txt')) else ''
    lines.append(f"== {n}: chat {pl.get('n_ctx')} at {pl.get('chat_memory')}, experts in RAM {pl.get('experts_in_ram')}, guesser {pl.get('guesser_mib')} MiB, card use [{mem}]")
    lines += ['   ' + g for g in gl]
    if 'check measure was over' in e: bad.append(f'{n}: a plan was over')
    if 'buffers but has only' in e or 'may spill' in e: bad.append(f'{n}: buffers near or over the card')
    for f in sorted(glob.glob(os.path.join(o, n + '.*.json'))) + [os.path.join(o, n + '.json')]:
        r = j(os.path.basename(f))
        if r and 'timings' in r:
            t = r['timings']; lines.append(f"   {os.path.basename(f)}: {r.get('tokens_predicted')} words, write {t.get('predicted_per_second',0):.1f}, read {t.get('prompt_per_second',0):.0f} ({t.get('prompt_n')}), drafted {t.get('draft_n',0)} kept {t.get('draft_n_accepted',0)}")
p27 = ((j('27b-mtp.plan.json') or {}).get('plan') or {})
if not p27.get('guesser_mib'): bad.append('27b-mtp: guesser not counted')
pg = ((j('gptoss.plan.json') or {}).get('plan') or {})
if pg.get('experts_in_ram'): bad.append('gptoss: experts went to RAM')
a, b = j('game-ref.json'), j('game.json')
if a and b:
    same = a.get('tokens') == b.get('tokens'); lines.append(f"== game: same words as without the game: {same}; {b.get('tokens_predicted')} words")
    if not same: bad.append('game: words differ')
else: bad.append('game: no reply')
for f in ['game.moves.txt', 'game.in-game-mem.txt']:
    if os.path.exists(os.path.join(o, f)): lines.append('   ' + f + ': ' + open(os.path.join(o, f)).read().strip().replace('\n', ' | '))
print('PASS' if not bad else 'CHECK - ' + '; '.join(bad))
print('\n'.join(lines))
PY
cat "$OUT/summary.txt"; echo "done $(date -u +%T)"; touch "$OUT/DONE"
