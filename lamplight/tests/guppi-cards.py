#!/usr/bin/env python3
# Lamplight 0648 test: GUPPI on four cards with experts that don't all fit in RAM (Models, handoffs #194: Ergo). The experts
# that stay on the cards come from every card's layers in turn, the chat that was asked for stays, no card is over, and the
# server loads and answers. LLAMA_GUPPI_STATIC_EXPS_SPREAD=0 is the old way: all of them on the last cards.
# Runs on the processor with four stand-in cards (ggml-rpc-server) and a made-up brain of 24 layers.
#   python3 lamplight/tests/guppi-cards.py <llama.cpp checkout, built with GGML_RPC=ON> [work folder]
import json, os, re, subprocess, sys, tempfile, time, urllib.request
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: guppi-cards.py <llama.cpp checkout, built> [work folder]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='gcards-')
BIN = os.path.join(SRC, 'build', 'bin')
os.makedirs(WORK, exist_ok=True)
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
import gguf
kit = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'guppi.py'), encoding='utf-8').read()
exec(kit[kit.index('def make_moe'):kit.index('def make_dense')])
LAYERS, CARDS, PORT, RPC = 24, 4, 18361, 50181
brain = os.path.join(WORK, 'cards.gguf')
make_moe(brain, ctx=32768, E=64, L=LAYERS, FF=512) # 24 MiB of experts a layer, 576 in all
web = urllib.request.build_opener(urllib.request.ProxyHandler({}))
fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''), flush=True)
    fails += not ok
def post(path, body):
    r = urllib.request.Request(f'http://127.0.0.1:{PORT}{path}', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    return json.load(web.open(r, timeout=300))
def run(card_mib, ram_mib, extra=(), **env):
    rpcs = [subprocess.Popen([os.path.join(BIN, 'ggml-rpc-server'), '-H', '127.0.0.1', '-p', str(RPC + i)], stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL) for i in range(CARDS)]
    log = os.path.join(WORK, 'server.log')
    e = {**os.environ, 'LLAMA_GUPPI': '1', 'LLAMA_GUPPI_MARGIN_MIB': '0', 'LLAMA_GUPPI_RAM_FREE_MIB': '0', 'LLAMA_GUPPI_DEBUG': '1',
         'LLAMA_GUPPI_TEST_CARD_KIB': str(card_mib*1024), 'LLAMA_GUPPI_TEST_RAM_AVAIL_MIB': str(ram_mib), 'LLAMA_GUPPI_REPEAT': '0', **env}
    p = subprocess.Popen([os.path.join(BIN, 'llama-server'), '-m', brain, '--port', str(PORT), '-t', '2', '--no-repack', '-lv', '4', '-np', '1',
                          '-c', '8192', '-ub', '256', '--rpc', ','.join(f'127.0.0.1:{RPC + i}' for i in range(CARDS)), *extra],
                         env=e, stdout=subprocess.DEVNULL, stderr=open(log, 'w'))
    plan, words = {}, 0
    try:
        for _ in range(300):
            if p.poll() is not None: break
            try: web.open(f'http://127.0.0.1:{PORT}/health', timeout=1); break
            except OSError: time.sleep(0.2)
        if p.poll() is None:
            plan = post('/context', {'guppi': True}).get('plan') or {}
            words = post('/completion', {'prompt': [1] + [3 + (i*37) % 300 for i in range(300)], 'n_predict': 16, 'temperature': 0, 'ignore_eos': True}).get('tokens_predicted', 0)
    except OSError as err: print('  server:', err)
    finally:
        for q in (p, *rpcs): q.kill(); q.wait()
    text = open(log, encoding='utf-8', errors='replace').read()
    m = re.search(r'the experts of (\d+) layer\(s\) \(([0-9,]+); (\d+) MiB\) stay on the card', text)
    need = [int(x) for x in re.findall(r'measure \S+ n=\d+ ub=\d+: need (\d+) MiB', text)][-CARDS:]
    return plan, words, sorted(int(x) for x in m.group(2).split(',')) if m else [], need, text
card_of = lambda il, n=LAYERS + 1: il*CARDS//n
def show(kept): return [sum(card_of(il) == c for il in kept) for c in range(CARDS)]

plan, words, kept, need, text = run(120, 400)
check('RAM 176 MiB short, four cards of 120: 8 layers of experts kept, two on each card', show(kept) == [2, 2, 2, 2], (show(kept), kept))
check('  no card is over its size', need and max(need) <= 120, need)
check('  the chat asked for stays and is said to fit', plan.get('n_ctx') == 8192 and 'more than the memory holds' not in text, plan.get('n_ctx'))
check('  the server loads and answers', words == 16, text[-1500:])
_, _, old, need_old, _ = run(120, 400, LLAMA_GUPPI_STATIC_EXPS_SPREAD='0')
check('LLAMA_GUPPI_STATIC_EXPS_SPREAD=0: the old way, all from the end, the last card over', old and old == list(range(LAYERS - len(old), LAYERS)) and max(need_old) > 120, (old, need_old))
_, words, kept, need, text = run(120, 400, ('-ts', '1,1,1,3'))
own = [min(3, il*6//(LAYERS + 1)) for il in range(LAYERS)]
check('--tensor-split 1,1,1,3 by hand: the kept layers follow the cards the layers really sit on', kept and len({own[il] for il in kept}) == CARDS and max(need) <= 120, (kept, need))
print(f'{fails} failed' if fails else 'all passed')
sys.exit(1 if fails else 0)
