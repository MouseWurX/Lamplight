#!/usr/bin/env python3
# Lamplight 0597 check on a real brain and a real card, GUPPI on: a made-up LoRA (random, on every layer's attn_output, high
# rank so it takes real card memory) is loaded into a running server, switched, and unloaded. Prints what the card had free at
# every step, how long each step took and whether the expert cache made room. Words: the plain ones must come back after the
# LoRA is off and after it is gone, and the LoRA's must repeat. A fresh server with --lora is compared too, for information:
# GUPPI may plan it otherwise, and a real card's words can depend on the plan.
#   python3 lamplight/tests/live-lora-real.py <folder with llama-server> <brain.gguf> <work folder> [rank, 256] [extra server args...]
import json, os, subprocess, sys, time, urllib.error, urllib.request
if len(sys.argv) < 4: sys.exit('usage: live-lora-real.py <bin> <brain.gguf> <work folder> [rank] [server args]')
BIN, BRAIN, WORK = (os.path.abspath(a) for a in sys.argv[1:4])
RANK = int(sys.argv[4]) if len(sys.argv) > 4 else 256
EXTRA = sys.argv[5:]
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'llama.cpp', 'gguf-py') if os.path.isdir(os.path.join(ROOT, 'llama.cpp', 'gguf-py')) else os.path.join(ROOT, 'gguf-py'))
import numpy as np
from gguf import GGUFReader, GGUFWriter
os.makedirs(WORK, exist_ok=True)
r = GGUFReader(BRAIN); arch = r.fields['general.architecture'].contents()
lora = os.path.join(WORK, f'made-up-r{RANK}.gguf')
w = GGUFWriter(lora, arch); w.add_type('adapter'); w.add_string('adapter.type', 'lora'); w.add_float32('adapter.lora.alpha', float(RANK))
rng = np.random.default_rng(5); n = mib = 0
for t in r.tensors:
    if t.name.endswith('.attn_output.weight') and len(t.shape) == 2:
        n_in, n_out = int(t.shape[0]), int(t.shape[1])
        a = (rng.standard_normal((RANK, n_in)) / n_in ** 0.5).astype(np.float32); b = (rng.standard_normal((n_out, RANK)) * 0.3 / RANK ** 0.5).astype(np.float32)
        w.add_tensor(t.name + '.lora_a', a); w.add_tensor(t.name + '.lora_b', b); n += 1; mib += (a.nbytes + b.nbytes) / 1048576
if not n: sys.exit('FAIL no attn_output.weight in this brain')
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close(); del r
print(f'LoRA: {n} layers, rank {RANK}, {mib:.0f} MiB, {arch}', flush=True)
fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({str(why)[:400]})' if why != '' and not ok else ''), flush=True); fails += not ok
PORT = 50490
def http(path, body=None, timeout=600):
    q = urllib.request.Request(f'http://127.0.0.1:{PORT}{path}', data=None if body is None else json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    try: return 200, json.loads(urllib.request.urlopen(q, timeout=timeout).read())
    except urllib.error.HTTPError as e: return e.code, json.loads(e.read() or b'{}')
def start(name, *args):
    p = subprocess.Popen([os.path.join(BIN, 'llama-server' + ('.exe' if os.name == 'nt' else '')), '-m', BRAIN, '--port', str(PORT), '-np', '1', *args, *EXTRA],
                         stdout=subprocess.DEVNULL, stderr=open(os.path.join(WORK, name + '.log'), 'w'))
    for _ in range(1200):
        try:
            if urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health', timeout=2).status == 200: return p
        except Exception: pass
        if p.poll() is not None: break
        time.sleep(0.5)
    p.kill(); print(open(os.path.join(WORK, name + '.log'), errors='replace').read()[-3000:]); sys.exit(f'FAIL {name}: the server did not start')
TASK = 'Write a Python function that reads a CSV file of orders and prints the total for each customer, then explain it in a few sentences.\n'
def step(what):
    code, g = http('/completion', {'prompt': TASK, 'n_predict': 200, 'temperature': 0, 'cache_prompt': True, 'return_tokens': True})
    t = g.get('timings', {}); free = http('/context', {'guppi': True})[1]; live = (free.get('guppi') or free).get('live', {}) if isinstance(free, dict) else {}
    print(f"  {what}: write {t.get('predicted_per_second', 0):.1f} tok/s, read {t.get('prompt_n')} tokens, card free {live.get('card_free_mib')} MiB, {json.dumps(g.get('content', ''))[:90]}", flush=True)
    return g.get('tokens')
p = start('live', '--live-lora')
try:
    plain = step('plain'); again = step('plain again')
    check('the plain words repeat (else the word checks below say nothing)', plain and plain == again)
    code, a = http('/lora-adapters/load', {'path': lora}); print('  load:', json.dumps(a), flush=True)
    check('the LoRA loads', code == 200, a)
    on = step('LoRA on'); check('it changes the words', on and on != plain)
    http('/lora-adapters', []); off = step('switched off'); check('switched off: the plain words', off == plain)
    http('/lora-adapters', [{'id': a.get('id', 0), 'scale': 1}]); on2 = step('on again'); check('on again: the same words as before', on2 == on)
    code, u = http('/lora-adapters/unload', {'id': a.get('id', 0)}); print('  unload:', json.dumps(u), flush=True)
    check('it unloads', code == 200, u)
    gone = step('unloaded'); check('unloaded: the plain words', gone == plain)
    ok = True
    for i in range(5):
        code, a = http('/lora-adapters/load', {'path': lora, 'scale': 0}); ok = ok and code == 200
        code, u = http('/lora-adapters/unload', {'id': a.get('id', 0)}); ok = ok and code == 200
    gone = step('after five more loads and unloads'); check('five more loads and unloads: the plain words', ok and gone == plain)
finally:
    p.kill(); p.wait()
p = start('fresh', '--lora', lora)
try: fresh = step('fresh server with --lora'); print('  INFO a fresh server with --lora writes the same words:', fresh == on, flush=True)
finally: p.kill(); p.wait()
print('ALL PASS' if not fails else f'{fails} FAILED'); sys.exit(1 if fails else 0)
