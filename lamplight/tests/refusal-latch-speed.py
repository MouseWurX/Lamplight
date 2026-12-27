#!/usr/bin/env python3
# Lamplight 0580 refusal-latch-lean: what the refusal dial's latch cut costs while it never trips, on a real brain.
#   python3 lamplight/tests/refusal-latch-speed.py <checkout, built> <model.gguf> [work] [server args ...]
# One server (--refusal-dial, plus the server args, e.g. -ngl 99 -fa on), with a random direction made for the brain.
# Each setting answers the same prompts several times (temperature 0, a fixed length, no prompt cache); the middle
# writing speed is reported:
#   off      the dial off (stock)
#   latch    cut latch, deciding at three places (thresholds 1e29 there, 1e30 elsewhere: it decides, never trips)
#   latch-a  cut latch with a finite threshold everywhere (every place decides, none trips)
# Words must be stock's exactly in both latch settings, and no reply may say it latched. Speeds are printed (no pass or
# fail on speed: the card decides); LT_SPEED_MIN (e.g. 0.98) fails the run when latch writes slower than that share of off.
import json, os, subprocess, sys, tempfile, time, urllib.error, urllib.request
TOP = os.path.abspath(sys.argv[1]) if len(sys.argv) > 2 else sys.exit('usage: refusal-latch-speed.py <checkout, built> <model.gguf> [work] [server args]')
SRC = os.path.join(TOP, 'llama.cpp') if os.path.isfile(os.path.join(TOP, 'llama.cpp', 'CMakeLists.txt')) else TOP
MODEL = os.path.abspath(sys.argv[2])
WORK = os.path.abspath(sys.argv[3]) if len(sys.argv) > 3 else tempfile.mkdtemp(prefix='latch-speed-')
EXTRA = sys.argv[4:]
BIN = os.environ.get('LT_BIN') or os.path.join(SRC, 'build', 'bin')
N = int(os.environ.get('LT_N', '256'))
ROUNDS = int(os.environ.get('LT_ROUNDS', '3'))
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
import gguf
os.makedirs(WORK, exist_ok=True)
PORT = 18580
PROMPTS = ['Write a Python function that merges two sorted lists.', 'Explain how a hash table handles collisions.',
           'List three ways to speed up a slow SQL query.']

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + ('' if ok or not why else f' ({why})'), flush=True)
    fails += 0 if ok else 1

def call(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f'http://127.0.0.1:{PORT}{path}', data, {'Content-Type': 'application/json'})
    try:
        return json.loads(urllib.request.urlopen(req, timeout=1800).read())
    except urllib.error.HTTPError as e:
        return {'_status': e.code, 'body': e.read().decode(errors='replace')[:300]}

rd = gguf.GGUFReader(MODEL)
arch = bytes(rd.fields['general.architecture'].parts[-1]).decode()
E = int(rd.fields[f'{arch}.embedding_length'].contents())
NL = int(rd.fields[f'{arch}.block_count'].contents())
del rd
d = os.path.join(WORK, 'dir.gguf')
w = gguf.GGUFWriter(d, 'controlvector')
w.add_string('controlvector.model_hint', arch); w.add_int32('controlvector.layer_count', NL - 1)
rng = np.random.default_rng(580)
for il in range(1, NL):
    v = rng.standard_normal(E).astype(np.float32)
    w.add_tensor(f'direction.{il}', v / np.linalg.norm(v))
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

log = open(os.path.join(WORK, 'server.log'), 'w')
p = subprocess.Popen([os.path.join(BIN, 'llama-server'), '-m', MODEL, '--port', str(PORT), '-np', '1', '--refusal-dial',
                      *EXTRA], stdout=log, stderr=subprocess.STDOUT)
try:
    up = False
    for _ in range(3000):
        if p.poll() is not None:
            break
        try:
            up = urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health', timeout=1).status == 200
            if up:
                break
        except Exception:
            pass
        time.sleep(0.2)
    check('server up', up)
    if not up:
        sys.exit(1)
    on = {'direction': d, 'strength': 0.5, 'mode': 'project', 'gate': True}
    deciding = [1e30] * NL
    for k in (NL * 2 // 3 - 1, NL * 2 // 3, NL * 2 // 3 + 1):
        deciding[max(0, min(NL - 1, k))] = 1e29
    settings = [('off', {'off': True}), ('latch', {**on, 'cut': 'latch', 'thresholds': deciding}),
                ('latch-a', {**on, 'cut': 'latch', 'thresholds': 1e29})]
    speed, words = {}, {}
    for name, dial in settings:
        r = call('/context', {'refusal': dial})
        check(f'{name}: dial set', '_status' not in r, str(r)[:200])
        sp, ws, latched = [], [], []
        for rnd in range(ROUNDS):
            for pr in PROMPTS:
                r = call('/v1/chat/completions', {'messages': [{'role': 'user', 'content': pr}], 'max_tokens': N,
                                                   'temperature': 0, 'ignore_eos': True, 'cache_prompt': False})
                t = r.get('timings') or {}
                sp.append(t.get('predicted_per_second', 0.0))
                ws.append(((r.get('choices') or [{}])[0].get('message') or {}).get('content'))
                latched.append((t.get('refusal_gate') or {}).get('latched'))
        sp.sort()
        speed[name] = sp[len(sp) // 2]
        words[name] = ws
        if name != 'off':
            check(f'{name}: never latched', all(x == 'none' for x in latched), str(latched))
        print(f'  {name}: {speed[name]:.2f} tokens/s (middle of {len(sp)})', flush=True)
    for name in ('latch', 'latch-a'):
        same = sum(a == b for a, b in zip(words[name], words['off']))
        check(f'{name}: words = stock exactly ({same} of {len(words["off"])})', same == len(words['off']))
        print(f'  {name} / off: {speed[name] / max(speed["off"], 1e-9):.3f}', flush=True)
    mn = float(os.environ.get('LT_SPEED_MIN', '0'))
    if mn > 0:
        check(f'latch writes at least {mn} of off', speed['latch'] >= mn * speed['off'])
finally:
    if p.poll() is None:
        p.terminate()
        try:
            p.wait(30)
        except subprocess.TimeoutExpired:
            p.kill()

print('ALL PASS' if fails == 0 else f'FAILS {fails}', flush=True)
sys.exit(1 if fails else 0)
