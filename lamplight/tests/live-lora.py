#!/usr/bin/env python3
# Lamplight 0595-0597 test: LoRAs loaded, stacked, swapped and unloaded on the running llama-server.
# The reference for every set of LoRAs is a fresh server started with them (--lora); the live server must give the same
# words, and the plain brain's words again once they are off or gone.
# 0595 lora-chat-memory: a saved chat only comes back to a request with the LoRAs it was read with, and does come back.
# 0596 lora-kept: POST /context with a LoRA on keeps the brain and the LoRA in memory; --lora-init-without-apply starts off.
# 0597 live-lora: POST /lora-adapters/load and /unload, errors, a reply that still uses the LoRA, a retrained file under the
#   same name, and (on the stand-in card, ggml-rpc-server) a full expert cache that makes room.
# The brain and the LoRAs are tiny and made up (random weights, 16 experts, 4 a word, every weight F32).
#   python3 lamplight/tests/live-lora.py <llama.cpp checkout with the patches, built with GGML_RPC=ON> [work folder] [-dev CUDA0]
import json, os, shutil, subprocess, sys, tempfile, threading, time, urllib.error, urllib.request
ARGS = sys.argv[1:]
DEV = None
if '-dev' in ARGS:
    i = ARGS.index('-dev'); DEV = ARGS[i + 1]; del ARGS[i:i + 2]
SRC = os.path.abspath(ARGS[0]) if ARGS else sys.exit('usage: live-lora.py <llama.cpp checkout, built> [work folder] [-dev CUDA0]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')
WORK = os.path.abspath(ARGS[1]) if len(ARGS) > 1 else tempfile.mkdtemp(prefix='livelora-')
HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.environ.get('LT_BIN') or os.path.join(SRC, 'build', 'bin')
EXE = '.exe' if os.name == 'nt' else ''
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType
src = open(os.path.join(HERE, 'experts-per-word.py'), encoding='utf-8').read().replace('\r\n', '\n')
exec(src[src.index('def make_moe'):src.index("MODEL = ")])
os.makedirs(WORK, exist_ok=True)
brain = os.path.join(WORK, 'moe-k4.gguf')
if not os.path.exists(brain): make_moe(brain, used=4)
E, L, D, FF, R = 16, 4, 64, 32, 8

def make_lora(out, seed, s=0.5, bad=False):
    # experts (ffn_up/down_exps) and attention (attn_q), so both kinds of product carry it
    w = GGUFWriter(out, 'qwen3moe')
    w.add_type('adapter'); w.add_string('adapter.type', 'lora'); w.add_float32('adapter.lora.alpha', float(R))
    rng = np.random.default_rng(seed)
    def t(name, *shape): w.add_tensor(name, (rng.standard_normal(shape) * s).astype(np.float32))
    for i in range(L):
        t(f'blk.{i}.attn_q.weight.lora_a', R, D + (8 if bad else 0)); t(f'blk.{i}.attn_q.weight.lora_b', D, R)
        t(f'blk.{i}.ffn_up_exps.weight.lora_a', E, R, D);    t(f'blk.{i}.ffn_up_exps.weight.lora_b', E, FF, R)
        t(f'blk.{i}.ffn_down_exps.weight.lora_a', E, R, FF); t(f'blk.{i}.ffn_down_exps.weight.lora_b', E, D, R)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

red, blue, red2, wrong = (os.path.join(WORK, n + '.gguf') for n in ('red', 'blue', 'red-retrained', 'wrong-shape'))
make_lora(red, 1); make_lora(blue, 2); make_lora(red2, 3); make_lora(wrong, 4, bad=True)

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({str(why)[:400]})' if why != '' and not ok else ''), flush=True)
    fails += not ok

procs = []
PORT = 50471
def http(port, path, body=None):
    r = urllib.request.Request(f'http://127.0.0.1:{port}{path}', data=None if body is None else json.dumps(body).encode(),
                               headers={'Content-Type': 'application/json'})
    try:
        return 200, json.loads(urllib.request.urlopen(r, timeout=120).read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b'{}')
class Server:
    def __init__(self, name, *args, env=None):
        global PORT
        PORT += 1; self.port = PORT; self.log = os.path.join(WORK, name + '.log')
        e = {**os.environ, 'LLAMA_GUPPI': '0', **(env or {})}
        card = ['-dev', DEV, '-ngl', '99'] if DEV else []
        self.p = subprocess.Popen([os.path.join(BIN, 'llama-server' + EXE), '-m', brain, '--port', str(self.port), '-c', '512', '-np', '1',
                                   '-t', '2', '-b', '128', '-ub', '64', '--no-warmup', '-lv', '4', *card, *args],
                                  stdout=subprocess.DEVNULL, stderr=open(self.log, 'w'), env=e)
        procs.append(self.p)
        for _ in range(300):
            try: urllib.request.urlopen(f'http://127.0.0.1:{self.port}/health', timeout=1).read(); return
            except Exception:
                if self.p.poll() is not None: break
                time.sleep(0.1)
        raise SystemExit(f'{name}: the server did not start: ' + self.text()[-2000:])
    def text(self): return open(self.log, errors='replace').read()
    def get(self, path): return http(self.port, path)
    def post(self, path, body): return http(self.port, path, body)
    def gen(self, prompt, n=24, lora=None, **kw):
        b = {'prompt': prompt, 'n_predict': n, 'temperature': 0, 'cache_prompt': True, 'ignore_eos': True, 'return_tokens': True, **kw}
        if lora is not None: b['lora'] = [{'id': i, 'scale': s} for i, s in lora.items()]
        code, r = self.post('/completion', b)
        return r.get('tokens') if code == 200 else (code, r)
    def cached(self, prompt, **kw):
        lora = kw.pop('lora', None)
        b = {'prompt': prompt, 'n_predict': 24, 'temperature': 0, 'cache_prompt': True, 'ignore_eos': True, 'return_tokens': True}
        if lora is not None: b['lora'] = [{'id': i, 'scale': s} for i, s in lora.items()]
        r = self.post('/completion', b)[1]
        return r['tokens'], r['timings']['prompt_n']
    def alive(self): return self.p.poll() is None
    def stop(self): self.p.kill(); self.p.wait()

P1 = [(i * 7) % 900 + 100 for i in range(120)]   # two chats that share nothing
P2 = [(i * 11) % 900 + 1100 for i in range(120)]
try:
    # ---- the references, each from a fresh server
    def ref(name, *args):
        s = Server('ref-' + name, *args); out = (s.gen(P1), s.gen(P2)); s.stop(); return out
    plain  = ref('plain')
    r_red  = ref('red', '--lora', red)
    r_blue = ref('blue', '--lora', blue)
    r_both = ref('both', '--lora-scaled', f'{red}:0.5,{blue}:0.75')
    r_red2 = ref('red2', '--lora', red2)
    check('the references differ (each LoRA changes the words)', len({str(x) for x in (plain, r_red, r_blue, r_both, r_red2)}) == 5)

    # ---- off by default
    s = Server('off', '--lora', red)
    code, r = s.post('/lora-adapters/load', {'path': blue})
    check('without --live-lora loading is refused', code != 200 and 'live-lora' in str(r), (code, r))
    code, r = s.post('/lora-adapters/unload', {'id': 0})
    check('without --live-lora unloading is refused', code != 200 and s.gen(P1) == r_red[0], (code, r))
    s.stop()

    # ---- load, stack, swap, unload
    s = Server('live', '--live-lora')
    check('live server, nothing loaded: the plain words', s.gen(P1) == plain[0])
    code, r = s.post('/lora-adapters/load', {'path': red})
    check('red loads and gets id 0', code == 200 and r.get('id') == 0, (code, r))
    check('red on: the words of a server started with it', (s.gen(P1), s.gen(P2)) == r_red)
    code, r = s.post('/lora-adapters/load', {'path': blue, 'scale': 0})
    check('blue loads switched off, id 1, red alone still plays', code == 200 and r.get('id') == 1 and s.gen(P1) == r_red[0], (code, r))
    s.post('/lora-adapters', [{'id': 0, 'scale': 0.5}, {'id': 1, 'scale': 0.75}])
    check('stacked, red 0.5 and blue 0.75: the words of a server started so', (s.gen(P1), s.gen(P2)) == r_both)
    s.post('/lora-adapters', [])
    check('both off: the plain words again', (s.gen(P1), s.gen(P2)) == plain)
    check('per request: blue only', (s.gen(P1, lora={1: 1}), s.gen(P2, lora={1: 1})) == r_blue)

    # ---- 0595: saved chats and LoRAs
    t, n = s.cached(P1, lora={0: 1}); ok = t == r_red[0]
    t, n = s.cached(P2);              ok = ok and t == plain[1]
    t, n = s.cached(P1)
    check('0595 a chat saved with red on is not given to a plain request', ok and t == plain[0], n)
    t, n = s.cached(P1, lora={0: 1})
    check('0595 red back on: right words, and its saved chat comes back (little read again)', t == r_red[0] and n < 40, n)
    t, n = s.cached(P1)
    check('0595 red off again: right words, and the plain chat comes back', t == plain[0] and n < 40, n)

    # ---- errors leave everything as it was
    for what, path in (('a file that is not there', os.path.join(WORK, 'nope.gguf')), ('a brain', brain), ('a LoRA of the wrong shape', wrong)):
        code, r = s.post('/lora-adapters/load', {'path': path})
        check(f'{what} is refused, the server goes on', code == 400 and s.alive() and s.gen(P1) == plain[0], (code, r))
    for body in ({}, {'path': 3}, {'path': red, 'scale': 'x'}, []):
        code, r = s.post('/lora-adapters/load', body)
        check(f'a malformed load {json.dumps(body)[:40]} is refused', code == 400, (code, r))
    code, r = s.post('/lora-adapters/unload', {'id': 7})
    check('unloading an id nobody has is refused', code == 400, (code, r))

    # ---- 0596: a new context with LoRAs in memory; the file is not needed again
    gone = os.path.join(WORK, 'gone.gguf'); shutil.copy(blue, gone)
    code, r = s.post('/lora-adapters/load', {'path': gone, 'scale': 0}); gid = r.get('id')
    os.remove(gone)
    code, r = s.post('/context', {'n_ubatch': 128})
    check('0596 a context change keeps the brain with LoRAs loaded', code == 200 and r.get('brain_kept') is True, (code, r))
    check('0596 ... and the LoRAs, whose words are the same', s.gen(P1, lora={0: 1}) == r_red[0] and s.gen(P1, lora={gid: 1}) == r_blue[0] and s.gen(P1) == plain[0])

    # ---- unload
    code, r = s.post('/lora-adapters/unload', {'id': 0})
    ids = [x['id'] for x in s.get('/lora-adapters')[1]]
    check('red unloads, the others keep their ids', code == 200 and ids == [1, gid], (code, r, ids))
    code, r = s.post('/completion', {'prompt': P1, 'n_predict': 4, 'lora': [{'id': 0, 'scale': 1}]})
    check('a request that names it gets an error', code == 400, (code, r))
    code, r = s.post('/lora-adapters', [{'id': 0, 'scale': 1}])
    check('switching it on gets an error', code == 400, (code, r))
    check('after the unload: plain words, blue still right', s.gen(P1) == plain[0] and s.gen(P1, lora={1: 1}) == r_blue[0])

    # ---- a retrained file under the same name
    same = os.path.join(WORK, 'same-name.gguf'); shutil.copy(red, same)
    a = s.post('/lora-adapters/load', {'path': same, 'scale': 0})[1]['id']; first = s.gen(P1, lora={a: 1})
    s.post('/lora-adapters/unload', {'id': a}); shutil.copy(red2, same)
    b = s.post('/lora-adapters/load', {'path': same, 'scale': 0})[1]['id']; second = s.gen(P1, lora={b: 1})
    check('a retrained file under the same name plays its new words', first == r_red[0] and second == r_red2[0] and a != b)

    # ---- unload while a reply uses it
    long_ref = s.gen(P1, n=300, lora={b: 1})
    s.gen(P2)
    out, done = {}, {}
    def reply(): out['t'] = s.gen(P1, n=300, lora={b: 1}); done['reply'] = time.time()
    th = threading.Thread(target=reply); th.start()
    for _ in range(500):
        if any(x.get('is_processing') for x in s.get('/slots')[1]): break
        time.sleep(0.002)
    busy = any(x.get('is_processing') for x in s.get('/slots')[1])
    code, r = s.post('/lora-adapters/unload', {'id': b}); done['unload'] = time.time(); th.join()
    waited = 'goes as soon as the replies that use it are done' in s.text()
    check('unloading waits for the reply that uses it, whose words are whole', busy and waited and code == 200 and out['t'] == long_ref, (busy, waited, code, r))
    for i in range(6):
        k = s.post('/lora-adapters/load', {'path': (red, blue)[i % 2]})[1]['id']
        good = s.gen(P1) == (r_red, r_blue)[i % 2][0]
        code, r = s.post('/lora-adapters/unload', {'id': k})
        if not good or code != 200: break
    check('six swaps in a row: right words each time, plain at the end', good and code == 200 and s.gen(P1) == plain[0], (i, code, r))
    s.stop()

    # ---- two replies at once with different LoRAs
    s = Server('two', '--live-lora', '-np', '2', '-c', '1024')
    for f in (red, blue): s.post('/lora-adapters/load', {'path': f, 'scale': 0})
    got = {}
    ts = [threading.Thread(target=lambda i=i: got.__setitem__(i, s.gen(P1, lora={i: 1}))) for i in (0, 1)]
    [t.start() for t in ts]; [t.join() for t in ts]
    check('two replies at once, red and blue: each its own words', got[0] == r_red[0] and got[1] == r_blue[0])
    s.stop()

    s = Server('init-off', '--lora', red, '--lora-init-without-apply')
    check('0596 --lora-init-without-apply starts with the LoRA off', s.gen(P1) == plain[0] and s.gen(P1, lora={0: 1}) == r_red[0])
    s.stop()

    # ---- the experts' cache on a card: with and without room
    if DEV: card = ['-dev', DEV, '-ngl', '99']
    else:
        rpc = subprocess.Popen([os.path.join(BIN, 'ggml-rpc-server' + EXE), '-p', '50470'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        procs.append(rpc); time.sleep(1.5); card = ['--rpc', '127.0.0.1:50470', '-ngl', '99']
    card += ['--n-cpu-moe', str(L), '--moe-cache-mib', '1']
    freef = os.path.join(WORK, 'free.txt'); open(freef, 'w').write('100000')
    s = Server('cache', '--live-lora', *card, env={'LLAMA_MOE_CACHE_FILL': '1', 'LLAMA_GUPPI_TEST_FREE': freef})
    c_plain = s.gen(P1)
    code, r = s.post('/lora-adapters/load', {'path': red})
    c_red = s.gen(P1)
    check('expert cache, room to spare: loads without a new context', code == 200 and 'room' not in r, (code, r))
    if not DEV: check('expert cache: the words of the brain without it', (c_plain, c_red) == (plain[0], r_red[0]))
    s.post('/lora-adapters/unload', {'id': 0})
    check('expert cache: plain words after the unload', s.gen(P1) == c_plain)
    open(freef, 'w').write('1')
    code, r = s.post('/lora-adapters/load', {'path': wrong})
    check('no room: a LoRA of the wrong shape is refused, the old settings are back', code == 400 and s.gen(P1) == c_plain, (code, r))
    # twice with P1 between: the second time the prompt comes from the saved chat, as in the reply below, so a real card rounds alike
    s.gen(P2, n=300); s.gen(P1); long_plain = s.gen(P2, n=300)
    out = {}
    s.gen(P1)
    th = threading.Thread(target=lambda: out.__setitem__('t', s.gen(P2, n=300))); th.start()
    for _ in range(500):
        if any(x.get('is_processing') for x in s.get('/slots')[1]): break
        time.sleep(0.002)
    code, r = s.post('/lora-adapters/load', {'path': red}); th.join()
    room = r.get('room', {})
    check('no room: the context is made again around it, brain kept', code == 200 and room.get('ok') is True and room.get('brain_kept') is True, (code, r))
    check('... and the working reply goes on to the same words', room.get('jobs_kept') == 1 and out['t'] == long_plain, room)
    check('... and red plays', s.gen(P1) == c_red)
    code, r = s.post('/lora-adapters/unload', {'id': r.get('id')})
    check('its room goes back when it is unloaded', code == 200 and r.get('room', {}).get('ok') is True and s.gen(P1) == c_plain, (code, r))
    s.stop()
finally:
    for p in procs:
        if p.poll() is None: p.kill()
print('ALL PASS' if not fails else f'{fails} FAILED')
sys.exit(1 if fails else 0)
