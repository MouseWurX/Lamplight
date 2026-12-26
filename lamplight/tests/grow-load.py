#!/usr/bin/env python3
# Lamplight 0299 grow-load test, on a stand-in card on this machine (ggml-rpc-server; build the checkout with
# GGML_RPC=ON). A made-up mixture-of-experts brain is served over HTTP by a slow server here (range requests, a delay
# per request and a bandwidth cap), fetched by llama-grow-get, and loaded by llama-server with LLAMA_LOAD_GROW=1 while
# it arrives. The words and odds must be the same as a normal load of the finished file with every weight on the card,
# the server must answer before the download ends when the MoE cache brings the experts in, and must wait for them
# where it can't; a stopped download must resume to the same bytes.
#   python3 lamplight/tests/grow-load.py <llama.cpp checkout with the patches, built with GGML_RPC=ON> [work folder]
# Needs llama-server, ggml-rpc-server and llama-grow-get in <checkout>/build/bin, numpy and gguf-py.
import hashlib, http.server, json, os, re, shutil, socketserver, subprocess, sys, tempfile, threading, time, urllib.request
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: grow-load.py <llama.cpp checkout, built> [work folder]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='grow-load-')
HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(SRC, 'build', 'bin')
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType
src = open(os.path.join(HERE, 'experts-per-word.py'), encoding='utf-8').read().replace('\r\n', '\n')
# 128 experts of 256 KiB per expert weight (three a layer, four layers): 384 MiB of experts, about 155 MiB of core
exec(src[src.index('def make_moe'):src.index("MODEL = ")].replace('HD, FF = 16, 4, 64, 4, 2, 16, 32', 'HD, FF = 128, 4, 128, 4, 2, 32, 512'))
os.makedirs(WORK, exist_ok=True)
BRAIN = os.path.join(WORK, 'moe-128.gguf')
if not os.path.exists(BRAIN): make_moe(BRAIN)
BRAIN_SHA = hashlib.sha256(open(BRAIN, 'rb').read()).hexdigest()

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''), flush=True)
    fails += not ok

# --- the slow web server: ranges only, DELAY s per request, RATE bytes/s per connection
DELAY, RATE = 0.02, 6 << 20
served = {'requests': 0, 'bytes': 0}
class Slow(http.server.BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    def log_message(self, *a): pass
    def do_GET(self):
        size = os.path.getsize(BRAIN)
        m = re.match(r'bytes=(\d+)-(\d*)', self.headers.get('Range', ''))
        if not m:
            self.send_response(200); self.send_header('Content-Length', '0'); self.end_headers(); return
        a = int(m.group(1)); b = int(m.group(2)) if m.group(2) else size - 1
        b = min(b, size - 1)
        time.sleep(DELAY)
        self.send_response(206)
        self.send_header('Content-Range', f'bytes {a}-{b}/{size}')
        self.send_header('Content-Length', str(b - a + 1))
        self.send_header('ETag', '"' + BRAIN_SHA[:16] + '"')
        self.send_header('Accept-Ranges', 'bytes')
        self.end_headers()
        served['requests'] += 1
        with open(BRAIN, 'rb') as f:
            f.seek(a); left = b - a + 1
            while left > 0:
                k = min(left, 256 << 10)
                self.wfile.write(f.read(k)); left -= k; served['bytes'] += k
                time.sleep(k / RATE)
class TServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
web = TServer(('127.0.0.1', 0), Slow)
threading.Thread(target=web.serve_forever, daemon=True).start()
URL = f'http://127.0.0.1:{web.server_address[1]}/moe-128.gguf'

RPC_PORT = 50298
rpc = subprocess.Popen([os.path.join(BIN, 'ggml-rpc-server'), '-p', str(RPC_PORT)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(1.5)
CARD = ['--rpc', f'127.0.0.1:{RPC_PORT}', '-ngl', '99']
CACHE = ['-ot', 'exps=CPU', '--moe-cache-mib', '512', '--moe-cache-cpu-share', '0']
PROMPT = 'The quick brown fox jumps over the lazy dog because'
procs = []

def clean_env(extra):
    # GUPPI (on by default) plans from the file it reads, which a brain still downloading doesn't give it yet: off, so
    # every row runs the same layout
    return {**{k: v for k, v in os.environ.items() if not k.startswith('LLAMA_')}, 'LLAMA_GUPPI': '0', **extra}
def start(model, port, args, env, log):
    p = subprocess.Popen([os.path.join(BIN, 'llama-server'), '-m', model, '--port', str(port), '-c', '512', '-np', '1',
                          '-t', '2', '-lv', '4', *args], stdout=subprocess.DEVNULL,
                         stderr=open(os.path.join(WORK, log), 'w'), env=clean_env(env))
    procs.append(p)
    return p
def ready(port, p, timeout=300):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if p.poll() is not None: return None
        try:
            urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=1).read(); return time.time()
        except Exception: time.sleep(0.05)
    return None
def gen(port):
    body = json.dumps({'prompt': PROMPT, 'n_predict': 32, 'temperature': 0, 'n_probs': 3, 'cache_prompt': False}).encode()
    r = json.loads(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/completion', data=body,
                   headers={'Content-Type': 'application/json'}), timeout=600).read())
    return r['content'], [[t['logprob'] for t in x['top_logprobs']] for x in r['completion_probabilities']]
def stop(p):
    p.terminate()
    try: p.wait(20)
    except subprocess.TimeoutExpired: p.kill(); p.wait()
def log(name):
    return open(os.path.join(WORK, name), encoding='utf-8', errors='replace').read()
def fetch(dst, extra=()):
    for sfx in ('', '.lamplight-have', '.lamplight-want'):
        if os.path.exists(dst + sfx): os.remove(dst + sfx)
    g = subprocess.Popen([os.path.join(BIN, 'llama-grow-get'), URL, dst, '--jobs', '4', '--chunk-mib', '4', *extra],
                         stdout=open(dst + '.get.log', 'w'), stderr=subprocess.STDOUT)
    procs.append(g)
    for _ in range(600):
        if os.path.exists(dst + '.lamplight-have'): break
        time.sleep(0.01)
    return g

try:
    # reference: the finished file, every weight on the card (a normal full load)
    p = start(BRAIN, 18298, CARD, {}, 'ref.log')
    check('reference server starts', ready(18298, p) is not None, log('ref.log')[-500:])
    ref = gen(18298); stop(p)
    check('reference answers', len(ref[0]) > 0)
    # the MoE cache on the finished file gives the same numbers
    p = start(BRAIN, 18298, CARD + CACHE, {}, 'ref-cache.log')
    ready(18298, p); refc = gen(18298); stop(p)
    check('MoE cache, share 0, finished file: same words and odds as the full load', refc == ref)

    # 1. grow-load with the MoE cache: answers before the download ends, same words
    dst = os.path.join(WORK, 'grow-1.gguf')
    served.update(requests=0, bytes=0)
    t0 = time.time()
    g = fetch(dst)
    p = start(dst, 18298, CARD + CACHE, {'LLAMA_LOAD_GROW': '1'}, 'grow-1.log')
    t_ready = ready(18298, p, 600)
    t_ready_rel = (t_ready - t0) if t_ready else None
    out = gen(18298) if t_ready else None
    t_answer = time.time() - t0
    g.wait(600)
    t_done = time.time() - t0
    stop(p)
    L = log('grow-1.log')
    check('1: the downloader finished', g.returncode == 0, open(dst + '.get.log').read()[-400:])
    check('1: the file is byte for byte the brain', hashlib.sha256(open(dst, 'rb').read()).hexdigest() == BRAIN_SHA)
    check('1: the engine saw a brain still downloading', 'is still downloading; it loads as it arrives' in L)
    check('1: answering before the download ends was logged', 'answering before the download ends' in L, L[-800:])
    check(f'1: ready ({t_ready_rel and round(t_ready_rel, 1)} s) and answered ({round(t_answer, 1)} s) before the download ended ({round(t_done, 1)} s)',
          t_ready is not None and t_answer < t_done - 0.5)
    check('1: same words and odds as the full load', out == ref, f'{out and out[0]!r} vs {ref[0]!r}')
    m = re.search(r'ranges asked for first', open(dst + '.get.log').read() + L)
    wants = os.path.getsize(dst + '.lamplight-want') if os.path.exists(dst + '.lamplight-want') else 0
    check(f'1: the engine asked for experts first ({wants} bytes of asks)', wants > 0)

    # 2. no MoE cache, experts in RAM: waits for every expert before answering, same words
    dst = os.path.join(WORK, 'grow-2.gguf')
    t0 = time.time()
    g = fetch(dst)
    p = start(dst, 18298, CARD + ['-ot', 'exps=CPU'], {'LLAMA_LOAD_GROW': '1'}, 'grow-2.log')
    t_ready = ready(18298, p, 600)
    out = gen(18298) if t_ready else None
    g.wait(600)
    stop(p)
    L = log('grow-2.log')
    check('2: without the cache it waits for the experts first (logged)', 'waiting for' in L and 'expert weights' in L, L[-600:])
    ref_cpu_p = start(BRAIN, 18298, CARD + ['-ot', 'exps=CPU'], {}, 'ref-cpu.log'); ready(18298, ref_cpu_p); ref_cpu = gen(18298); stop(ref_cpu_p)
    check('2: same words and odds as the same layout loaded from the finished file', out == ref_cpu)

    # 3. everything on the card: loads as it arrives, same words
    dst = os.path.join(WORK, 'grow-3.gguf')
    g = fetch(dst)
    p = start(dst, 18298, CARD, {'LLAMA_LOAD_GROW': '1'}, 'grow-3.log')
    t_ready = ready(18298, p, 600)
    out = gen(18298) if t_ready else None
    g.wait(600)
    stop(p)
    check('3: all on the card, same words and odds as the full load', out == ref)

    # 4. a cache that answers some misses on the processor (share 1) must wait for every expert first
    dst = os.path.join(WORK, 'grow-4.gguf')
    g = fetch(dst)
    p = start(dst, 18298, CARD + ['-ot', 'exps=CPU', '--moe-cache-mib', '512', '--moe-cache-cpu-share', '1'], {'LLAMA_LOAD_GROW': '1'}, 'grow-4.log')
    t_ready = ready(18298, p, 600)
    out = gen(18298) if t_ready else None
    g.wait(600)
    stop(p)
    L = log('grow-4.log')
    check('4: share above 0 waits for the experts first, and says why', 'cpu-share above 0' in L, L[-600:])
    p = start(BRAIN, 18298, CARD + ['-ot', 'exps=CPU', '--moe-cache-mib', '512', '--moe-cache-cpu-share', '1'], {}, 'ref-4.log'); ready(18298, p); ref4 = gen(18298); stop(p)
    check('4: same words and odds as share 1 on the finished file', out == ref4)

    # 5. off unless set: the same half-downloaded file without LLAMA_LOAD_GROW is not treated as growing
    dst = os.path.join(WORK, 'grow-1.gguf')
    p = start(dst, 18298, CARD, {}, 'grow-5.log'); ready(18298, p); stop(p)
    check('5: off unless LLAMA_LOAD_GROW=1', 'grow-load' not in log('grow-5.log'))

    # 6. a stopped download resumes and fetches only what is missing
    dst = os.path.join(WORK, 'grow-6.gguf')
    g = fetch(dst)
    time.sleep(10)
    g.kill(); g.wait()
    before = served['bytes']
    g = subprocess.Popen([os.path.join(BIN, 'llama-grow-get'), URL, dst, '--jobs', '4'], stdout=open(dst + '.get2.log', 'w'), stderr=subprocess.STDOUT)
    procs.append(g)
    g.wait(600)
    again = served['bytes'] - before
    size = os.path.getsize(BRAIN)
    check('6: resumed download finished', g.returncode == 0, open(dst + '.get2.log').read()[-300:])
    check('6: resumed file is byte for byte the brain', hashlib.sha256(open(dst, 'rb').read()).hexdigest() == BRAIN_SHA)
    check(f'6: the resume fetched less than the whole file ({again >> 20} of {size >> 20} MiB)', again < size * 0.9)
    r = subprocess.run([os.path.join(BIN, 'llama-grow-get'), URL, dst], capture_output=True, text=True)
    check('6: a finished file is left alone', r.returncode == 0 and 'already complete' in r.stdout)
finally:
    for p in procs:
        if p.poll() is None:
            p.kill()
    rpc.kill()
    web.shutdown()
print('grow-load: %s (%d failed)' % ('PASS' if fails == 0 else 'FAIL', fails))
sys.exit(1 if fails else 0)
