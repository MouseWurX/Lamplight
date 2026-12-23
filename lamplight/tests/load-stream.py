#!/usr/bin/env python3
# Lamplight 0200 load-stream and 0201 ram-trim test, on a stand-in card on this machine (ggml-rpc-server; build the
# checkout with GGML_RPC=ON). The card weights of a mapped brain must be read past the mapping (the process keeps fewer
# file pages resident), big RAM tensors with mmap off must be read unbuffered, the words must not change, and
# POST /context {"trim_ram": ...} must give mapped expert pages back while the brain stays loaded and answers the same.
# The warm tier (0020) must cap its pin to free RAM minus the headroom.
#   python3 lamplight/tests/load-stream.py <llama.cpp checkout with the patches, built with GGML_RPC=ON> [work folder]
# It needs llama-completion, llama-server and ggml-rpc-server in <checkout>/build/bin, numpy and gguf-py.
import json, os, re, subprocess, sys, tempfile, time, urllib.error, urllib.request
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: load-stream.py <llama.cpp checkout, built> [work folder]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='load-stream-')
HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(SRC, 'build', 'bin')
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType
src = open(os.path.join(HERE, 'experts-per-word.py'), encoding='utf-8').read().replace('\r\n', '\n')
# experts big enough that each expert table is 8 MiB (the unbuffered-read floor): 16 experts x 512 x 256 x 4 bytes
exec(src[src.index('def make_moe'):src.index("MODEL = ")].replace('HD, FF = 16, 4, 64, 4, 2, 16, 32', 'HD, FF = 16, 4, 256, 4, 2, 64, 512'))
os.makedirs(WORK, exist_ok=True)
brain = os.path.join(WORK, 'moe-8mib-experts.gguf')
if not os.path.exists(brain): make_moe(brain)
PROMPT = os.path.join(WORK, 'prompt.txt')
with open(PROMPT, 'w', newline='\n') as f: f.write(' '.join(f'word{i % 37} x{i % 11}' for i in range(60)))
PORT = 50251
rpc = subprocess.Popen([os.path.join(BIN, 'ggml-rpc-server'), '-p', str(PORT)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(1.5)
fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''))
    fails += not ok
CARD = ('--rpc', f'127.0.0.1:{PORT}', '-ngl', '99', '-ot', 'exps=CPU')
def run(env, extra=()):
    r = subprocess.run([os.path.join(BIN, 'llama-completion'), '-m', brain, '-f', PROMPT, '-n', '48', '-c', '512', '-no-cnv',
                        '--temp', '0', '-t', '2', '-lv', '4', *extra], capture_output=True, text=True, errors='replace',
                       env={**{k: v for k, v in os.environ.items() if not k.startswith('LLAMA_')}, **env}, timeout=600)
    return r.returncode, r.stdout, r.stderr
def mem(err, stage):  # (resident MiB, of which file pages) from the load memory report
    m = re.search(r'load memory: ' + re.escape(stage) + r'\s+anon\+swap\s+(\d+) MiB, resident\s+(\d+) MiB \(file\s+(\d+)', err)
    return (int(m.group(2)), int(m.group(3))) if m else None
def streamed(err):
    m = re.search(r'load stream: ([\d.]+) GiB of card weights and ([\d.]+) GiB of RAM weights', err)
    return (float(m.group(1)), float(m.group(2))) if m else None
REPORT = {'LLAMA_LOAD_MEM_REPORT': '1'}
STREAM = {'LLAMA_LOAD_STREAM': '1'}
server = None
try:
    # 0200, mapped brain on the stand-in card, experts in RAM
    code, base, err_b = run(REPORT, CARD + ('--load-mode', 'mmap'))
    check('mmap, card: answers with it off', code == 0, err_b[-400:])
    check('off: no load stream line', streamed(err_b) is None)
    code, out, err_s = run(STREAM, CARD + ('--load-mode', 'mmap'))
    check('mmap, card: answers with it on', code == 0, err_s[-400:])
    st = streamed(err_s)
    check('on: card weights were read past the mapping (%s)' % (st,), st is not None and st[0] > 0.05)
    check('on: the expert tables in RAM stay mapped (no RAM weights streamed with mmap)', st is not None and st[1] == 0.0)
    check('on: the same words as with it off', out == base and len(base) > 0)
    mb, ms = mem(err_b, 'context made'), mem(err_s, 'context made')
    check('memory report printed at each stage', all(mem(err_s, s) for s in ('before mapping', 'buffers made', 'before weights', 'weights loaded', 'context made')))
    # 0379: while answering, a line each time RAM moves by LLAMA_LOAD_MEM_WATCH_MIB (a tiny step here: every step), asked for by name only
    code, outw, err_w = run({**REPORT, 'LLAMA_LOAD_MEM_WATCH_MIB': '0.001'}, CARD + ('--load-mode', 'mmap'))
    check('the RAM watch logs the answering steps, same words', code == 0 and re.search(r'load memory: step \d+ \(\d+ tok\)', err_w) is not None and outw == base, err_w[-400:])
    check('the stream alone does not start the RAM watch', re.search(r'load memory: step \d+', err_s) is None)
    # file pages left in this process: off keeps the card weights' pages mapped (between the RAM tensors), on doesn't
    check('on: fewer file pages resident after the load (off %s MiB, on %s MiB)' % (mb and mb[1], ms and ms[1]),
          mb is not None and ms is not None and ms[1] + 50 < mb[1])
    # 0200, mmap off: RAM tensors of 8 MiB or more read unbuffered (ik_llama.cpp #3056)
    code, base_n, _ = run({}, ('--load-mode', 'none'))
    code2, out_n, err_n = run(STREAM, ('--load-mode', 'none'))
    st = streamed(err_n)
    check('mmap off: big RAM tensors read unbuffered (%s)' % (st,), code2 == 0 and st is not None and st[1] >= 0.09)
    check('mmap off: the same words as with it off', out_n == base_n and len(base_n) > 0 and out_n == base)
    # check_tensors reads through the mapping on purpose: it stays as it was
    code, out_c, err_c = run(STREAM, CARD + ('--load-mode', 'mmap', '--check-tensors'))
    check('--check-tensors: nothing streamed, same words', code == 0 and streamed(err_c) is None and out_c == base, err_c[-300:])

    # 0201: POST /context {"trim_ram": ...}
    def post(path, body, timeout=120):
        req = urllib.request.Request(f'http://127.0.0.1:18291{path}', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r: return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e: return e.code, json.loads(e.read() or b'{}')
    def start(extra, env={}):
        log = open(os.path.join(WORK, 'server.log'), 'w')
        p = subprocess.Popen([os.path.join(BIN, 'llama-server'), '-m', brain, '--port', '18291', '-c', '512', '-t', '2', '-np', '1', *extra],
                             stdout=log, stderr=subprocess.STDOUT, env={**{k: v for k, v in os.environ.items() if not k.startswith('LLAMA_')}, **env})
        for _ in range(240):
            try:
                with urllib.request.urlopen('http://127.0.0.1:18291/health', timeout=2) as r:
                    if r.status == 200: return p
            except Exception: time.sleep(0.5)
        p.kill(); sys.exit('server did not start: ' + open(os.path.join(WORK, 'server.log')).read()[-2000:])
    def complete():
        _, r = post('/completion', {'prompt': open(PROMPT).read(), 'n_predict': 32, 'temperature': 0, 'cache_prompt': False})
        return r.get('content')
    server = start(CARD + ('--load-mode', 'mmap'))
    before = complete()
    code, r = post('/context', {'trim_ram': 'experts'})
    t = r.get('trim_ram') or {}
    check('trim experts: answered at once (%s)' % t, code == 200 and t.get('ok') is True and t.get('what') == 'experts')
    check('trim experts: asked about the expert tables (%s MiB)' % t.get('asked_mib'), 90 <= (t.get('asked_mib') or 0) <= 100)
    check('trim experts: resident memory fell (%s MiB)' % t.get('freed_mib'), (t.get('freed_mib') or 0) > 50)
    check('trim experts: free RAM before and after reported', (t.get('free_ram_mib_after') or 0) > 0 and (t.get('free_ram_mib_before') or 0) > 0)
    check('trim: the brain stays loaded and answers the same', complete() == before and before)
    code, r = post('/context', {'trim_ram': 'all'})
    check('trim all: asks about more than the experts', code == 200 and (r.get('trim_ram') or {}).get('asked_mib', 0) > 100, r)
    code, r = post('/context', {'trim_ram': 'some'})
    check('trim with a wrong value: refused', code == 400, r)
    check('trim: still the same words after both', complete() == before)
    server.terminate(); server.wait(30)
    server = start(('--load-mode', 'none'))
    code, r = post('/context', {'trim_ram': True})
    t = r.get('trim_ram') or {}
    check('trim, mmap off: nothing asked, says why (%s)' % t.get('why'), code == 200 and t.get('asked_mib') == 0 and 'not mapped' in (t.get('why') or ''))
    server.terminate(); server.wait(30); server = None

    # 0201: warm tier capped to free RAM minus the headroom. Learn the fingerprint from a refusal first (as expert-tiers.py)
    rank = os.path.join(WORK, 'ranking.txt')
    with open(rank, 'w', newline='\n') as f: f.write('bob-moe-ranking 2 0 test\n0 1 5\n')
    _, _, logw = run({'LLAMA_EXPERT_WARM_MIB': '64', 'LLAMA_EXPERT_WARM_RANKING': rank}, ('--load-mode', 'mmap'))
    m = re.search(r'this brain ([0-9a-f]{16})', logw)
    if m:
        with open(rank, 'w', newline='\n') as f: f.write(f'bob-moe-ranking 2 {m.group(1)} test\n' + ''.join(f'{l} {e} {16 - e}\n' for l in range(4) for e in range(16)))
    _, out_w, logw = run({'LLAMA_EXPERT_WARM_MIB': '64', 'LLAMA_EXPERT_WARM_RANKING': rank, 'LLAMA_EXPERT_WARM_HEADROOM_MIB': '100000000'}, ('--load-mode', 'mmap'))
    check('warm: capped when the headroom leaves no room', m is not None and 'warm experts capped at 0 MiB' in logw, logw[-400:])
    _, _, logw2 = run({'LLAMA_EXPERT_WARM_MIB': '64', 'LLAMA_EXPERT_WARM_RANKING': rank}, ('--load-mode', 'mmap'))
    check('warm: not capped with room to spare', m is not None and 'warm experts capped' not in logw2)
    check('warm capped: the same words', out_w == base_n)
finally:
    if server: server.kill()
    rpc.kill()
print('ALL PASS' if fails == 0 else f'{fails} FAILED')
sys.exit(1 if fails else 0)
