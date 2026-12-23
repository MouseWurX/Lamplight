#!/usr/bin/env python3
# Lamplight 0252 test: LLAMA_KV_STRATA=<copy type> (StrataFlux, after FLYX) with LLAMA_KV_SPLIT=N. Past the split, the
# card scans a low-bit copy of every cell, picks each row's most attended cells per KV head, reads only those exactly
# from RAM and corrects the copy's attention with them. With every cell picked (LLAMA_KV_STRATA_MIN/MAX over the
# context) the correction swaps the whole copy for the exact cache, so the words must match the split alone; with the
# usual picks it is lossy (Turbo only), so the test checks that it runs and says so. A tiny brain on a stand-in card
# (ggml-rpc-server; build with GGML_RPC=ON), and on a Vulkan card when one is there (lavapipe counts).
# A q8_0 cache keeps the Hadamard turn on in both runs (StrataFlux turns K and V for its copy, which an f16 cache
# otherwise skips, and that alone can flip a near tie on a random brain).
#   python3 lamplight/tests/kv-strata.py <llama.cpp checkout with the patches, built with GGML_RPC=ON> [work folder]
# It needs llama-completion, llama-server, test-llama-archs and ggml-rpc-server in <checkout>/build/bin, numpy and gguf-py.
import json, os, subprocess, sys, tempfile, time, urllib.request
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: kv-strata.py <llama.cpp checkout, built> [work folder]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='kvstrata-')
HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(SRC, 'build', 'bin')
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType
src = open(os.path.join(HERE, 'experts-per-word.py'), encoding='utf-8').read().replace('\r\n', '\n')
exec(src[src.index('def make_moe'):src.index("MODEL = ")].replace('HD, FF = 16, 4, 64, 4, 2, 16, 32', 'HD, FF = 16, 4, 64, 4, 2, 64, 32')
     .replace('add_context_length(512)', 'add_context_length(4096)'))
os.makedirs(WORK, exist_ok=True)
brain = os.path.join(WORK, 'moe-hd64-4k.gguf')
if not os.path.exists(brain): make_moe(brain)
LONG = os.path.join(WORK, 'prompt-long.txt')
with open(LONG, 'w') as f: f.write(' '.join(f'word{i % 37} x{i % 11}' for i in range(300)))  # about 1,440 tokens
PORT = 50246
rpc = subprocess.Popen([os.path.join(BIN, 'ggml-rpc-server'), '-p', str(PORT)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       env={**os.environ, 'GGML_VK_VISIBLE_DEVICES': 'none'})
time.sleep(1.5)
fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''))
    fails += not ok
SPLIT = {'LLAMA_KV_SPLIT': '256'}
ALL = {**SPLIT, 'LLAMA_KV_STRATA': 'q8_0', 'LLAMA_KV_STRATA_MIN': '4096', 'LLAMA_KV_STRATA_MAX': '4096'}
def run(env, model=brain, dev=('--rpc', f'127.0.0.1:{PORT}', '-dev', 'RPC0'), n='48', ub='512', kv='q8_0', extra=(), vk='none'):
    r = subprocess.run([os.path.join(BIN, 'llama-completion'), '-m', model, *dev, '-ngl', '99', '-f', LONG, '-n', n,
                        '-c', '2048', '-b', ub, '-ub', ub, '-fa', 'on', '-no-cnv', '--temp', '0', '-t', '2', '-lv', '4',
                        '-ctk', kv, '-ctv', kv, *extra],
                       capture_output=True, text=True, errors='replace', env={**os.environ, 'GGML_VK_VISIBLE_DEVICES': vk, **env}, timeout=1200)
    return r.returncode, r.stdout, r.stderr
USED = 'StrataFlux: writing past cell 256'
try:
    code, base, err = run(SPLIT)
    check('the split alone answers', code == 0, err[-300:])
    code, out, err = run(ALL)
    check('every cell picked: it says it is on', 'StrataFlux: every cell again at q8_0' in err and USED in err, err[-300:])
    check('every cell picked: the same words as the split alone', code == 0 and out == base)
    for t in ('q2_kv', 'q4_0'):
        code, out, err = run({**SPLIT, 'LLAMA_KV_STRATA': t})
        check(f'{t} copy, the usual picks: it runs and says so', code == 0 and USED in err and len(out) > len(base) - 400, err[-300:])
    # guess-ahead rounds and small batches: 8 rows at a time, each row on its own
    code, base8, err = run(SPLIT, ub='8', n='24')
    code2, out8, err = run(ALL, ub='8', n='24')
    check('8-row batches, every cell picked: the same words as the split alone', code == 0 and code2 == 0 and out8 == base8 and USED in err, err[-300:])
    # Qwen 3.5 / 3.6's kind of brain (attention between recurrent layers), made by test-llama-archs
    q35 = os.path.join(WORK, 'q35'); os.makedirs(q35, exist_ok=True)
    if not os.path.exists(os.path.join(q35, 'qwen35moe-moe.gguf')):
        subprocess.run([os.path.join(BIN, 'test-llama-archs'), '-a', '^qwen35moe$', '-o', q35], capture_output=True, timeout=300)
    hb = os.path.join(q35, 'qwen35moe-moe.gguf')
    code, hbase, err = run(SPLIT, model=hb)
    code2, hout, err = run(ALL, model=hb)
    check('qwen35moe, every cell picked: the same words as the split alone', code == 0 and code2 == 0 and hout == hbase and USED in err, err[-300:])
    for name, env, why in [
        ('no split', {'LLAMA_KV_STRATA': 'q2_kv'}, 'it needs LLAMA_KV_SPLIT'),
        ('a type it cannot hold', {**SPLIT, 'LLAMA_KV_STRATA': 'nonsense'}, 'not a type the cache can hold')]:
        code, out, err = run(env, n='8')
        check(f'{name}: NOT USED, and it still answers', code == 0 and 'LLAMA_KV_STRATA' in err and 'NOT USED' in err and why in err, err[-300:])
    # the server: a chat saved, erased and restored makes the copy again from RAM, and answers as the split alone
    def server(env, port):
        slots = os.path.join(WORK, f'slots-{port}'); os.makedirs(slots, exist_ok=True)
        log = open(os.path.join(WORK, f'srv-{port}.log'), 'w')
        p = subprocess.Popen([os.path.join(BIN, 'llama-server'), '-m', brain, '--rpc', f'127.0.0.1:{PORT}', '-dev', 'RPC0', '-ngl', '99',
                              '--port', str(port), '-c', '2048', '-np', '1', '-fa', 'on', '-t', '2', '-ctk', 'q8_0', '-ctv', 'q8_0',
                              '--slot-save-path', slots, '-lv', '4'],
                             stdout=subprocess.DEVNULL, stderr=log, env={**os.environ, 'GGML_VK_VISIBLE_DEVICES': 'none', **env})
        for _ in range(600):
            try:
                urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=1).read(); return p
            except Exception: time.sleep(0.1)
        return p
    def post(port, path, body):
        req = urllib.request.Request(f'http://127.0.0.1:{port}{path}', json.dumps(body).encode(), {'Content-Type': 'application/json'})
        return json.loads(urllib.request.urlopen(req, timeout=600).read())
    text = open(LONG).read()
    def chat(port):
        ask = lambda: post(port, '/completion', {'prompt': text, 'n_predict': 24, 'temperature': 0, 'cache_prompt': True})['content']
        first = ask()
        post(port, '/slots/0?action=save', {'filename': 'a.bin'})
        post(port, '/slots/0?action=erase', {})
        post(port, '/completion', {'prompt': 'other ' * 400, 'n_predict': 8, 'temperature': 0, 'cache_prompt': True})
        post(port, '/slots/0?action=restore', {'filename': 'a.bin'})
        return first, ask()
    answers = {}
    for name, env, port in (('split', SPLIT, 50247), ('strata', ALL, 50248)):
        srv = server(env, port)
        try:
            answers[name] = chat(port)
        except Exception as e:
            answers[name] = (repr(e), '')
        finally:
            srv.terminate(); srv.wait(30)
    slog = open(os.path.join(WORK, 'srv-50248.log'), errors='replace').read()
    check('server: the same answer as the split alone', answers['strata'][0] == answers['split'][0] and not answers['strata'][0].startswith('<HTTPError'),
          f"{answers['strata'][0][:60]!r} vs {answers['split'][0][:60]!r}")
    check('server: restored, the copy is made again and the answer is the same', 'the copy made again from RAM' in slog and
          answers['strata'][1] == answers['split'][1], f"{answers['strata'][1][:60]!r} vs {answers['split'][1][:60]!r}")
    # a Vulkan card (lavapipe counts): every copy type, now each has a vector product there (0256). Matched against the
    # whole chat on the card (no split): lavapipe's rounding already moves the split alone off it on this random brain
    r = subprocess.run([os.path.join(BIN, 'llama-completion'), '--list-devices'], capture_output=True, text=True, errors='replace',
                       env={**os.environ, 'GGML_VK_VISIBLE_DEVICES': '0'})
    if 'Vulkan0' in r.stdout + r.stderr:
        vdev = ('-dev', 'Vulkan0')
        code, vbase, err = run({}, dev=vdev, vk='0')
        check('Vulkan, a quantized cache split on the card runs (0254)', run(SPLIT, dev=vdev, vk='0', n='8')[0] == 0)
        for t in ('q2_kv', 'q3_0', 'q4_0'):
            code2, vout, err = run({**ALL, 'LLAMA_KV_STRATA': t}, dev=vdev, vk='0')
            check(f'Vulkan, {t} copy, every cell picked: the same words as the whole chat on the card', code == 0 and code2 == 0 and
                  vout == vbase and USED in err and 'NOT USED' not in err, err[-300:])
    else:
        print('SKIP Vulkan: no Vulkan device')
finally:
    rpc.kill()
print('ALL PASS' if fails == 0 else f'{fails} FAILED')
sys.exit(1 if fails else 0)
