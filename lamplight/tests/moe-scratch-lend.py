#!/usr/bin/env python3
# Lamplight 0511 test: the part of the working memory that only big reading steps use holds experts while writing
# (LLAMA_MOE_CACHE_SCRATCH=1), on the tiny made-up Mistral Nano 5 brain moe-route-ahead.py writes. Only where experts sit
# may change: the words must be the same as without it, with more hits while writing, also when long reads come between
# (they run over the lent slots, which must then count as empty), with several chats, and with the lookup in the graph (0366).
# Needs a card: a Vulkan build on any Vulkan device (llvmpipe works).
#   python3 lamplight/tests/moe-scratch-lend.py <llama.cpp checkout with the patches> [work folder]
# LAMPLIGHT_BIN=<folder with llama-server> picks the build (default <checkout>/build/bin).
# LAMPLIGHT_TEST_BRAIN=<file> and LAMPLIGHT_TEST_CACHE_MIB run it on another small brain.
import json, os, re, subprocess, sys, tempfile, threading, time, urllib.request
if len(sys.argv) < 2:
    sys.exit('usage: moe-scratch-lend.py <llama.cpp checkout, built with Vulkan> [work folder]')
SRC = os.path.abspath(sys.argv[1])
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='scratch-lend-')
BIN = os.environ.get('LAMPLIGHT_BIN') or os.path.join(SRC, 'build', 'bin')

# the brain writer of moe-route-ahead.py (its code up to where that test starts)
ra_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'moe-route-ahead.py')
ra_src = open(ra_path).read()
ra_src = ra_src[:ra_src.index('os.makedirs(WORK')]
ns = {'__file__': ra_path}
saved = sys.argv
sys.argv = [ra_path, SRC, WORK]
exec(compile(ra_src, ra_path, 'exec'), ns)
sys.argv = saved
os.makedirs(WORK, exist_ok=True)
brain = os.environ.get('LAMPLIGHT_TEST_BRAIN') or os.path.join(WORK, 'nemochonk-tiny.gguf')
if not os.path.exists(brain):
    ns['make_nemochonk'](brain)

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''), flush=True)
    fails += not ok

words = lambda w, n: ' '.join(f'{w}{i}' for i in range(n))
port = int(os.environ.get('LAMPLIGHT_TEST_PORT', '18510'))

more = []  # more arguments for the server
# one server: a write, a long read, a write, a long read again, then two or more chats at once
def serve(env, np=1, ub='256', mib=os.environ.get('LAMPLIGHT_TEST_CACHE_MIB', '2'), chats=0, shorts=0):
    global port
    port += 1
    log = os.path.join(WORK, f'srv-{port}.log')
    p = subprocess.Popen([os.path.join(BIN, 'llama-server'), '-m', brain, '-c', str(2048*np), '-t', '2', '-ngl', '99', '--n-cpu-moe', '99',
        '--moe-cache-mib', mib, '--moe-cache-cpu-share', '0', '-lm', 'none', '-lv', '4', '-b', '256', '-ub', ub, '--port', str(port), '-np', str(np), *more],
        env={**os.environ, 'LLAMA_GUPPI': '0', 'GGML_VK_VISIBLE_DEVICES': os.environ.get('GGML_VK_VISIBLE_DEVICES', '0'), **env},
        stdout=open(log, 'w'), stderr=subprocess.STDOUT)
    def post(prompt, n):
        req = urllib.request.Request(f'http://127.0.0.1:{port}/completion', headers={'Content-Type': 'application/json'},
            data=json.dumps({'prompt': prompt, 'n_predict': n, 'temperature': 0, 'cache_prompt': False, 'ignore_eos': True, 'return_tokens': True}).encode())
        return json.load(urllib.request.urlopen(req, timeout=900))['tokens']
    try:
        for _ in range(300):
            try:
                urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2)
                break
            except Exception:
                if p.poll() is not None: break
                time.sleep(0.5)
        outs = [post(words('word', 8), 40), post(words('long ', 300), 40), post(words('word', 8), 40), post(words('thing ', 260), 24)]
        outs += [post(words(f'short{i} ', 6), 1) for i in range(shorts)]  # batches of about 26 tokens
        if chats:
            res = [None]*chats
            def one(i): res[i] = post(words(f'chat{i} ', 4 + 40*i), 24)
            ts = [threading.Thread(target=one, args=(i,)) for i in range(chats)]
            [t.start() for t in ts]; [t.join() for t in ts]
            outs += res
    except Exception as e:
        outs = [repr(e)]
    finally:
        p.terminate()
        p.wait()
    text = open(log, errors='replace').read()
    hit = re.findall(r'ubatch <= 8: hits = (\d+), misses = (\d+)', text)
    return outs, text, (tuple(map(int, hit[-1])) if hit else None)

ON  = {'LLAMA_MOE_CACHE_SCRATCH': '1', 'LLAMA_MOE_CACHE_SCRATCH_MARGIN_MIB': '0.25'}
IG  = {'LLAMA_MOE_CACHE_IN_GRAPH': '1', 'GGML_VK_HOST_DEVICE_LOCAL': '1'}  # llvmpipe has one kind of memory, 0517 would refuse to pin it
LENT = 'the working memory lends'
GONE = 'the slots in the working memory: emptied'

base, text, h0 = serve({})
if 'Vulkan' not in text:
    print('SKIP no Vulkan card in this build:', text[-300:])
    sys.exit(0)
check('it answers without the key', len(base) == 4 and h0 is not None and LENT not in text, (base, text[-600:]))

out, text, h = serve(ON)
m = re.search(LENT + r' ([\d.]+) MiB to the cache while writing: (\d+) slots for the last (\d+) of (\d+) layers', text)
check('the working memory is lent', m is not None and int(m.group(2)) > 0, text[-1500:])
check('write, long read, write, long read: the same words', out == base, (out, base))
check('the long reads emptied the slots', GONE in text, text[-600:])
check('more hits while writing', h is not None and h[0] > h0[0], (h, h0))
print('     lent:', m.group(0) if m else None, '| hits, misses without:', h0, 'with:', h)

out, text, hg = serve({**ON, **IG})
check('with the lookup in the graph: the same words, on, and lent', out == base and 'planned inside the graph' in text and LENT in text, (out, base, text[-600:]))
check('with the lookup in the graph: the same totals as the host plan', hg == h, (hg, h))

out, text, _ = serve({**ON, 'LLAMA_MOE_CACHE_READ_IN_PLACE': '0'})
b2, _, _ = serve({'LLAMA_MOE_CACHE_READ_IN_PLACE': '0'})
check('long reads that copy layers instead of reading in place: the same words', out == b2 and LENT in text, (out, b2, text[-900:]))

out, text, _ = serve({**ON, **IG, 'GGML_VK_SUBALLOCATION_BLOCK_SIZE': str(4*1024*1024)})
check('a working memory of several buffers: the same words', out == base and LENT in text, (out, base, text[-900:]))

# Lamplight 0572 vk-home-check: a big new card buffer that fills slowly sits in the PC's RAM, so another is asked for. No
# device here does that, so the test key says how many checks come out slow; the words must stay the same whatever happens
HOME = {**ON, 'GGML_VK_HOME_CHECK_MIB': '1'}
for name, env, now, ram in (('the second is good', {'GGML_VK_HOME_CHECK': '1', 'GGML_VK_HOME_CHECK_TEST': '1'}, True, False),
                            ('both slow', {'GGML_VK_HOME_CHECK': '1', 'GGML_VK_HOME_CHECK_TEST': '2'}, False, True),
                            ('only looking', {'GGML_VK_HOME_CHECK': '2', 'GGML_VK_HOME_CHECK_TEST': '1'}, False, True)):
    out, text, _ = serve({**HOME, **env})
    check(f'0572, {name}: the same words', out == base and ('is on the card now' in text) == now
          and ("stays in the PC's RAM" in text) == ram, (out == base, re.findall('home check[^\n]*', text)[:8]))

b3, _, _ = serve({}, np=3, chats=3)
for name, env in (('host plan', ON), ('in the graph', {**ON, **IG})):
    out, text, _ = serve(env, np=3, chats=3)
    # chats at once are batched as they arrive, which may round differently: only the four alone must match
    check(f'three slots, {name}: the same words alone, and three chats at once answer', out[:4] == b3[:4] and len(out) == 7 and all(out) and LENT in text, (out, b3, text[-900:]))

out, text, _ = serve({**ON, 'LLAMA_MOE_CACHE_BORROW': '1'}, ub='64', mib='8')
check('with borrowed reading it stands down', len(out) == 4 and LENT not in text and 'LLAMA_MOE_CACHE_SCRATCH' not in text.replace('LLAMA_MOE_CACHE_SCRATCH NOT USED', ''), text[-600:])

# Lamplight 0539: the look-ahead (0041) next to it: the next layer's guessed experts go into the lent slots too, and none may
# still be on its way when a long read takes the memory back. Tried on the brain of moe-lookahead.py (qwen3moe) and, since
# 0605, on Mistral Nano 5, which scores its experts itself and hands over what the next layer's router is tried on
LA = {'LLAMA_MOE_LOOKAHEAD': '3'}
def ahead(text):
    m = re.findall(r'looked ahead: (\d+) experts uploaded ahead \([\d.]+ MiB\), (\d+) of them used', text)
    return tuple(map(int, m[-1])) if m else (0, 0)
nsent = {}
for name, env in (('one layer ahead', LA), ('wrong guesses', {**LA, 'LLAMA_MOE_LOOKAHEAD_SCRAMBLE': '1'}), ('without lending', None)):
    out, text, gh = serve({**ON, **env} if env else LA)
    nsent[name] = up = ahead(text)
    check(f'0605, Mistral Nano 5 with the look-ahead, {name}: experts sent ahead, the same words', out == base and (LENT in text) == (env is not None) and up[0] > 0 and 'makes no guess' not in text, (out == base, up, text[-900:]))
    print('     sent ahead, used:', up, '| hits, misses without:', h0, 'with:', gh)
a, b = nsent['one layer ahead'], nsent['wrong guesses']
check('0605: the guesses are used more than wrong ones', a[1]*max(b[0], 1) > b[1]*max(a[0], 1), (a, b))

nano, epw_path = brain, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'experts-per-word.py')
epw = open(epw_path, encoding='utf-8').read().replace('\r\n', '\n')
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType
exec(epw[epw.index('def make_moe'):epw.index('MODEL = ')])
brain = os.path.join(WORK, 'moe-k2.gguf')
if not os.path.exists(brain):
    make_moe(brain)
more = ['--override-kv', 'qwen3moe.context_length=int:2048']  # it is written for 512
ON2 = {**ON, 'LLAMA_MOE_CACHE_SCRATCH_MARGIN_MIB': '0.02'}
g0, _, gh0 = serve({}, mib='1')
sent = {}
for name, env in (('one layer ahead', LA), ('wrong guesses', {**LA, 'LLAMA_MOE_LOOKAHEAD_SCRAMBLE': '1'}), ('one and two layers ahead', {**LA, 'LLAMA_MOE_LOOKAHEAD_DEPTH': '1,2'}),
                  ('on the compute stream', {**LA, 'LLAMA_MOE_LOOKAHEAD_INLINE': '1'})):
    out, text, gh = serve({**ON2, **env}, mib='1')
    sent[name] = up = ahead(text)
    check(f'with the look-ahead, {name}: lent, experts sent ahead, the same words', out == g0 and len(g0) == 4 and LENT + ' nothing' not in text and LENT in text and up[0] > 0, (out == g0, up, text[-900:]))
    print('     sent ahead, used:', up, '| hits, misses without:', gh0, 'with:', gh)
a, b = sent['one layer ahead'], sent['wrong guesses']
check('with the look-ahead: the guesses are used more than wrong ones', a[1]*max(b[0], 1) > b[1]*max(a[0], 1), (a, b))
g3, _, _ = serve({}, np=3, chats=3, mib='1')
out, text, _ = serve({**ON2, **LA}, np=3, chats=3, mib='1')
check('with the look-ahead, three slots: the same words alone, and three chats at once answer', out[:4] == g3[:4] and len(out) == 7 and all(out) and ahead(text)[0] > 0, (out, g3, text[-900:]))
brain, more = nano, []

# small batches that need more than was kept for them: it says so, stops lending, and the words stay
out, text, _ = serve({**ON, 'LLAMA_MOE_CACHE_SCRATCH_MARGIN_MIB': '-3'})
check('a small batch that needs more than was kept: more is kept, the same words', out == base and 'more is kept from now on' in text and text.count(LENT) > 1, (out, base, text[-600:]))

# Lamplight 0515: with fewer slots than a layer has experts, a batch of 32 copies whole layers, and what that needs is no
# longer kept free. Batches of such sizes that keep coming get it back
SMALL = {'mib': '1', 'shorts': 12}
b4, _, h4 = serve({}, **SMALL)
for name, env in (('host plan', ON), ('in the graph', {**ON, **IG}), ('copied reads', {**ON, 'LLAMA_MOE_CACHE_READ_IN_PLACE': '0'})):
    out, text, h = serve(env, **SMALL)
    ref = b4 if name != 'copied reads' else serve({'LLAMA_MOE_CACHE_READ_IN_PLACE': '0'}, **SMALL)[0]
    m = re.search(LENT + r'.*?for batches of up to (\d+) tokens', text)
    check(f'few slots, {name}: lent for small batches only, the same words, more hits', out == ref and m is not None and int(m.group(1)) < 16 and h[0] > h4[0], (out == ref, m and m.group(0), h, h4, text[-600:]))
    check(f'few slots, {name}: batches in between that keep coming get their room back', 'keep emptying the slots' in text or m is None, text[-600:])

print('ALL PASS' if fails == 0 else f'{fails} FAILED')
sys.exit(1 if fails else 0)
