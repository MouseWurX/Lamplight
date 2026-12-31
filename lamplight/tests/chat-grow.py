#!/usr/bin/env python3
# Lamplight 0634 test: a chat memory that starts small and grows on the card when the chat needs it (LLAMA_KV_GROW=1). Only
# where things lie changes, so every row must write the words of the same server with the whole chat memory made at the
# start: when it grows before a long prompt, in the middle of a reply, with several chats, with an MTP guesser, after a chat
# saved to RAM or to a file comes back, and after it got smaller again. The most used experts must be back after each growth.
# On the tiny Mistral Nano 5 brain of moe-route-ahead.py and on test-llama-archs' tiny Qwen 4 (attention, indexer and
# recurrent memory) with an MTP block. Needs a card: a Vulkan build on any Vulkan device (llvmpipe works).
#   python3 lamplight/tests/chat-grow.py <llama.cpp checkout with the patches> [work folder]
# LAMPLIGHT_BIN=<folder with llama-server, test-llama-archs> picks the build (default <checkout>/build/bin).
import json, os, re, subprocess, sys, tempfile, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
if len(sys.argv) < 2:
    sys.exit('usage: chat-grow.py <llama.cpp checkout, built with Vulkan> [work folder]')
SRC = os.path.abspath(sys.argv[1])
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='chat-grow-')
BIN = os.environ.get('LAMPLIGHT_BIN') or os.path.join(SRC, 'build', 'bin')
HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(WORK, exist_ok=True)

# the brain writer of moe-route-ahead.py (its code up to where that test starts)
ra_path = os.path.join(HERE, 'moe-route-ahead.py')
ra_src = open(ra_path, encoding='utf-8').read()
ns = {'__file__': ra_path}
saved = sys.argv
sys.argv = [ra_path, SRC, WORK]
exec(compile(ra_src[:ra_src.index('os.makedirs(WORK')], ra_path, 'exec'), ns)
sys.argv = saved
nano = os.path.join(WORK, 'nemochonk-tiny.gguf')
if not os.path.exists(nano):
    ns['make_nemochonk'](nano)
q4 = os.path.join(WORK, 'q4-mtp.gguf')
if not os.path.exists(q4):
    subprocess.check_call([os.path.join(BIN, 'test-llama-archs'), '-a', 'qwen4exp', '-s', '4', '-o', WORK], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.check_call([sys.executable, '-I', os.path.join(HERE, 'tiny-qwen4-mtp-brain.py'), SRC, os.path.join(WORK, 'qwen4exp-moe.gguf'), q4])

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''), flush=True)
    fails += not ok

ports = iter(range(int(os.environ.get('LAMPLIGHT_TEST_PORT', '18710')), 19999))
SIZE = 4096  # (the tiny Nano's rows are too short for 8 bits, so its chat memory stays 16-bit)

# steps: ('say', ids, n) one request | ('all', [(ids, n), ...]) requests at the same time | ('save'|'restore'|'erase', slot)
def serve(brain, steps, env, args=(), np=1):
    port = next(ports)
    log = os.path.join(WORK, f'srv-{port}.log')
    more = ['--override-kv', f'qwen4exp.context_length=int:{SIZE}'] if brain == q4 else []
    p = subprocess.Popen([os.path.join(BIN, 'llama-server'), '-m', brain, '-c', str(SIZE), '-t', '1', '-ngl', '99', '--n-cpu-moe', '99',
        '--moe-cache-mib', '14' if '--spec-type' in args else '9' if brain == q4 else '4', '--moe-cache-cpu-share', '0', '-lm', 'none', '-lv', '4', '-b', '256', '-ub', '256', '--port', str(port),
        '-np', str(np), '-kvu', '-fa', 'on', *(['-ctk', 'q8_0', '-ctv', 'q8_0'] if brain == q4 else []), '--slot-save-path', WORK, *more, *args],
        env={**os.environ, 'LLAMA_GUPPI': '0', 'GGML_VK_VISIBLE_DEVICES': os.environ.get('GGML_VK_VISIBLE_DEVICES', '0'),
             'LLAMA_KV_GROW_CACHE_MIN_MIB': '0.1', **env}, stdout=open(log, 'w'), stderr=subprocess.STDOUT)
    def post(path, body):
        req = urllib.request.Request(f'http://127.0.0.1:{port}{path}', headers={'Content-Type': 'application/json'}, data=json.dumps(body).encode())
        return json.load(urllib.request.urlopen(req, timeout=600))
    def say(ids, n):
        return post('/completion', {'prompt': ids, 'n_predict': n, 'temperature': 0, 'cache_prompt': True, 'ignore_eos': True, 'return_tokens': True})['tokens']
    outs = []
    try:
        for _ in range(600):
            try:
                urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2)
                break
            except Exception:
                if p.poll() is not None: break
                time.sleep(0.25)
        for st in steps:
            if st[0] == 'say':
                outs.append(say(st[1], st[2]))
            elif st[0] == 'all':
                with ThreadPoolExecutor(len(st[1])) as ex:
                    outs.append(list(ex.map(lambda r: say(*r), st[1])))
            elif st[0] == 'free':
                open(env['LLAMA_LIVE_GUARD_TEST_FREE'], 'w').write(st[1])
            else:
                post(f'/slots/{st[1]}?action={st[0]}', {'filename': 'chat-grow-slot.bin'} if st[0] != 'erase' else {})
    except Exception as e:
        outs.append(repr(e))
    finally:
        p.terminate()
        p.wait()
    return outs, open(log, errors='replace').read()

def ids(n, seed):  # n tokens that don't repeat in a pattern
    return [3 + (i*i*7 + i*13 + seed*101) % 90 for i in range(n)]

GROW = {'LLAMA_KV_GROW': '1', 'LLAMA_KV_GROW_FROM': '512', 'LLAMA_KV_GROW_STEP': '512'}
MOVE = r'the chat memory (grew|shrank) from (\d+) to (\d+) tokens in (\d+) ms \((\d+) in use\).*?its (\d+) most used experts'
IG   = {'LLAMA_MOE_CACHE_IN_GRAPH': '1', 'GGML_VK_HOST_DEVICE_LOCAL': '1'}
LEND = {'LLAMA_MOE_CACHE_SCRATCH': '1', 'LLAMA_MOE_CACHE_SCRATCH_MARGIN_MIB': '0.25'}

def apart(out, base):  # where each answer leaves the other one's words (-1: the same)
    first = lambda x, y: next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), -1 if len(x) == len(y) else min(len(x), len(y)))
    return [first(x, y) if isinstance(x, list) and isinstance(y, list) else x for x, y in zip(out, base)]

def moves(text):
    return [(a, int(b), int(c), int(n)) for a, b, c, _, _, n in re.findall(MOVE, text)]

a, b, c = ids(300, 1), ids(1500, 2), ids(200, 3)
# short; the same chat goes on and writes past the first size; a long prompt; a short one again (it gets smaller); long again
CHAT = [('say', a, 40), ('say', a + ids(120, 4), 300), ('say', b, 30), ('say', c, 40), ('say', b + ids(900, 5), 20)]
TWO  = [('say', a, 24), ('all', [(ids(400, 6), 24), (ids(700, 7), 24)]), ('say', c, 24)]
SAVE = [('say', b, 20), ('save', 0), ('erase', 0), ('say', c, 20), ('restore', 0), ('say', b + ids(8, 8), 20)]

jobs = {}
def job(name, *a, **k):
    jobs[name] = (a, k)
mtp = ['--spec-type', 'draft-mtp', '--spec-draft-n-max', '3']
for bn, brain in (('Nano', nano), ('Qwen 4', q4)):
    job((bn, 'whole'), brain, CHAT, {})
    job((bn, 'grows'), brain, CHAT, GROW)
    job((bn, 'grows, lookup in the graph, slots in the working memory'), brain, CHAT, {**GROW, **IG, **LEND})
    job((bn, 'two whole'), brain, TWO, {}, np=2)
    job((bn, 'two grow'), brain, TWO, GROW, np=2)
    job((bn, 'saved whole'), brain, SAVE, {}, ['--cache-ram', '0'])
    job((bn, 'saved grows'), brain, SAVE, GROW, ['--cache-ram', '0'])
job(('Qwen 4', 'mtp whole'), q4, CHAT, {}, mtp)
job(('Qwen 4', 'mtp grows'), q4, CHAT, GROW, mtp)
job(('Qwen 4', 'mtp grows, shared working memory'), q4, CHAT, {**GROW, 'LLAMA_SHARE_COMPUTE_BUFFERS': '1'}, mtp)
# 0636: the brain's working memory in more than one piece, as on a big card once the mask passes 512 MiB
PIECES = {**GROW, 'LLAMA_SHARE_COMPUTE_BUFFERS': '1', 'GGML_VK_SUBALLOCATION_BLOCK_SIZE': str(4 << 20)}
job(('Qwen 4', 'mtp grows, shared in pieces'), q4, CHAT, PIECES, mtp)
job(('Qwen 4', 'in pieces, 0636 off'), q4, CHAT, {**PIECES, 'LLAMA_SHARE_FIT': '0'}, mtp)
# 0637: a card short of memory cuts the reading step until the chat memory is made again
FREE = os.path.join(WORK, 'free.txt')
open(FREE, 'w').write('100')
job(('Nano', 'guard'), nano, [('say', c, 8), ('free', '9000'), ('say', b, 8)], {**GROW, 'LLAMA_LIVE_GUARD': '1', 'LLAMA_LIVE_GUARD_CHAT_STEP': '64', 'LLAMA_LIVE_GUARD_TEST_FREE': FREE})
job(('Nano', 'no room'), nano, [('say', a, 24), ('say', b, 24), ('say', c, 24)], {**GROW, 'LLAMA_KV_GROW_CACHE_MIN_MIB': '100000'})
job(('Nano', 'shelf'), nano, [('say', a, 24)], {**GROW, 'LLAMA_MOE_CACHE_BORROW': '1'})
# 0614: a brain bigger than RAM: every miss comes from the drive or the RAM cache, which go on over a growth
DRIVE = {'LLAMA_MOE_DRIVE': '1', 'LLAMA_MOE_DRIVE_ALL': '1', 'LLAMA_MOE_DRIVE_MIB': '1'}
RAM   = {**DRIVE, 'LLAMA_MOE_RAM_CACHE_MIB': '3', 'LLAMA_MOE_RAM_CACHE_CHUNK_MIB': '0.5'}
FOCUS = {**RAM, 'LLAMA_MOE_FOCUS': '1', 'LLAMA_MOE_FOCUS_LEARN': '256', 'LLAMA_MOE_FOCUS_LOSS': '0', 'LLAMA_MOE_STANDIN': 'score', 'LLAMA_MOE_STANDIN_LOSS': '0'}
MAP = ['-lm', 'mmap']
for bn, brain in (('Nano', nano), ('Qwen 4', q4)):
    job((bn, 'drive whole'), brain, CHAT, DRIVE, MAP)
    job((bn, 'drive grows'), brain, CHAT, {**GROW, **DRIVE}, MAP)
    job((bn, 'RAM cache whole'), brain, CHAT, RAM, MAP)
    job((bn, 'RAM cache grows'), brain, CHAT, {**GROW, **RAM}, MAP)
    job((bn, 'RAM cache grows, slots in the working memory'), brain, CHAT, {**GROW, **RAM, **LEND}, MAP)
    job((bn, 'focus whole'), brain, CHAT, FOCUS, MAP)
    job((bn, 'focus grows'), brain, CHAT, {**GROW, **FOCUS}, MAP)
with ThreadPoolExecutor(int(os.environ.get('LAMPLIGHT_TEST_JOBS', '4'))) as ex:
    futs = {n: ex.submit(serve, *a, **k) for n, (a, k) in jobs.items()}
    res = {n: f.result() for n, f in futs.items()}

text = res['Nano', 'whole'][1]
if 'Vulkan' not in text:
    print('SKIP no Vulkan card in this build:', text[-300:])
    sys.exit(0)

def same(bn, name, whole, n_moves, alone=None):
    (out, text), (base, bt) = res[bn, name], res[bn, whole]
    mv = moves(text)
    if alone is not None:  # chats at once are batched as they arrive, which may round differently: those must only answer
        ok = [len(out) == len(base) > max(alone) and all(map(all, out)) and all(out[i] == base[i] for i in alone)]
    else:
        ok = [out == base and len(out) >= 2 and all(isinstance(o, list) and o for o in out)]
    check(f'{bn}, {name}: the words of a chat memory made whole', all(ok), (apart(out, base), text[-900:]))
    check(f'{bn}, {name}: it grew, and no more than needed', len(mv) >= n_moves and mv[0][:2] == ('grew', 512) and all(m[2] <= SIZE for m in mv), mv)
    check(f'{bn}, {name}: experts are back after each', all(m[3] > 0 for m in mv), mv)
    check(f'{bn}, {name}: the whole one never moved', not moves(bt), moves(bt))
    print('     ', [f'{m[0]} {m[1]} to {m[2]}, {m[3]} experts' for m in mv])
    return mv

for bn in ('Nano', 'Qwen 4'):
    for name in ('grows', 'grows, lookup in the graph, slots in the working memory'):
        mv = same(bn, name, 'whole', 4)
        check(f'{bn}, {name}: it got smaller for the short prompt', any(m[0] == 'shrank' for m in mv), mv)
        last = mv[max([i for i, m in enumerate(mv) if m[0] == 'shrank'], default=-1) + 1:]
        # the saved start of the long prompt comes back from RAM first, then the rest of it is read: once for each
        check(f'{bn}, {name}: the long prompt did not grow it a step at a time', last[-1:] and last[-1][2] >= 2560 and len(last) <= 2, mv)
    same(bn, 'two grow', 'two whole', 2, alone=(0, 2))
    same(bn, 'saved grows', 'saved whole', 2)
    same(bn, 'drive grows', 'drive whole', 4)
    same(bn, 'RAM cache grows', 'RAM cache whole', 4)
    same(bn, 'RAM cache grows, slots in the working memory', 'RAM cache whole', 4)
    same(bn, 'focus grows', 'focus whole', 4)
    for name in ('drive grows', 'RAM cache grows', 'focus grows'):
        text = res[bn, name][1]
        check(f'0614: {bn}, {name}: the drive tier was made once and goes on', text.count('drive tier on:') == 1 and text.count('RAM cache on:') == ('drive' not in name) and 'NOT USED' not in text,
              [l for l in text.splitlines() if 'tier on' in l or 'cache on' in l or 'NOT USED' in l])
    check(f'0614: {bn}: focus and the stand-ins were on', all('scored stand-ins ON' in res[bn, n][1] and 'llama_moe_focus: ' in res[bn, n][1] for n in ('focus whole', 'focus grows')))
same('Qwen 4', 'mtp grows', 'mtp whole', 4)
same('Qwen 4', 'mtp grows, shared working memory', 'mtp whole', 4)
same('Qwen 4', 'mtp grows, shared in pieces', 'mtp whole', 4)
text = res['Qwen 4', 'mtp grows, shared in pieces'][1]
check('0636: the guesser stays in the pieces of the working memory', 'NOT SHARED' not in text and "the main brain's (" in text, text[-900:])
check('0636: LLAMA_SHARE_FIT=0 is as before, and writes the same', 'NOT SHARED' in res['Qwen 4', 'in pieces, 0636 off'][1] and res['Qwen 4', 'in pieces, 0636 off'][0] == res['Qwen 4', 'mtp whole'][0])
for (bn, name), (_, text) in res.items():  # the first cache of a growth is the last one
    if 'the chat memory grew' in text:
        check(f'0637: {bn}, {name}: no second cache for a growth', "doesn't fit beside the cache" not in text[text.index('all slots are idle'):], name)
out, text = res['Nano', 'guard']
check('0637: the cut reading step ends with the growth', text.count('the step is capped at 64') == 1 and 'at step 64 (asked 256)' in text and
      'grew' in text and 'at step 64' not in text.split('the chat memory grew')[-1], (out, [l for l in text.splitlines() if 'live guard' in l or 'chat memory grew' in l]))
check('Nano, in the graph and lent: both were on', all(s in res['Nano', 'grows, lookup in the graph, slots in the working memory'][1] for s in ('planned inside the graph', 'the working memory lends')))
check('Qwen 4 with MTP drafted', 'draft acceptance' in res['Qwen 4', 'mtp grows'][1] or 'draft_n' in res['Qwen 4', 'mtp grows'][1])

out, text = res['Nano', 'no room']
check('no room for a longer chat: it says so and the server goes on', 'would leave the expert cache less than' in text and not moves(text) and isinstance(out[0], list), (out, text[-900:]))
out, text = res['Nano', 'shelf']
check('with borrowed reading it stands down', len(out) == 1 and isinstance(out[0], list) and 'LLAMA_KV_GROW NOT USED' in text and not moves(text), (out, text[-900:]))

print('chat-grow:', 'all passed' if fails == 0 else f'{fails} FAILED', f'(logs in {WORK})')
sys.exit(fails > 0)
