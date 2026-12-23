#!/usr/bin/env python3
# Lamplight 0130/0135 test: MTP replay over a LONG chat. The short check (vulkan-replay.py) writes 48 words twice; Bob's
# quality A/B saw more repeat-guard stops with replay on in long tool chats, so this one keeps one chat going for many
# turns (the prompt grows, the engine reuses its memory of the chat, MTP guesses and misses over and over) and asks
# for the exact same words as the brain writing alone with no guessing at all. Every mode must match that, word for
# word, on the processor and on Vulkan: no guessing, guessing with snapshots (replay off) and guessing with replay on.
# A tiny qwen35moe brain from tests/test-llama-archs gets one MTP block (as ctx-change-mtp.py does).
# In the cloud this runs on software Vulkan (Mesa lavapipe: GGML_VK_VISIBLE_DEVICES=0, set here); --cpu-only skips Vulkan.
#   python3 lamplight/tests/replay-long.py <llama.cpp checkout, built with LLAMA_BUILD_TESTS=ON> [work folder] [--cpu-only] [--turns N]
import json, os, random, subprocess, sys, tempfile, time, urllib.request
args = [a for a in sys.argv[1:] if not a.startswith('--')]
flags = sys.argv[1:]
SRC = os.path.abspath(args[0]) if args else sys.exit('usage: replay-long.py <llama.cpp checkout, built> [work folder] [--cpu-only] [--turns N]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
WORK = os.path.abspath(args[1]) if len(args) > 1 else tempfile.mkdtemp(prefix='replaylong-')
TURNS = int(flags[flags.index('--turns') + 1]) if '--turns' in flags else 12
HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(SRC, 'build', 'bin')
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
import gguf
src = open(os.path.join(HERE, 'ctx-change-mtp.py'), encoding='utf-8').read().replace('\r\n', '\n')
exec(src[src.index('def add_mtp'):src.index('brain = os.path.join')])
os.makedirs(WORK, exist_ok=True)
brain = os.path.join(WORK, 'qwen35moe-mtp.gguf')
plain = os.path.join(WORK, 'qwen35moe-moe.gguf')
if not os.path.exists(brain):
    subprocess.check_call([os.path.join(BIN, 'test-llama-archs'), '-a', 'qwen35moe', '-s', '4', '-o', WORK], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    add_mtp(os.path.join(WORK, 'qwen35moe-moe.gguf'), brain)

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''), flush=True)
    fails += not ok
def post(port, path, body, timeout=900):
    req = urllib.request.Request(f'http://127.0.0.1:{port}{path}', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(req, timeout=timeout))

# the chat: each turn adds a "user" line (made-up words, like a tool result) to everything said so far
rnd = random.Random(7)
WORDS = 'file mail open list read the a to of and is on in for with note page sheet cell row save send done error ok yes no'.split()
users = [' '.join(rnd.choice(WORDS) for _ in range(rnd.randint(4, 40))) for _ in range(TURNS)]

# modes: the brain alone (no guessing; the file without the MTP block, the rest is the same), and two guessers each with
# snapshots and with replay: MTP alone (the tiny brain's MTP block is random, so it misses every guess: whole rollbacks)
# and MTP mixed with a short n-gram lookup (copies repeats from the chat, so some guesses are kept: partial rollbacks;
# drafts stay at 3 or less so they go through the replay, not the long-draft checkpoint)
GUESS = {'mtp': ['--spec-type', 'draft-mtp'],
         'mixed': ['--spec-type', 'draft-mtp,ngram-simple', '--spec-ngram-simple-size-n', '2', '--spec-ngram-simple-size-m', '3']}
def run(dev, mode, port):
    env = {**os.environ, 'GGML_VK_VISIBLE_DEVICES': '0'}
    env.pop('LLAMA_RS_REPLAY', None)
    if mode.endswith('replay'): env['LLAMA_RS_REPLAY'] = '1'
    log = os.path.join(WORK, f'server-{dev}-{mode}.txt')
    a = [os.path.join(BIN, 'llama-server'), '-m', plain if mode == 'plain' else brain, '--port', str(port), '-c', '8192',
         '--override-kv', 'qwen35moe.context_length=int:8192', '-np', '1', '-t', '2', '-b', '256', '-ub', '256', '-fa', 'on', '-lv', '4']
    if mode != 'plain': a += GUESS[mode.split('-')[0]]
    a += ['-dev', 'none', '-ngl', '0'] if dev == 'cpu' else ['-dev', 'Vulkan0', '-ngl', '99']
    srv = subprocess.Popen(a, stdout=subprocess.DEVNULL, stderr=open(log, 'w'), env=env)
    outs, chat = [], ''
    try:
        for _ in range(600):
            try:
                urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=1); break
            except Exception:
                if srv.poll() is not None: raise RuntimeError('the engine stopped at start')
                time.sleep(0.5)
        for i, u in enumerate(users):
            chat += f'\nuser: {u}\nbob:'
            o = post(port, '/completion', {'prompt': chat, 'n_predict': 96 if i % 3 else 200, 'temperature': 0, 'cache_prompt': True})
            outs.append(o)
            chat += o.get('content', '')
    except Exception as e:
        check(f'{dev} {mode}: server answered every turn', False, repr(e))
    finally:
        srv.terminate()
        try: srv.wait(20)
        except Exception: srv.kill()
    text = open(log, encoding='utf-8', errors='replace').read().replace('\r\n', '\n')
    check(f'{dev} {mode}: no GGML_ASSERT or crash', 'GGML_ASSERT' not in text and srv.returncode in (0, -15, 143), 'see ' + log)
    if mode != 'plain':
        want = 'true' if mode.endswith('replay') else 'false'
        check(f'{dev} {mode}: the engine says rs_replay = {want}', f'rs_replay             = {want}' in text, 'see ' + log)
    return outs

modes = [(d, m) for d in (('cpu',) if '--cpu-only' in flags else ('cpu', 'vulkan')) for m in ('plain', 'mtp-snapshots', 'mtp-replay', 'mixed-snapshots', 'mixed-replay')]
res, port = {}, 18950
for k in modes:
    t0 = time.time(); res[k] = run(*k, port); port += 1
    print(f'  ({k[0]} {k[1]}: {len(res[k])} turns in {time.time() - t0:.0f} s)', flush=True)
base = [o.get('content') for o in res[('cpu', 'plain')]]
check('the plain run wrote every turn', len(base) == TURNS and all(base))
for k, outs in res.items():
    name = f'{k[0]} {k[1]}'
    got = [o.get('content') for o in outs]
    first = next((i for i, (g, b) in enumerate(zip(got, base)) if g != b), None if len(got) == len(base) else min(len(got), len(base)))
    check(f'{name}: the same words as the processor writing alone, every turn', first is None, f'turn {first} differs' if first is not None else '')
    if k[1] != 'plain':
        dn = sum((o.get('timings', {}).get('draft_n') or 0) for o in outs)
        da = sum((o.get('timings', {}).get('draft_n_accepted') or 0) for o in outs)
        print(f'  {name}: guessed {dn}, kept {da}', flush=True)
        check(f'{name}: guessed, and missed often enough to roll back many times', dn > 0 and dn - da >= TURNS, f'guessed {dn}, kept {da}')
        if k[1].startswith('mixed'):
            check(f'{name}: some guesses kept (partial rollbacks)', da > 0, f'guessed {dn}, kept {da}')
print(f'\n{"all passed" if fails == 0 else f"{fails} failed"}')
sys.exit(1 if fails else 0)
