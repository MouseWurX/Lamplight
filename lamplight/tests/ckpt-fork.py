#!/usr/bin/env python3
# Lamplight 0570 test: LLAMA_CKPT_FORK=1 saves a context checkpoint where a prompt parts from the one before it, on tiny
# made-up brains that test-llama-archs writes.
#   python3 lamplight/tests/ckpt-fork.py <llama.cpp checkout with the patch> [work folder]
# LAMPLIGHT_BIN=<folder> picks the build (default <checkout>/build/bin): llama-server and test-llama-archs.
# The prompts are the same 600 tokens, a few that change, then the same 300: a clock time late in the instructions.
# Checks, for DeepSeek V4.1 and a Mamba-2 brain (both can only go back to a saved point):
#   off, every question after the first reads the last step again; on, only the second does, the later ones read from where
#   the prompts part; the words are the same off, on and with no prompt kept; the same with two chats at once;
#   a brain that can go back to any token saves nothing more with the key on.
import json, os, re, subprocess, sys, tempfile, threading, time, urllib.request
if len(sys.argv) < 2:
    sys.exit('usage: ckpt-fork.py <llama.cpp checkout, built> [work folder]')
SRC = os.path.abspath(sys.argv[1])
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='ckpt-fork-')
BIN = os.environ.get('LAMPLIGHT_BIN') or os.path.join(SRC, 'build', 'bin')
os.makedirs(WORK, exist_ok=True)
exe = lambda n: os.path.join(BIN, n + ('.exe' if os.name == 'nt' else ''))
UB, HEAD, TAIL = 256, 600, 300

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''), flush=True)
    fails += not ok

def brain(arch):
    subprocess.run([exe('test-llama-archs'), '-a', arch, '-s', '1', '-o', WORK + os.sep], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return os.path.join(WORK, sorted(f for f in os.listdir(WORK) if re.fullmatch(re.escape(arch) + r'(-\w+)?\.gguf', f))[-1])

def prompt(chat, turn):
    return [5 + (i*7 + i//11 + chat*13) % 101 for i in range(HEAD)] + [5 + (turn*17 + i*3) % 101 for i in range(6)] \
         + [5 + (i*5 + i//7 + chat) % 101 for i in range(TAIL)]

port = 18700
def serve(model, arch, fork, chats=1, keep=True):
    """[chat][turn] -> (tokens read, the reply), and the log"""
    global port
    port += 1
    log = os.path.join(WORK, f'srv-{port}.log')
    env = {**os.environ, 'LLAMA_GUPPI': '0', 'LLAMA_CKPT_FORK': str(fork), 'GGML_VK_VISIBLE_DEVICES': '', 'CUDA_VISIBLE_DEVICES': ''}
    with open(log, 'w') as f:
        p = subprocess.Popen([exe('llama-server'), '-m', model, '-t', '2', '-np', str(chats), '-c', str(2048*chats), '-ub', str(UB), '-b', str(UB),
                              '--override-kv', f'{arch}.context_length=int:16384',
                              '--cache-ram', '0', '--port', str(port), '-lv', '4', '--no-warmup'], env=env, stdout=f, stderr=subprocess.STDOUT)
    out = [[] for _ in range(chats)]
    def talk(c):
        for turn in range(4):
            q = urllib.request.Request(f'http://127.0.0.1:{port}/completion', headers={'Content-Type': 'application/json'}, data=json.dumps(
                {'prompt': prompt(c, turn), 'n_predict': 24, 'temperature': 0, 'cache_prompt': keep, 'ignore_eos': True, 'return_tokens': True, 'id_slot': c}).encode())
            r = json.load(urllib.request.urlopen(q, timeout=300))
            out[c].append((r['timings']['prompt_n'], r['tokens']))
    try:
        for _ in range(240):
            try:
                urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2).read()
                break
            except Exception:
                if p.poll() is not None: break
                time.sleep(0.25)
        ts = [threading.Thread(target=talk, args=(c,)) for c in range(chats)]
        for t in ts: t.start()
        for t in ts: t.join()
        if any(len(c) != 4 for c in out): sys.exit(f'FAIL {arch}: a request failed, see {log}')
    finally:
        p.kill(); p.wait()
    return out, open(log, errors='replace').read()

reads = lambda o: [[r for r, _ in c] for c in o]
words = lambda o: [[t for _, t in c] for c in o]
SAVED = 'where this prompt parts from the last one'
after = 6 + TAIL + 32 + 6 # from the saved point on: it sits 32 tokens early, and the changed tokens may begin alike
for arch in ('deepseek41', 'mamba2'):
    m = brain(arch)
    cold, _ = serve(m, arch, 0, keep=False)
    off, lo = serve(m, arch, 0)
    on,  l1 = serve(m, arch, 1)
    print(f'  {arch}: read off {reads(off)}, on {reads(on)}')
    check(f'{arch}: off, nothing new is saved', SAVED not in lo)
    check(f'{arch}: off, every later question reads more than what changed', all(r > after for r in reads(off)[0][1:]), str(reads(off)))
    check(f'{arch}: on, the third and fourth read only from where they part', all(r <= after for r in reads(on)[0][2:]), str(reads(on)))
    check(f'{arch}: on, the second reads no more than before', reads(on)[0][1] == reads(off)[0][1], str(reads(on)))
    check(f'{arch}: same words off and on', words(off) == words(on))
    check(f'{arch}: same words as with no prompt kept', words(cold) == words(on))
    two, l2 = serve(m, arch, 1, chats=2)
    print(f'  {arch}: two chats read {reads(two)}')
    check(f'{arch}: two chats at once: each gets its own saved point', all(max(c[2:]) <= after for c in reads(two)), str(reads(two)))
    check(f'{arch}: two chats at once: the first chat has the same words', words(two)[0] == words(on)[0])
arch = 'llama'
m = brain(arch)
on, l1 = serve(m, arch, 1)
check('llama: goes back to any token, saves nothing', SAVED not in l1 and all(r <= after for r in reads(on)[0][1:]), str(reads(on)))
print('all passed' if not fails else f'{fails} failed')
sys.exit(1 if fails else 0)
