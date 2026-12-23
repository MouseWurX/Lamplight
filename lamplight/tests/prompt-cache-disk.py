#!/usr/bin/env python3
# Lamplight 0253 test: LLAMA_CACHE_DISK=DIR[:GiB]. What the server's prompt cache (--cache-ram) would drop to make room
# in RAM goes to a file in DIR, and comes back when a prompt picks it. The test gives the cache 1 MiB of RAM, so every
# saved chat leaves RAM at once, then asks the long chat again: with the folder set it comes back from disk (only the
# new words are read), the answer matches, and the files go away when the server stops. Without the folder the chat
# is read again from the start.
#   python3 lamplight/tests/prompt-cache-disk.py <llama.cpp checkout with the patches, built> [work folder]
# It needs llama-server in <checkout>/build/bin, numpy and gguf-py.
import json, os, shutil, subprocess, sys, tempfile, time, urllib.request
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: prompt-cache-disk.py <llama.cpp checkout, built> [work folder]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='pcdisk-')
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
LONG = ' '.join(f'word{i % 37} x{i % 11}' for i in range(300))  # about 1,440 tokens
fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''))
    fails += not ok
def server(env, port, log_name):
    log = open(os.path.join(WORK, log_name), 'w')
    p = subprocess.Popen([os.path.join(BIN, 'llama-server'), '-m', brain, '--port', str(port), '-c', '4096', '-np', '1', '-t', '2',
                          '--cache-ram', '1', '-lv', '4'],
                         stdout=subprocess.DEVNULL, stderr=log, env={**os.environ, 'GGML_VK_VISIBLE_DEVICES': 'none', **env})
    for _ in range(600):
        try:
            urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=1).read(); return p
        except Exception: time.sleep(0.1)
    return p
def ask(port, prompt):
    req = urllib.request.Request(f'http://127.0.0.1:{port}/completion', json.dumps(
        {'prompt': prompt, 'n_predict': 12, 'temperature': 0, 'cache_prompt': True}).encode(), {'Content-Type': 'application/json'})
    d = json.loads(urllib.request.urlopen(req, timeout=300).read())
    return d['content'], d['timings']['prompt_n']
def run(env, port, name):
    srv = server(env, port, f'srv-{name}.log')
    try:
        first = ask(port, LONG)
        ask(port, 'other ' * 40)          # pushes the long chat out of the slot, into the cache and out of its RAM
        files_mid = sorted(os.listdir(DISK)) if os.path.isdir(DISK) else []
        again = ask(port, LONG + ' word5')
        files_end = sorted(os.listdir(DISK)) if os.path.isdir(DISK) else []
    finally:
        srv.terminate(); srv.wait(30)
    left = sorted(os.listdir(DISK)) if os.path.isdir(DISK) else []
    return first, again, files_mid, files_end, left, open(os.path.join(WORK, f'srv-{name}.log'), errors='replace').read()
DISK = os.path.join(WORK, 'disk')
shutil.rmtree(DISK, ignore_errors=True)
try:
    first, again, mid, end, left, log = run({}, 50311, 'off')
    check('off: the long chat is read again from the start', again[1] > 1000, f'{again[1]} tokens read')
    check('off: no folder made', not os.path.isdir(DISK))
    base_answer = again[0]
    first, again, mid, end, left, log = run({'LLAMA_CACHE_DISK': DISK + ':1'}, 50312, 'on')
    check('on: it says it is on', 'entries leaving RAM go to' in log, log[-300:])
    check('on: the chat went to disk', 'to disk in' in log and len(mid) >= 1, f'{mid}')
    check('on: it came back from disk', 'back from disk in' in log)
    check('on: only the new words were read', again[1] < 50, f'{again[1]} tokens read')
    check('on: the same answer as with it off', again[0] == base_answer, f'{again[0]!r} vs {base_answer!r}')
    check('on: the files go when the server stops', left == [], f'{left}')
except Exception as e:
    check('runs', False, repr(e))
# a folder it can't use: NOT USED, and it still answers
try:
    bad = os.path.join(WORK, 'a-file')
    open(bad, 'w').close()
    srv = server({'LLAMA_CACHE_DISK': bad + ':1'}, 50314, 'srv-badfolder.log')
    try:
        ans = ask(50314, 'hello ' * 5)
    finally:
        srv.terminate(); srv.wait(30)
    log = open(os.path.join(WORK, 'srv-badfolder.log'), errors='replace').read()
    check('a folder it cannot use: NOT USED, and it still answers', 'LLAMA_CACHE_DISK' in log and 'NOT USED' in log and ans[1] > 0)
except Exception as e:
    check('a folder it cannot use', False, repr(e))
print('ALL PASS' if fails == 0 else f'{fails} FAILED')
sys.exit(1 if fails else 0)
