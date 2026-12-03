#!/usr/bin/env python3
# Lamplight 0273 test (LLAMA_CACHE_DISK_DIR / LLAMA_CACHE_DISK_MIB; after FLYX's disk cache for conversations that gave
# their slot away, enwove/flyx, Apache-2.0), on the real llama-server with a tiny made-up brain (test-llama-archs
# -a '^llama$' -o DIR makes one, with llama.context_length raised to 8192).
# One slot and a small RAM prompt cache: chat A is pushed out of RAM by chats B and C.
#   - with the disk tier, A's follow-up is read back from disk (only its new part is read) and the words are the very
#     same as reading the whole prompt; the file is gone after it is read back;
#   - without it, A's follow-up reads its whole prompt again (as before);
#   - LLAMA_CACHE_DISK_MIB caps the files (the oldest go).
#   python3 lamplight/tests/cache-disk.py <folder with llama-server> <tiny brain .gguf> [work folder]
import atexit, glob, json, os, subprocess, sys, tempfile, time, urllib.request
if len(sys.argv) < 3:
    sys.exit('usage: cache-disk.py <folder with llama-server> <tiny brain .gguf> [work folder]')
BIN = os.path.join(os.path.abspath(sys.argv[1]), 'llama-server.exe' if os.name == 'nt' else 'llama-server')
MODEL = os.path.abspath(sys.argv[2])
WORK = os.path.abspath(sys.argv[3]) if len(sys.argv) > 3 else tempfile.mkdtemp(prefix='cachedisk-')
os.makedirs(WORK, exist_ok=True)
DISK = os.path.join(WORK, 'disk')

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({str(why)[:400]})' if why and not ok else ''), flush=True)
    fails += not ok

PORT = 50373
procs = []
atexit.register(lambda: [q.kill() for q in procs])
def start(env, log):
    path = os.path.join(WORK, f'{log}.log')
    p = subprocess.Popen([BIN, '-m', MODEL, '--port', str(PORT), '-c', '8192', '-np', '1', '-t', '2', '--cache-ram', '2', '-lv', '4'],
                         stdout=subprocess.DEVNULL, stderr=open(path, 'w'), env={**os.environ, **env})
    procs.append(p)
    for _ in range(300):
        try:
            urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health', timeout=1).read(); return p, path
        except Exception: time.sleep(0.2)
    raise SystemExit('server did not start: ' + open(path).read()[-2000:])
def gen(prompt, n=8):
    r = urllib.request.Request(f'http://127.0.0.1:{PORT}/completion', headers={'Content-Type': 'application/json'},
        data=json.dumps({'prompt': prompt, 'n_predict': n, 'temperature': 0, 'cache_prompt': True, 'return_tokens': True}).encode())
    r = json.loads(urllib.request.urlopen(r, timeout=300).read())
    return r['tokens'], r['timings']['prompt_n']

def chat(seed, n=700):
    return [1] + [(i * seed) % 100 + 10 for i in range(n)]
A, B, C = chat(7), chat(11), chat(13)

def run(env, log):
    p, path = start(env, log)
    a_tokens, _ = gen(A)
    gen(B)
    gen(C)
    files_mid = glob.glob(os.path.join(DISK, '*.bin'))
    size_mid = sum(os.path.getsize(f) for f in files_mid)
    follow = A + a_tokens + [20, 21, 22]
    toks, read = gen(follow)
    files_end = glob.glob(os.path.join(DISK, '*.bin'))
    p.kill(); p.wait()
    return toks, read, files_mid, files_end, open(path, errors='replace').read(), size_mid

toks_off, read_off, _, _, log_off, _ = run({}, 'off')
check('0273 off: the RAM cache is too small, A was pushed out (its follow-up reads the whole prompt)', read_off > len(A), read_off)
check('0273 off: no disk lines', 'written to disk' not in log_off)

toks_on, read_on, mid, end, log_on, _ = run({'LLAMA_CACHE_DISK_DIR': DISK, 'LLAMA_CACHE_DISK_MIB': '64'}, 'on')
check('0273 on: entries pushed out of RAM are written to disk', len(mid) >= 1 and 'written to disk' in log_on, (mid, log_on[-500:]))
check("0273 on: A's follow-up is read back from disk (reads only its new part)", 'read back from disk' in log_on and read_on < 32, read_on)
check('0273 on: the very same words as reading the whole prompt', toks_on == toks_off, (toks_on, toks_off))
check('0273 on: the file read back is gone', all(f not in end for f in mid), (mid, end))

_, _, mid_cap, _, log_cap, sizes = run({'LLAMA_CACHE_DISK_DIR': DISK, 'LLAMA_CACHE_DISK_MIB': '2'}, 'cap')
check('0273 cap: the files stay under LLAMA_CACHE_DISK_MIB', sizes <= 2 * 1024 * 1024 + 4096, sizes)

print('ALL PASS' if fails == 0 else f'{fails} FAILED')
sys.exit(1 if fails else 0)
