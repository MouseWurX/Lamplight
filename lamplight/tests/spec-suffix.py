#!/usr/bin/env python3
# Lamplight 0153 test: --spec-type ngram-suffix guesses from one store of every chat the server has read or written.
#   python3 lamplight/tests/spec-suffix.py <Lamplight checkout, built with LLAMA_BUILD_TESTS=ON> [work folder]
# The tiny brain is the made-up one from llama.cpp's tests/test-llama-archs (as in spec-gate.py). Its random words
# repeat a lot, so guesses get kept; how much faster a real brain writes is measured on the PC, not here.
# Checks: the words are those of writing without guesses (greedy), guesses are made and kept, a second chat that writes
# what an earlier chat wrote has its guesses kept at once (the store is shared), and the tunables are read.
import hashlib, json, os, subprocess, sys, tempfile, time, urllib.request
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: spec-suffix.py <Lamplight checkout, built> [work folder]')
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='suffix-')
BIN = os.path.join(SRC, 'build', 'bin')
os.makedirs(WORK, exist_ok=True)
brain = os.path.join(WORK, 'qwen4exp-moe.gguf')
if not os.path.exists(brain):
    subprocess.check_call([os.path.join(BIN, 'test-llama-archs'), '-a', 'qwen4exp', '-s', '4', '-o', WORK], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    setmeta = os.path.join(SRC, 'gguf-py', 'gguf', 'scripts', 'gguf_set_metadata.py')
    env = {**os.environ, 'PYTHONPATH': os.path.join(SRC, 'gguf-py')}
    for k, v in (('qwen4exp.attention.indexer.top_k', '64'), ('qwen4exp.context_length', '8192')):
        subprocess.check_call([sys.executable, setmeta, '--force', brain, k, v], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''))
    fails += not ok

PROMPTS = [' '.join(f'word{(i * 7) % 31}' for i in range(24)), 'a b c d e f g h i j k l m n o p', ' '.join(f'word{(i * 7) % 31}' for i in range(24))]
def serve(port, env, spec):
    log = os.path.join(WORK, f'server-{port}.txt')
    p = subprocess.Popen([os.path.join(BIN, 'llama-server'), '-m', brain, '--port', str(port), '-c', '2048', '-np', '1', '-t', '2', *spec],
                         stdout=subprocess.DEVNULL, stderr=open(log, 'w'), env={**os.environ, **env})
    res = []
    try:
        for _ in range(200):
            try:
                urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=1); break
            except Exception:
                time.sleep(0.3)
        for pr in PROMPTS:
            body = json.dumps({'prompt': pr, 'n_predict': 300, 'temperature': 0, 'cache_prompt': False})
            req = urllib.request.Request(f'http://127.0.0.1:{port}/completion', data=body.encode(), headers={'Content-Type': 'application/json'})
            r = json.load(urllib.request.urlopen(req, timeout=600))
            t = r.get('timings', {})
            res.append((hashlib.md5(r['content'].encode()).hexdigest(), t.get('draft_n') or 0, t.get('draft_n_accepted') or 0))
    finally:
        p.terminate(); p.wait()
    return res, open(log, encoding='utf-8', errors='replace').read()

plain, _ = serve(50351, {}, ['--spec-type', 'none'])
suf, log = serve(50352, {'LLAMA_TRACE': '1'}, ['--spec-type', 'ngram-suffix'])
check('the server takes --spec-type ngram-suffix', "adding speculative implementation 'ngram-suffix'" in log or suf[0][1] > 0)
for i in range(len(PROMPTS)):
    check(f'chat {i + 1}: the same words as writing without guesses', suf[i][0] == plain[i][0])
check('guesses are made and most are kept', suf[0][1] > 20 and suf[0][2] > 0.5 * suf[0][1], f'{suf[0][1:]}')
d3, a3 = suf[2][1], suf[2][2]
check('chat 3 writes what chat 1 wrote: its guesses are kept (the store is shared)', a3 > 0.9 * d3 and a3 >= suf[0][2], f'chat 1 {suf[0][1:]}, chat 3 {suf[2][1:]}')
mod, _ = serve(50353, {}, ['--spec-type', 'ngram-mod'])
print(f'INFO kept guesses per chat, ngram-suffix {[r[2] for r in suf]} vs ngram-mod {[r[2] for r in mod]}')
tight, log = serve(50354, {'LLAMA_SPEC_SUFFIX_N_MAX': '2', 'LLAMA_TRACE': '1'}, ['--spec-type', 'ngram-suffix'])
check('LLAMA_SPEC_SUFFIX_N_MAX=2 is read', 'n_max=2' in log or (0 < tight[0][1] < suf[0][1]), f'{tight[0][1:]}')
check('the same words with n_max 2', tight[0][0] == plain[0][0])
print('ALL PASS' if not fails else f'{fails} FAILED')
sys.exit(1 if fails else 0)
