#!/usr/bin/env python3
# Lamplight 0344 test: LLAMA_PROMPT_PREFETCH=1 reads the word-table rows (qwen4exp per_layer_token_embd, read lazily
# from the mapped file) of a whole prompt in the background when the prompt arrives. Tiny qwen4exp brain from
# test-llama-archs, llama-server on the CPU, GUPPI off, no warm-up. Checks:
#   - the rows it reads are exactly the rows the reading steps look up (LLAMA_TABLE_COUNT, prompt only: n_predict 1)
#   - a second prompt that shares a start reads only the rows of its new part (its count of tokens matches)
#   - it says the rows are in memory; the words are the same as without it (two prompts, 24 words each)
#   - off by default (no line without the key) and the server stops cleanly
#   - GUPPI turns it on for a qwen4exp brain (note in its plan), LLAMA_GUPPI_PROMPT_PREFETCH=0 keeps it off
#   - 0426 LLAMA_PROMPT_PREFETCH_READ=1: the same rows, read with file reads (it says how many pages), same words
#   python3 lamplight/tests/prompt-prefetch.py <llama.cpp checkout with the patches, built with LLAMA_BUILD_TESTS=ON> [work]
import json, os, signal, subprocess, sys, tempfile, time, urllib.request
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: prompt-prefetch.py <llama.cpp checkout, built> [work folder]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='ppf-')
BIN = os.path.join(SRC, 'build', 'bin')
os.makedirs(WORK, exist_ok=True)
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np

brain = os.path.join(WORK, 'qwen4exp-moe.gguf')
if not os.path.exists(brain):
    subprocess.check_call([os.path.join(BIN, 'test-llama-archs'), '-a', 'qwen4exp', '-o', WORK], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    setmeta = os.path.join(SRC, 'gguf-py', 'gguf', 'scripts', 'gguf_set_metadata.py')
    env = {**os.environ, 'PYTHONPATH': os.path.join(SRC, 'gguf-py')}
    for k, v in (('qwen4exp.attention.indexer.top_k', '64'), ('qwen4exp.context_length', '8192')):
        subprocess.check_call([sys.executable, setmeta, '--force', brain, k, v], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''))
    fails += not ok

PORT = 18344
P1 = ' '.join(f'word{i}' for i in range(400))
P2 = P1 + ' ' + ' '.join(f'other{i}' for i in range(150))
S1 = 'The cat sat on the mat and looked at the dog.'   # short ones for the row check: the test table has 512 rows only
S2 = S1 + ' Then it went to sleep by the warm fire.'

def serve(env, tag):
    e = {k: v for k, v in os.environ.items() if not k.startswith(('LLAMA_TABLE_', 'LLAMA_PROMPT_PREFETCH'))}
    e.update({'LLAMA_GUPPI': '0', 'GGML_VK_VISIBLE_DEVICES': '', **env})
    log = open(os.path.join(WORK, f'{tag}.log'), 'w')
    p = subprocess.Popen([os.path.join(BIN, 'llama-server'), '-m', brain, '--port', str(PORT), '-c', '4096', '-ngl', '0',
                          '-t', '2', '--lazy-mode', 'on', '--no-warmup', '-np', '1', '-b', '256', '-ub', '128'],
                         stdout=log, stderr=subprocess.STDOUT, env=e)
    for _ in range(300):
        try:
            urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health', timeout=2); return p
        except Exception:
            if p.poll() is not None: break
            time.sleep(0.2)
    raise SystemExit(f'server {tag} did not start, see {log.name}')

def ask(prompt, n):
    body = json.dumps({'prompt': prompt, 'n_predict': n, 'temperature': 0, 'cache_prompt': True}).encode()
    r = urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{PORT}/completion', body, {'Content-Type': 'application/json'}), timeout=300)
    j = json.loads(r.read()); return j['content'], j.get('timings', {}).get('prompt_n')

def stop(p, tag):
    p.send_signal(signal.SIGINT)
    try:
        rc = p.wait(60)
    except subprocess.TimeoutExpired:
        p.kill(); rc = 'hung'
    return rc, open(os.path.join(WORK, f'{tag}.log')).read()

# 1: rows read = rows looked up (prompt only)
dump = os.path.join(WORK, 'rows.txt'); cnt = os.path.join(WORK, 'count.u32')
for f in (dump, cnt):
    if os.path.exists(f): os.remove(f)
p = serve({'LLAMA_PROMPT_PREFETCH': '1', 'LLAMA_PROMPT_PREFETCH_DUMP': dump, 'LLAMA_TABLE_COUNT': cnt}, 'rows')
_, n1 = ask(S1, 1)
time.sleep(0.5)
_, n2 = ask(S2, 1)
time.sleep(0.5)
rc, log = stop(p, 'rows')
lines = open(dump).read().strip().split('\n') if os.path.exists(dump) else []
check('two prompts, two row lists', len(lines) == 2, f'{len(lines)} lists')
counted = set(np.nonzero(np.fromfile(cnt, dtype=np.uint32))[0].tolist()) if os.path.exists(cnt) else set()
read = set()
for ln in lines:
    rs = [int(x) for x in ln.split()]
    check('each row once in a list', len(rs) == len(set(rs)))
    read |= set(rs)
# the rows of an all-EOS window (hash 0: each head's first row) are also looked up by the context's own dummy step at
# start, which is not a prompt
from gguf import GGUFReader
EOS_ROWS = set(int(x) for x in GGUFReader(brain).fields['qwen4exp.ple.head_offsets'].contents())
check('rows read = rows looked up', read - counted == set() and (counted - read) <= EOS_ROWS and 0 < len(read) < 512, f'read {len(read)}, looked up {len(counted)}, only read {len(read - counted)}, only looked up {len(counted - read)}')
said = [int(x) for x in __import__('re').findall(r'rows \([0-9.]+ MiB\) for (\d+) prompt tokens', log)]
check('the second prompt reads only its new part', len(said) == 2 and said[0] == n1 and said[1] == n2 and n2 < n1 + 20,
      f'said {said}, prompt_n {n1} {n2}')
check('rows in memory', log.count('rows in memory after') == 2)
check('stops cleanly', rc == 0, f'exit {rc}')

# 2: same words, off by default
words = {}
for tag, env in (('off', {}), ('on', {'LLAMA_PROMPT_PREFETCH': '1'})):
    p = serve(env, tag)
    words[tag] = [ask(P1, 24)[0], ask('A short question about ' + P2[:300], 24)[0]]
    rc, log = stop(p, tag)
    if tag == 'off':
        check('off by default', 'llama_prompt_prefetch' not in log)
    else:
        check('on: it reads', 'llama_prompt_prefetch:' in log)
    check(f'{tag}: stops cleanly', rc == 0, f'exit {rc}')
check('same words with and without it', words['off'] == words['on'], f"{words['off']!r} vs {words['on']!r}")

# 2b (0426): file reads give the same rows and the same words
dump2 = os.path.join(WORK, 'rows-read.txt')
if os.path.exists(dump2): os.remove(dump2)
p = serve({'LLAMA_PROMPT_PREFETCH': '1', 'LLAMA_PROMPT_PREFETCH_READ': '1', 'LLAMA_PROMPT_PREFETCH_DUMP': dump2}, 'read-rows')
ask(S1, 1); time.sleep(0.5); ask(S2, 1); time.sleep(0.5)
rc, log = stop(p, 'read-rows')
check('read: same row lists', os.path.exists(dump2) and open(dump2).read() == open(dump).read())
import re as _re
pg = [int(x) for x in _re.findall(r'file reads done: (\d+) pages in (?:\d+) reads', log)]
check('read: file reads done for both prompts', len(pg) == 2 and all(x > 0 for x in pg), f'{pg}')
check('read: says so', 'with file reads (LLAMA_PROMPT_PREFETCH_READ' in log and log.count('rows in memory after') == 2)
check('read: stops cleanly', rc == 0, f'exit {rc}')
p = serve({'LLAMA_PROMPT_PREFETCH': '1', 'LLAMA_PROMPT_PREFETCH_READ': '1', 'LLAMA_PROMPT_PREFETCH_THREADS': '4'}, 'read')
wr = [ask(P1, 24)[0], ask('A short question about ' + P2[:300], 24)[0]]
rc, log = stop(p, 'read')
check('read: same words as off', wr == words['off'], f'{wr!r} vs {words["off"]!r}')
check('read: stops cleanly (words)', rc == 0 and 'file reads done' in log, f'exit {rc}')

# 3: GUPPI turns it on (qwen4exp), LLAMA_GUPPI_PROMPT_PREFETCH=0 off
for tag, env, want in (('guppi', {'LLAMA_GUPPI': '1'}, True), ('guppi-off', {'LLAMA_GUPPI': '1', 'LLAMA_GUPPI_PROMPT_PREFETCH': '0'}, False)):
    p = serve(env, tag)
    ask(S1, 2)
    time.sleep(0.5)
    rc, log = stop(p, tag)
    got = 'llama_prompt_prefetch:' in log and 'LLAMA_PROMPT_PREFETCH=1, card-tested' in log
    check(f'{tag}: GUPPI ' + ('turns it on' if want else 'leaves it off'), got == want and ('llama_prompt_prefetch' in log) == want)
    check(f'{tag}: stops cleanly', rc == 0, f'exit {rc}')

print('ALL PASS' if fails == 0 else f'{fails} FAILED')
sys.exit(1 if fails else 0)
