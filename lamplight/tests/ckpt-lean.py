#!/usr/bin/env python3
# Lamplight 0193 + 0194 test, on the real llama-server with a tiny made-up Qwen 3.6 shaped brain (recurrent layers, so
# the server keeps context checkpoints and a wrong one would show in the words).
# 0193 LLAMA_RESERVE_AT_LOAD=1: the compute graphs' reservation that the setup asks for after the load is made at the
#   load, so the first request makes none ("reserving ..." in the log).
# 0194 LLAMA_CKPT_LEAN=1 (after Avalon 5f1cdc76):
#   - a checkpoint already made at the same n_tokens is kept, not copied again ("already made, kept"), and the words and
#     odds are the very same as with the key unset (the same batches, so the same sums);
#   - no break nor checkpoint at a user message that starts in the first 512 tokens (a short system prompt); the next
#     turn of that chat still reads only its new part;
#   - a checkpoint that goes is freed by a thread of its own (no crash, nothing else to see here).
#   python3 lamplight/tests/ckpt-lean.py <llama.cpp checkout with the patches, built> [work folder]
# It needs llama-server in <checkout>/build/bin, numpy and the checkout's gguf-py. Real speeds come from the PC.
import json, os, re, subprocess, sys, tempfile, time, urllib.request, urllib.error
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: ckpt-lean.py <llama.cpp checkout, built> [work folder]')
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='ckptlean-')
HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(SRC, 'build', 'bin', 'llama-server.exe' if os.name == 'nt' else 'llama-server')
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType

def read(name):
    return open(os.path.join(HERE, name), encoding='utf-8').read().replace('\r\n', '\n')
src = read('mask-made.py')
exec(src[src.index('def make_q35'):src.index('os.makedirs(WORK')].replace('add_context_length(512)', 'add_context_length(4096)'))
os.makedirs(WORK, exist_ok=True)
MODEL = os.path.join(WORK, 'lean-q35.gguf')
if not os.path.exists(MODEL): make_q35(MODEL)

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''), flush=True)
    fails += not ok

PORT = 50331
def start(env=None, log='srv'):
    path = os.path.join(WORK, f'{log}.log')
    lf = open(path, 'w')
    p = subprocess.Popen([BIN, '-m', MODEL, '--port', str(PORT), '-c', '4096', '-np', '1', '-t', '2', '-b', '256', '-ub', '256',
                          '--chat-template', 'chatml', '-lv', '4'],
                         stdout=subprocess.DEVNULL, stderr=lf, env={**os.environ, **(env or {})})
    for _ in range(300):
        try:
            urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health', timeout=1).read(); return p, path
        except Exception: time.sleep(0.2)
    raise SystemExit('server did not start: ' + open(path).read()[-2000:])
def stop(p):
    p.kill(); p.wait()
def logtext(path):
    return open(path, errors='replace').read().replace('\r\n', '\n')
def req(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    r = urllib.request.Request(f'http://127.0.0.1:{PORT}{path}', data=data, headers={'Content-Type': 'application/json'})
    return json.loads(urllib.request.urlopen(r, timeout=300).read())
def gen(prompt, n=32):
    r = req('/completion', {'prompt': prompt, 'n_predict': n, 'temperature': 0, 'n_probs': 3, 'cache_prompt': True, 'return_tokens': True})
    odds = [[round(t['logprob'], 5) for t in x['top_logprobs']] for x in r['completion_probabilities']]
    return {'tokens': r['tokens'], 'odds': odds, 'read': r['timings']['prompt_n']}
def chat(msgs, n=24):
    r = req('/v1/chat/completions', {'messages': msgs, 'max_tokens': n, 'temperature': 0, 'cache_prompt': True})
    return r['choices'][0]['message'].get('content') or '', r['timings']['prompt_n'], r['usage']['prompt_tokens']
def same(a, b):
    return a['tokens'] == b['tokens'] and a['odds'] == b['odds']

rng = np.random.default_rng(11)
def words(n):
    return [int(x) for x in rng.integers(300, 20000, n)]
A = words(1400); B = words(900); Q = words(30)
WORDS = 'river stone lamp quiet bridge orange window paper forest silver morning garden letter winter candle'.split()
def text(n, seed):
    g = np.random.default_rng(seed)
    return ' '.join(WORDS[int(i)] for i in g.integers(0, len(WORDS), n))

# ---- 0193: reservation at load
for key in ('0', '1'):
    p, path = start({'LLAMA_RESERVE_AT_LOAD': key}, log=f'reserve-{key}')
    before = logtext(path).count('reserving ...')
    gen(A[:300], n=4)
    after = logtext(path).count('reserving ...')
    stop(p)
    print(f'INFO 0193 key={key}: reservations at load {before}, in the first request {after - before}')
    if key == '1':
        check('0193: the load says it reserved', 'reserved at load' in logtext(path))
        check('0193: the first request makes no reservation', after == before, f'{after - before} in the first request')

# ---- 0194 same-state checkpoints kept: the same prompt twice (a retry), then a switch to B and back
runs = {}
for key in ('0', '0b', '1'):
    p, path = start({'LLAMA_CKPT_LEAN': key[0]}, log=f'lean-{key}')
    a1 = gen(A); a2 = gen(A); b = gen(B); a3 = gen(A + a1['tokens'] + Q)
    stop(p)
    lt = logtext(path)
    runs[key] = (a1, a2, b, a3, lt.count('already made, kept'), lt.count('created context checkpoint'),
                 [float(x) for x in re.findall(r'created context checkpoint .*?size = ([0-9.]+) MiB', lt)])
off, on = runs['0'], runs['1']
print('INFO 0194: two runs with the key unset agree with each other: ' + str([same(runs['0'][i], runs['0b'][i]) for i in range(4)]))
print(f'INFO 0194: checkpoints copied: off {off[5]}, on {on[5]}; kept instead: on {on[4]}; sizes {sorted(set(on[6]))[:4]} MiB')
check('0194: the key unset keeps none', off[4] == 0)
check('0194: a retry keeps the checkpoint it was restored from', on[4] >= 1, f'kept {on[4]}')
check('0194: fewer checkpoint copies', on[5] < off[5], f'{on[5]} vs {off[5]}')
for i, name in enumerate(('first read', 'retry', 'other chat', 'next turn')):
    check(f'0194: {name}: the same tokens and odds as with the key unset', same(on[i], off[i]))
    check(f'0194: {name}: the same amount read', on[i]['read'] == off[i]['read'], f"{on[i]['read']} vs {off[i]['read']}")
check('0194: the retry reads only a few tokens', on[1]['read'] <= 8, f"read {on[1]['read']}")

# ---- 0194 no break at a user message in the first 512 tokens (a short system prompt)
SYS = text(40, 1); U1 = text(600, 2); U2 = text(60, 3)
res = {}
for key in ('0', '1'):
    p, path = start({'LLAMA_CKPT_LEAN': key}, log=f'user-{key}')
    m = [{'role': 'system', 'content': SYS}, {'role': 'user', 'content': U1}]
    c1, read1, n1 = chat(m)
    c2, read2, n2 = chat(m + [{'role': 'assistant', 'content': c1}, {'role': 'user', 'content': U2}])
    stop(p)
    small = [int(x) for x in re.findall(r'created context checkpoint .*?n_tokens = (\d+)', logtext(path)) if int(x) < 512]
    res[key] = (c1, c2, read2, n2, n1, small)
    print(f'INFO 0194 key={key}: first {n1} tokens, next turn read {read2} of {n2}; checkpoints under 512 tokens: {small}')
check('0194: unset, the short system prompt gets its checkpoint (the old way)', len(res['0'][5]) >= 1)
check('0194: on, the checkpoint at the user message after the short system prompt is gone (near-end ones stay)', len(res['1'][5]) == len(res['0'][5]) - 1 and min(res['0'][5]) not in res['1'][5], f"{res['1'][5]} vs {res['0'][5]}")
check('0194: on, the next turn still reads only its new part', res['1'][2] < res['1'][3] - res['1'][4] + 40, f"read {res['1'][2]}")
print(f"INFO 0194: same words with the short-prompt break gone: first {res['0'][0] == res['1'][0]}, next {res['0'][1] == res['1'][1]} (other batch sizes can move the last digits)")

print('ALL PASS' if fails == 0 else f'{fails} FAILED')
sys.exit(1 if fails else 0)
