#!/usr/bin/env python3
# Lamplight 0543 test: Progressive Memory (LLAMA_KV_TIERS) on Qwen 4's QSA attention (qwen4exp) and its MTP block.
# QSA picks blocks of cells with its indexer, then attends to them; with tiers on, the picked cells are read from the
# sharpest copy that holds them, gathered (a word or a short round) or from an f16 copy with the rings laid over it (a
# long batch). The checks that can see a fault, on a tiny qwen4exp brain whose attention is made to matter:
#  - f16 rings that hold the whole chat (LLAMA_KV_SINK f16:128 + f16:1000) over a q4_0 cache give f16's odds, word by
#    word (gather), in batches (overlay), and in batches forced to gather; the indexer kept at f16 (LLAMA_KV_IDX_TYPE)
#    so both sides pick the same blocks;
#  - the logs say which way ran, and the indexer cache is never tiered;
#  - with an MTP block: tiers on with MTP drafting give the same words as tiers on without it, with the draft memory at
#    the cache's type (its rings used) and at f16 (its duller rings skipped).
#   python3 lamplight/tests/kv-tiers-qsa.py <checkout, built with LLAMA_BUILD_TESTS=ON> [work folder] [build folder]
import json, os, re, subprocess, sys, tempfile, time, urllib.request
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: kv-tiers-qsa.py <checkout, built> [work folder] [build folder]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='kvtqsa-')
BIN = os.path.join(SRC, sys.argv[3] if len(sys.argv) > 3 else 'build', 'bin')
HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(WORK, exist_ok=True)
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
from gguf import GGUFReader

base = os.path.join(WORK, 'qwen4exp-moe.gguf')
hot = os.path.join(WORK, 'qwen4exp-hot.gguf')
hot_mtp = os.path.join(WORK, 'qwen4exp-hot-mtp.gguf')
if not os.path.exists(hot):
    subprocess.check_call([os.path.join(BIN, 'test-llama-archs'), '-a', 'qwen4exp', '-o', WORK], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    setmeta = os.path.join(SRC, 'gguf-py', 'gguf', 'scripts', 'gguf_set_metadata.py')
    env = {**os.environ, 'PYTHONPATH': os.path.join(SRC, 'gguf-py')}
    for k, v in (('qwen4exp.attention.indexer.top_k', '64'), ('qwen4exp.context_length', '8192')):
        subprocess.check_call([sys.executable, setmeta, '--force', base, k, v], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    # sharper attention and a louder attention output, so the cache's type shows in the odds
    import shutil
    shutil.copy(base, hot)
    r = GGUFReader(hot, 'r+')
    gain = {'blk.1.attn_q_norm.weight': 8, 'blk.1.attn_k_norm.weight': 8, 'blk.1.attn_v.weight': 10, 'blk.1.attn_output.weight': 20}
    for t in r.tensors:
        if t.name in gain:
            t.data[...] = t.data * gain[t.name]
    r.data.flush()
    del r
if not os.path.exists(hot_mtp):
    subprocess.check_call([sys.executable, '-I', os.path.join(HERE, 'tiny-qwen4-mtp-brain.py'), SRC, hot, hot_mtp])
text = os.path.join(WORK, 'kld.txt')
with open(text, 'w') as f:
    rng = np.random.default_rng(1)
    f.write(' '.join(f'word{int(a)} x{int(b)}' for a, b in zip(rng.integers(0, 37, 2500), rng.integers(0, 11, 2500))))

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''))
    fails += not ok
KEYS = ('LLAMA_KV_TIERS', 'LLAMA_KV_SINK', 'LLAMA_KV_TIERS_QSA', 'LLAMA_KV_IDX_TYPE', 'LLAMA_KV_TIERS_SLACK')
def kld(name, ctk, ub, env):
    # each step size has its own f16 base: a card's one-word and batch kernels add up in other orders, so a base read
    # at another step size can flip a near-tie that has nothing to do with the cache
    e = {k: v for k, v in os.environ.items() if k not in KEYS}
    e.update({'LLAMA_ATTN_ROT_DISABLE': '1', 'LLAMA_KV_TIERS_SLACK': '256', **env})
    args = [os.path.join(BIN, 'llama-perplexity'), '-m', hot, '-f', text, '-c', '1024', '-b', '1024', '-ub', str(ub), '-fa', 'on',
            '-t', '4', '-lv', '4', '-ctk', ctk, '-ctv', ctk, '--kl-divergence-base', os.path.join(WORK, f'base-ub{ub}.kld')]
    if name != 'base':
        args.append('--kl-divergence')
    for _ in range(2):  # the log thread can lose the last lines at exit now and then: one more go
        r = subprocess.run(args, capture_output=True, text=True, errors='replace', env=e, timeout=1800)
        out = r.stdout + r.stderr
        m = re.search(r'Same top p: +([0-9.]+)', out)
        if m or name == 'base':
            break
    k = re.search(r'Mean +KLD: +([0-9.]+)', out)
    return (float(m.group(1)) if m else None), out, (float(k.group(1)) if k else None)
for ub in (1, 256):
    kld('base', 'f16', ub, {'LLAMA_KV_IDX_TYPE': 'f16'})
plain, _, plain_kld = kld('q4', 'q4_0', 256, {'LLAMA_KV_IDX_TYPE': 'f16'})
print(f'q4_0 cache against f16: same top {plain}, mean KLD {plain_kld}')
check('a q4_0 cache moves the odds (the check can see the cache)', plain is not None and plain < 100.0, str(plain))
full = {'LLAMA_KV_TIERS': 'f16:1000', 'LLAMA_KV_SINK': 'f16:128', 'LLAMA_KV_IDX_TYPE': 'f16'}
for name, ub, extra, way in (('word by word (gather)', 1, {}, 'QSA picks its cells'),
                             ('batches (overlay)', 256, {}, 'laid over the cache'),
                             ('batches forced to gather', 256, {'LLAMA_KV_TIERS_QSA': 'gather'}, 'QSA picks its cells'),
                             ('word by word forced to overlay', 1, {'LLAMA_KV_TIERS_QSA': 'overlay'}, 'laid over the cache')):
    same, out, k = kld(name, 'q4_0', ub, {**full, **extra})
    print(f'{name}: same top {same}, mean KLD {k}')
    # every word read from f16 rings: f16's top word every time. On a card the picked cells are added up in another
    # order than the base's (gathered, padded to 256), so allow a rare near-tie flip: at most a fifth of the flips the
    # q4_0 cache makes, and at least 99.9% the same
    exact = same == 100.0 or (same is not None and plain is not None and same >= 99.9 and 100.0 - same <= (100.0 - plain) / 5)
    check(f'f16 rings over q4_0, {name}: f16\'s top word every time', exact, f'{same}, KLD {k} vs q4_0 {plain_kld}')
    check(f'f16 rings over q4_0, {name}: the log names the way', way in out)
    check(f'f16 rings over q4_0, {name}: the indexer is not tiered', 'NOT USED for the idx_' in out)

# MTP: tiers on, with and without drafting
PORT = 50331
def serve(env, mtp, log):
    e = {k: v for k, v in os.environ.items() if k not in KEYS}
    e['LLAMA_GUPPI'] = '0'  # GUPPI (on by default since 0287) sets the memory itself and clears LLAMA_KV_TIERS
    e.update(env)
    args = [os.path.join(BIN, 'llama-server'), '-m', hot_mtp, '--port', str(PORT), '-c', '4096', '-t', '4', '-np', '1', '-fa', 'on',
            '-ctk', 'q4_0', '-ctv', 'q4_0', '-b', '256', '-ub', '256', '-lv', '4']
    if mtp:
        args += ['--spec-type', 'draft-mtp'] + (['-ctkd', 'q4_0', '-ctvd', 'q4_0'] if mtp == 2 else [])
    p = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=open(log, 'w'), env=e)
    for _ in range(300):
        try:
            urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health', timeout=1); break
        except Exception:
            time.sleep(0.3)
    return p
def ask():
    body = {'prompt': ' '.join(f'word{i % 37} x{i % 11}' for i in range(700)), 'n_predict': 64, 'temperature': 0, 'cache_prompt': False}
    req = urllib.request.Request(f'http://127.0.0.1:{PORT}/completion', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    r = json.load(urllib.request.urlopen(req, timeout=900))
    return r.get('content'), r.get('timings', {})
tiers = {'LLAMA_KV_TIERS': 'q8_0:256,q4_0:600', 'LLAMA_KV_TIERS_SLACK': '256', 'LLAMA_KV_IDX_TYPE': 'q8_0'}
got = {}
has_server = any(os.path.exists(os.path.join(BIN, b)) for b in ('llama-server', 'llama-server.exe'))
if not has_server:
    print('SKIP the MTP checks: no llama-server in this build')
for name, mtp in ((('tiers', 0), ('tiers + MTP, draft memory f16', 1), ('tiers + MTP, draft memory q4_0', 2)) if has_server else ()):
    log = os.path.join(WORK, f'server-{mtp}.log')
    p = serve(tiers, mtp, log)
    try:
        got[name] = ask()
    finally:
        p.terminate(); p.wait()
    txt = open(log, errors='replace').read()
    if mtp:
        check(f'{name}: drafts', (got[name][1].get('draft_n') or 0) > 0, str(got[name][1]))
        check(f'{name}: same words as tiers without MTP', got[name][0] == got['tiers'][0])
    if mtp == 1:
        check(f'{name}: duller rings skipped', 'skipped: duller than the cache (f16/f16)' in txt)
    if mtp == 2:
        check(f'{name}: the MTP block reads its rings', txt.count('Progressive Memory: every word at q4_0/q4_0') >= 2 and txt.count('QSA picks its cells') >= 2)
print(f'{fails} failed' if fails else 'all passed')
sys.exit(1 if fails else 0)
