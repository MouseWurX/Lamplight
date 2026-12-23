#!/usr/bin/env python3
# Lamplight 0260 test: tree rounds (guess trees verified in one pass; after FLYX's golden test, enwove/flyx,
# Apache-2.0). Tiny made-up brains from test-llama-archs (weights drawn wider than its default, so every layer moves
# the odds): dense Llama, Qwen 3, a Gemma 2 with a sliding window, a Llama MoE, and Qwen 3.5 / 3.6 delta-net brains
# (dense and MoE, LLAMA_RS_REPLAY=1 LLAMA_TREE_GDN=1). Each runs tree-verify.cpp with flash attention off and on:
# plain decoding's next words are hidden on random paths inside random trees of 3, 7 and 15 guesses; every round is
# checked in one pass, walked, committed and compacted. It must write plain decoding's words, and each kept row's odds
# must be as close to plain decoding's as the chain twin's are (the same rounds as chains: the processor's products
# over several rows round a little differently from one row, trees or not).
# Lamplight 0412: Qwen 4 too (delta net, gate and n-gram layers), its indexer keeping 8 and 24 blocks' worth of cells, so
# the guesses' pooled keys decide what is read, and everything; three conversations with a tree each in the same batches;
# and, on brains without delta-net layers, rounds grown a few rows a decode.
#   python3 lamplight/tests/tree-verify.py <llama.cpp checkout with the patches, built> [work folder]
import os, re, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: tree-verify.py <checkout, built> [work folder]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
WORK = sys.argv[2] if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='tree-')
os.makedirs(WORK, exist_ok=True)
BIN = os.path.join(SRC, 'build', 'bin')
HERE = os.path.dirname(os.path.abspath(__file__))

exe = os.path.join(WORK, 'tree-verify')
subprocess.run(['c++', '-O2', '-std=c++17', '-I', os.path.join(SRC, 'include'), '-I', os.path.join(SRC, 'ggml', 'include'),
                os.path.join(HERE, 'tree-verify.cpp'), '-L', BIN, '-lllama', '-lggml', '-lggml-base',
                '-Wl,-rpath,' + BIN, '-o', exe], check=True)

brains = [('llama', 'llama-dense'), ('qwen3', 'qwen3-dense'), ('gemma2', 'gemma2-dense'), ('llama', 'llama-moe'),
          ('qwen35', 'qwen35-dense'), ('qwen35moe', 'qwen35moe-moe'), ('qwen4exp', 'qwen4exp-moe')]
for arch in sorted(set(a for a, _ in brains)):
    subprocess.run([os.path.join(BIN, 'test-llama-archs'), '-a', f'^{arch}$', '-s', '4', '-d', '0.5', '-o', WORK + os.sep],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def with_top_k(name, k):
    out = f'{name}-k{k}'
    shutil.copy(os.path.join(WORK, name + '.gguf'), os.path.join(WORK, out + '.gguf'))
    subprocess.run([sys.executable, os.path.join(SRC, 'gguf-py', 'gguf', 'scripts', 'gguf_set_metadata.py'), '--force',
                    os.path.join(WORK, out + '.gguf'), 'qwen4exp.attention.indexer.top_k', str(k)], check=True,
                   env={**os.environ, 'PYTHONPATH': os.path.join(SRC, 'gguf-py')}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return ('qwen4exp', out)
brains += [with_top_k('qwen4exp-moe', k) for k in (8, 24)]

def run(model, fa, env, tol=None):
    args = [exe, model, str(fa), '24', '80', '7'] + ([f'{tol:g}'] if tol is not None else [])
    r = subprocess.run(args, env=env, capture_output=True, text=True)
    m = re.search(r'same words (\d+)/(\d+), max \|odds diff\| (\S+), row/memory errors (\d+)', r.stdout)
    if not m:
        return None, (r.stdout + r.stderr[-2000:]).strip()
    return (int(m[1]), int(m[2]), float(m[3]), int(m[4]), 'PASS' in r.stdout), r.stdout.strip().splitlines()[-2]

def case(job):
    arch, name, fa, mode, extra = job
    model = os.path.join(WORK, name + '.gguf')
    if not os.path.exists(model):
        return False, f'{name}: not made (test-llama-archs)'
    env = {**os.environ, 'LLAMA_GUPPI': '0', **extra}
    if arch.startswith(('qwen35', 'qwen4')):
        env.update(LLAMA_RS_REPLAY='1', LLAMA_TREE_GDN='1')
    twin, why = run(model, fa, dict(env, TREE_CHAIN='1'), 1.0)
    if twin is None:
        return False, f'{name} fa={fa} {mode}: chain twin did not run: {why}'
    # float rounding alone: twice the chain twin's, but never under 3e-4 (a Gemma 2 brain's tree rows once came to
    # 1.5e-4 against a twin of 4.3e-5, same words; a wrong mask or commit moves odds by 0.1 and more and changes words)
    tol = max(3e-4, 2 * twin[2] + 1e-6)
    res, line = run(model, fa, env, tol)
    return res is not None and res[4], f'{name:16s} fa={fa} {mode}: {line}  (chain twin {twin[2]:.3g})'

one, three = {}, {'TREE_SEQS': '3'}
jobs = []
for arch, name in brains:
    for fa in (0, 1):
        jobs.append((arch, name, fa, 'one tree', one))
        jobs.append((arch, name, fa, 'three trees', three))
        jobs.append((arch, name, fa, 'three trees, one memory', {**three, 'TREE_UNIFIED': '1'}))
        if fa: # the mask made on the card from positions (GUPPI's choice): tree rounds take the table
            jobs.append((arch, name, fa, 'three trees, position mask', {**three, 'TREE_UNIFIED': '1', 'LLAMA_KQ_MASK_POS': '1'}))
        if arch in ('llama', 'qwen3', 'gemma2'):
            jobs.append((arch, name, fa, 'grown', {**three, 'TREE_GROW': '2', 'TREE_UNIFIED': '1'}))

fails = 0
with ThreadPoolExecutor(max(1, (os.cpu_count() or 2)//2)) as pool:
    for ok, line in pool.map(case, jobs):
        fails += not ok
        print('ok  ' if ok else 'FAIL', line, flush=True)
print('all passed' if fails == 0 else f'{fails} of {len(jobs)} failed')
sys.exit(1 if fails else 0)
