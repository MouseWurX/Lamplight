#!/usr/bin/env python3
# Lamplight 0260 test: tree rounds (guess trees verified in one pass; after FLYX's golden test, enwove/flyx,
# Apache-2.0). Tiny made-up brains from test-llama-archs (weights drawn wider than its default, so every layer moves
# the odds): dense Llama, Qwen 3, a Gemma 2 with a sliding window, a Llama MoE, and Qwen 3.5 / 3.6 delta-net brains
# (dense and MoE, LLAMA_RS_REPLAY=1 LLAMA_TREE_GDN=1). Each runs tree-verify.cpp with flash attention off and on:
# plain decoding's next words are hidden on random paths inside random trees of 3, 7 and 15 guesses; every round is
# checked in one pass, walked, committed and compacted. It must write plain decoding's words, and each kept row's odds
# must be as close to plain decoding's as the chain twin's are (the same rounds as chains: the processor's products
# over several rows round a little differently from one row, trees or not).
#   python3 lamplight/tests/tree-verify.py <llama.cpp checkout with the patches, built> [work folder]
import os, re, subprocess, sys, tempfile
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: tree-verify.py <checkout, built> [work folder]')
WORK = sys.argv[2] if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='tree-')
os.makedirs(WORK, exist_ok=True)
BIN = os.path.join(SRC, 'build', 'bin')
HERE = os.path.dirname(os.path.abspath(__file__))

exe = os.path.join(WORK, 'tree-verify')
subprocess.run(['c++', '-O2', '-std=c++17', '-I', os.path.join(SRC, 'include'), '-I', os.path.join(SRC, 'ggml', 'include'),
                os.path.join(HERE, 'tree-verify.cpp'), '-L', BIN, '-lllama', '-lggml', '-lggml-base',
                '-Wl,-rpath,' + BIN, '-o', exe], check=True)

brains = [('llama', 'llama-dense'), ('qwen3', 'qwen3-dense'), ('gemma2', 'gemma2-dense'), ('llama', 'llama-moe'),
          ('qwen35', 'qwen35-dense'), ('qwen35moe', 'qwen35moe-moe')]
for arch in sorted(set(a for a, _ in brains)):
    subprocess.run([os.path.join(BIN, 'test-llama-archs'), '-a', f'^{arch}$', '-d', '0.5', '-o', WORK + os.sep],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def run(model, fa, env, tol=None):
    args = [exe, model, str(fa), '24', '80', '7'] + ([f'{tol:g}'] if tol is not None else [])
    r = subprocess.run(args, env=env, capture_output=True, text=True)
    m = re.search(r'same words (\d+)/(\d+), max \|odds diff\| (\S+), row/memory errors (\d+)', r.stdout)
    if not m:
        return None, r.stdout + r.stderr[-2000:]
    return (int(m[1]), int(m[2]), float(m[3]), int(m[4]), 'PASS' in r.stdout), r.stdout.strip().splitlines()[-2]

fails = 0
for arch, name in brains:
    model = os.path.join(WORK, name + '.gguf')
    if not os.path.exists(model):
        print(f'{name}: not made (test-llama-archs)'); fails += 1; continue
    env = dict(os.environ)
    if arch.startswith('qwen35'):
        env.update(LLAMA_RS_REPLAY='1', LLAMA_TREE_GDN='1')
    for fa in (0, 1):
        twin, _ = run(model, fa, dict(env, TREE_CHAIN='1'), 1.0)
        if twin is None:
            print(f'{name} fa={fa}: chain twin did not run'); fails += 1; continue
        # float rounding alone: twice the chain twin's, but never under 1e-4 (a Gemma 2 brain's tree rows once came to
        # 7.8e-5 against a twin of 2.7e-5, same words; a wrong mask or commit moves odds by far more and changes words)
        tol = max(1e-4, 2 * twin[2] + 1e-6)
        res, line = run(model, fa, env, tol)
        ok = res is not None and res[4]
        fails += 0 if ok else 1
        print(f'{"ok  " if ok else "FAIL"} {name:14s} fa={fa}: {line}  (chain twin {twin[2]:.3g})')
print('all passed' if fails == 0 else f'{fails} failed')
sys.exit(1 if fails else 0)
