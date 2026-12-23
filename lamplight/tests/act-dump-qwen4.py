#!/usr/bin/env python3
# Lamplight 0332 test: llama-act-dump's stream on qwen4exp (Qwen 4), whose layers keep hc streams (Models handoff #65).
#  - default (--act-at out): rows = tokens on every layer, n_embd wide: the mean over the hc streams of l_last-<il>
#  - --act-at in: the stream entering layer il (layer_inp-<il>, before its PLE / ple2 add), n_embd wide
#  - in layer il+1 = out layer il (both the hc mean of l_last-<il>); in layer 0 = the word lookup (token_embd rows)
#  - with a second hash head on (0331, loud gate): layer 0's input is unchanged (taken before the ple2 add), layer 1's moves
#  - f16 (the default) = f32 rounded; info.json names what was read
#   python3 lamplight/tests/act-dump-qwen4.py <llama.cpp checkout with the patches, built with LLAMA_BUILD_TESTS=ON> [work folder]
import json, os, subprocess, sys, tempfile
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: act-dump-qwen4.py <llama.cpp checkout, built> [work folder]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='adq4-')
BIN = os.path.join(SRC, 'build', 'bin')
os.makedirs(WORK, exist_ok=True)
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
from gguf import GGUFReader

brain = os.path.join(WORK, 'qwen4exp-moe.gguf')
if not os.path.exists(brain):
    subprocess.check_call([os.path.join(BIN, 'test-llama-archs'), '-a', 'qwen4exp', '-o', WORK], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    setmeta = os.path.join(SRC, 'gguf-py', 'gguf', 'scripts', 'gguf_set_metadata.py')
    env = {**os.environ, 'PYTHONPATH': os.path.join(SRC, 'gguf-py')}
    for k, v in (('qwen4exp.attention.indexer.top_k', '64'), ('qwen4exp.context_length', '8192')):
        subprocess.check_call([sys.executable, setmeta, '--force', brain, k, v], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
R = GGUFReader(brain)
D = int(R.fields['qwen4exp.embedding_length'].contents())
L = int(R.fields['qwen4exp.block_count'].contents())
EMB = next(np.array(t.data) for t in R.tensors if t.name == 'token_embd.weight').reshape(-1, D)

pf = os.path.join(WORK, 'prompts.txt')
with open(pf, 'w') as f:
    f.write(' '.join(f'word{i}' for i in range(40)) + '\nabc def ghi\n')

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''))
    fails += not ok
def dump(name, *extra, model=None):
    d = os.path.join(WORK, name)
    os.makedirs(d, exist_ok=True)
    r = subprocess.run([os.path.join(BIN, 'llama-act-dump'), '-m', model or brain, '--act-prompts', pf, '--act-out', d, '-t', '2', *extra],
                       capture_output=True, text=True, timeout=300)
    info = json.load(open(os.path.join(d, 'info.json'))) if r.returncode == 0 else {}
    return r, d, info
def rows(d, il, dt='f32'):
    return np.fromfile(os.path.join(d, f'layer-{il}.{dt}'), dtype=np.float32 if dt == 'f32' else np.float16).reshape(-1, D)

r, dout, info = dump('out', '--act-dtype', 'f32')
check('stream (out) runs on qwen4exp', r.returncode == 0, r.stderr[-400:])
ntok = info.get('tokens', -1)
check('out: rows = tokens on every layer, n_embd wide', ntok > 0 and all(rows(dout, il).shape[0] == ntok for il in range(L)), str(info))
check('out: info names l_last (hc mean)', info.get('tensor') == 'l_last-<il> (hc mean)' and info.get('at') == 'out', str(info))

r, din, info = dump('in', '--act-dtype', 'f32', '--act-at', 'in')
check('stream (in) runs on qwen4exp', r.returncode == 0, r.stderr[-400:])
check('in: rows = tokens on every layer, n_embd wide', all(rows(din, il).shape[0] == ntok for il in range(L)), str(info))
check('in: info names layer_inp (hc mean)', info.get('tensor') == 'layer_inp-<il> (hc mean)' and info.get('at') == 'in', str(info))
for il in range(L - 1):
    a, b = rows(din, il + 1), rows(dout, il)
    check(f'in layer {il + 1} = out layer {il}', np.allclose(a, b, rtol=0, atol=1e-6), f'max diff {np.abs(a - b).max()}')
ids = [i for line in open(os.path.join(din, 'index.jsonl')) for i in json.loads(line)['ids']]
check('in layer 0 = the word lookup of each token', np.allclose(rows(din, 0), EMB[ids], rtol=0, atol=1e-6),
      f'max diff {np.abs(rows(din, 0) - EMB[ids]).max()}')

# ple2.py makes a loud-table copy without ple2 and one with a loud ple2 gate on the PLE layer (layer 0)
p2 = os.path.join(WORK, 'ple2')
subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ple2.py'), SRC, p2], capture_output=True, timeout=600)
if os.path.exists(os.path.join(p2, 'gate-loud.gguf')):
    r1, d1, _ = dump('ple2-off', '--act-dtype', 'f32', '--act-at', 'in', model=os.path.join(p2, 'gate0.gguf'))
    r2, d2, _ = dump('ple2-on',  '--act-dtype', 'f32', '--act-at', 'in', model=os.path.join(p2, 'gate-loud.gguf'))
    check('ple2 on: layer 0 input unchanged (before the ple2 add)', r1.returncode == 0 and r2.returncode == 0 and np.array_equal(rows(d1, 0), rows(d2, 0)))
    check('ple2 on: layer 1 input moves (after it)', r1.returncode == 0 and r2.returncode == 0 and not np.array_equal(rows(d1, 1), rows(d2, 1)))
else:
    check('ple2.py made its files', False)

r, dh, info = dump('in-f16', '--act-at', 'in')
check('in, f16 (the default) = f32 rounded', r.returncode == 0 and all(np.array_equal(rows(dh, il, 'f16'), rows(din, il).astype(np.float16)) for il in range(L)))
r, _, _ = dump('bad', '--act-at', 'middle')
check('--act-at with another word is refused', r.returncode != 0)

print('ALL PASS' if fails == 0 else f'{fails} FAILED')
sys.exit(1 if fails else 0)
