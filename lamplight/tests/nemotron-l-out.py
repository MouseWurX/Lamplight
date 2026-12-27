#!/usr/bin/env python3
# Lamplight 0550 test: on Nemotron-H brains (Nemotron 3, Cascade 3) "l_out-<il>" is the stream after every layer, and a control
# vector acts on every layer. Before, both existed only inside the feed-forward layers, ahead of the residual.
#   python3 lamplight/tests/nemotron-l-out.py <llama.cpp checkout, built with LLAMA_BUILD_TESTS=ON> [work folder] [llama-act-dump args, e.g. -dev Vulkan0 -ngl 99]
# LT_BIN: another folder with the programs.
import os, subprocess, sys, tempfile
if len(sys.argv) < 2: sys.exit('usage: nemotron-l-out.py <checkout, built> [work folder] [llama-act-dump args]')
SRC = os.path.abspath(sys.argv[1])
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='nlout-')
CARD = sys.argv[3:] or ['-dev', 'none', '-ngl', '0']
BIN = os.environ.get('LT_BIN') or os.path.join(SRC, 'build', 'bin')
os.makedirs(WORK, exist_ok=True)
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
from gguf import GGUFReader, GGUFWriter

brain = os.path.join(WORK, 'nemotron_h_moe-dense.gguf')
if not os.path.exists(brain):
    subprocess.check_call([os.path.join(BIN, 'test-llama-archs'), '-a', 'nemotron_h_moe', '-o', WORK], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
R = GGUFReader(brain)
D, L = (int(R.fields['nemotron_h_moe.' + k].contents()) for k in ('embedding_length', 'block_count'))
prompts = os.path.join(WORK, 'prompts.txt')
open(prompts, 'w').write(' '.join(f'word{i}' for i in range(12)) + '\n')
fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''))
    fails += not ok
def dump(name, *extra):
    d = os.path.join(WORK, name); os.makedirs(d, exist_ok=True)
    r = subprocess.run([os.path.join(BIN, 'llama-act-dump'), '-m', brain, '--act-prompts', prompts, '--act-out', d, '--act-dtype', 'f32', '-t', '2', *CARD, *extra],
                       capture_output=True, text=True, errors='replace', timeout=300)
    check(f'{name}: runs, a row per token on all {L} layers', r.returncode == 0, r.stderr[-300:])
    return [np.fromfile(os.path.join(d, f'layer-{il}.f32'), np.float32).reshape(-1, D) for il in range(L)] if r.returncode == 0 else None
def gap(a, b): return float(np.linalg.norm(a - b) / np.linalg.norm(b))

out = dump('out')
if out:
    # big, so that after the next layer the stream is still mostly this vector: only the residual carries it there
    push = np.random.default_rng(1).normal(size=D).astype(np.float32) * float(np.abs(out[-1]).mean()) * 1000
    for il in range(1, L):
        f = os.path.join(WORK, f'cv-{il}.gguf')
        w = GGUFWriter(f, 'controlvector'); w.add_string('controlvector.model_hint', 'nemotron_h_moe'); w.add_uint32('controlvector.layer_count', L)
        for k in range(1, L): w.add_tensor(f'direction.{k}', push if k == il else np.zeros(D, np.float32))
        w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
        got = dump(f'cv{il}', '--control-vector', f)
        if not got: continue
        moved = [gap(got[k] - out[k], np.broadcast_to(push, out[k].shape)) for k in range(L)]
        check(f'a control vector on layer {il} moves that layer\'s stream by the vector (gap {moved[il]:.1e})', moved[il] < 1e-3)
        check('and nothing before it', all(gap(got[k], out[k]) < 1e-6 for k in range(il)))
        if il + 1 < L:
            check(f'the stream after layer {il + 1} still carries it (gap {moved[il + 1]:.1e})', moved[il + 1] < 0.1)
print('ALL PASS' if fails == 0 else f'{fails} FAILED')
sys.exit(1 if fails else 0)
