#!/usr/bin/env python3
# Lamplight 0336 test: llama-cvector-generator on Qwen 4 (qwen4exp names its layer output l_last-<il>, hc-wide).
#   python3 lamplight/tests/cvector-qwen4.py <llama.cpp checkout, built with LLAMA_BUILD_TESTS=ON> [work folder] [extra args...]
# Tiny made-up brains from tests/test-llama-archs (qwen4exp, and qwen35moe as the l_out case), made 6 layers deep.
# For each: llama-cvector-generator --method mean writes direction.1 .. direction.n_layer-1, unit length, and each one
# equals the same mean worked out here from llama-act-dump's stream (on Qwen 4 the hc mean, 0332): direction.k from the
# stream after layer k-1, positive minus negative per token, rows kept as the generator keeps them, mean, unit length.
# Extra args go to both tools (e.g. -ngl 99 -dev CUDA0 on a card).
import json, os, subprocess, sys, tempfile
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: cvector-qwen4.py <checkout, built> [work] [args]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='cvq4-')
EXTRA = sys.argv[3:]
BIN = os.environ.get('LT_BIN') or os.path.join(SRC, 'build', 'bin')
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import gguf
os.makedirs(WORK, exist_ok=True)
N = 6

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''), flush=True)
    fails += not ok

def deepen(src, dst, arch):
    r = gguf.GGUFReader(src); n = int(r.fields[f'{arch}.block_count'].contents())
    w = gguf.GGUFWriter(dst, arch)
    for k, f in r.fields.items():
        if k.startswith('GGUF.') or k == 'general.architecture':
            continue
        t = f.types[0]; sub = f.types[-1] if t == gguf.GGUFValueType.ARRAY else None; v = f.contents()
        if sub is not None and len(v) == 0:
            continue
        if k == f'{arch}.block_count': v = N
        elif sub is not None and len(v) == n and not k.startswith('tokenizer'): v = [v[i % n] for i in range(N)]
        w.add_key_value(k, v, t, sub_type=sub)
    for t in r.tensors:
        shape = list(reversed([int(x) for x in t.shape]))
        if not t.name.startswith('blk.'):
            w.add_tensor(t.name, np.array(t.data), raw_shape=shape, raw_dtype=t.tensor_type); continue
        il = int(t.name.split('.')[1]); rest = t.name.split('.', 2)[2]
        for j in ([il] if '.ple_' in t.name else range(il, N, n)):
            w.add_tensor(f'blk.{j}.{rest}', np.array(t.data), raw_shape=shape, raw_dtype=t.tensor_type)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

pos = ['tok_5 tok_9 tok_17', 'tok_3 tok_40 tok_22', 'tok_8 tok_61 tok_2']
neg = ['tok_50 tok_19 tok_7', 'tok_33 tok_4 tok_12', 'tok_80 tok_6 tok_21']
for name, lines in (('pos', pos), ('neg', neg)):
    open(os.path.join(WORK, f'{name}.txt'), 'w').write('\n'.join(lines) + '\n')

for arch in ('qwen4exp', 'qwen35moe'):
    raw = os.path.join(WORK, f'{arch}-moe.gguf')
    if not os.path.exists(raw):
        subprocess.check_call([os.path.join(BIN, 'test-llama-archs'), '-a', f'^{arch}$', '-s', '4', '-o', WORK],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    brain = os.path.join(WORK, f'{arch}-{N}.gguf'); deepen(raw, brain, arch)
    out = os.path.join(WORK, f'cv-{arch}.gguf')
    if os.path.exists(out):
        os.remove(out)
    g = subprocess.run([os.path.join(BIN, 'llama-cvector-generator'), '-m', brain, '--positive-file', os.path.join(WORK, 'pos.txt'),
                        '--negative-file', os.path.join(WORK, 'neg.txt'), '--method', 'mean', '-o', out, *EXTRA],
                       capture_output=True, text=True)
    check(f'{arch}: llama-cvector-generator ran', g.returncode == 0 and os.path.exists(out), g.stderr[-300:])
    if not os.path.exists(out):
        continue
    dirs = {t.name: np.array(t.data, dtype=np.float32) for t in gguf.GGUFReader(out).tensors}
    check(f'{arch}: direction.1 .. direction.{N - 1}', sorted(dirs) == [f'direction.{k}' for k in range(1, N)], str(sorted(dirs)))
    check(f'{arch}: each direction unit length', all(abs(np.linalg.norm(v) - 1) < 1e-4 for v in dirs.values()))
    # the same from llama-act-dump's stream
    acts = {}
    for name in ('pos', 'neg'):
        d = os.path.join(WORK, f'act-{arch}-{name}'); os.makedirs(d, exist_ok=True)
        a = subprocess.run([os.path.join(BIN, 'llama-act-dump'), '-m', brain, '--act-prompts', os.path.join(WORK, f'{name}.txt'),
                            '--act-out', d, '--act-layers', 'all', '--act-dtype', 'f32', *EXTRA], capture_output=True, text=True)
        check(f'{arch}: llama-act-dump {name} ran', a.returncode == 0, a.stderr[-300:])
        E = len(next(iter(dirs.values())))
        acts[name] = {il: np.fromfile(os.path.join(d, f'layer-{il}.f32'), dtype=np.float32).reshape(-1, E) for il in range(N)}
    worst = 1.0
    for k in range(1, N):
        diff = acts['pos'][k - 1] - acts['neg'][k - 1]
        keep = diff[(diff > 1e-6).any(axis=1)]  # the generator keeps a row when any value is above 1e-6
        ref = keep.mean(axis=0); ref /= np.linalg.norm(ref)
        worst = min(worst, float(np.dot(ref, dirs[f'direction.{k}'])))
    check(f'{arch}: every direction = the mean worked out from act-dump (worst cosine {worst:.6f})', worst > 0.9999)
    # Lamplight 0347: the prompt read in small steps (ubatches of 3 and of 1 token) gives the same directions; the old
    # tool hit GGML_ASSERT(diff_filtered.size() == n_layers - 1) here, as on the real Qwen 4 35B-A3B (handoffs #85)
    for ub in ('3', '1'):
        out_ub = os.path.join(WORK, f'cv-{arch}-ub{ub}.gguf')
        if os.path.exists(out_ub):
            os.remove(out_ub)
        g = subprocess.run([os.path.join(BIN, 'llama-cvector-generator'), '-m', brain, '--positive-file', os.path.join(WORK, 'pos.txt'),
                            '--negative-file', os.path.join(WORK, 'neg.txt'), '--method', 'mean', '-o', out_ub, *EXTRA,
                            '-b', '512', '-ub', ub], capture_output=True, text=True)
        check(f'{arch}: read in steps of {ub} token(s): ran', g.returncode == 0 and os.path.exists(out_ub), g.stderr[-300:])
        if not os.path.exists(out_ub):
            continue
        d_ub = {t.name: np.array(t.data, dtype=np.float32) for t in gguf.GGUFReader(out_ub).tensors}
        same = sorted(d_ub) == sorted(dirs) and min(float(np.dot(d_ub[k], dirs[k])) for k in dirs) > 0.9999
        check(f'{arch}: read in steps of {ub} token(s): same directions', same)

print('ALL PASS' if fails == 0 else f'FAILS {fails}', flush=True)
sys.exit(1 if fails else 0)
