#!/usr/bin/env python3
# Lamplight 0433 test: Vulkan's fused expert kernels (GGML_VK_MOE_FUSE=1) in whole brains. The kernels round differently from
# the separate ones, so the odds are compared by their error, and two runs with the key on must give the same bytes. The op
# checks are `test-backend-ops -o MOE_GATE_UP` and `-o MOE_DOWN_SUM` with the key on.
#   1. tiny made-up expert brains (Qwen 3.5, Qwen 4) run gdn-fuse-step.cpp: a long read, then rounds of 1 to 5 tokens with
#      rollbacks, one and three sequences. Also with command replay (0432) on top: the same bytes as without it.
#   2. the tiny Mistral Nano 5 brain of moe-in-graph.py and the Qwen 3 MoE brain of moe-borrow.py with an expert cache far smaller than its experts, whose weights are
#      views of the cache's banks; with borrowed reading (0048) the banks are striped (0051). Both kernels must run there, and
#      two runs must give the same words.
#   python3 lamplight/tests/vk-moe-fuse.py <build>/bin [work folder]
import array, filecmp, os, subprocess, sys, tempfile
BIN = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: vk-moe-fuse.py <build>/bin [work folder]')
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='moe-fuse-')
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(os.path.dirname(HERE))
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
UP, DOWN = 'vk-moe-fuse: MOE_GATE_UP', 'vk-moe-fuse: MOE_DOWN_SUM'
os.makedirs(WORK, exist_ok=True)
os.environ.setdefault('GGML_VK_VISIBLE_DEVICES', '0')
for k in ('GGML_VK_SLOW_INT_DOT', 'GGML_VK_ROUNDS_Q8', 'GGML_VK_MOE_FUSE', 'GGML_VK_MOE_GATE_UP_TOKENS', 'GGML_VK_GRAPH_REPLAY'):
    os.environ.pop(k, None)

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why else ''), flush=True)
    fails += not ok

# 1.
exe = os.environ.get('GDN_FUSE_STEP') or os.path.join(WORK, 'gdn-fuse-step')
if 'GDN_FUSE_STEP' not in os.environ:
    subprocess.run(['c++', '-O2', '-std=c++17', '-I', os.path.join(SRC, 'include'), '-I', os.path.join(SRC, 'ggml', 'include'),
                    os.path.join(HERE, 'gdn-fuse-step.cpp'), '-L', BIN, '-lllama', '-lggml', '-lggml-base', '-Wl,-rpath,' + BIN,
                    '-o', exe], check=True)
steps = os.path.join(WORK, 'steps')
os.makedirs(steps, exist_ok=True)
for arch in ('qwen35moe', 'qwen4exp'):
    subprocess.run([os.path.join(BIN, 'test-llama-archs'), '-a', f'^{arch}$', '-d', '0.5', '-o', steps + os.sep],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
from gguf import GGUFReader, GGUFWriter, GGUFValueType
def unscaled(path, out):
    # test-llama-archs gives every weight a scale tensor, as an NVFP4 file has; a scale stands between the product and the rest
    # of the chain, so nothing may be fused then
    r = GGUFReader(path)
    w = GGUFWriter(out, r.get_field('general.architecture').contents())
    for f in r.fields.values():
        if f.name.startswith('GGUF.') or f.name == 'general.architecture':
            continue
        if f.types[0] == GGUFValueType.ARRAY and len(f.data) == 0:
            continue
        w.add_key_value(f.name, f.contents(), f.types[0], f.types[-1] if f.types[0] == GGUFValueType.ARRAY else None)
    for t in r.tensors:
        if not t.name.endswith('.scale'):
            w.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
for f in [f for f in os.listdir(steps) if f.endswith('-moe.gguf')]:
    unscaled(os.path.join(steps, f), os.path.join(steps, f[:-5] + '-unscaled.gguf'))
brains = sorted(f[:-5] for f in os.listdir(steps) if f.endswith('-moe-unscaled.gguf'))
check('test-llama-archs made the brains', len(brains) >= 2, brains)

def step(brain, seqs, tag, env):
    out = os.path.join(steps, f'{brain}-{seqs}-{tag}.bin')
    r = subprocess.run([exe, os.path.join(steps, brain + '.gguf'), 'Vulkan0', '4', seqs, out], capture_output=True, text=True,
                       env={**os.environ, 'LLAMA_GRAPH_SLOTS': '8', **env})
    return r.returncode, out, r.stderr
def odds(path):
    a = array.array('f')
    with open(path, 'rb') as f:
        a.frombytes(f.read())
    return a
FUSE = {'GGML_VK_MOE_FUSE': '1', 'GGML_VK_MOE_GATE_UP_TOKENS': '4'}
for b in brains:
    for s in '13':
        off, on = step(b, s, 'off', {}), step(b, s, 'on', FUSE)
        again, rep = step(b, s, 'again', FUSE), step(b, s, 'replay', {**FUSE, 'GGML_VK_GRAPH_REPLAY': '1'})
        if any(r[0] for r in (off, on, again, rep)):
            check(f'{b}, {s} sequence(s)', False, [r[2][-300:] for r in (off, on, again, rep) if r[0]])
            continue
        x, y = odds(off[1]), odds(on[1])
        err = sum((p - q)**2 for p, q in zip(x, y))/max(sum(p*p for p in x), 1e-30) if len(x) == len(y) and len(x) else 1.0
        fused = [n for n in (UP, DOWN) if n in on[2]]
        check(f'{b}, {s} sequence(s): both kernels ran, only with the key', len(fused) == 2 and 'vk-moe-fuse' not in off[2], fused)
        check(f'{b}, {s} sequence(s): the odds agree', err < 1e-6, f'nmse {err:.2e}')
        check(f'{b}, {s} sequence(s): the same bytes twice, and with command replay',
              filecmp.cmp(on[1], again[1], shallow=False) and filecmp.cmp(on[1], rep[1], shallow=False))
        for r in (off, on, again, rep):
            os.remove(r[1])

# 2. the setup and the helpers of moe-in-graph.py, without its checks, and the brain writer of moe-borrow.py
def load(name, until, argv):
    path = os.path.join(HERE, name)
    src = open(path).read()
    ns = {'__file__': path}
    saved = sys.argv
    sys.argv = [path, *argv]
    exec(compile(src[:src.index(until)], path, 'exec'), ns)
    sys.argv = saved
    return ns
os.environ['LAMPLIGHT_BIN'] = BIN
ns = load('moe-in-graph.py', 'code, base, err, tot0, _ = run({})', [SRC, os.path.join(WORK, 'moe')])
wide = os.path.join(WORK, 'moe-wide.gguf')
if not os.path.exists(wide):
    load('moe-borrow.py', 'os.makedirs(WORK', [SRC, WORK])['make_moe'](wide)
wide_q = os.path.join(WORK, 'moe-wide-q4_0.gguf')
if not os.path.exists(wide_q):
    subprocess.run([os.path.join(BIN, 'llama-quantize'), wide, wide_q, 'Q4_0'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
wide_iq = os.path.join(WORK, 'moe-wide-iq3_xxs.gguf')
if not os.path.exists(wide_iq):
    import numpy as np   # IQ3_XXS needs an importance file: one where every column counts the same
    flat = os.path.join(WORK, 'flat-imatrix.gguf')
    w = GGUFWriter(flat, 'imatrix'); w.add_type('imatrix')
    w.add_array('imatrix.datasets', ['flat']); w.add_uint32('imatrix.chunk_count', 1); w.add_uint32('imatrix.chunk_size', 512)
    for t in GGUFReader(wide).tensors:
        if len(t.shape) >= 2 and t.name.endswith('.weight'):
            n3 = int(t.shape[2]) if len(t.shape) > 2 else 1
            w.add_tensor(t.name + '.in_sum2', np.ones((n3, int(t.shape[0])), np.float32))
            w.add_tensor(t.name + '.counts', np.ones((n3, 1), np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    subprocess.run([os.path.join(BIN, 'llama-quantize'), '--imatrix', flat, wide, wide_iq, 'IQ3_XXS'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
run, longp = ns['run'], ns['longp']
ON, BW = {'LLAMA_MOE_CACHE_IN_GRAPH': '1'}, {'LLAMA_MOE_CACHE_BORROW': '1'}
small = dict(mib='24')
big = dict(extra=('-b', '256', '-ub', '64'), p=longp, mib='24', n='32')
for what, brain, want in [('Mistral Nano 5, no gate', ns['brain'], (DOWN,)), ('Qwen 3 MoE', wide, (UP, DOWN)), ('Qwen 3 MoE Q4_0', wide_q, (UP, DOWN))]:
    ns['brain'] = brain
    for name, env, kw in [('the host plans the cache', {}, small), ('planned inside the graph', ON, small),
                          ('borrowed reading (striped banks), then writing', {**BW, **ON}, big)]:
        off, a, b = run(env, **kw), run({**env, **FUSE}, **kw), run({**env, **FUSE}, **kw)
        check(f'expert cache, {what}, {name}: the kernels ran, the same words twice',
              off[0] == a[0] == b[0] == 0 and a[1] == b[1] and all(x in a[2] for x in want) and 'vk-moe-fuse' not in off[2],
              f'exit {off[0]} {a[0]} {b[0]}, repeat {a[1] == b[1]}, gate+up {UP in a[2]}, down {DOWN in a[2]}, words as key off: {a[1] == off[1]}')

# Lamplight 0582: the same with 8-bit activations (GGML_VK_ROUNDS_Q8=1). A card without a fast integer dot needs GGML_VK_SLOW_INT_DOT=1
os.environ['GGML_VK_SLOW_INT_DOT'] = '1'
ns['brain'] = wide_iq
Q8 = {**FUSE, 'GGML_VK_ROUNDS_Q8': '1'}
for name, env, kw in [('the host plans the cache', {}, small), ('planned inside the graph', ON, small),
                      ('borrowed reading (striped banks), then writing', {**BW, **ON}, big)]:
    a, b, c = run({**env, **Q8}, **kw), run({**env, **Q8}, **kw), run({**env, 'GGML_VK_ROUNDS_Q8': '1'}, **kw)
    check(f'8-bit activations, Qwen 3 MoE IQ3_XXS, {name}: the kernels ran, the same words twice',
          a[0] == b[0] == c[0] == 0 and a[1] == b[1] and a[2].count('8-bit activations') == 2,
          f'exit {a[0]} {b[0]} {c[0]}, repeat {a[1] == b[1]}, words as the separate kernels: {a[1] == c[1]}')

print('all passed' if fails == 0 else f'{fails} failed')
sys.exit(1 if fails else 0)
