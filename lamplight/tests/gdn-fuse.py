#!/usr/bin/env python3
# Lamplight 0417/0418 test: the conv state and the inputs of a delta-net layer in one kernel each (GGML_CUDA_GDN_FUSE=0 off,
# GGML_VK_GDN_FUSE=0 off). Tiny made-up brains from test-llama-archs (Qwen 3.5 dense and MoE, Qwen 4) run gdn-fuse-step.cpp with
# the key off and on: without rollback, with rollback slots (the default with guess-ahead) and with LLAMA_RS_REPLAY=1, on one
# and on three sequences. The odds of every row must be the same bytes, and the engine must say that the fusions ran.
# In the cloud it runs on software Vulkan (Mesa lavapipe). On a card: give its device name (CUDA0, Vulkan0).
#   python3 lamplight/tests/gdn-fuse.py <build>/bin [device] [work folder]
import concurrent.futures, filecmp, os, re, subprocess, sys, tempfile
BIN = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: gdn-fuse.py <build>/bin [device] [work folder]')
DEV = sys.argv[2] if len(sys.argv) > 2 else 'Vulkan0'
WORK = os.path.abspath(sys.argv[3]) if len(sys.argv) > 3 else tempfile.mkdtemp(prefix='gdnfuse-')
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(os.path.dirname(HERE))
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
os.makedirs(WORK, exist_ok=True)

# GDN_FUSE_STEP: a driver built by hand (Windows)
exe = os.environ.get('GDN_FUSE_STEP') or os.path.join(WORK, 'gdn-fuse-step')
if 'GDN_FUSE_STEP' not in os.environ:
    subprocess.run(['c++', '-O2', '-std=c++17', '-I', os.path.join(SRC, 'include'), '-I', os.path.join(SRC, 'ggml', 'include'),
                    os.path.join(HERE, 'gdn-fuse-step.cpp'), '-L', BIN, '-lllama', '-lggml', '-lggml-base', '-Wl,-rpath,' + BIN,
                    '-o', exe], check=True)

for arch in ('qwen35', 'qwen35moe', 'qwen4exp'):
    subprocess.run([os.path.join(BIN, 'test-llama-archs'), '-a', f'^{arch}$', '-d', '0.5', '-o', WORK + os.sep],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
brains = sorted(f[:-5] for f in os.listdir(WORK) if f.endswith('.gguf'))

def run(brain, mode, seqs, key):
    out = os.path.join(WORK, f'{brain}-{mode}-{seqs}-{key}.bin')
    env = {**os.environ, 'GGML_CUDA_GDN_FUSE': key, 'GGML_VK_GDN_FUSE': key}
    env.pop('LLAMA_RS_REPLAY', None)
    if mode == 'replay':
        env['LLAMA_RS_REPLAY'] = '1'
    r = subprocess.run([exe, os.path.join(WORK, brain + '.gguf'), DEV, '0' if mode == 'plain' else '4', str(seqs), out],
                       env=env, capture_output=True, text=True)
    return r.returncode, out, set(re.findall(r'gdn-fuse: (.*) fused', r.stderr)), r.stderr[-600:]

want = {'plain': 'conv state', 'slots': 'conv state with rollback slots', 'replay': 'conv history'}
cases = [(b, m, s) for b in brains for m in want for s in (1, 3)]
fails = 0 if any('qwen4exp' in b for b in brains) and any('qwen35' in b for b in brains) else 1
if fails:
    print('FAIL test-llama-archs did not make the brains:', brains)

with concurrent.futures.ThreadPoolExecutor(2) as pool:
    jobs = {(c, k): pool.submit(run, *c, k) for c in cases for k in '01'}
    for c in cases:
        off, on = jobs[(c, '0')].result(), jobs[(c, '1')].result()
        why = ''
        if off[0] or on[0]:
            why = f'did not run: {off[3] if off[0] else on[3]}'
        elif off[2]:
            why = 'fused with the key off'
        elif want[c[1]] not in on[2] or 'delta-net inputs' not in on[2]:
            why = f'not fused, the engine says {sorted(on[2])}'
        elif os.path.getsize(off[1]) == 0 or not filecmp.cmp(off[1], on[1], shallow=False):
            why = 'the odds differ'
        fails += why != ''
        print(('FAIL ' if why else 'PASS ') + f'{c[0]}, {c[1]}, {c[2]} sequence(s)' + (f': {why}' if why else ': same odds, ' + ', '.join(sorted(on[2]))))
        for r in (off, on):
            if os.path.exists(r[1]):
                os.remove(r[1])
print('all passed' if fails == 0 else f'{fails} failed')
sys.exit(1 if fails else 0)
