#!/usr/bin/env python3
# Lamplight 0430/0431 test: Qwen 4's hyper-connection gate folded into the hc_post kernel (GGML_CUDA_HC_GATE_FUSE=1,
# GGML_VK_HC_GATE_FUSE=1) and, on Vulkan, its selection mask in one kernel (GGML_VK_TOP_K_MASK=0 off). A tiny made-up
# qwen4exp brain from test-llama-archs runs gdn-fuse-step.cpp with the keys off, each alone and both on: with and without
# rollback slots, on one and on three sequences, with one pool table and with a table per slot (0420). The odds of every row
# must be the same bytes, and the engine must say which of the two ran.
# In the cloud it runs on software Vulkan (Mesa lavapipe). On a card: give its device name (CUDA0, Vulkan0).
#   python3 lamplight/tests/hc-gate-mask.py <build>/bin [device] [work folder]
import concurrent.futures, filecmp, os, subprocess, sys, tempfile
BIN = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: hc-gate-mask.py <build>/bin [device] [work folder]')
DEV = sys.argv[2] if len(sys.argv) > 2 else 'Vulkan0'
WORK = os.path.abspath(sys.argv[3]) if len(sys.argv) > 3 else tempfile.mkdtemp(prefix='hcgate-')
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(os.path.dirname(HERE))
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
VK = DEV.startswith('Vulkan')
os.makedirs(WORK, exist_ok=True)

# GDN_FUSE_STEP: a driver built by hand (Windows)
exe = os.environ.get('GDN_FUSE_STEP') or os.path.join(WORK, 'gdn-fuse-step')
if 'GDN_FUSE_STEP' not in os.environ:
    subprocess.run(['c++', '-O2', '-std=c++17', '-I', os.path.join(SRC, 'include'), '-I', os.path.join(SRC, 'ggml', 'include'),
                    os.path.join(HERE, 'gdn-fuse-step.cpp'), '-L', BIN, '-lllama', '-lggml', '-lggml-base', '-Wl,-rpath,' + BIN,
                    '-o', exe], check=True)

subprocess.run([os.path.join(BIN, 'test-llama-archs'), '-a', '^qwen4exp$', '-d', '0.5', '-o', WORK + os.sep],
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
brains = sorted(f[:-5] for f in os.listdir(WORK) if f.endswith('.gguf'))
if not brains:
    sys.exit('FAIL test-llama-archs did not make the brain')

def run(brain, slots, seqs, pools, gate, mask):
    out = os.path.join(WORK, f'{brain}-{slots}-{seqs}-{pools}-{gate}{mask}.bin')
    env = {**os.environ, 'GGML_CUDA_HC_GATE_FUSE': gate, 'GGML_VK_HC_GATE_FUSE': gate, 'GGML_VK_TOP_K_MASK': mask,
           'LLAMA_IDX_SLOT_POOLS': pools}
    r = subprocess.run([exe, os.path.join(WORK, brain + '.gguf'), DEV, slots, seqs, out], env=env, capture_output=True, text=True)
    return r.returncode, out, 'hc-gate-fuse: ' in r.stderr, 'vk-top-k-mask: ' in r.stderr, r.stderr[-600:]

cases = [(b, k, s, p) for b in brains for k in '04' for s, p in (('1', '0'), ('3', '0'), ('3', '1'))]
keys = ['00', '10', '01', '11'] if VK else ['00', '10']
fails = 0
with concurrent.futures.ThreadPoolExecutor(2) as pool:
    jobs = {(c, k): pool.submit(run, *c, *k) for c in cases for k in keys}
    for c in cases:
        res = {k: jobs[(c, k)].result() for k in keys}
        for k in keys[1:]:
            off, on = res['00'], res[k]
            why = ''
            if off[0] or on[0]:
                why = f'did not run: {off[4] if off[0] else on[4]}'
            elif off[2] or off[3]:
                why = 'ran with the keys off'
            elif (on[2], on[3]) != (k[0] == '1', k[1] == '1'):
                why = f'gate ran: {on[2]}, mask ran: {on[3]}'
            elif os.path.getsize(off[1]) == 0 or not filecmp.cmp(off[1], on[1], shallow=False):
                why = 'the odds differ'
            fails += why != ''
            what = ' + '.join(n for n, b in (('gate', k[0]), ('mask', k[1])) if b == '1')
            print(('FAIL ' if why else 'PASS ') + f'{c[0]}, {c[1]} rollback slots, {c[2]} sequence(s), pools {c[3]}, {what}: ' + (why or 'same odds'), flush=True)
        for r in res.values():
            if os.path.exists(r[1]):
                os.remove(r[1])
print('all passed' if fails == 0 else f'{fails} failed')
sys.exit(1 if fails else 0)
