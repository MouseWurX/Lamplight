#!/usr/bin/env python3
# Lamplight 0444/0445/0446 test: Qwen 4 attends to the picked cells through row lists (LLAMA_QSA_ROWS=1) instead of a mask over
# the whole chat memory. A tiny made-up Qwen 4 brain (test-llama-archs, 64 picked cells) runs qsa-rows-step.cpp: one sequence;
# three sequences in one chat memory, with one table of pools and with one per slot (0420); three with a memory each,
# where the mask has to stay. Checks:
#   - the engine says that it uses the lists with the key, and never without it or with a memory per sequence
#   - the odds are the mask's odds up to rounding (the sums run in another order), or its bytes where the mask stays
#   - a second run with the key gives the same bytes
#   python3 lamplight/tests/qsa-rows.py <build>/bin [device: CPU, Vulkan0] [work folder]
import array, concurrent.futures, os, subprocess, sys, tempfile
BIN = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: qsa-rows.py <build>/bin [device] [work folder]')
DEV = sys.argv[2] if len(sys.argv) > 2 else 'CPU'
WORK = os.path.abspath(sys.argv[3]) if len(sys.argv) > 3 else tempfile.mkdtemp(prefix='qsarows-')
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(os.path.dirname(HERE))
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
SAYS = 'attention over the picked cells enabled'
os.makedirs(WORK, exist_ok=True)
base = {k: v for k, v in os.environ.items() if k not in ('LLAMA_QSA_ROWS', 'GGML_VK_FA_ROWS', 'LLAMA_IDX_SLOT_POOLS')}
base.setdefault('GGML_VK_VISIBLE_DEVICES', '0')

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why else ''), flush=True)
    fails += not ok

exe = os.environ.get('QSA_ROWS_STEP') or os.path.join(WORK, 'qsa-rows-step') # QSA_ROWS_STEP: a driver built by hand (Windows)
if 'QSA_ROWS_STEP' not in os.environ:
    subprocess.run(['c++', '-O2', '-std=c++17', '-I', os.path.join(SRC, 'include'), '-I', os.path.join(SRC, 'ggml', 'include'),
                    os.path.join(HERE, 'qsa-rows-step.cpp'), '-L', BIN, '-lllama', '-lggml', '-lggml-base', '-Wl,-rpath,' + BIN,
                    '-o', exe], check=True)
subprocess.run([os.path.join(BIN, 'test-llama-archs'), '-a', '^qwen4exp$', '-d', '0.5', '-o', WORK + os.sep],
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
brains = sorted(f for f in os.listdir(WORK) if f.endswith('.gguf'))
check('test-llama-archs made the brain', bool(brains))
for b in brains:
    for k, v in (('qwen4exp.attention.indexer.top_k', '64'), ('qwen4exp.context_length', '8192')):
        subprocess.check_call([sys.executable, os.path.join(SRC, 'gguf-py', 'gguf', 'scripts', 'gguf_set_metadata.py'), '--force', os.path.join(WORK, b), k, v],
                              env={**os.environ, 'PYTHONPATH': os.path.join(SRC, 'gguf-py')}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def step(brain, seqs, kvu, tag, env):
    out = os.path.join(WORK, f'{brain}-{seqs}-{kvu}-{tag}.bin')
    r = subprocess.run([exe, os.path.join(WORK, brain), DEV, seqs, kvu, out], capture_output=True, text=True, env={**base, **env})
    data = open(out, 'rb').read() if r.returncode == 0 else b''
    if os.path.exists(out):
        os.remove(out)
    return r.returncode, data, SAYS in r.stderr, r.stderr[-600:]

ON = {'LLAMA_QSA_ROWS': '1', 'GGML_VK_FA_ROWS': '1'}
POOLS = {'LLAMA_IDX_SLOT_POOLS': '1'}
cases = [('one sequence', '1', '0', {}, True), ('three sequences, one memory', '3', '1', {}, True),
         ('three sequences, one memory, pools per slot', '3', '1', POOLS, True), ('three sequences, a memory each', '3', '0', {}, False)]
with concurrent.futures.ThreadPoolExecutor(2) as pool:
    jobs = {(b, c[0], t): pool.submit(step, b, c[1], c[2], f'{i}{t}', {**c[3], **e})
            for b in brains for i, c in enumerate(cases) for t, e in (('off', {}), ('on', ON), ('again', ON))}
    for b in brains:
        for name, _, _, _, lists in cases:
            off, on, again = (jobs[(b, name, t)].result() for t in ('off', 'on', 'again'))
            if off[0] or on[0] or again[0]:
                check(f'{b[:-5]}, {name}', False, 'did not run: ' + (off[3] if off[0] else on[3]))
                continue
            x, y = array.array('f', off[1]), array.array('f', on[1])
            err = sum((p - q)**2 for p, q in zip(x, y)) / sum(p*p for p in x)
            check(f'{b[:-5]}, {name}: ' + ('lists' if lists else 'the mask stays'), on[2] == lists and not off[2], f'says so with the key: {on[2]}, without: {off[2]}')
            check(f'{b[:-5]}, {name}: the odds of the mask', len(x) == len(y) and err == err and (err < 1e-6 if lists else off[1] == on[1]), f'error {err:.1e}')
            check(f'{b[:-5]}, {name}: the same bytes twice', on[1] == again[1])
sys.exit(1 if fails else 0)
