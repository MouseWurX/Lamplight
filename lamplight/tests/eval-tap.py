#!/usr/bin/env python3
# Lamplight 0549 test: collecting values beside a normal run (the eval tap) instead of stopping the model at every step.
#   python3 lamplight/tests/eval-tap.py <llama.cpp checkout, built> [work folder] [-dev Vulkan0] [-m model.gguf -f text.txt]
# 1. eval-tap-step: the odds of every word with the tap are the same bytes as in a run nobody watches, every value asked
#    for was copied; it also prints what the stops change (that is the measurement, no pass or fail).
# 2. llama-imatrix, llama-act-dump and llama-cvector-generator run both ways (LLAMA_COLLECT=copy and stop). On the
#    processor, where merged steps round the same, the files must be the same bytes; on a card the gap is printed.
# Without -m it uses a tiny made-up mixture-of-experts brain (experts-per-word.py's). Software Vulkan (llvmpipe) needs
# GGML_VK_VISIBLE_DEVICES=0 GGML_VK_HOST_DEVICE_LOCAL=1. LT_BIN = the build's bin folder, EVAL_TAP_STEP = a driver built by hand (Windows).
import os, subprocess, sys, tempfile
ARGS = sys.argv[1:]
def opt(name, default=None):
    if name not in ARGS: return default
    i = ARGS.index(name); v = ARGS[i + 1]; del ARGS[i:i + 2]; return v
DEV, MODEL, TEXT = opt('-dev', 'none'), opt('-m'), opt('-f')
SRC = os.path.abspath(ARGS[0]) if ARGS else sys.exit('usage: eval-tap.py <llama.cpp checkout, built> [work folder] [-dev Vulkan0] [-m model -f text]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')
WORK = os.path.abspath(ARGS[1]) if len(ARGS) > 1 else tempfile.mkdtemp(prefix='evaltap-')
HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.environ.get('LT_BIN') or os.path.join(SRC, 'build', 'bin')
os.makedirs(WORK, exist_ok=True)
os.environ['LLAMA_GUPPI'] = '0'
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType
if MODEL is None:
    src = open(os.path.join(HERE, 'experts-per-word.py'), encoding='utf-8').read().replace('\r\n', '\n')
    exec(src[src.index('def make_moe'):src.index("MODEL = ")])
    MODEL = os.path.join(WORK, 'moe-k4.gguf')
    if not os.path.exists(MODEL): make_moe(MODEL, used=4)
    CTX = 64
else:
    CTX = 512
if TEXT is None:
    TEXT = os.path.join(WORK, 'text.txt')
    open(TEXT, 'w').write(' '.join(f'word{i % 7} the mill kept {i} lanterns by the river, and every night it counted {i * 3} stars.' for i in range(200)))
fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''), flush=True)
    fails += not ok
exe = os.environ.get('EVAL_TAP_STEP') or os.path.join(WORK, 'eval-tap-step')
if 'EVAL_TAP_STEP' not in os.environ:
    subprocess.run(['c++', '-O2', '-std=c++17', '-I', os.path.join(SRC, 'include'), '-I', os.path.join(SRC, 'ggml', 'include'),
                    os.path.join(HERE, 'eval-tap-step.cpp'), '-L', BIN, '-lllama', '-lggml', '-lggml-base', '-Wl,-rpath,' + BIN, '-o', exe], check=True)
for chunks, step, mib in ((2, CTX, None), (2, CTX // 4, None), (2, CTX, '1')):
    env = {**os.environ, **({'LLAMA_EVAL_TAP_MIB': mib} if mib else {})}
    r = subprocess.run([exe, MODEL, TEXT, DEV, str(chunks), str(CTX), str(step)], capture_output=True, text=True, errors='replace', env=env)
    print('\n'.join('  ' + l for l in r.stdout.splitlines() if l.startswith(('ODDS', 'VALUES'))))
    check(f'step {step}{", 1 MiB of room for copies" if mib else ""}: watching with the tap leaves every word\'s odds as they are, every value copied', r.returncode == 0, r.stderr[-400:])

card = ['-ngl', '0', '-dev', 'none'] if DEV == 'none' else ['-ngl', '99', '-dev', DEV]
def tool(name, how, args):
    env = {**os.environ, 'LLAMA_COLLECT': how}
    r = subprocess.run([os.path.join(BIN, name), '-m', MODEL, '-t', '2', *card, *args], capture_output=True, text=True, errors='replace', env=env)
    return r.returncode, r.stdout + r.stderr
def compare(name, a, b):
    same = open(a, 'rb').read() == open(b, 'rb').read()
    if same or DEV == 'none':
        check(f'{name}: the same bytes both ways', same)
        return
    if a.endswith('.gguf'):
        x, y = ({t.name: np.array(t.data, np.float64).ravel() for t in GGUFReader(p).tensors if not t.name.endswith('.stats')} for p in (a, b))
    else:
        x, y = ({'': np.fromfile(p, np.float32).astype(np.float64)} for p in (a, b))
    gap = max(float(np.linalg.norm(x[k] - y[k]) / (np.linalg.norm(y[k]) + 1e-30)) for k in x) if x.keys() == y.keys() else 9
    check(f'{name}: the same to rounding (largest gap of a tensor {gap:.1e})', gap < 5e-2)
prompts = os.path.join(WORK, 'prompts.txt')
open(prompts, 'w').write('The little shop on the corner sold bread in the morning.\nword1 word2 word3 word4 word5 word6\n')
pos, neg = os.path.join(WORK, 'pos.txt'), os.path.join(WORK, 'neg.txt')
open(pos, 'w').write('The mill is happy and bright today\nword1 word2 word3\n'); open(neg, 'w').write('The mill is sad and dark tonight\nword4 word5 word6\n')
res = {}
for how in ('copy', 'stop'):
    d = os.path.join(WORK, how); os.makedirs(d, exist_ok=True)
    said = 'collecting beside a normal run' if how == 'copy' else 'collecting with stops'
    c, log = tool('llama-imatrix', how, ['-f', TEXT, '-o', os.path.join(d, 'im.gguf'), '-c', str(CTX), '-b', str(CTX), '--chunks', '3'])
    check(f'llama-imatrix, {how}: runs and says how', c == 0 and said in log, log[-400:])
    c, log = tool('llama-act-dump', how, ['--act-prompts', prompts, '--act-out', d, '--act-dtype', 'f32', '--act-tensors', 'stream,experts'])
    if 'no expert input' in log or 'has experts' in log:
        c, log = tool('llama-act-dump', how, ['--act-prompts', prompts, '--act-out', d, '--act-dtype', 'f32'])
    check(f'llama-act-dump, {how}: runs and says how', c == 0 and said in log, log[-400:])
    c, log = tool('llama-cvector-generator', how, ['--positive-file', pos, '--negative-file', neg, '-o', os.path.join(d, 'cv.gguf'), '--method', 'mean'])
    check(f'llama-cvector-generator, {how}: runs and says how', c == 0 and said in log, log[-400:])
a, b = os.path.join(WORK, 'copy'), os.path.join(WORK, 'stop')
if fails == 0:
    compare('imatrix', os.path.join(a, 'im.gguf'), os.path.join(b, 'im.gguf'))
    compare('control vector', os.path.join(a, 'cv.gguf'), os.path.join(b, 'cv.gguf'))
    n = 0
    for root, _, files in os.walk(a):
        for f in files:
            p = os.path.join(root, f); q = os.path.join(b, os.path.relpath(p, a))
            if f.startswith('layer-') or (DEV == 'none' and f.startswith('expert-')):
                n += 1
                if open(p, 'rb').read() != open(q, 'rb').read(): compare('act-dump ' + os.path.relpath(p, a), p, q)
    check(f'act-dump: {n} files compared', n > 0)
print('ALL PASS' if fails == 0 else f'{fails} FAILED')
sys.exit(1 if fails else 0)
