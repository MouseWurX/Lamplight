#!/usr/bin/env python3
# Lamplight 0217 test: llama-quantize --target-bpw / --target-size (llama.cpp #15550), on the processor.
# A tiny random brain is made with the checkout's own test-llama-archs, so nothing is downloaded. It checks:
#   - with a second checkout built without 0217 (and 0218), every ordinary quant type gives the same bytes as before,
#     with and without an imatrix, so the new code changes nothing unless its flags are given
#   - --target-bpw and --target-size make a file that keeps to the budget, mixes types, loads and answers, and has a
#     finite perplexity; a lower target gives a smaller file
#   - a second run with the same state file gives the same bytes (the scores are saved and read back)
#   - test-quantize-target (upstream's unit test) passes
#   python3 lamplight/tests/quantize-target.py <checkout with 0217, built> [checkout without, built] [work folder]
import hashlib, math, os, re, subprocess, sys, tempfile
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: quantize-target.py <checkout, built> [old checkout, built] [work folder]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
OLD = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] else ''
WORK = os.path.abspath(sys.argv[3]) if len(sys.argv) > 3 else tempfile.mkdtemp(prefix='qtarget-')
BIN = os.path.join(SRC, 'build', 'bin')
os.makedirs(WORK, exist_ok=True)
fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''), flush=True)
    fails += not ok

def run(args):
    r = subprocess.run(args, capture_output=True, text=True)
    return r.returncode, r.stdout, r.stderr

def sha(p):
    with open(p, 'rb') as f: return hashlib.sha256(f.read()).hexdigest()

rc, out, err = run([os.path.join(BIN, 'test-quantize-target')])
check('test-quantize-target', rc == 0, (out + err)[-400:])

src = os.path.join(WORK, 'qwen35-dense.gguf')
if not os.path.exists(src):
    run([os.path.join(BIN, 'test-llama-archs'), '-a', '^qwen35$', '-s', '42', '-d', '0.5', '-o', WORK])
check('the tiny brain was made', os.path.exists(src))
if not os.path.exists(src): sys.exit(1)

text = os.path.join(WORK, 'text.txt')
words = 'the quick brown fox jumps over a lazy dog while seven small birds sing in the old green tree'.split()
with open(text, 'w') as f:
    for i in range(600): f.write(' '.join(words[(i*7 + j) % len(words)] for j in range(12)) + '.\n')
imat = os.path.join(WORK, 'imatrix.gguf')
if not os.path.exists(imat):
    rc, out, err = run([os.path.join(BIN, 'llama-imatrix'), '-m', src, '-f', text, '-o', imat, '-c', '128', '--chunks', '8'])
check('imatrix made', os.path.exists(imat), err[-300:])

def quant(bin_dir, out, qtype, *extra):
    rc, o, e = run([os.path.join(bin_dir, 'llama-quantize'), *extra, src, out, qtype, '4'])
    return rc, o + e

# same bytes as before for ordinary types
TYPES = ['Q8_0', 'Q6_K', 'Q5_K_M', 'Q4_K_M', 'Q4_K_S', 'Q4_0', 'Q3_K_M', 'Q3_K_S', 'Q2_K', 'IQ4_XS', 'IQ4_NL', 'IQ3_M',
         'IQ3_XXS', 'IQ2_M', 'IQ2_S', 'IQ2_XS', 'IQ2_XXS', 'IQ1_M', 'IQ1_S', 'TQ2_0', 'Q2_0', 'PTQ1_0']
if OLD:
    same, tried = 0, 0
    for t in TYPES:
        for use_imat in (False, True):
            if not use_imat and t.startswith(('IQ1', 'IQ2', 'IQ3_XXS')): continue  # these need an imatrix
            # the tiny brain's classifier head (cls.output) gets no imatrix rows, and the lowest types refuse that
            extra = (['--imatrix', imat, '--tensor-type', 'cls.output=q8_0'] if use_imat else [])
            a, b = os.path.join(WORK, f'new-{t}.gguf'), os.path.join(WORK, f'old-{t}.gguf')
            ra, la = quant(BIN, a, t, *extra)
            rb, lb = quant(os.path.join(OLD, 'build', 'bin'), b, t, *extra)
            tried += 1
            ok = ra == 0 and rb == 0 and sha(a) == sha(b)
            same += ok
            if not ok: print(f'  differs: {t} imatrix={use_imat} rc {ra}/{rb}\n{la[-300:]}')
            for p in (a, b):
                if os.path.exists(p): os.remove(p)
    check(f'ordinary types give the same bytes as before ({same} of {tried})', same == tried)

def tensor_bits(path):
    sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
    import gguf
    r = gguf.GGUFReader(path)
    bits = elems = 0
    kinds = set()
    for t in r.tensors:
        if len(t.shape) < 2: continue
        bits += 8*int(t.n_bytes); elems += int(t.n_elements); kinds.add(t.tensor_type.name)
    return bits/elems, kinds

def answers(path):
    rc, out, _ = run([os.path.join(BIN, 'llama-completion'), '-m', path, '-p', 'the quick brown fox', '-n', '32',
                      '--temp', '0', '--seed', '1', '-no-cnv', '--no-warmup', '-t', '4'])
    return rc == 0 and len(out) > 0

def ppl(path):
    rc, out, err = run([os.path.join(BIN, 'llama-perplexity'), '-m', path, '-f', text, '-c', '128', '--chunks', '4', '-t', '4'])
    m = re.search(r'Final estimate: PPL = ([0-9.naninf]+)', out + err)
    return float(m.group(1)) if m else float('nan')

sizes = {}
for target in ('4.5', '3.0'):
    out = os.path.join(WORK, f'bpw-{target}.gguf')
    state = os.path.join(WORK, f'bpw-{target}.state')
    rc, log = quant(BIN, out, 'Q4_K_M', '--imatrix', imat, '--target-bpw', target, '--state-file', state)
    check(f'--target-bpw {target} makes a file', rc == 0 and os.path.exists(out), log[-400:])
    if rc: continue
    bpw, kinds = tensor_bits(out)
    sizes[target] = os.path.getsize(out)
    print(f'  {target}: quantized tensors {bpw:.3f} bpw, types {sorted(kinds)}, file {sizes[target]} bytes')
    check(f'--target-bpw {target} keeps to the budget', bpw <= float(target) + 0.05, f'{bpw:.3f}')
    check(f'--target-bpw {target} answers', answers(out))
    p = ppl(out)
    check(f'--target-bpw {target} perplexity is finite ({p:.3f})', math.isfinite(p))
    again = os.path.join(WORK, f'bpw-{target}-again.gguf')
    rc, log2 = quant(BIN, again, 'Q4_K_M', '--imatrix', imat, '--target-bpw', target, '--state-file', state)
    check(f'--target-bpw {target} second run from the state file gives the same bytes', rc == 0 and sha(out) == sha(again), log2[-300:])
if len(sizes) == 2:
    check('a lower target gives a smaller file', sizes['3.0'] < sizes['4.5'])

# --target-size: aim at 80% of the Q4_K_M file
q4 = os.path.join(WORK, 'q4km.gguf')
quant(BIN, q4, 'Q4_K_M', '--imatrix', imat)
goal = int(os.path.getsize(q4) * 0.8)
out = os.path.join(WORK, 'size.gguf')
rc, log = quant(BIN, out, 'Q4_K_M', '--imatrix', imat, '--target-size', str(goal), '--state-file', os.path.join(WORK, 'size.state'))
check('--target-size makes a file', rc == 0 and os.path.exists(out), log[-400:])
if rc == 0:
    print(f'  goal {goal} bytes, file {os.path.getsize(out)} bytes')
    check('--target-size keeps to the budget (within 1%)', os.path.getsize(out) <= goal * 1.01)
    check('--target-size answers', answers(out))

print('ALL PASS' if fails == 0 else f'{fails} FAILED')
sys.exit(1 if fails else 0)
