#!/usr/bin/env python3
# Lamplight 0172 test: experts split into a busy and a rare part (lamplight/split-experts.py, LAMPLIGHT_EXPERT_SPLIT=1)
# on a tiny made-up mixture-of-experts brain (16 experts, 2 per word, 4 layers, random weights; see experts-per-word.py).
#   python3 lamplight/tests/expert-split.py <llama.cpp checkout with the patches, built> [work folder]
# Needs llama-completion and llama-quantize in <checkout>/build/bin, numpy and the checkout's gguf-py. Checks: the split
# brain writes the same words as the whole one (F32, and Q8_0 with both parts Q8_0); it is refused without the key; the
# parts can take different types (busy Q8_0, rare Q4_0) and still load and write; a layer left out of the plan stays
# whole; the imatrix rows follow their experts.
import json, os, subprocess, sys, tempfile
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: expert-split.py <llama.cpp checkout, built> [work folder]')
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='expert-split-')
HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(SRC, 'build', 'bin')
SPLIT = os.path.join(HERE, '..', 'split-experts.py')
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType, GGMLQuantizationType
src = open(os.path.join(HERE, 'experts-per-word.py'), encoding='utf-8').read().replace('\r\n', '\n')
exec(src[src.index('def make_moe'):src.index("MODEL = ")])
os.makedirs(WORK, exist_ok=True)
fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''))
    fails += not ok
ON = {'LAMPLIGHT_EXPERT_SPLIT': '1'}
def env(extra):
    e = {k: v for k, v in os.environ.items() if k != 'LAMPLIGHT_EXPERT_SPLIT'}
    e.update(extra); return e
def write(model, extra=None):
    r = subprocess.run([os.path.join(BIN, 'llama-completion'), '-m', model, '-p', 'The quick brown fox jumps over the lazy dog because',
                        '-n', '48', '-c', '512', '-no-cnv', '--temp', '0', '-t', '2', '--no-warmup', '-lv', '4'],
                       capture_output=True, text=True, errors='replace', env=env(extra or {}), timeout=300)
    return r.returncode, r.stdout, r.stderr
def quantize(src_, dst, ftype, extra_args=(), extra_env=None):
    r = subprocess.run([os.path.join(BIN, 'llama-quantize'), *extra_args, src_, dst, ftype], capture_output=True, text=True,
                       errors='replace', env=env(extra_env or {}), timeout=300)
    return r.returncode, r.stdout + r.stderr
def types(path):
    return {t.name: t.tensor_type for t in GGUFReader(path).tensors}

whole = os.path.join(WORK, 'moe.gguf'); make_moe(whole)
plan = {'busy': {'0': [3, 7, 1], '1': [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15], '3': [15]}}  # layer 2 left whole
plan_path = os.path.join(WORK, 'split.json'); json.dump(plan, open(plan_path, 'w'))
split = os.path.join(WORK, 'moe-split.gguf')
r = subprocess.run([sys.executable, SPLIT, '--plan', plan_path, '--in', whole, '--out', split], capture_output=True, text=True)
check('split-experts.py writes the split brain', r.returncode == 0 and os.path.exists(split), r.stderr[-400:])

R = GGUFReader(split)
T = {t.name: t for t in R.tensors}
check('the file says lamplight.expert_split = 1', 'lamplight.expert_split' in R.fields and int(R.fields['lamplight.expert_split'].contents()) == 1)
check('layer 0: 3 busy + zero, 13 rare + zero', T['blk.0.ffn_up_exps.weight'].data.shape[0] == 4 and T['blk.0.ffn_up_exps_rare.weight'].data.shape[0] == 14)
check('layer 2 left whole (no rare part, no table)', 'blk.2.ffn_up_exps_rare.weight' not in T and 'blk.2.ffn_exps_split.weight' not in T
      and T['blk.2.ffn_up_exps.weight'].data.shape[0] == 16)
W = {t.name: t for t in GGUFReader(whole).tensors}
tab = np.array(T['blk.0.ffn_exps_split.weight'].data)
ok = True
for e in range(16):
    b, rr = int(tab[0, e]), int(tab[1, e])
    if e in plan['busy']['0']:
        ok &= rr == 13 and np.array_equal(T['blk.0.ffn_down_exps.weight'].data[b], W['blk.0.ffn_down_exps.weight'].data[e])
    else:
        ok &= b == 3 and np.array_equal(T['blk.0.ffn_down_exps_rare.weight'].data[rr], W['blk.0.ffn_down_exps.weight'].data[e])
check('the table points each expert at its own weights, and the other part at its zero expert', ok)
check('the zero experts are zero', not np.any(T['blk.0.ffn_gate_exps.weight'].data[3]) and not np.any(T['blk.0.ffn_gate_exps_rare.weight'].data[13]))

code0, base, err0 = write(whole)
check('the whole brain writes', code0 == 0 and len(base) > 20, err0[-300:])
code, out, err = write(split)
check('the split brain is refused without LAMPLIGHT_EXPERT_SPLIT=1', code != 0 and 'LAMPLIGHT_EXPERT_SPLIT=1' in err, err[-300:])
code, out, err = write(split, ON)
check('with the key it says how many layers are split', '3 layers have busy and rare expert tensors' in err, err[-400:])
check('the split brain writes the same words (F32)', code == 0 and out == base, f'{out[-120:]!r} vs {base[-120:]!r}')

q_whole = os.path.join(WORK, 'moe-q8.gguf'); q_split = os.path.join(WORK, 'moe-split-q8.gguf')
c1, log1 = quantize(whole, q_whole, 'Q8_0')
c2, log2 = quantize(split, q_split, 'Q8_0', extra_env=ON)
check('both quantize to Q8_0', c1 == 0 and c2 == 0, (log1 + log2)[-400:])
if c1 == 0 and c2 == 0:
    a = write(q_whole); b = write(q_split, ON)
    check('Q8_0: the split brain writes the same words', a[0] == 0 and b[0] == 0 and a[1] == b[1], f'{b[1][-120:]!r} vs {a[1][-120:]!r}')

mixed = os.path.join(WORK, 'moe-split-mixed.gguf')
c, log = quantize(split, mixed, 'Q8_0', ('--tensor-type', 'ffn_up_exps_rare=q4_0', '--tensor-type', 'ffn_gate_exps_rare=q4_0',
                                          '--tensor-type', 'ffn_down_exps_rare=q4_0'), ON)
check('the parts quantize to different types', c == 0, log[-400:])
if c == 0:
    ty = types(mixed)
    check('busy Q8_0, rare Q4_0', ty['blk.0.ffn_up_exps.weight'] == GGMLQuantizationType.Q8_0 and ty['blk.0.ffn_up_exps_rare.weight'] == GGMLQuantizationType.Q4_0
          and ty['blk.0.ffn_exps_split.weight'] == GGMLQuantizationType.F32, str({k: v.name for k, v in ty.items() if 'blk.0.ffn' in k}))
    code, out, err = write(mixed, ON)
    check('the mixed brain loads and writes', code == 0 and len(out) > 20, err[-300:])

# a GGUF imatrix in llama-imatrix's layout: <name>.in_sum2 [ne0, n_mat], <name>.counts [1, n_mat], <name>.stats [12]
im = os.path.join(WORK, 'im.gguf'); im_out = os.path.join(WORK, 'im-split.gguf')
w = GGUFWriter(im, 'qwen3moe'); w.add_string('general.type', 'imatrix'); w.add_array('imatrix.datasets', ['x'])
w.add_uint32('imatrix.chunk_count', 1); w.add_uint32('imatrix.chunk_size', 512)
for il in range(4):
    for part, ne0 in (('ffn_gate_exps', 64), ('ffn_up_exps', 64), ('ffn_down_exps', 32)):
        n = f'blk.{il}.{part}.weight'
        w.add_tensor(n + '.in_sum2', (np.arange(16, dtype=np.float32)[:, None] + 1) * np.ones((16, ne0), np.float32))
        w.add_tensor(n + '.counts', np.arange(16, dtype=np.float32)[:, None] + 100)
        w.add_tensor(n + '.stats', np.zeros(12, np.float32))
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
split2 = os.path.join(WORK, 'moe-split2.gguf')
r = subprocess.run([sys.executable, SPLIT, '--plan', plan_path, '--in', whole, '--out', split2, '--imatrix', im, '--imatrix-out', im_out], capture_output=True, text=True)
check('the imatrix splits with the brain', r.returncode == 0, r.stderr[-400:])
if r.returncode == 0:
    I = {t.name: np.array(t.data) for t in GGUFReader(im_out).tensors}
    b = I['blk.0.ffn_up_exps.weight.in_sum2']; rr = I['blk.0.ffn_up_exps_rare.weight.in_sum2']
    c = I['blk.0.ffn_up_exps_rare.weight.counts']
    rare0 = [e for e in range(16) if e not in plan['busy']['0']]
    check('imatrix rows follow their experts, the zero experts count 0',
          b.shape == (4, 64) and rr.shape == (14, 64) and [int(x) for x in b[:3, 0]] == [4, 8, 2] and int(rr[0, 0]) == rare0[0] + 1
          and int(c[13, 0]) == 0 and int(c[0, 0]) == rare0[0] + 100 and 'blk.0.ffn_up_exps_rare.weight.stats' in I
          and 'blk.2.ffn_up_exps_rare.weight.in_sum2' not in I, f'{b[:3, 0]} {rr[:2, 0]} {c[:, 0]}')
    q_im = os.path.join(WORK, 'moe-split-im.gguf')
    c, log = quantize(split, q_im, 'Q4_K', ('--imatrix', im_out), ON)
    check('llama-quantize takes the split imatrix (no size mismatch)', c == 0 and 'is different from tensor size' not in log, log[-400:])

print('ALL PASS' if fails == 0 else f'{fails} FAILED')
sys.exit(1 if fails else 0)
