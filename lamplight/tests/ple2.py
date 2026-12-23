#!/usr/bin/env python3
# Lamplight 0331 test: a second hash head (ple2) into rows of a qwen4exp brain's word-pair table (Models handoff, model 1b).
#  - a gate of zeros gives exactly the words of a copy of the brain whose ple2 rows are zeros and that has no ple2 at all
#    (head-1 lookups that land on a ple2 row read zeros), memory map and table window
#  - a nonzero gate changes the words, the same with the table window on
#  - a token mask of zeros (no n-gram fully covered) gives the gate-0 words even with a loud gate
#  - ple2.ngram_size left out = 3; a size of 2 hashes other n-grams (other words)
#  - a slot pointing past the table stops the load
#  - Lamplight 0334: with its own table (ple2_table, F32 or Q8_0) the slots index it, there is no ple2_rows and the first
#    head hides nothing: gate 0 = the brain without ple2 exactly (map and window); a loud gate changes the words; a Q8_0
#    table gives the words of an F32 table holding the same values
#  - Lamplight 0333: ple2.layers lists every layer the head adds at (own proj and gate each, rows looked up once): gate 0
#    everywhere = the zeroed copy; a zero gate on an extra layer changes nothing; a loud gate there does; a layer that
#    is not the PLE layer works alone; a layer past the last (MTP side) stops the load
#   python3 lamplight/tests/ple2.py <llama.cpp checkout with the patches, built with LLAMA_BUILD_TESTS=ON> [work folder]
import os, shutil, subprocess, sys, tempfile
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: ple2.py <llama.cpp checkout, built> [work folder]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='ple2-')
BIN = os.path.join(SRC, 'build', 'bin')
os.makedirs(WORK, exist_ok=True)
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
import gguf
from gguf import GGUFReader, GGUFWriter

brain = os.path.join(WORK, 'qwen4exp-moe.gguf')
if not os.path.exists(brain):
    subprocess.check_call([os.path.join(BIN, 'test-llama-archs'), '-a', 'qwen4exp', '-o', WORK], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    setmeta = os.path.join(SRC, 'gguf-py', 'gguf', 'scripts', 'gguf_set_metadata.py')
    env = {**os.environ, 'PYTHONPATH': os.path.join(SRC, 'gguf-py')}
    for k, v in (('qwen4exp.attention.indexer.top_k', '64'), ('qwen4exp.context_length', '8192')):
        subprocess.check_call([sys.executable, setmeta, '--force', brain, k, v], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
prompt = os.path.join(WORK, 'prompt.txt')
with open(prompt, 'w') as f:
    f.write(' '.join(f'word{i}' for i in range(300)))

R = GGUFReader(brain)
ARCH = 'qwen4exp'
def kv(name):
    return R.fields[f'{ARCH}.{name}'].contents()
TABLE = next(t for t in R.tensors if t.name == 'per_layer_token_embd.weight')
HEAD_DIM, N = int(TABLE.shape[0]), int(TABLE.shape[1])
N_EMBD = int(kv('embedding_length'))
N_VOCAB = int(kv('vocab_size'))
PLE_LAYER = int(kv('ple.layers')[0])
print(f'table: {N} rows of {HEAD_DIM}, n_embd {N_EMBD}, vocab {N_VOCAB}, PLE layer {PLE_LAYER}')

SLOTS = [32, 32]
ROWS = None  # rows the second head owns: the busiest rows of this prompt (below), so hiding them from head 1 shows
rng = np.random.default_rng(11)
PROJ = (rng.standard_normal((N_EMBD, HEAD_DIM * len(SLOTS))) * 0.5).astype(np.float32)  # numpy [out, in] = ggml {in, out}

def build(name, gate=0.0, mask=None, ngram=None, rows=None, ple2=True, zero_rows=False, table_scale=40.0, layers=None, own=None, own_q8=False):
    # layers: {layer: gate} writes qwen4exp.ple2.layers; None leaves the key out (= the PLE layer, with gate)
    # a copy of the brain (table made 40 times louder, as in table-keep.py, so the table can change words), with or
    # without the ple2 keys and tensors
    rows = ROWS if rows is None else rows
    out = os.path.join(WORK, name)
    w = GGUFWriter(out, ARCH)
    for f in R.fields.values():
        if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith('GGUF.'):
            continue
        vt = f.types[0]
        if vt == gguf.GGUFValueType.ARRAY and len(f.data) == 0:
            continue  # the writer refuses empty arrays (the tiny brain has two, unused)
        st = f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
        w.add_key_value(f.name, f.contents(), vt, sub_type=st)
    tensors = []
    for t in R.tensors:
        d = np.array(t.data)
        if t.name == 'per_layer_token_embd.weight':
            d = (d * table_scale).astype(np.float32)
            if zero_rows:
                d = d.copy(); d[ROWS] = 0
        tensors.append((t.name, d, t.tensor_type))
    if ple2:
        w.add_uint32(f'{ARCH}.ple2.n_heads', len(SLOTS))
        m = ngram or 3
        if ngram is not None:
            w.add_uint32(f'{ARCH}.ple2.ngram_size', ngram)
        u64 = gguf.GGUFValueType.UINT64
        w.add_key_value(f'{ARCH}.ple2.layer_multipliers', list((7, 11, 13)[:m]), gguf.GGUFValueType.ARRAY, sub_type=u64)
        w.add_key_value(f'{ARCH}.ple2.head_slots', list(SLOTS), gguf.GGUFValueType.ARRAY, sub_type=u64)
        if own is None:
            tensors.append(('ple2_rows.weight', np.asarray(rows, dtype=np.int32), gguf.GGMLQuantizationType.I32))
        elif own_q8:
            q = gguf.quants.quantize(own.astype(np.float32), gguf.GGMLQuantizationType.Q8_0)
            tensors.append(('ple2_table.weight', q, gguf.GGMLQuantizationType.Q8_0))
        else:
            tensors.append(('ple2_table.weight', own.astype(np.float32), gguf.GGMLQuantizationType.F32))
        mk = np.ones(N_VOCAB, dtype=np.int8) if mask is None else np.asarray(mask, dtype=np.int8)
        tensors.append(('ple2_token_mask.weight', mk, gguf.GGMLQuantizationType.I8))
        if layers is not None:
            w.add_key_value(f'{ARCH}.ple2.layers', sorted(layers), gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.UINT32)
        for il, g in sorted((layers if layers is not None else {PLE_LAYER: gate}).items()):
            tensors.append((f'blk.{il}.ple2_proj.weight', PROJ, gguf.GGMLQuantizationType.F32))
            tensors.append((f'blk.{il}.ple2_gate.weight', np.full(N_EMBD, g, dtype=np.float32), gguf.GGMLQuantizationType.F32))
    for n, d, tt in tensors:
        w.add_tensor_info(n, d.shape, d.dtype, d.nbytes, tt)  # a Q8_0 table goes as its bytes; the writer works out the shape
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file()
    for n, d, tt in tensors:
        w.write_tensor_data(d)
    w.close()
    return out

fails = 0
def run(model, env=None):
    e = {k: v for k, v in os.environ.items() if not k.startswith('LLAMA_TABLE_')}
    r = subprocess.run([os.path.join(BIN, 'llama-completion'), '-m', model, '-f', prompt, '-n', '32', '-c', '2048', '-fa', 'on',
                        '-no-cnv', '--temp', '0', '-t', '2', '--lazy-mode', 'on', '-lv', '4'],
                       capture_output=True, text=True, env={**e, **(env or {})}, timeout=300)
    return r.returncode, r.stdout, r.stderr
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''))
    fails += not ok
WIN = {'LLAMA_TABLE_DIRECT': '1', 'LLAMA_TABLE_DIRECT_MIB': '0.04'}

loud = build('loud.gguf', ple2=False)
cnt = os.path.join(WORK, 'count.u32')
c, base, _ = run(loud, {'LLAMA_TABLE_COUNT': cnt})
check('the loud brain answers', c == 0 and len(base) > 0)
counts = np.fromfile(cnt, dtype='<u4')
ROWS = np.array(sorted(np.argsort(-counts.astype(np.int64), kind='stable')[:sum(SLOTS)]), dtype=np.int32)
c, zout, _ = run(build('zero-rows.gguf', ple2=False, zero_rows=True))
check('zeroing the ple2 rows changes the words (so the test can tell)', c == 0 and zout != base)

g0 = build('gate0.gguf', gate=0.0)
for dname, d in (('map', None), ('window', WIN)):
    c, out, err = run(g0, d)
    check(f'gate 0 = the copy with those rows zeroed and no ple2 ({dname})', c == 0 and out == zout,
          f'exit {c}: {err[-300:]}' if c else 'different words')
check('the load says the second head is on', 'second hash head' in err, err[-400:])

gl = build('gate-loud.gguf', gate=4.0)
c, lout, _ = run(gl)
check('a nonzero gate changes the words', c == 0 and lout != zout)
c, lwout, _ = run(gl, WIN)
check('a nonzero gate, table window on, same words as the memory map', c == 0 and lwout == lout)

c, out, _ = run(build('mask0.gguf', gate=4.0, mask=np.zeros(N_VOCAB)))
check('a token mask of zeros adds nothing (gate-0 words)', c == 0 and out == zout)
# EOS (id 0, what a cut or missing token reads as) left out: the first tokens' windows are never covered, the rest are
mk = np.ones(N_VOCAB); mk[int(kv('ple.eos_token_id'))] = 0
c, out, _ = run(build('mask-noeos.gguf', gate=4.0, mask=mk))
check('a mask without EOS still adds once a window is all real tokens', c == 0 and out != zout)

c3, out3, _ = run(build('ngram3.gguf', gate=4.0, ngram=3))
check('ple2.ngram_size left out = 3', c3 == 0 and out3 == lout)
c2, out2, _ = run(build('ngram2.gguf', gate=4.0, ngram=2))
check('ple2.ngram_size 2 hashes other n-grams', c2 == 0 and out2 != lout)

bad = ROWS.copy(); bad[3] = N
c, _, err = run(build('bad-row.gguf', rows=bad))
check('a slot pointing past the table stops the load', c != 0 and 'ple2' in err.lower(), err[-300:])

# the tiny brain's words barely react to a late add, so read the stream (llama-act-dump, f32) after each layer instead
def stream(model, il):
    d = model + '.act'
    os.makedirs(d, exist_ok=True)
    subprocess.run([os.path.join(BIN, 'llama-act-dump'), '-m', model, '--act-prompts', prompt, '--act-out', d, '--act-dtype', 'f32',
                    '--act-layers', str(il), '-t', '2'], capture_output=True, timeout=300)
    p = os.path.join(d, f'layer-{il}.f32')
    return np.fromfile(p, dtype=np.float32) if os.path.exists(p) else None
# Lamplight 0334: the head's own table
OWN = (rng.standard_normal((sum(SLOTS), HEAD_DIM)) * 2.0).astype(np.float32)
for dname, d in (('map', None), ('window', WIN)):
    c, out, err = run(build('own-gate0.gguf', own=OWN), d)
    check(f'own table, gate 0 = the brain without ple2, exactly ({dname})', c == 0 and out == base, err[-300:] if c else 'different words')
check('own table: the load says so', 'own table' in err, err[-300:])
c, own_loud, err = run(build('own-loud.gguf', gate=4.0, own=OWN))
check('own table: a loud gate changes the words', c == 0 and own_loud != base, err[-300:])
c, out, _ = run(build('own-loud.gguf', gate=4.0, own=OWN), WIN)
check('own table: loud gate, table window on, same words', c == 0 and out == own_loud)
sa, sb = stream(build('own-a.gguf', gate=4.0, own=OWN), PLE_LAYER), stream(build('own-b.gguf', gate=4.0, own=-OWN), PLE_LAYER)
check('own table: the add reads the own table (its values move the stream)', sa is not None and sb is not None and not np.array_equal(sa, sb))
q8 = gguf.quants.quantize(OWN, gguf.GGMLQuantizationType.Q8_0)
deq = gguf.quants.dequantize(q8, gguf.GGMLQuantizationType.Q8_0).reshape(OWN.shape).astype(np.float32)
c1, out_q8, err = run(build('own-q8.gguf', gate=4.0, own=OWN, own_q8=True))
c2, out_deq, _ = run(build('own-deq.gguf', gate=4.0, own=deq))
check('own table: Q8_0 = an F32 table of the same values', c1 == 0 and c2 == 0 and out_q8 == out_deq and out_q8 != base, err[-300:] if c1 else '')

# Lamplight 0333: several layers
N_LAYER = int(kv('block_count')) - int(R.fields[f'{ARCH}.nextn_predict_layers'].contents() if f'{ARCH}.nextn_predict_layers' in R.fields else 0)
other = 1 if PLE_LAYER == 0 else 0
c, out, err = run(build('l2-zero.gguf', layers={PLE_LAYER: 0.0, other: 0.0}))
check('ple2.layers: gate 0 on every listed layer = the zeroed copy', c == 0 and out == zout, err[-300:] if c else 'different words')
c, out, _ = run(build('l2-extra0.gguf', layers={PLE_LAYER: 4.0, other: 0.0}))
check('ple2.layers: a zero gate on an extra layer changes nothing', c == 0 and out == lout)
m0, m1 = build('l2-extra0.gguf', layers={PLE_LAYER: 4.0, other: 0.0}), build('l2-extra.gguf', layers={PLE_LAYER: 4.0, other: 4.0})
lo, hi = sorted((PLE_LAYER, other))
a0, a1, b0, b1 = stream(m0, lo), stream(m1, lo), stream(m0, hi), stream(m1, hi)
ok = all(x is not None for x in (a0, a1, b0, b1))
check('ple2.layers: a loud gate on the extra layer moves its stream, not the one before it',
      ok and (np.array_equal(a0, a1) if other == hi else True) and not np.array_equal(b0 if other == hi else a0, b1 if other == hi else a1))
c, out, err = run(build('l2-only.gguf', layers={other: 4.0}))
check('ple2.layers: a layer that is not the PLE layer works alone', c == 0 and out != zout, err[-300:])
c, outw, _ = run(build('l2-only.gguf', layers={other: 4.0}), WIN)
check('ple2.layers: the same with the table window', c == 0 and outw == out)
c, _, err = run(build('l2-mtp.gguf', layers={PLE_LAYER: 0.0, N_LAYER: 0.0}))
check('ple2.layers: a layer past the last (MTP side) stops the load', c != 0 and 'ple2 layer' in err, err[-300:])

print('ALL PASS' if fails == 0 else f'{fails} FAILED')
sys.exit(1 if fails else 0)
