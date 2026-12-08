#!/usr/bin/env python3
# Lamplight 0291/0304: a WickBook copy of a GGUF for speed profiles only. Every linear weight of the blocks (attention,
# DeltaNet and MLP projections whose input width is a multiple of 128) is replaced by WickBook v1 parts with random
# books and random indices of the asked width; every other tensor and key is copied as it is. The copy writes nonsense,
# but it has exactly the shapes, sizes and kernels of a real WickBook brain (the Models project's files are private),
# so it times the engine next to the stock file it came from on the same card.
#   python3 -I wb-fake.py <src.gguf> <dst.gguf> [d4b8|d4b12|d2b12|...][s] [gguf-py folder]
# A trailing s (d4b8s) shares signs as the Models project's shared-sign files do: in each block q/k/v/qkv/attn_gate keep
# byte-identical copies of one sign vector a width, ffn gate/up of another.
import os, sys
src, dst = sys.argv[1], sys.argv[2]
shape = sys.argv[3] if len(sys.argv) > 3 else 'd4b8'
sys.path.insert(0, sys.argv[4] if len(sys.argv) > 4 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'gguf-py'))
import numpy as np
import gguf

SHARE = shape.endswith('s')
DIM, BITS = int(shape[1]), int(shape.rstrip('s').split('b')[1])
assert (DIM, BITS) in ((4, 8), (4, 12), (2, 12)) or (DIM == 4 and 6 <= BITS <= 12) or (DIM == 2 and 7 <= BITS <= 12), shape
LINEARS = {'attn_q', 'attn_k', 'attn_v', 'attn_output', 'attn_qkv', 'attn_gate', 'ffn_up', 'ffn_gate', 'ffn_down',
           'ssm_out', 'ssm_alpha', 'ssm_beta', 'ssm_in'}

r = gguf.GGUFReader(src)
arch = r.fields['general.architecture'].contents()
w = gguf.GGUFWriter(dst, arch)
for f in r.fields.values():
    if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith('GGUF.'):
        continue
    t = f.types[0]
    w.add_key_value(f.name, f.contents(), t, sub_type=f.types[-1] if t == gguf.GGUFValueType.ARRAY else None)
w.add_uint32('wickbook.version', 1)

coded, plan = 0, []
for t in r.tensors:
    parts = t.name.split('.')
    K = int(t.shape[0]); N = int(t.shape[1]) if len(t.shape) > 1 else 1
    if (len(parts) == 4 and parts[0] == 'blk' and parts[2] in LINEARS and parts[3] == 'weight' and len(t.shape) == 2
            and K % 128 == 0):
        stem = t.name[:-len('.weight')]
        tiles = (N + 127) // 128
        rowbytes = K // DIM * BITS // 8
        idx_bytes = N * rowbytes
        w.add_array(f'wickbook.shape.{stem}', [K, N])
        w.add_array(f'wickbook.books.{stem}', [DIM, BITS, 0])
        desc = []
        for i in range(tiles):
            desc += [0, i * 128 * rowbytes]
        w.add_array(f'wickbook.desc.{stem}', desc)
        for suf, dt, n in (('wb_idx', np.int8, idx_bytes), ('wb_book', np.int8, (1 << BITS) * DIM),
                           ('wb_book_scale', np.float32, 1), ('wb_row_scale', np.float16, N), ('wb_sign', np.int8, K)):
            w.add_tensor_info(f'{stem}.{suf}', (n,), np.dtype(dt), n * np.dtype(dt).itemsize,
                              {np.int8: gguf.GGMLQuantizationType.I8, np.float32: gguf.GGMLQuantizationType.F32,
                               np.float16: gguf.GGMLQuantizationType.F16}[dt])
            plan.append(('new', stem, suf, dt, n, K, N))
        coded += 1
    else:
        w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
        plan.append(('copy', t))

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_ti_data_to_file()
rng = np.random.default_rng(1)
shared = {}
for p in plan:
    if p[0] == 'copy':
        w.write_tensor_data(p[1].data, tensor_endianess=r.endianess)
        continue
    _, stem, suf, dt, n, K, N = p
    if suf == 'wb_idx':
        a = rng.integers(-128, 128, size=n, dtype=np.int8)
    elif suf == 'wb_book':
        a = rng.integers(-127, 128, size=n, dtype=np.int8)
    elif suf == 'wb_book_scale':
        a = np.array([1.0 / 127.0], np.float32)
    elif suf == 'wb_row_scale':
        a = (rng.uniform(0.5, 1.5, size=n) / np.sqrt(K) / 64.0).astype(np.float16)
    else:
        a = np.where(rng.integers(0, 2, size=n) == 1, 1, -1).astype(np.int8)
        part = stem.split('.')[2]
        grp = {'attn_q': 'a', 'attn_k': 'a', 'attn_v': 'a', 'attn_qkv': 'a', 'attn_gate': 'a', 'ffn_gate': 'f', 'ffn_up': 'f'}.get(part)
        if SHARE and grp:
            a = shared.setdefault((stem.split('.')[1], grp, n), a)
    w.write_tensor_data(a)
w.close()
print(f'wb-fake: {coded} linears coded as {shape} in {dst}')
