#!/usr/bin/env python3
"""Lamplight 0659 check: a GGUF made by lamplight/tools/edge0-to-gguf.py holds the experts of Qwen3.8-Flash-Next, squeezed.
Edge0's experts come from that model's, so an expert multiplied out (gate * down-pair, up * down-pair, up-pair * down) must
point the same way as the original one (cosine about 0.75 to 0.9), and the same expert through another pair must not (about 0).
A wrong scale, pair, row order or block layout shows here. The guessing head's experts are full width: about 0.9.

usage: edge0-pack.py <converted.gguf> [layer:expert ...]     (default 0:0 20:77 47:511 and the head's first expert)
Reads only the originals' few MB from Hugging Face (Qwen/Qwen3.8-Flash-Next, bf16). Needs numpy.
"""
import importlib.util
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('edge0', os.path.join(HERE, '..', 'tools', 'edge0-to-gguf.py'))
edge0 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(edge0)
from gguf import quants  # noqa: E402  (the path comes with edge0-to-gguf.py)

T = edge0.T
path = os.path.abspath(sys.argv[1])
own, name = edge0.Folder(os.path.dirname(path)), os.path.basename(path)
head = edge0.Header(own, name)
qwen = edge0.HuggingFace('Qwen/Qwen3.8-Flash-Next')
index = json.loads(qwen.read('model.safetensors.index.json'))['weight_map']
n_lat, n_group = (head.value(f'qwen4exp.expert_latent_{k}') for k in ('length', 'groups'))
n_ff, n_embd = head.value('qwen4exp.expert_feed_forward_length'), head.value('qwen4exp.embedding_length')
places, fails = {}, []
IQ4_NL = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.float32)


def decode(b, t, ne):
    if t == T.IQ4_NL:
        b = b.reshape(-1, 18)
        q = np.concatenate([IQ4_NL[b[:, 2:] & 15], IQ4_NL[b[:, 2:] >> 4]], axis=1)
    elif t == T.Q2_0:
        b = b.reshape(-1, 18)
        q = np.stack([(b[:, 2:] >> s) & 3 for s in (0, 2, 4, 6)], axis=2).reshape(len(b), 64).astype(np.float32) - 1
    else:
        return (b.copy().view(np.float32) if t == T.F32 else quants.dequantize(b.reshape(ne[1], -1), t)).reshape(ne[1], ne[0])
    return (q * b[:, :2].copy().view(np.float16).astype(np.float32)).reshape(ne[1], ne[0])


def ours(tensor, e=None):
    ne, t, off = head.tensors[tensor]
    n = edge0.nbytes(ne[:2], t)
    return decode(edge0.u8(own.read(name, head.data + off + (e or 0) * n, n)), T(t), ne)


def theirs(tensor, e, row0, rows, cols):
    f = index[tensor]
    if f not in places:
        n = int.from_bytes(qwen._try(f, 0, 8)[0], 'little')
        places[f] = n + 8, json.loads(qwen._try(f, 8, n)[0])
    data, h = places[f]
    s = h[tensor]
    assert s['dtype'] == 'BF16' and s['shape'][2] == cols
    at = data + s['data_offsets'][0] + 2 * cols * (e * s['shape'][1] + row0)
    return (np.frombuffer(qwen._try(f, at, 2 * rows * cols)[0], '<u2').astype(np.uint32) << 16).view(np.float32).reshape(rows, cols)


def cos(a, b):
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def check(ok, what):
    print(('PASS ' if ok else 'FAIL ') + what)
    if not ok:
        fails.append(what)


for le in sys.argv[2:] or ('0:0', '20:77', '47:511'):
    il, e = (int(x) for x in le.split(':'))
    b = f'blk.{il}.ffn_'
    g = int(ours(b + 'latent_group.weight')[e].argmax())
    D, U = ours(b + 'latent_down.weight'), ours(b + 'latent_up.weight')
    gate, up, down = (ours(f'{b}{k}_exps.weight', e) for k in ('gate', 'up', 'down'))
    q = f'model.language_model.layers.{il}.mlp.experts.'
    gu, dn = theirs(q + 'gate_up_proj', e, 0, 2 * n_ff, n_embd), theirs(q + 'down_proj', e, 0, n_embd, n_ff)
    c = {}
    for k in (g, (g + 1) % n_group):
        s = slice(k * n_lat, (k + 1) * n_lat)
        c[k == g] = cos(gate @ D[s], gu[:n_ff]), cos(up @ D[s], gu[n_ff:]), cos(U[:, s] @ down, dn)
    check(min(c[True]) > 0.5 and max(abs(x) for x in c[False]) < 0.2,
          f'layer {il} expert {e} (pair {g}): gate, up, down against Qwen\'s {"%.3f %.3f %.3f" % c[True]}, through the next pair {"%.3f %.3f %.3f" % c[False]}')

il = head.value('qwen4exp.block_count') - 1
if f'blk.{il}.nextn.eh_proj.weight' in head.tensors:
    q = 'mtp.layers.0.mlp.experts.'
    gu, dn = theirs(q + 'gate_up_proj', 1, 0, 2 * n_ff, n_embd), theirs(q + 'down_proj', 1, 0, n_embd, n_ff)
    c = [cos(ours(f'blk.{il}.ffn_{k}_exps.weight', 1), x) for k, x in (('gate', gu[:n_ff]), ('up', gu[n_ff:]), ('down', dn))]
    check(min(c) > 0.8, 'guessing head, expert 1: gate, up, down against Qwen\'s %.3f %.3f %.3f' % tuple(c))

print(f'\n{"all pass" if not fails else str(len(fails)) + " failed"}')
sys.exit(1 if fails else 0)
