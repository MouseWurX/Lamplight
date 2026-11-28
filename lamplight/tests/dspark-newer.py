#!/usr/bin/env python3
# Lamplight 0165 test helper: rewrite an Inkling 2 DSpark draft from the older layout (upstream #32773, Unsloth's
# dspark-Inkling-2-Mini-Q8_0_Old.gguf) into the newer one (upstream #32218, the converter in its conversion/inkling2.py),
# with the same maths, so the two must draft the same guesses:
#   ctx_mix rows = softmax(dspark_fuse rows), markov_ctx_mix = its last row, ctx_norm = dflare_norm,
#   markov_ctx_norm = dspark_norm, mask_embd repeated per slot, markov_w2 = lm_head @ hidden_out and its bias
#   lm_head @ hidden_out.bias (in float64), markov_w1 cut to the unpadded vocabulary, the sliding window counting the
#   anchor, no vocab_size keys, token_embd_norm = the target's.
#   dspark-newer.py <older draft.gguf> <target.gguf> <newer draft.gguf>
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'gguf-py'))
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType

src, tgt, dst = sys.argv[1:4]
r = GGUFReader(src); t = GGUFReader(tgt)
A = 'dflash.'
vu = int(r.fields[A + 'vocab_size_unpadded'].contents())
block = int(r.fields[A + 'block_size'].contents())
T = {x.name: np.array(x.data) for x in r.tensors}
TT = {x.name: np.array(x.data) for x in t.tensors}
w = GGUFWriter(dst, 'dflash')
for f in r.fields.values():
    if f.name.startswith('GGUF.') or f.name == 'general.architecture' or f.name in (A + 'vocab_size', A + 'vocab_size_unpadded'):
        continue
    v = f.contents(); ty = f.types[0]
    if f.name == A + 'attention.sliding_window':
        v = int(v) + 1
    if ty == GGUFValueType.ARRAY:
        w.add_array(f.name, v)
    else:
        w.add_key_value(f.name, v, ty)
w.add_bool(A + 'has_markov_context', True)

def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True)); return e / e.sum(axis=-1, keepdims=True)

fuse = T.pop('dspark_fuse.weight').astype(np.float64)          # numpy (n_layer + 1, n_taps)
L = fuse.shape[0] - 1
mix = softmax(fuse).astype(np.float32)
head = TT['output.weight'].astype(np.float64)[:vu]             # numpy (vocab, n_embd)
hid = T.pop('dspark_hidden_out.weight').astype(np.float64)     # numpy (n_embd, rank)
hid_b = T.pop('dspark_hidden_out.bias').astype(np.float64)
out = {}
for name, a in T.items():
    if name.endswith('.dflare_norm.weight'):
        out[name.replace('dflare_norm', 'ctx_norm')] = a
    elif name == 'dspark_norm.weight':
        out['markov_ctx_norm.weight'] = a
    elif name == 'mask_embd.weight':
        out[name] = np.ascontiguousarray(np.broadcast_to(a.reshape(1, -1), (block - 1, a.size)))
    elif name == 'markov_w1.weight':
        out[name] = np.ascontiguousarray(a[:vu])
    else:
        out[name] = a
for i in range(L):
    out[f'blk.{i}.ctx_mix.weight'] = mix[i]
out['markov_ctx_mix.weight'] = mix[L]
out['markov_w2.weight'] = (head @ hid).astype(np.float32)
out['markov_w2.bias'] = (head @ hid_b).astype(np.float32)
out['token_embd_norm.weight'] = TT['token_embd_norm.weight']
for name, a in out.items():
    w.add_tensor(name, np.ascontiguousarray(a.astype(np.float32)))
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print(f'wrote {dst}: {len(out)} tensors')
