#!/usr/bin/env python3
# Lamplight 0671 one-rounding: gives the layers a brain's file repeats one rounding, so that Lamplight's one copy of them
# (0669, LLAMA_ONE_COPY=1) can hold their experts too.
#   python3 lamplight/tools/one-rounding.py <brain.gguf>             says which layers repeat and what they could share
#   python3 lamplight/tools/one-rounding.py <brain.gguf> <out.gguf>  writes a copy where each repeat holds the first one's bytes
# Agnes 3.1 Flash has layers 16-19 three times. Before squeezing the three are the same, but makers round each on its own
# (an importance matrix counts each pass apart), so their experts end up with other bytes. A repeat is known by its router
# (ffn_gate_inp), which makers leave alone. The new file answers a little differently from the old one, as two roundings of
# one brain do; with and without LLAMA_ONE_COPY=1 it answers the same. It keeps all its layers, so any llama.cpp runs it.
# A tensor whose type differs between the copies is left as it is. Of a brain in several files, give the part with the layers.
import os, re, shutil, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'llama.cpp', 'gguf-py'))
from gguf import GGUFReader

if len(sys.argv) not in (2, 3):
    sys.exit('usage: one-rounding.py <brain.gguf> [out.gguf]')
src = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else None
if out and os.path.exists(out):
    sys.exit(f'{out} is there already')
layers = {}
for t in GGUFReader(src).tensors:
    m = re.match(r'blk\.(\d+)\.(.+)', t.name)
    if m:
        layers.setdefault(int(m[1]), {})[m[2]] = (int(t.data_offset), int(t.n_bytes), t.tensor_type.name, tuple(int(x) for x in t.shape))

STEP = 16 << 20
def same(f, a, b):
    if a[1:] != b[1:]: return False
    for o in range(0, a[1], STEP):
        n = min(STEP, a[1] - o)
        f.seek(a[0] + o); x = f.read(n)
        f.seek(b[0] + o); y = f.read(n)
        if x != y: return False
    return True

ROUTER = 'ffn_gate_inp.weight'
todo, shared, rounded, apart, first_of = [], 0, 0, 0, {}
with open(src, 'rb') as f:
    for il in sorted(layers):
        for ip in sorted(layers):
            if ip >= il: break
            if ip in first_of or ROUTER not in layers[ip] or ROUTER not in layers[il] or not same(f, layers[ip][ROUTER], layers[il][ROUTER]): continue
            first_of[il] = ip
            for name, t in layers[il].items():
                p = layers[ip].get(name)
                if p and same(f, p, t): shared += t[1]
                elif p and p[1:] == t[1:]:
                    rounded += t[1]
                    todo.append((p[0], t[0], t[1]))
                else:
                    apart += t[1]
                    print(f'blk.{il}.{name}: {t[2]} here, {p[2] if p else "missing"} in layer {ip}; left as it is')
            break
if not first_of:
    sys.exit('no layer repeats an earlier one')
print('repeats: ' + ', '.join(f'{il} is {ip}' for il, ip in first_of.items()))
print(f'{shared/1e9:.3f} GB are the same bytes already, {rounded/1e9:.3f} GB were rounded differently, {apart/1e9:.3f} GB have another type')
if out:
    shutil.copyfile(src, out)
    with open(out, 'r+b') as f:
        for a, b, size in todo:
            for o in range(0, size, STEP):
                n = min(STEP, size - o)
                f.seek(a + o); x = f.read(n)
                f.seek(b + o); f.write(x)
    print(f'{out}: each repeat now holds the first one\'s bytes')
