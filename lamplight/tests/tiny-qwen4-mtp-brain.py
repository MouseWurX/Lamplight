# Lamplight 0293: makes a tiny qwen4exp (Qwen 4) brain with an MTP block, from test-llama-archs' tiny qwen4exp brain:
# the MTP block is a copy of its last (QSA) attention block plus random nextn weights (eh_proj, norms, hc head), so
# almost every guess is thrown away but the block's attention, indexer and memory run as on a real file.
#   python3 -I lamplight/tests/tiny-qwen4-mtp-brain.py <llama.cpp checkout> <tiny qwen4exp gguf> <out gguf>
import sys
import numpy as np
sys.path.insert(0, sys.argv[1] + '/gguf-py')
import gguf

ARCH = 'qwen4exp'
src = gguf.GGUFReader(sys.argv[2])
n_layer = int(src.fields[f'{ARCH}.block_count'].contents())
n_embd = int(src.fields[f'{ARCH}.embedding_length'].contents())
hc = int(src.fields[f'{ARCH}.hyper_connection.count'].contents())
hc_lr = int(src.fields[f'{ARCH}.hyper_connection.low_rank'].contents())
w = gguf.GGUFWriter(sys.argv[3], ARCH)

for k, f in src.fields.items():
    if k.startswith('GGUF.') or k == 'general.architecture':
        continue
    t = f.types[0]
    sub = f.types[-1] if t == gguf.GGUFValueType.ARRAY else None
    v = f.contents()
    if k == f'{ARCH}.block_count': v = n_layer + 1
    elif k == f'{ARCH}.nextn_predict_layers': v = 1
    elif sub is not None and k.endswith(('recurrent_layers', 'compress_ratios')) and len(v) == n_layer:
        v = v + [0 if k.endswith('recurrent_layers') else v[-1]]  # the MTP block: full attention, the trunk's ratio
    elif sub is not None and len(v) == 0:
        continue
    w.add_key_value(k, v, t, sub_type=sub)

def put(name, t):
    w.add_tensor(name, np.array(t.data), raw_shape=list(reversed([int(x) for x in t.shape])), raw_dtype=t.tensor_type)
for t in src.tensors:
    put(t.name, t)
last = f'blk.{n_layer - 1}.'
for t in src.tensors:
    # the optional per-tensor scales stay with the trunk (the loader skips them for the MTP block)
    if t.name.startswith(last) and not t.name.endswith(('.scale', '.input_scale', '.k_scale', '.v_scale')):
        put(f'blk.{n_layer}.' + t.name[len(last):], t)
rng = np.random.default_rng(7)
L = f'blk.{n_layer}.nextn.'
w.add_tensor(L + 'eh_proj.weight', (rng.standard_normal((n_embd, 2 * n_embd)) * 0.05).astype(np.float32))
w.add_tensor(L + 'enorm.weight', np.ones(n_embd, np.float32))
w.add_tensor(L + 'hnorm.weight', np.ones(hc * n_embd, np.float32))
w.add_tensor(L + 'hc_head_norm.weight', np.ones((hc, n_embd), np.float32))
w.add_tensor(L + 'hc_head_down.weight', (rng.standard_normal((hc_lr, hc * n_embd)) * 0.05).astype(np.float32))
w.add_tensor(L + 'hc_head_up.weight', (rng.standard_normal((hc * n_embd, hc_lr)) * 0.05).astype(np.float32))
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
