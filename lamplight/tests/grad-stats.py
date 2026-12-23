#!/usr/bin/env python3
# Lamplight 0397-0399 test: llama-grad-stats against PyTorch on a tiny random Qwen2-style brain.
# PyTorch runs the same weights forward and backward on the same tokens; for every linear layer the sum over tokens of
# the squared loss gradient at each output row must match the engine's out_sum2 (CPU). Rows: data labels, marked spans
# (--grad-span), sampled words (--grad-sample: repeatable, not compared), and a Q8_0 brain (quantized OUT_PROD).
#   python3 lamplight/tests/grad-stats.py <llama.cpp checkout, built in build-cpu or build> [work folder]
# Needs torch + transformers (CPU is enough).
import os, subprocess, sys, tempfile
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: grad-stats.py <checkout, built> [work folder]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='grad-stats-')
os.makedirs(WORK, exist_ok=True)
BIN = next(p for p in (os.path.join(SRC, 'build-cpu', 'bin'), os.path.join(SRC, 'build', 'bin')) if os.path.isdir(p))
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np, torch
from gguf import GGUFReader, GGUFWriter, GGUFValueType
from transformers import Qwen2Config, Qwen2ForCausalLM

torch.manual_seed(5)
N_CTX = 256  # the engine pads the context to 256
vocab = GGUFReader(os.path.join(SRC, 'models', 'ggml-vocab-qwen2.gguf'))
n_vocab = len(vocab.fields['tokenizer.ggml.tokens'].contents())
cfg = Qwen2Config(vocab_size=n_vocab, hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4,
                  num_key_value_heads=2, max_position_embeddings=512, rope_theta=10000.0, rms_norm_eps=1e-6,
                  tie_word_embeddings=False, attn_implementation='eager')
model = Qwen2ForCausalLM(cfg).float().eval()
with torch.no_grad():
    for p in model.parameters():
        p.normal_(0, 0.08)
    for n, p in model.named_parameters():
        if n.endswith('norm.weight'):
            p.copy_(1 + 0.1*torch.randn_like(p))

brain = os.path.join(WORK, 'qwen2-tiny.gguf')
sd = {k: v.detach().numpy().astype(np.float32) for k, v in model.state_dict().items()}
w = GGUFWriter(brain, 'qwen2')
w.add_context_length(512); w.add_embedding_length(64); w.add_block_count(2); w.add_feed_forward_length(96)
w.add_head_count(4); w.add_head_count_kv(2); w.add_rope_freq_base(10000.0); w.add_layer_norm_rms_eps(1e-6); w.add_file_type(0)
for f in vocab.fields.values():
    if f.name.startswith('tokenizer.'):
        t = f.types[0]
        if t == GGUFValueType.ARRAY: w.add_array(f.name, f.contents())
        else: w.add_key_value(f.name, f.contents(), t)
names = {'self_attn.q_proj': 'attn_q', 'self_attn.k_proj': 'attn_k', 'self_attn.v_proj': 'attn_v', 'self_attn.o_proj': 'attn_output',
         'mlp.gate_proj': 'ffn_gate', 'mlp.up_proj': 'ffn_up', 'mlp.down_proj': 'ffn_down',
         'input_layernorm': 'attn_norm', 'post_attention_layernorm': 'ffn_norm'}
gguf_of = {}
w.add_tensor('token_embd.weight', sd['model.embed_tokens.weight'])
w.add_tensor('output_norm.weight', sd['model.norm.weight'])
w.add_tensor('output.weight', sd['lm_head.weight']); gguf_of['lm_head'] = 'output.weight'
for i in range(2):
    for hf, gg in names.items():
        for kind in ('weight', 'bias'):
            k = f'model.layers.{i}.{hf}.{kind}'
            if k in sd:
                w.add_tensor(f'blk.{i}.{gg}.{kind}', sd[k])
        if 'norm' not in gg:
            gguf_of[f'model.layers.{i}.{hf}'] = f'blk.{i}.{gg}.weight'
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

env = dict(os.environ, LLAMA_GUPPI='0')
def tokenize(gguf, txt, bos):
    a = [os.path.join(BIN, 'llama-tokenize'), '-m', gguf, '-p', txt, '--ids', '--log-disable'] + ([] if bos else ['--no-bos'])
    out = subprocess.run(a, capture_output=True, text=True, env=env).stdout.strip().splitlines()[-1]
    return [int(t) for t in out.strip('[]').split(',') if t.strip()]

# the text: 40 sentences, every 5th one's last words marked as a span (<a> ... </a>)
pieces, inside = [], []
for i in range(40):
    pieces.append(f'the {i} quick brown fox jumps over' + (' ' if i % 5 == 2 else ' lazy dogs ')); inside.append(False)
    if i % 5 == 2:
        pieces.append(f'lazy dogs {i} sleep'); inside.append(True)
        pieces.append(' '); inside.append(False)
plain = ''.join(pieces)
marked = ''.join(('<a>' + p + '</a>') if m else p for p, m in zip(pieces, inside))
text = os.path.join(WORK, 'calib.txt'); open(text, 'w').write(plain * 2)
spans = os.path.join(WORK, 'calib-spans.txt'); open(spans, 'w').write(marked * 2)

def run_engine(gguf, txt, extra=()):
    out = os.path.join(WORK, 'grads.gguf')
    r = subprocess.run([os.path.join(BIN, 'llama-grad-stats'), '-m', gguf, '-f', txt, '-c', str(N_CTX), '--chunks', '1',
                        '-o', out, '-t', '4', *extra], capture_output=True, text=True, env=env)
    if r.returncode != 0:
        print(r.stderr[-3000:]); sys.exit('FAIL: llama-grad-stats failed')
    line = [l for l in r.stderr.splitlines() if 'chunk 1/1' in l]
    loss = float(line[0].split('loss')[1].split()[0]) if line else float('nan')
    rd = GGUFReader(out)
    return {t.name: np.array(t.data, dtype=np.float64).reshape(-1) for t in rd.tensors}, loss, rd

# PyTorch: the engine's loss is ggml's cross entropy, a mean over all N_CTX rows of the (weighted) one-hot labels
def run_torch(m, tokens, w):
    grads, hooks = {}, []
    def hook(name):
        def f(mod, gin, gout): grads[name] = gout[0].detach()[0].double()
        return f
    for n, mod in m.named_modules():
        if n in gguf_of: hooks.append(mod.register_full_backward_hook(hook(n)))
    m.zero_grad()
    x = torch.tensor([tokens])
    ce = torch.nn.functional.cross_entropy(m(x).logits[0][:-1], x[0, 1:], reduction='none')
    wt = torch.tensor(w[:-1], dtype=ce.dtype)
    (ce*wt).sum().div(N_CTX).backward()
    for h in hooks: h.remove()
    return grads, float((ce*wt).sum() / wt.sum())

fails = 0
def compare(tag, eng, grads, tol=1e-3):
    global fails
    worst, who = 0.0, ''
    for hf, gg in sorted(gguf_of.items(), key=lambda kv: kv[1]):
        ref = (grads[hf]**2).sum(0).numpy()
        got = eng.get(gg + '.out_sum2')
        if got is None:
            print(f'FAIL {tag} {gg}: missing'); fails += 1; continue
        rel = np.abs(got - ref).max() / max(np.abs(ref).max(), 1e-30)
        if rel > worst: worst, who = rel, gg
    ok = worst < tol
    fails += not ok
    print(f'{"OK  " if ok else "FAIL"} {tag:34s} {len(gguf_of)} weights, max rel err {worst:.2e} ({who})')

def check_loss(tag, a, b, tol=1e-3):
    global fails
    ok = abs(a - b) <= tol*max(1.0, abs(b))
    fails += not ok
    print(f'{"OK  " if ok else "FAIL"} {tag:34s} engine {a:.4f} torch {b:.4f}')

# 1. data labels, every word counts (empirical Fisher), F32 weights
tokens = tokenize(brain, plain*2, True)[:N_CTX]
eng, eloss, rd = run_engine(brain, text)
grads, tloss = run_torch(model, tokens, [1.0]*N_CTX)
compare('data labels, F32', eng, grads); check_loss('loss, data labels', eloss, tloss)
lab = rd.get_field('grad_stats.labels'); print('     labels key:', bytes(lab.parts[lab.data[0]]).decode())

# 2. spans: only words inside <a> ... </a> count (the tool tokenizes each piece on its own)
segs = []  # the tool cuts the text at the markers, so unmarked neighbours form one piece
for p, m in list(zip(pieces, inside))*2:
    if segs and segs[-1][1] == m: segs[-1][0] += p
    else: segs.append([p, m])
toks, wts, first = [], [], True
for p, m in segs:
    t = tokenize(brain, p, first); first = False
    toks += t; wts += [1.0 if m else 0.0]*len(t)
toks, wts = toks[:N_CTX], wts[:N_CTX]
pos_w = wts[1:] + [0.0]  # position i counts when word i+1 does
eng, eloss, _ = run_engine(brain, spans, ('--grad-span', '<a>', '</a>'))
grads, tloss = run_torch(model, toks, pos_w)
compare(f'spans ({int(sum(pos_w))} of {N_CTX} words)', eng, grads); check_loss('loss, spans', eloss, tloss)

# 3. true Fisher: words drawn from the model; same seed = same numbers, another seed = other numbers, all finite
e1, l1, rd1 = run_engine(brain, text, ('--grad-sample', '7'))
e2, l2, _ = run_engine(brain, text, ('--grad-sample', '7'))
e3, l3, _ = run_engine(brain, text, ('--grad-sample', '8'))
k = 'blk.0.ffn_down.weight.out_sum2'
same = all(np.array_equal(e1[n], e2[n]) for n in e1)
fin = all(np.isfinite(v).all() for v in e1.values())
diff = not np.array_equal(e1[k], e3[k]) and not np.array_equal(e1[k], eng[k])
lab = rd1.get_field('grad_stats.labels'); lab = bytes(lab.parts[lab.data[0]]).decode()
ok = same and fin and diff and lab == 'sampled'
fails += not ok
print(f'{"OK  " if ok else "FAIL"} {"sampled words (true Fisher)":34s} repeat {same}, finite {fin}, seeds differ {diff}, labels {lab}, loss {l1:.3f}')

# 4. quantized brain (Q8_0): the backward goes through OUT_PROD with quantized weights; PyTorch gets the decoded weights
q8 = os.path.join(WORK, 'qwen2-tiny-q8_0.gguf')
r = subprocess.run([os.path.join(BIN, 'llama-quantize'), brain, q8, 'Q8_0'], capture_output=True, text=True, env=env)
if r.returncode != 0:
    print(r.stderr[-2000:]); sys.exit('FAIL: llama-quantize failed')
from gguf.quants import dequantize
qr = GGUFReader(q8)
deq = {t.name: dequantize(t.data, t.tensor_type).reshape([int(d) for d in reversed(t.shape)]) for t in qr.tensors}
inv = {v: k for k, v in names.items()}
with torch.no_grad():
    for n, p in model.named_parameters():
        if n == 'model.embed_tokens.weight': g = 'token_embd.weight'
        elif n == 'model.norm.weight': g = 'output_norm.weight'
        elif n == 'lm_head.weight': g = 'output.weight'
        else:
            parts = n.split('.'); g = f'blk.{parts[2]}.{names[".".join(parts[3:-1])]}.{parts[-1]}'
        p.copy_(torch.from_numpy(np.ascontiguousarray(deq[g], dtype=np.float32)).reshape(p.shape))
qtypes = sorted({t.tensor_type.name for t in qr.tensors})
eng, eloss, _ = run_engine(q8, text)
grads, tloss = run_torch(model, tokens, [1.0]*N_CTX)
# the CPU's Q8_0 products round the activations to 8 bits in the forward pass (the engine on the same weights in F32
# differs from its own Q8_0 run by 0.2-1.6% per weight), so this row allows 3%
compare(f'Q8_0 brain ({"/".join(qtypes)})', eng, grads, 3e-2); check_loss('loss, Q8_0', eloss, tloss)

# 5. a tiny random Mistral 5 Nano (NemoChonk) shape: delta-net layers, sparse attention, experts, hyper-connections.
# No PyTorch class here, so: the run finishes, every number is finite and above 0, every expert weight counts
# n_tokens * experts used; with a Vulkan build next to the processor's, both agree (indexer cut off, weights x0.35
# so the random brain is not saturated, 32-bit Vulkan math).
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'moe-route-ahead.py')).read()
ns = {'os': os, 'np': np, 'SRC': SRC, 'GGUFReader': GGUFReader, 'GGUFWriter': GGUFWriter, 'GGUFValueType': GGUFValueType}
lines = src[src.index('def make_nemochonk'):].split('\n')
end = next(i for i in range(1, len(lines)) if lines[i] and not lines[i][0].isspace())
exec('\n'.join(lines[:end]), ns)
nano = os.path.join(WORK, 'nemochonk-tiny.gguf')
ns['make_nemochonk'](nano)
nr = GGUFReader(nano, 'r+')
for t in nr.tensors:
    if t.tensor_type.name == 'F32' and len(t.shape) >= 2 and 'norm' not in t.name and 'token_embd' not in t.name:
        np.asarray(t.data)[...] *= 0.35
del nr
ntext = os.path.join(WORK, 'nano-calib.txt')
open(ntext, 'w').write(' '.join(f'the {i} quick brown fox jumps over lazy dogs and runs away' for i in range(400)))
def nano_run(bin_dir, gguf, out, extra_env={}):
    r = subprocess.run([os.path.join(bin_dir, 'llama-grad-stats'), '-m', gguf, '-f', ntext, '-c', str(N_CTX), '--chunks', '2',
                        '-o', out, '-t', '4', '-ngl', '99'], capture_output=True, text=True, env=dict(env, **extra_env))
    if r.returncode != 0:
        print(r.stderr[-3000:]); return None
    return {t.name: np.array(t.data, dtype=np.float64).reshape(-1) for t in GGUFReader(out).tensors}
nano_out = nano_run(BIN, nano, os.path.join(WORK, 'nano.gguf'))
ok = nano_out is not None
if ok:
    sums = [k for k in nano_out if k.endswith('.out_sum2')]
    fin = all(np.isfinite(nano_out[k]).all() and nano_out[k].max() > 0 for k in sums)
    exps = [k for k in sums if '_exps' in k]
    cnt = all(nano_out[k.replace('out_sum2', 'counts')].sum() == 2*N_CTX*4 for k in exps)
    ok = fin and cnt and len(exps) > 0
    print(f'{"OK  " if ok else "FAIL"} {"Nano shape, processor":34s} {len(sums)} weights, finite {fin}, expert counts {cnt} ({len(exps)} expert weights)')
else:
    print('FAIL Nano shape, processor: llama-grad-stats failed')
fails += not ok
VK = os.path.join(SRC, 'build-vk', 'bin')
if nano_out is not None and os.path.exists(os.path.join(VK, 'llama-grad-stats')):
    dense = os.path.join(WORK, 'nemochonk-tiny-nocut.gguf')
    import shutil; shutil.copy(nano, dense)
    subprocess.run([sys.executable, os.path.join(SRC, 'gguf-py', 'gguf', 'scripts', 'gguf_set_metadata.py'), dense,
                    'nemochonk.attention.indexer.top_k', '256', '--force'], capture_output=True)
    a = nano_run(BIN, dense, os.path.join(WORK, 'nano-cpu.gguf'))
    b = nano_run(VK, dense, os.path.join(WORK, 'nano-vk.gguf'), {'GGML_VK_DISABLE_F16': '1', 'GGML_VK_VISIBLE_DEVICES': os.environ.get('GGML_VK_VISIBLE_DEVICES', '0')})
    if a is None or b is None:
        print('FAIL Nano shape, Vulkan vs processor: a run failed'); fails += 1
    else:
        worst = max(np.abs(a[k] - b[k]).max() / np.abs(a[k]).max() for k in a if k.endswith('.out_sum2'))
        ok = worst < 1e-3
        fails += not ok
        print(f'{"OK  " if ok else "FAIL"} {"Nano shape, Vulkan vs processor":34s} max rel err {worst:.2e}')
else:
    print('     (no build-vk: Vulkan row skipped)')

# 6. saving many weights (0429): a 48-layer tiny random Qwen2-style brain (337 weights); every weight's
# out_sum2 and counts must be in the file (the old size math ran out of room in save())
deep = os.path.join(WORK, 'qwen2-deep.gguf')
NL = 48
rng = np.random.default_rng(3)
rw = lambda *sh: (rng.standard_normal(sh)*0.08).astype(np.float32)
w = GGUFWriter(deep, 'qwen2')
w.add_context_length(512); w.add_embedding_length(64); w.add_block_count(NL); w.add_feed_forward_length(96)
w.add_head_count(4); w.add_head_count_kv(2); w.add_rope_freq_base(10000.0); w.add_layer_norm_rms_eps(1e-6); w.add_file_type(0)
for f in vocab.fields.values():
    if f.name.startswith('tokenizer.'):
        t = f.types[0]
        if t == GGUFValueType.ARRAY: w.add_array(f.name, f.contents())
        else: w.add_key_value(f.name, f.contents(), t)
w.add_tensor('token_embd.weight', rw(n_vocab, 64)); w.add_tensor('output_norm.weight', np.ones(64, np.float32))
w.add_tensor('output.weight', rw(n_vocab, 64))
for i in range(NL):
    p = f'blk.{i}.'
    w.add_tensor(p+'attn_norm.weight', np.ones(64, np.float32)); w.add_tensor(p+'ffn_norm.weight', np.ones(64, np.float32))
    w.add_tensor(p+'attn_q.weight', rw(64, 64)); w.add_tensor(p+'attn_q.bias', rw(64))
    w.add_tensor(p+'attn_k.weight', rw(32, 64)); w.add_tensor(p+'attn_k.bias', rw(32))
    w.add_tensor(p+'attn_v.weight', rw(32, 64)); w.add_tensor(p+'attn_v.bias', rw(32))
    w.add_tensor(p+'attn_output.weight', rw(64, 64))
    w.add_tensor(p+'ffn_gate.weight', rw(96, 64)); w.add_tensor(p+'ffn_up.weight', rw(96, 64)); w.add_tensor(p+'ffn_down.weight', rw(64, 96))
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
want = 1 + 7*NL
r = subprocess.run([os.path.join(BIN, 'llama-grad-stats'), '-m', deep, '-f', text, '-c', str(N_CTX), '--chunks', '1',
                    '-o', os.path.join(WORK, 'deep.gguf'), '-t', '4'], capture_output=True, text=True, env=env)
got = 0
if r.returncode == 0:
    names = [t.name for t in GGUFReader(os.path.join(WORK, 'deep.gguf')).tensors]
    got = sum(n.endswith('.out_sum2') for n in names)
    ok = got == want and sum(n.endswith('.counts') for n in names) == want
else:
    print(r.stderr[-1500:]); ok = False
fails += not ok
print(f'{"OK  " if ok else "FAIL"} {"save, many weights":34s} {got} of {want} weights in the file')

print('ALL PASS' if fails == 0 else f'{fails} FAILED')
sys.exit(1 if fails else 0)
