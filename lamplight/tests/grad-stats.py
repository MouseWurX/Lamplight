#!/usr/bin/env python3
# Lamplight 0397-0398 test: llama-grad-stats against PyTorch on a tiny random Qwen2-style brain.
# PyTorch runs the same weights forward and backward on the same tokens; for every linear layer the sum over tokens of
# the squared loss gradient at each output row must match the engine's out_sum2 (F32 weights, CPU).
#   python3 lamplight/tests/grad-stats.py <llama.cpp checkout, built in build-cpu or build> [work folder]
# Needs torch + transformers (CPU is enough).
import os, subprocess, sys, tempfile
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: grad-stats.py <checkout, built> [work folder]')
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

text = os.path.join(WORK, 'calib.txt')
with open(text, 'w') as f:
    f.write(' '.join(f'the {i} quick brown fox jumps over lazy dogs' for i in range(200)))
env = dict(os.environ, LLAMA_GUPPI='0')
ids = subprocess.run([os.path.join(BIN, 'llama-tokenize'), '-m', brain, '-f', text, '--ids', '--log-disable'],
                     capture_output=True, text=True, env=env).stdout.strip().splitlines()[-1]
tokens = [int(t) for t in ids.strip('[]').split(',')][:N_CTX]
out = os.path.join(WORK, 'grads.gguf')
r = subprocess.run([os.path.join(BIN, 'llama-grad-stats'), '-m', brain, '-f', text, '-c', str(N_CTX), '--chunks', '1',
                    '-o', out, '-t', '4'], capture_output=True, text=True, env=env)
if r.returncode != 0:
    print(r.stderr[-3000:]); sys.exit('FAIL: llama-grad-stats failed')
loss_line = [l for l in r.stderr.splitlines() if 'chunk 1/1' in l]

# PyTorch: the engine's loss is ggml's cross entropy, a mean over all N_CTX rows (the last row has no label)
grads = {}
def hook(name):
    def f(mod, gin, gout): grads[name] = gout[0].detach()[0].double()
    return f
for n, m in model.named_modules():
    if n in gguf_of: m.register_full_backward_hook(hook(n))
x = torch.tensor([tokens])
logits = model(x).logits[0]
loss = torch.nn.functional.cross_entropy(logits[:-1], x[0, 1:], reduction='sum') / N_CTX
loss.backward()

rd = GGUFReader(out)
eng = {t.name: np.array(t.data, dtype=np.float64).reshape(-1) for t in rd.tensors}
fails = 0
for hf, gg in sorted(gguf_of.items(), key=lambda kv: kv[1]):
    ref = (grads[hf]**2).sum(0).numpy()
    got = eng.get(gg + '.out_sum2')
    if got is None:
        print(f'FAIL {gg}: missing'); fails += 1; continue
    rel = np.abs(got - ref).max() / max(np.abs(ref).max(), 1e-30)
    ok = rel < 1e-3
    fails += not ok
    print(f'{"OK  " if ok else "FAIL"} {gg:24s} rows {len(ref):6d} max rel err {rel:.2e}')
print('torch loss', float(loss) * N_CTX / (N_CTX - 1), '| engine', loss_line[0].split('chunk 1/1:')[1].strip() if loss_line else '?')
print('ALL PASS' if fails == 0 else f'{fails} FAILED')
sys.exit(1 if fails else 0)
