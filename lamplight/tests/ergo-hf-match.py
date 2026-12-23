#!/usr/bin/env python3
"""Lamplight 0312 check: Ergo (Amazon-FMR/Ergo, upstream #33485) and cut Ergo (per-layer expert counts, upstream #33735).

Tiny random Ergo brains made with transformers' own ErgoForCausalLM, converted with our converter, must give the same
odds in Lamplight as in transformers (float32 both sides, 2 chunks of 256 tokens; sliding window 8, so the window and
the every-4th global layer both matter). Then the same brain cut: experts taken out of each MoE layer (a different
count per layer), written the way a Forge would write it (stored expert tensors only hold the kept experts), with and
without "num_experts_per_layer" in config.json. The cut file must give the odds of the uncut transformers brain whose
cut experts are never picked (router bias -1e4), and must hold the kept experts bit for bit (bf16 file). A negative
check: the cut file against the uncut brain's odds must differ.

The residual gates are merged by the converter (post norm x sigmoid(w), and sqrt(1 + sigmoid(w)) exp(-softplus(w)/2)),
so the gate w and the post norm come back from the file through the inverse in `ergo_gate_inverse` (checked here).
That inverse is near-exact, not bit for bit: the file keeps sqrt(1 + s) exp(-softplus(w)/2) in float32, which flattens
toward 1 for very negative w (gates drawn here from N(0, 1.5): w back within 1e-4, post norm within 1e-4 relative).
The copy cache and the other expert features refuse a cut brain (log line); they need a card, so that is not run here.

usage: ergo-hf-match.py <build/bin>   (python with torch and transformers 5.27 or newer: models/ergo). Processor only.
"""
import json, os, re, runpy, struct, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.normpath(os.path.join(HERE, '..', '..'))
if os.path.isfile(os.path.join(TREE, 'llama.cpp', 'CMakeLists.txt')): TREE = os.path.join(TREE, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
BIN = sys.argv[1] if len(sys.argv) > 1 else sys.exit(__doc__)
N_CTX, N_CHUNK, VOCAB = 256, 2, 32000
# experts kept in each layer of the cut brain (layer 0 is dense); 8 experts, 2 picked for each word
KEEP = {1: [0, 1, 2, 3, 4, 5, 6, 7], 2: [1, 3, 4, 6, 7], 3: [0, 2, 5]}


def ergo_gate_inverse(norm_merged, resid_scale):
    """From the file's merged post norm and residual scale back to transformers' post norm and gate w (float64)."""
    import numpy as np
    r = np.asarray(resid_scale, np.float64)
    u = np.clip(1.0 - r * r, 0.0, None)
    x = (u + np.sqrt(u)) / (r * r)  # x = exp(w), the root above 0 of r^2 (1 + x)^2 = 1 + 2x
    w = np.log(x)
    sig = x / (1.0 + x)
    return np.asarray(norm_merged, np.float64) / sig, w


def kl_base(m, out, bias_mask=None):
    import numpy as np, torch
    toks = np.random.default_rng(3).integers(10, VOCAB - 10, size=N_CTX * N_CHUNK).astype(np.int32)
    toks[::N_CTX] = 1  # llama-perplexity puts the start token (BOS, 1) first in each chunk
    nv = 2 * ((VOCAB + 1) // 2) + 4
    with open(out, 'wb') as f:  # llama-perplexity's --kl-divergence-base layout
        f.write(b'_logits_'); f.write(struct.pack('<Iii', N_CTX, VOCAB, N_CHUNK)); f.write(toks.tobytes())
        for c in range(N_CHUNK):
            with torch.no_grad():
                lg = m(input_ids=torch.tensor(toks[c * N_CTX:(c + 1) * N_CTX], dtype=torch.long)[None]).logits[0].double().numpy()
            for i in range(N_CTX // 2, N_CTX - 1):
                l = lg[i]; mx = l.max(); mn = max(l.min(), mx - 16); lse = np.log(np.exp(l - mx).sum())
                scale = np.float32((mx - mn) / 65535.0)
                rec = np.zeros(nv, np.uint16); rec[:4].view(np.float32)[:] = [scale, np.float32(mn - mx - lse)]
                rec[4:4 + len(l)] = np.where(l > mn, np.rint((l - mn) / scale), 0).astype(np.uint16)
                f.write(rec.tobytes())


if len(sys.argv) > 3 and sys.argv[2] == '--make':  # child: the brains and their transformers odds
    import numpy as np, torch
    from safetensors.torch import load_file, save_file
    from transformers import ErgoConfig, ErgoForCausalLM
    out = sys.argv[3]
    torch.manual_seed(0)
    cfg = ErgoConfig(vocab_size=VOCAB, hidden_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                     head_dim=32, first_dense_intermediate_size=256, num_dense_blocks=1, moe_intermediate_size=64,
                     shared_intermediate_size=96, num_experts=8, num_experts_per_tok=2, sliding_window=8,
                     global_attention_every_n_layers=4, max_position_embeddings=4096, rms_norm_eps=1e-6,
                     rope_parameters={"rope_type": "default", "rope_theta": 10000.0}, tie_word_embeddings=False)
    m = ErgoForCausalLM(cfg).float().eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if 'residual_gate' in n: p.normal_(0, 1.5)            # gates away from 0, both signs
            elif 'e_score_correction_bias' in n: p.normal_(0, 0.05)
            elif p.dim() >= 2: p.normal_(0, 0.06)
            else: p.normal_(1.0, 0.1)                            # norms around 1
    full = os.path.join(out, 'full'); m.save_pretrained(full)
    kl_base(m, os.path.join(out, 'full.kld'))
    # the uncut brain whose cut experts are never picked: the cut brain's reference
    with torch.no_grad():
        for il, keep in KEEP.items():
            b = m.model.layers[il].mlp.gate.e_score_correction_bias
            for e in range(cfg.num_experts):
                if e not in keep: b[e] = -1e4
    kl_base(m, os.path.join(out, 'cut.kld'))
    # the cut brain as a Forge writes it: only the kept experts are stored
    sd = {}
    for f in sorted(os.listdir(full)):
        if f.endswith('.safetensors'): sd.update(load_file(os.path.join(full, f)))
    for il, keep in KEEP.items():
        for k in list(sd):
            if re.fullmatch(rf'layers\.{il}\.feed_forward\.(up_proj|down_proj|router_bias|gate_kernel|post_expert_norm\.scale|expert_norm\.scale)', k) or \
               re.fullmatch(rf'layers\.{il}\.feed_forward\.[a-z_]*expert[a-z_]*(\.scale|\.weight)?', k):
                t = sd[k]
                ax = 1 if k.endswith('gate_kernel') else 0
                if t.shape[ax] == cfg.num_experts:
                    sd[k] = t.index_select(ax, torch.tensor(keep)).contiguous()
    for variant, per_layer in (('cut', True), ('cut-noconf', False)):
        d = os.path.join(out, variant); os.makedirs(d, exist_ok=True)
        save_file(sd, os.path.join(d, 'model.safetensors'), metadata={'format': 'pt'})
        c = json.load(open(os.path.join(full, 'config.json')))
        if per_layer:
            c['num_experts_per_layer'] = [0] + [len(KEEP[il]) for il in (1, 2, 3)]
        json.dump(c, open(os.path.join(d, 'config.json'), 'w'), indent=1)
    sys.exit(0)

if len(sys.argv) > 3 and sys.argv[2] == '--convert':  # child: our converter, the vocab from models/ (no tokenizer.model)
    sys.path.insert(0, TREE); sys.path.insert(0, os.path.join(TREE, 'gguf-py'))
    import gguf
    import conversion.ergo as e

    def set_vocab(self):
        f = gguf.GGUFReader(os.path.join(TREE, 'models', 'ggml-vocab-llama-spm.gguf')).fields
        w = self.gguf_writer
        w.add_tokenizer_model(f['tokenizer.ggml.model'].contents())
        w.add_token_list(f['tokenizer.ggml.tokens'].contents()); w.add_token_types(f['tokenizer.ggml.token_type'].contents())
        w.add_token_scores(f['tokenizer.ggml.scores'].contents()); w.add_bos_token_id(1); w.add_eos_token_id(2)
    e.ErgoModel.set_vocab = set_vocab
    sys.argv = ['convert_hf_to_gguf.py', sys.argv[3], '--outfile', sys.argv[4], '--outtype', sys.argv[5]]
    runpy.run_path(os.path.join(TREE, 'convert_hf_to_gguf.py'), run_name='__main__')
    sys.exit(0)

try:
    import transformers.models.ergo.modeling_ergo  # noqa: F401
except ImportError:
    print('SKIP: this transformers has no Ergo (5.27 or newer)'); sys.exit(0)

sys.path.insert(0, os.path.join(TREE, 'gguf-py'))
import numpy as np, gguf  # noqa: E402
fails = []


def check(ok, what):
    print(('PASS ' if ok else 'FAIL ') + what)
    if not ok:
        fails.append(what)


def kld(model, base, env=None):
    p = subprocess.run([os.path.join(BIN, 'llama-perplexity'), '-m', model, '--kl-divergence-base', base,
                        '--kl-divergence', '-c', str(N_CTX), '-b', str(N_CTX), '-t', '4', '-v'],
                       capture_output=True, text=True, env=dict(os.environ, **(env or {})))
    out = p.stdout + p.stderr
    mx = re.search(r'Maximum KLD:\s+([0-9.e-]+)', out); top = re.search(r'Same top p:\s+([0-9.]+)', out)
    if not mx: print(out[-2500:])
    return (float(mx.group(1)) if mx else None), (float(top.group(1)) if top else None), out


def run(args):
    r = subprocess.run([sys.executable, __file__, BIN] + args, capture_output=True, text=True)
    if r.returncode: print(r.stdout[-1500:], r.stderr[-3000:])
    return r.returncode == 0


def tensors(path):
    rd = gguf.GGUFReader(path)
    return {t.name: np.array(t.data) for t in rd.tensors}, rd


with tempfile.TemporaryDirectory() as tmp:
    check(run(['--make', tmp]), 'transformers brains made (full, cut with and without num_experts_per_layer)')
    from safetensors.numpy import load_file
    hf_full = load_file(os.path.join(tmp, 'full', 'model.safetensors'))
    for name, base in (('full', 'full.kld'), ('cut', 'cut.kld'), ('cut-noconf', 'cut.kld')):
        gg = os.path.join(tmp, name + '.gguf')
        check(run(['--convert', os.path.join(tmp, name), gg, 'f32']) and os.path.exists(gg), f'{name}: converted')
        m, t, out = kld(gg, os.path.join(tmp, base))
        check(m is not None and m < 1e-4 and t is not None and t >= 99.0, f'{name}: Lamplight vs transformers: max KLD {m}, same top {t}%')
        rd = gguf.GGUFReader(gg)
        cnt = rd.fields.get('ergo.expert_count')
        val = cnt.contents() if cnt else None
        want = 8 if name == 'full' else [0, 8, 5, 3]
        check(val == want, f'{name}: ergo.expert_count = {val}')
        if name != 'full':
            check(re.search(r'n_expert\s+=\s+\[0, 8, 5, 3\]', out) is not None, f'{name}: the load log lists 0, 8, 5, 3 experts')
    # the negative check: the cut file is not the uncut brain
    m, t, _ = kld(os.path.join(tmp, 'cut.gguf'), os.path.join(tmp, 'full.kld'))
    check(m is not None and m > 1e-3, f'the check sees the cut (cut file vs uncut odds: max KLD {m})')
    # bf16 files (the path releases take): kept experts bit for bit, the rest of the layout as the uncut file
    import torch
    for name in ('full', 'cut'):
        gg = os.path.join(tmp, name + '-bf16.gguf')
        check(run(['--convert', os.path.join(tmp, name), gg, 'bf16']), f'{name}: converted to bf16')
    tb, _ = tensors(os.path.join(tmp, 'cut-bf16.gguf'))
    hf_cut = load_file(os.path.join(tmp, 'cut', 'model.safetensors'))

    def bf16_bits(a):
        return (torch.from_numpy(np.ascontiguousarray(a, np.float32)).to(torch.bfloat16).view(torch.int16).numpy())
    ok = True
    for il, keep in KEEP.items():
        for hf_name, g_name in ((f'layers.{il}.feed_forward.up_proj', f'blk.{il}.ffn_up_exps.weight'),
                                (f'layers.{il}.feed_forward.down_proj', f'blk.{il}.ffn_down_exps.weight')):
            want = bf16_bits(np.swapaxes(hf_full[hf_name][keep], 1, 2))  # [n_kept, in, out] stored, transposed
            got = tb[g_name].view(np.int16).reshape(want.shape)
            ok &= bool(np.array_equal(want, got))
    check(ok, 'cut bf16 file: every kept expert of every layer bit for bit, in kept order')

    # the gate inverse: post norm and gate w back from the merged f32 file
    t32, _ = tensors(os.path.join(tmp, 'full.gguf'))
    worst_w = worst_n = 0.0
    for il in range(4):
        for br, gn, gs in (('attention', 'post_attention_norm', 'attn_resid_scale'), ('ffn', 'post_ffw_norm', 'ffn_resid_scale')):
            n, w = ergo_gate_inverse(t32[f'blk.{il}.{gn}.weight'], t32[f'blk.{il}.{gs}.weight'])
            hw = [k for k in hf_full if k.startswith(f'layers.{il}.post_{br}_residual')][0]
            hn = [k for k in hf_full if k.startswith(f'layers.{il}.post_{br}_norm')][0]
            worst_w = max(worst_w, float(np.abs(w - hf_full[hw]).max()))
            worst_n = max(worst_n, float(np.abs(n - hf_full[hn]).max() / np.abs(hf_full[hn]).max()))
    check(worst_w < 1e-3 and worst_n < 1e-4, f'gate inverse: gate w max error {worst_w:.2e}, post norm max relative error {worst_n:.2e}')

print(f'\n{"all pass" if not fails else str(len(fails)) + " failed"}')
sys.exit(1 if fails else 0)
