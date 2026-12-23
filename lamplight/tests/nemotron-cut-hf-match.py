#!/usr/bin/env python3
"""Lamplight 0396 check: cut Nemotron-H MoE brains (WickTrim, Forge): a different expert count per MoE layer.

Nemotron-Labs Cascade 3 and Nemotron 3 Nano are `NemotronHForCausalLM` (GGUF arch `nemotron_h_moe`). A tiny random
one is made with transformers' own NemotronHForCausalLM (Mamba-2, attention and MoE layers, sigmoid router with a
correction bias, one shared expert, relu^2 experts), converted with our converter, and must give the same odds in
Lamplight as in transformers (float32 both sides, 2 chunks of 256 tokens). Then the same brain cut: experts taken out
of each MoE layer (a different count per layer), written the way WickTrim / a Forge writes it (only the kept experts
stored, numbered 0..n-1 in kept order, router rows and correction bias cut to match), with and without
"num_experts_per_layer" in config.json. The cut file must give the odds of the uncut transformers brain whose cut
experts are never picked (correction bias -1e4: the bias only chooses, the weights come from the unbiased sigmoid),
and must hold the kept experts bit for bit (bf16 file). Negative checks: the cut file against the uncut brain's odds
must differ, and a file whose count array disagrees with its router must be refused at load.

The copy cache and the other per-expert features refuse a cut brain (log line); they need a card, so that is not run.

usage: nemotron-cut-hf-match.py <build/bin>   (python with torch and transformers 5.27 or newer). Processor only.
"""
import json, os, re, runpy, struct, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.normpath(os.path.join(HERE, '..', '..'))
if os.path.isfile(os.path.join(TREE, 'llama.cpp', 'CMakeLists.txt')): TREE = os.path.join(TREE, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
BIN = sys.argv[1] if len(sys.argv) > 1 else sys.exit(__doc__)
N_CTX, N_CHUNK, VOCAB = 256, 2, 32000
BLOCKS = ['mamba', 'moe', 'attention', 'moe', 'mamba', 'moe']
# experts kept in each MoE layer of the cut brain; 8 experts, 2 picked for each word
KEEP = {1: [0, 1, 2, 3, 4, 5, 6, 7], 3: [1, 3, 4, 6, 7], 5: [0, 2, 5]}
WANT_COUNTS = [0, 8, 0, 5, 0, 3]


def kl_base(m, out):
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
    from transformers import NemotronHConfig, NemotronHForCausalLM
    out = sys.argv[3]
    # 'wide' (Lamplight 0410, nemotron-cut-trellis.py): expert rows shaped as Cascade's 2688 / 1856 in small: 384, a
    # multiple of 128, and 320, a multiple of 64 but not of 128
    wide = len(sys.argv) > 4 and sys.argv[4] == 'wide'
    torch.manual_seed(0)
    cfg = NemotronHConfig(vocab_size=VOCAB, hidden_size=384 if wide else 128, layers_block_type=BLOCKS, num_attention_heads=4,
                          num_key_value_heads=2, head_dim=32, mamba_num_heads=8, mamba_head_dim=16, n_groups=2,
                          ssm_state_size=16, conv_kernel=4, chunk_size=64, n_routed_experts=8, n_shared_experts=1,
                          moe_intermediate_size=320 if wide else 64, moe_shared_expert_intermediate_size=96, num_experts_per_tok=2,
                          routed_scaling_factor=2.5, n_group=1, topk_group=1, norm_topk_prob=True,
                          max_position_embeddings=4096, tie_word_embeddings=False)
    m = NemotronHForCausalLM(cfg).float().eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if 'e_score_correction_bias' in n: p.normal_(0, 0.05)
            elif n.endswith(('A_log', 'dt_bias', 'D', 'conv1d.bias')): continue  # transformers' own init
            elif p.dim() >= 2: p.normal_(0, 0.06)
            else: p.normal_(1.0, 0.1)                                         # norms around 1
    full = os.path.join(out, 'full'); m.save_pretrained(full)
    kl_base(m, os.path.join(out, 'full.kld'))
    # the uncut brain whose cut experts are never picked: the cut brain's reference
    with torch.no_grad():
        for il, keep in KEEP.items():
            b = m.model.layers[il].mixer.gate.e_score_correction_bias
            for e in range(cfg.n_routed_experts):
                if e not in keep: b[e] = -1e4
    kl_base(m, os.path.join(out, 'cut.kld'))
    # the cut brain as WickTrim / a Forge writes it: only the kept experts, renumbered in kept order
    sd = {}
    for f in sorted(os.listdir(full)):
        if f.endswith('.safetensors'): sd.update(load_file(os.path.join(full, f)))
    for il, keep in KEEP.items():
        pre = f'backbone.layers.{il}.mixer.'
        for k in list(sd):
            if k.startswith(pre + 'experts.'):
                del sd[k]
        full_sd = load_file(os.path.join(full, 'model.safetensors'))
        for new, old in enumerate(keep):
            for w in ('up_proj', 'down_proj'):
                sd[f'{pre}experts.{new}.{w}.weight'] = full_sd[f'{pre}experts.{old}.{w}.weight'].clone()
        for k in (pre + 'gate.weight', pre + 'gate.e_score_correction_bias'):
            sd[k] = sd[k].index_select(0, torch.tensor(keep)).contiguous()
    for variant, per_layer in (('cut', True), ('cut-noconf', False)):
        d = os.path.join(out, variant); os.makedirs(d, exist_ok=True)
        save_file(sd, os.path.join(d, 'model.safetensors'), metadata={'format': 'pt'})
        c = json.load(open(os.path.join(full, 'config.json')))
        if per_layer:
            c['num_experts_per_layer'] = WANT_COUNTS
        json.dump(c, open(os.path.join(d, 'config.json'), 'w'), indent=1)
    sys.exit(0)

if len(sys.argv) > 3 and sys.argv[2] == '--convert':  # child: our converter, the vocab from models/ (no tokenizer)
    sys.path.insert(0, TREE); sys.path.insert(0, os.path.join(TREE, 'gguf-py'))
    import gguf
    import conversion.nemotron as nm

    def set_vocab(self):
        f = gguf.GGUFReader(os.path.join(TREE, 'models', 'ggml-vocab-llama-spm.gguf')).fields
        w = self.gguf_writer
        w.add_tokenizer_model(f['tokenizer.ggml.model'].contents())
        w.add_token_list(f['tokenizer.ggml.tokens'].contents()); w.add_token_types(f['tokenizer.ggml.token_type'].contents())
        w.add_token_scores(f['tokenizer.ggml.scores'].contents()); w.add_bos_token_id(1); w.add_eos_token_id(2)
    nm.NemotronHModel.set_vocab = set_vocab
    sys.argv = ['convert_hf_to_gguf.py', sys.argv[3], '--outfile', sys.argv[4], '--outtype', sys.argv[5]]
    runpy.run_path(os.path.join(TREE, 'convert_hf_to_gguf.py'), run_name='__main__')
    sys.exit(0)

try:
    import transformers.models.nemotron_h.modeling_nemotron_h  # noqa: F401
except ImportError:
    print('SKIP: this transformers has no NemotronH'); sys.exit(0)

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
        cnt = rd.fields.get('nemotron_h_moe.expert_count')
        val = cnt.contents() if cnt else None
        want = 8 if name == 'full' else WANT_COUNTS
        check(val == want, f'{name}: nemotron_h_moe.expert_count = {val}')
        if name != 'full':
            check(re.search(r'n_expert\s+=\s+\[0, 8, 0, 5, 0, 3\]', out) is not None, f'{name}: the load log lists 0, 8, 0, 5, 0, 3 experts')
            check('Same top p' in out, f'{name}: runs with the cut layers')
    # the negative checks: the cut file is not the uncut brain; a count that disagrees with the router is refused
    m, t, _ = kld(os.path.join(tmp, 'cut.gguf'), os.path.join(tmp, 'full.kld'))
    check(m is not None and m > 1e-3, f'the check sees the cut (cut file vs uncut odds: max KLD {m})')
    from gguf.scripts.gguf_new_metadata import copy_with_new_metadata, MetadataDetails
    bad = os.path.join(tmp, 'bad.gguf')  # the cut file with layer 3's count said to be 6 (its router has 5 rows)
    rd = gguf.GGUFReader(os.path.join(tmp, 'cut.gguf'))
    wr = gguf.GGUFWriter(bad, arch=rd.fields['general.architecture'].contents(), endianess=rd.endianess)
    copy_with_new_metadata(rd, wr, {'nemotron_h_moe.expert_count': MetadataDetails(
        gguf.GGUFValueType.ARRAY, [0, 8, 0, 6, 0, 3], sub_type=gguf.GGUFValueType.UINT32)}, [])
    p = subprocess.run([os.path.join(BIN, 'llama-perplexity'), '-m', bad, '--kl-divergence-base',
                        os.path.join(tmp, 'cut.kld'), '--kl-divergence', '-c', str(N_CTX), '-t', '4'], capture_output=True, text=True)
    p.returncode = p.returncode if "router has 5 experts, the file's expert count says 6" in p.stdout + p.stderr else 0
    check(p.returncode != 0, 'a file whose router rows do not match its counts is refused at load')
    # bf16 files (the path releases take): kept experts bit for bit, in kept order
    import torch
    gg = os.path.join(tmp, 'cut-bf16.gguf')
    check(run(['--convert', os.path.join(tmp, 'cut'), gg, 'bf16']), 'cut: converted to bf16')
    tb, _ = tensors(gg)

    def bf16_bits(a):
        return torch.from_numpy(np.ascontiguousarray(a, np.float32)).to(torch.bfloat16).view(torch.int16).numpy()
    ok = True
    for il, keep in KEEP.items():
        for w, g in (('up_proj', 'ffn_up_exps'), ('down_proj', 'ffn_down_exps')):
            want = bf16_bits(np.stack([hf_full[f'backbone.layers.{il}.mixer.experts.{e}.{w}.weight'] for e in keep]))
            got = tb[f'blk.{il}.{g}.weight'].view(np.int16).reshape(want.shape)
            ok &= bool(np.array_equal(want, got))
    t32, _ = tensors(os.path.join(tmp, 'cut.gguf'))
    for il, keep in KEEP.items():  # router rows and correction bias, kept order (f32 file)
        ok &= bool(np.array_equal(hf_full[f'backbone.layers.{il}.mixer.gate.weight'][keep], t32[f'blk.{il}.ffn_gate_inp.weight'].reshape(len(keep), -1)))
        ok &= bool(np.array_equal(hf_full[f'backbone.layers.{il}.mixer.gate.e_score_correction_bias'][keep], t32[f'blk.{il}.exp_probs_b.bias'].reshape(-1)))
    check(ok, 'cut files: every kept expert bit for bit (bf16), router rows and bias exact (f32), in kept order')

print(f'\n{"all pass" if not fails else str(len(fails)) + " failed"}')
sys.exit(1 if fails else 0)
