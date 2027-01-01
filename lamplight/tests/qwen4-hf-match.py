#!/usr/bin/env python3
"""Lamplight 0276 check: tiny random Qwen 4 (dense) and Qwen 4 MoE brains made with transformers' own classes
(transformers #51678, commit e5f7ee3645 or later), converted with our converter, give the same odds in Lamplight
as in transformers (float32 both sides, 2 chunks of 256 tokens with an end-of-text inside, QSA budget 32 so the
sparse pick matters). A negative check (LLAMA_QWEN4_NORM_TOPK=0 on the MoE brain) must show a difference.

usage: qwen4-hf-match.py <build/bin>   (run with a python whose transformers has models/qwen4 and qwen4_moe)
Lamplight 0657: a third brain, `agnes`: the same Qwen 4 MoE class, its config.json rewritten to the names
Agnes-AI/Agnes-3.1-Flash publishes (agnes_moe, agnes_delta_attention, agnes_global_attention). Agnes's own model
code is transformers' Qwen 4 MoE code under other names (compared as text, Jan 2027), so none of it is run here.
Skips (exit 0) when transformers has no Qwen 4. Needs torch; processor only, ~2 minutes.
"""
import os, re, runpy, struct, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.normpath(os.path.join(HERE, '..', '..'))
if os.path.isfile(os.path.join(TREE, 'llama.cpp', 'CMakeLists.txt')): TREE = os.path.join(TREE, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
BIN = sys.argv[1]

if len(sys.argv) > 3 and sys.argv[2] == '--make':  # child: make one brain and its transformers KL base
    import numpy as np, torch
    kind, out = sys.argv[3], sys.argv[4]
    torch.manual_seed(0)
    common = dict(vocab_size=151936, hidden_size=256, num_hidden_layers=4,
                  layer_types=["linear_attention"] * 3 + ["full_attention"],
                  num_attention_heads=4, num_key_value_heads=2, head_dim=64, rms_norm_eps=1e-6, hidden_act="silu",
                  output_gate_type="sigmoid", hc_count=4, hc_lowrank=32,
                  linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=64, linear_value_head_dim=64,
                  linear_conv_kernel_dim=4, indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=64,
                  indexer_budget=32, indexer_compress_ratio=4, max_position_embeddings=4096,
                  eos_token_id=151643, bos_token_id=151643, tie_word_embeddings=False,
                  rope_parameters={"rope_type": "default", "rope_theta": 10000000.0, "partial_rotary_factor": 0.25,
                                   "mrope_section": [11, 11, 10], "mrope_interleaved": True})
    if kind == 'dense':
        from transformers.models.qwen4.configuration_qwen4 import Qwen4TextConfig as C
        from transformers.models.qwen4.modeling_qwen4 import Qwen4ForCausalLM as M
        cfg = C(intermediate_size=512, **common)
    else:
        from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig as C
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM as M
        cfg = C(num_experts=8, num_experts_per_tok=4, moe_intermediate_size=128, shared_expert_intermediate_size=128,
                ple_layer_ids=[2], ple_embed_dim=256, ple_conv_kernel_size=4, ngram_size=3, heads_per_ngram=8,
                ngram_vocab_size_base=2000, split_ngram_parts=4, **common)
    m = M(cfg).float().eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if p.dim() >= 2: p.normal_(0, 0.06)
            elif 'norm' in n: p.normal_(0, 0.1)
    m.save_pretrained(out)
    if kind == 'agnes':
        import json
        p = os.path.join(out, 'config.json'); j = json.load(open(p))
        j['architectures'], j['model_type'] = ['AgnesMoeForCausalLM'], 'agnes_moe_text'
        j['layer_types'] = ['agnes_delta_attention'] * 3 + ['agnes_global_attention']
        json.dump(j, open(p, 'w'))
    n_ctx, n_chunk = 256, 2
    toks = np.random.default_rng(3).integers(1000, 30000, size=n_ctx * n_chunk).astype(np.int32)
    toks[100] = toks[306] = 151643  # the n-gram hash restarts after an end-of-text
    nv = 2 * ((cfg.vocab_size + 1) // 2) + 4
    with open(os.path.join(out, 'hf.kld'), 'wb') as f:  # llama-perplexity's --kl-divergence-base layout
        f.write(b'_logits_'); f.write(struct.pack('<Iii', n_ctx, cfg.vocab_size, n_chunk)); f.write(toks.tobytes())
        for c in range(n_chunk):
            with torch.no_grad():
                lg = m(input_ids=torch.tensor(toks[c * n_ctx:(c + 1) * n_ctx], dtype=torch.long)[None]).logits[0].double().numpy()
            for i in range(n_ctx // 2, n_ctx - 1):
                l = lg[i]; mx = l.max(); mn = max(l.min(), mx - 16); lse = np.log(np.exp(l - mx).sum())
                scale = np.float32((mx - mn) / 65535.0)
                rec = np.zeros(nv, np.uint16); rec[:4].view(np.float32)[:] = [scale, np.float32(mn - mx - lse)]
                rec[4:4 + len(l)] = np.where(l > mn, np.rint((l - mn) / scale), 0).astype(np.uint16)
                f.write(rec.tobytes())
    sys.exit(0)

if len(sys.argv) > 3 and sys.argv[2] == '--convert':  # child: our converter, the vocab from models/ (no HF tokenizer)
    sys.path.insert(0, TREE); sys.path.insert(0, os.path.join(TREE, 'gguf-py'))
    import gguf
    import conversion.qwen4exp as q

    def set_vocab(self):
        f = gguf.GGUFReader(os.path.join(TREE, 'models', 'ggml-vocab-qwen35.gguf')).fields
        w = self.gguf_writer
        w.add_tokenizer_model(f['tokenizer.ggml.model'].contents()); w.add_tokenizer_pre(f['tokenizer.ggml.pre'].contents())
        w.add_token_list(f['tokenizer.ggml.tokens'].contents()); w.add_token_types(f['tokenizer.ggml.token_type'].contents())
        w.add_token_merges(f['tokenizer.ggml.merges'].contents()); w.add_eos_token_id(151643); w.add_bos_token_id(151643)
    q.Qwen4ExpTextModel.set_vocab = set_vocab
    sys.argv = ['convert_hf_to_gguf.py', sys.argv[3], '--outfile', sys.argv[4], '--outtype', 'f32', '--no-mtp']
    runpy.run_path(os.path.join(TREE, 'convert_hf_to_gguf.py'), run_name='__main__')
    sys.exit(0)

try:
    import transformers.models.qwen4.modeling_qwen4  # noqa: F401
    import transformers.models.qwen4_moe.modeling_qwen4_moe  # noqa: F401
except ImportError:
    print('SKIP: this transformers has no Qwen 4 (needs #51678)'); sys.exit(0)

fails = []


def check(ok, what):
    print(('PASS ' if ok else 'FAIL ') + what)
    if not ok:
        fails.append(what)


def kld(model, base, env=None):
    p = subprocess.run([os.path.join(BIN, 'llama-perplexity'), '-m', model, '--kl-divergence-base', base,
                        '--kl-divergence', '-c', '256', '-b', '256', '-t', '4'],
                       capture_output=True, text=True, env=dict(os.environ, **(env or {})))
    out = p.stdout + p.stderr
    mx = re.search(r'Maximum KLD:\s+([0-9.e-]+)', out); top = re.search(r'Same top p:\s+([0-9.]+)', out)
    if not mx: print(out[-1500:])
    return (float(mx.group(1)) if mx else None), (float(top.group(1)) if top else None)


with tempfile.TemporaryDirectory() as tmp:
    for kind in ('dense', 'moe', 'agnes'):
        hf, gg = os.path.join(tmp, kind), os.path.join(tmp, kind + '.gguf')
        r = subprocess.run([sys.executable, __file__, BIN, '--make', kind, hf], capture_output=True, text=True)
        check(r.returncode == 0, f'{kind}: transformers brain made'); print(r.stderr[-800:]) if r.returncode else None
        r = subprocess.run([sys.executable, __file__, BIN, '--convert', hf, gg], capture_output=True, text=True)
        check(r.returncode == 0 and os.path.exists(gg), f'{kind}: converted'); print(r.stderr[-1500:]) if r.returncode else None
        m, t = kld(gg, os.path.join(hf, 'hf.kld'))
        check(m is not None and m < 1e-4 and t is not None and t >= 99.8, f'{kind}: Lamplight vs transformers: max KLD {m}, same top {t}%')
        if kind == 'moe':
            m, t = kld(gg, os.path.join(hf, 'hf.kld'), {'LLAMA_QWEN4_NORM_TOPK': '0'})
            check(m is not None and m > 1e-3, f'moe: the check sees a change (LLAMA_QWEN4_NORM_TOPK=0: max KLD {m})')

print(f'\n{"all pass" if not fails else str(len(fails)) + " failed"}')
sys.exit(1 if fails else 0)
