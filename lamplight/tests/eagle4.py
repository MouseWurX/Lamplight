#!/usr/bin/env python3
# Lamplight 0263 eagle4-drafter test. Tiny random brains, nothing downloaded.
#   python3 lamplight/tests/eagle4.py <llama.cpp checkout with the patches, built> [work folder]
# It checks that:
#   - one EAGLE-4 step (encoder: each tap normalised, then fc; decoder: the eagle3 layer, the normalised output carried
#     on, the candidate head) gives what a numpy copy of FLYX's reference step gives (enwove/flyx, Apache-2.0,
#     python/reference/flyx_ref/eagle4.py), with a sliding window of 2 over 3 rows: the carried output, and the
#     logits (only the candidates finite, each the full head's score)
#   - llama-server drafts with it (--spec-type draft-eagle3) and writes the same greedy words as without drafts
#   - the converter turns a LlamaForCausalLMEagle4 checkpoint into that file: taps = ids + 1, the per-tap norms as one
#     vector, the candidate head, the keys (needs torch and safetensors; skipped without them)
import json, os, re, subprocess, sys, tempfile, time, urllib.request
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: eagle4.py <llama.cpp checkout, built> [work folder]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='eagle4-')
os.makedirs(WORK, exist_ok=True)
BIN = os.path.join(SRC, 'build', 'bin')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''))
    fails += not ok

subprocess.run([os.path.join(BIN, 'test-llama-archs'), '-a', '^qwen3$', '-d', '0.5', '-o', WORK + os.sep],
               check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
target = os.path.join(WORK, 'qwen3-dense.gguf')
tr = GGUFReader(target)
E = int(tr.fields['qwen3.embedding_length'].contents())
V = len(tr.fields['tokenizer.ggml.tokens'].data)
TAPS, FF, H, KV, HD, RANK, NC, WIN = [0, 1], 96, 4, 2, 32, 16, 8, 2

def write_draft(path, seed):
    w = GGUFWriter(path, 'eagle3'); P = 'eagle3.'
    for k, v in (('context_length', 256), ('embedding_length', E), ('block_count', 1), ('feed_forward_length', FF),
                 ('attention.head_count', H), ('attention.head_count_kv', KV), ('attention.key_length', HD),
                 ('attention.value_length', HD), ('rope.dimension_count', HD), ('target_hidden_size', E),
                 ('candidate_count', NC), ('attention.sliding_window', WIN)):
        w.add_uint32(P + k, v)
    w.add_float32(P + 'attention.layer_norm_rms_epsilon', 1e-6); w.add_float32(P + 'rope.freq_base', 10000.0)
    w.add_array(P + 'target_layers', TAPS)
    w.add_bool(P + 'norm_per_tap', True); w.add_bool(P + 'norm_output', True)
    for f in tr.fields.values():
        if f.name.startswith('tokenizer.'):
            t = f.types[0]
            w.add_array(f.name, f.contents()) if t == GGUFValueType.ARRAY else w.add_key_value(f.name, f.contents(), t)
    g = np.random.default_rng(seed)
    W = {}
    def T(name, *ne, s=0.1, around_one=False):
        shape = tuple(reversed(ne))
        a = (1.0 + g.standard_normal(shape) * 0.1 if around_one else g.standard_normal(shape) * s).astype(np.float32)
        W[name] = a; w.add_tensor(name, a)
    T('fc.weight', len(TAPS) * E, E, s=0.08); T('enc.output_norm.weight', len(TAPS) * E, around_one=True)
    b = 'blk.0.'
    T(b + 'attn_norm.weight', E, around_one=True); T(b + 'attn_norm_2.weight', E, around_one=True)
    T(b + 'attn_q.weight', 2 * E, H * HD); T(b + 'attn_k.weight', 2 * E, KV * HD); T(b + 'attn_v.weight', 2 * E, KV * HD)
    T(b + 'attn_output.weight', H * HD, E); T(b + 'ffn_norm.weight', E, around_one=True)
    T(b + 'ffn_gate.weight', E, FF); T(b + 'ffn_up.weight', E, FF); T(b + 'ffn_down.weight', FF, E)
    T('output_norm.weight', E, around_one=True); T('output.weight', E, V, s=0.3)
    T('cand_down.weight', E, RANK, s=0.3); T('cand_up.weight', RANK, V, s=0.3)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    return W

draft = os.path.join(WORK, 'eagle4.gguf')
W = write_draft(draft, 4)

# ---- 1. one step against the reference ----------------------------------------------------------------------------
exe = os.path.join(WORK, 'eagle4-step')
subprocess.run(['c++', '-O2', '-std=c++17', '-I', os.path.join(SRC, 'include'), '-I', os.path.join(SRC, 'ggml', 'include'),
                os.path.join(HERE, 'eagle4-step.cpp'), '-L', BIN, '-lllama', '-lggml', '-lggml-base',
                '-Wl,-rpath,' + BIN, '-o', exe], check=True)
out = os.path.join(WORK, 'step.bin')
r = subprocess.run([exe, target, draft, out], capture_output=True, text=True)
check('the EAGLE-4 file loads and runs a step', r.returncode == 0, r.stderr[-800:])
if r.returncode == 0:
    raw = open(out, 'rb').read()
    n_enc, n_embd, n_vocab = np.frombuffer(raw[:12], np.int32)
    a = np.frombuffer(raw[12:], np.float32)
    R = 3
    feat, a = a[:R * n_enc].reshape(R, n_enc), a[R * n_enc:]
    h_got, a = a[:R * n_embd].reshape(R, n_embd), a[R * n_embd:]
    g_got, a = a[:R * n_embd].reshape(R, n_embd), a[R * n_embd:]
    lg_got = a[:R * n_vocab].reshape(R, n_vocab)
    f64 = lambda x: np.asarray(x, np.float64)
    rms = lambda x, w: x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6) * w
    embed = f64(next(t for t in tr.tensors if t.name == 'token_embd.weight').data).reshape(V, E)
    taps = f64(feat).reshape(R, len(TAPS), E)
    normed = rms(taps, f64(W['enc.output_norm.weight']).reshape(len(TAPS), E)).reshape(R, -1)
    h = normed @ f64(W['fc.weight']).T
    check('encoder: the hidden h = fc(each tap normalised)', np.abs(h - h_got).max() < 1e-3, f'{np.abs(h - h_got).max():.3g}')
    toks = [5, 17, 33]
    x = np.concatenate([rms(embed[toks], f64(W['blk.0.attn_norm.weight'])), rms(f64(h_got), f64(W['blk.0.attn_norm_2.weight']))], -1)
    q = (x @ f64(W['blk.0.attn_q.weight']).T).reshape(R, H, HD)
    k = (x @ f64(W['blk.0.attn_k.weight']).T).reshape(R, KV, HD)
    v = (x @ f64(W['blk.0.attn_v.weight']).T).reshape(R, KV, HD)
    def rope_norm(t):  # llama.cpp's NORM rotary (adjacent pairs; the converter permutes HF's NeoX halves into it)
        o = t.copy()
        for p in range(R):
            for i in range(HD // 2):
                th = p * 10000.0 ** (-2 * i / HD)
                c, s = np.cos(th), np.sin(th)
                x0, x1 = t[p, :, 2 * i], t[p, :, 2 * i + 1]
                o[p, :, 2 * i], o[p, :, 2 * i + 1] = x0 * c - x1 * s, x0 * s + x1 * c
        return o
    q, k = rope_norm(q), rope_norm(k)
    att = np.zeros((R, H, HD))
    for p in range(R):
        keys = [j for j in range(R) if j <= p and p - j < WIN]   # the window: positions less than WIN before it
        for hh in range(H):
            kvh = hh // (H // KV)
            s = np.array([q[p, hh] @ k[j, kvh] for j in keys]) / np.sqrt(HD)
            s = np.exp(s - s.max()); s /= s.sum()
            att[p, hh] = sum(s[i] * v[j, kvh] for i, j in enumerate(keys))
    res = f64(h_got) + att.reshape(R, -1) @ f64(W['blk.0.attn_output.weight']).T
    t = rms(res, f64(W['blk.0.ffn_norm.weight']))
    gate = t @ f64(W['blk.0.ffn_gate.weight']).T
    res = res + ((gate / (1 + np.exp(-gate))) * (t @ f64(W['blk.0.ffn_up.weight']).T)) @ f64(W['blk.0.ffn_down.weight']).T
    g = rms(res, f64(W['output_norm.weight']))
    check('decoder: the carried output g = norm(layer output) (window 2)', np.abs(g - g_got).max() < 2e-3, f'{np.abs(g - g_got).max():.3g}')
    rough = (f64(g_got) @ f64(W['cand_down.weight']).T) @ f64(W['cand_up.weight']).T
    full = f64(g_got) @ f64(W['output.weight']).T
    ok_c = ok_s = ok_d = 0
    for p in range(R):
        cands = set(np.argsort(-rough[p], kind='stable')[:NC].tolist())
        finite = set(np.nonzero(np.isfinite(lg_got[p]))[0].tolist())
        ok_c += finite == cands
        ok_s += all(abs(lg_got[p, c] - full[p, c]) < 2e-3 for c in finite)
        ok_d += int(np.argmax(lg_got[p])) == max(cands, key=lambda c: (full[p, c], -c))
    check('candidate head: only the rank-r head\'s best 8 are finite', ok_c == R, f'{ok_c}/{R}')
    check('candidate head: each scored by the full head', ok_s == R, f'{ok_s}/{R}')
    check('the draft is the best candidate', ok_d == R, f'{ok_d}/{R}')

# ---- 2. the server --------------------------------------------------------------------------------------------------
PROMPTS = ['hello world this is', 'one two three four five six seven eight nine ten']
port = [19100]
def run(tag, args, env_extra={}):
    port[0] += 1
    log = os.path.join(WORK, f'{tag}.log')
    p = subprocess.Popen([os.path.join(BIN, 'llama-server'), '-m', target, '-c', '512', '-np', '1', '-t', '2',
                          '--port', str(port[0])] + args, stdout=subprocess.DEVNULL, stderr=open(log, 'w'),
                         env={**os.environ, **env_extra})
    res = None
    try:
        for _ in range(300):
            try:
                urllib.request.urlopen(f'http://127.0.0.1:{port[0]}/health', timeout=1).read(); break
            except Exception:
                if p.poll() is not None: break
                time.sleep(0.3)
        if p.poll() is None:
            res = []
            for pr in PROMPTS:
                body = {'prompt': pr, 'n_predict': 48, 'temperature': 0.0, 'cache_prompt': False, 'n_probs': 1}
                d = json.loads(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port[0]}/completion',
                    json.dumps(body).encode(), {'Content-Type': 'application/json'}), timeout=300).read())
                toks = json.loads(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port[0]}/tokenize',
                    json.dumps({'content': pr, 'add_special': True}).encode(), {'Content-Type': 'application/json'}),
                    timeout=60).read())['tokens']
                res.append((d['content'], d.get('timings', {}).get('draft_n', 0),
                            toks + [c['id'] for c in d.get('completion_probabilities', [])]))
    finally:
        p.terminate()
        try: p.wait(timeout=30)
        except subprocess.TimeoutExpired: p.kill(); p.wait()
    return res, open(log).read()

ref, _ = run('ref', [])
spec, log = run('eagle4', ['-md', draft, '--spec-type', 'draft-eagle3', '--spec-draft-n-max', '4'])
check('server: it drafts', spec is not None and sum(n for _, n, _ in spec) > 0, log[-600:])
words = lambda o: [c for c, _, _ in o] if o else None
check('server: the same greedy words as without drafts', words(spec) is not None and words(spec) == words(ref))

# Lamplight 0264: EAGLE-2 trees (LLAMA_SPEC_TREE=15, beam 4 x 10 steps), plain and with the answer planted on paths
TREE = {'LLAMA_SPEC_TREE': '15', 'LLAMA_TRACE': '1'}
tree, log_t = run('eagle4-tree', ['-md', draft, '--spec-type', 'draft-eagle3', '--spec-draft-n-max', '15'], TREE)
n_tree = len(re.findall(r'tree round: 15 guesses', log_t))
check('server: EAGLE-4 tree rounds of 15 guesses', n_tree > 0, log_t[-800:])
check('server: EAGLE-4 trees, the same greedy words', words(tree) == words(ref), f'{words(tree)} vs {words(ref)}')
truth = os.path.join(WORK, 'truth.txt')
open(truth, 'w').write('\n'.join(' '.join(map(str, ids)) for _, _, ids in ref) + '\n')
deep, log_d = run('eagle4-tree-deep', ['-md', draft, '--spec-type', 'draft-eagle3', '--spec-draft-n-max', '15'],
                  {**TREE, 'LLAMA_SPEC_TREE_TEST_TRUTH': truth})
kept_n = [int(m) for m in re.findall(r'tree round: \d+ guesses, \d+ after the anchor, (\d+) kept', log_d)]
print(f'  EAGLE-4 trees: {n_tree} rounds; planted: {len(kept_n)} rounds, kept per round {sorted(set(kept_n))}')
check('server: planted EAGLE-4 trees keep 2 or more guesses in a round', max(kept_n, default=0) >= 2, log_d[-600:])
check('server: planted EAGLE-4 trees, the same greedy words', words(deep) == words(ref))

# ---- 3. the converter -----------------------------------------------------------------------------------------------
try:
    import torch
    from safetensors.torch import save_file
except ImportError:
    print('SKIP converter (needs torch and safetensors)')
    torch = None
if torch is not None:
    hf, tgt_dir = os.path.join(WORK, 'hf-eagle4'), os.path.join(WORK, 'hf-target')
    os.makedirs(hf, exist_ok=True); os.makedirs(tgt_dir, exist_ok=True)
    HH = 64; ids = [0, 2]
    json.dump({'architectures': ['LlamaForCausalLM'], 'model_type': 'llama', 'hidden_size': HH, 'num_hidden_layers': 4,
               'num_attention_heads': 4, 'num_key_value_heads': 2, 'intermediate_size': 96, 'vocab_size': V,
               'rms_norm_eps': 1e-6, 'rope_theta': 10000.0}, open(os.path.join(tgt_dir, 'config.json'), 'w'))
    cfg = {'architectures': ['LlamaForCausalLMEagle4'], 'model_type': 'llama', 'hidden_size': HH, 'num_hidden_layers': 1,
           'num_attention_heads': 4, 'num_key_value_heads': 2, 'head_dim': 16, 'intermediate_size': 96, 'vocab_size': V,
           'rms_norm_eps': 1e-6, 'hidden_act': 'silu', 'tie_word_embeddings': False, 'fc_norm': True, 'norm_output': True,
           'eagle_config': {'use_aux_hidden_state': True, 'eagle_aux_hidden_state_layer_ids': ids},
           'rope_parameters': {'rope_type': 'default', 'rope_theta': 10000.0}, 'max_position_embeddings': 256,
           'layer_types': ['sliding_attention'], 'use_sliding_window': True, 'sliding_window': 64,
           'efficient_lm_head_config': {'type': 'low_rank', 'rank': 8, 'num_candidates': 4}}
    json.dump(cfg, open(os.path.join(hf, 'config.json'), 'w'))
    gen = torch.Generator().manual_seed(1)
    rnd = lambda *s: torch.randn(*s, generator=gen) * 0.1
    sd = {'fc.weight': rnd(HH, 2 * HH), 'fc_norm.0.weight': rnd(HH) + 1, 'fc_norm.1.weight': rnd(HH) + 2,
          'layers.0.input_layernorm.weight': rnd(HH) + 1, 'layers.0.hidden_norm.weight': rnd(HH) + 1,
          'layers.0.post_attention_layernorm.weight': rnd(HH) + 1,
          'layers.0.self_attn.q_proj.weight': rnd(64, 2 * HH), 'layers.0.self_attn.k_proj.weight': rnd(32, 2 * HH),
          'layers.0.self_attn.v_proj.weight': rnd(32, 2 * HH), 'layers.0.self_attn.o_proj.weight': rnd(HH, 64),
          'layers.0.mlp.gate_proj.weight': rnd(96, HH), 'layers.0.mlp.up_proj.weight': rnd(96, HH),
          'layers.0.mlp.down_proj.weight': rnd(HH, 96), 'norm.weight': rnd(HH) + 1, 'lm_head.weight': rnd(V, HH),
          'efficient_lm_head_down_proj.weight': rnd(8, HH), 'efficient_lm_head.weight': rnd(V, 8),
          'embed_tokens.weight': rnd(V, HH)}
    save_file(sd, os.path.join(hf, 'model.safetensors'))
    outf = os.path.join(WORK, 'converted.gguf')
    # the converter reads the tokenizer from the target folder; this test has none, so a stand-in writes the words
    shim = ("import sys, runpy; sys.path.insert(0, sys.argv[1]); sys.argv = sys.argv[2:]\n"
            "import conversion.llama as L\n"
            "def vocab(self):\n"
            "    self.gguf_writer.add_tokenizer_model('gpt2'); self.gguf_writer.add_tokenizer_pre('default')\n"
            f"    self.gguf_writer.add_token_list([f't{{i}}' for i in range({V})]); self.gguf_writer.add_token_types([1] * {V})\n"
            "L.LlamaModel.set_vocab = vocab\n"
            "runpy.run_path(sys.argv[0], run_name='__main__')\n")
    rc = subprocess.run([sys.executable, '-c', shim, SRC, os.path.join(SRC, 'convert_hf_to_gguf.py'), hf,
                         '--target-model-dir', tgt_dir, '--outfile', outf, '--outtype', 'f32'], capture_output=True, text=True)
    check('converter: LlamaForCausalLMEagle4 converts', rc.returncode == 0, (rc.stdout + rc.stderr)[-1500:])
    if rc.returncode == 0:
        cr = GGUFReader(outf)
        fld = lambda n: cr.fields[n].contents() if n in cr.fields else None
        T = {t.name: np.array(t.data) for t in cr.tensors}
        check('converter: eagle3 file, taps = ids + 1', fld('general.architecture') == 'eagle3' and list(fld('eagle3.target_layers')) == [1, 3],
              f"{fld('general.architecture')} {fld('eagle3.target_layers')}")
        check('converter: the EAGLE-4 keys', fld('eagle3.norm_per_tap') is True and fld('eagle3.norm_output') is True and
              fld('eagle3.candidate_count') == 4 and fld('eagle3.attention.sliding_window') == 64)
        norms = T.get('enc.output_norm.weight')
        check('converter: per-tap norms as one vector in tap order', norms is not None and
              np.allclose(norms.reshape(-1), torch.cat([sd['fc_norm.0.weight'], sd['fc_norm.1.weight']]).numpy()))
        check('converter: the candidate head', 'cand_down.weight' in T and 'cand_up.weight' in T and
              np.allclose(T['cand_down.weight'].reshape(8, HH), sd['efficient_lm_head_down_proj.weight'].numpy()) and
              np.allclose(T['cand_up.weight'].reshape(V, 8), sd['efficient_lm_head.weight'].numpy()))
        check('converter: no copy of the target\'s embeddings', 'token_embd.weight' not in T)

print('all passed' if fails == 0 else f'{fails} failed')
sys.exit(1 if fails else 0)
