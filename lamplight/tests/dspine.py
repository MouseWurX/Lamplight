#!/usr/bin/env python3
# Lamplight 0265 dspine-drafter test. Tiny random brains, nothing downloaded.
#   python3 lamplight/tests/dspine.py <llama.cpp checkout with the patches, built> [work folder]
# It checks that:
#   - a DSpine block (causal attention over the context and the block, the code bridge after each of 2 layers) gives
#     the lattice a float64 copy of FLYX's reference gives (enwove/flyx, Apache-2.0,
#     python/reference/flyx_ref/dspine.py): each row's top-k candidates, and each candidate's score after each
#     candidate of the row before (the anchor for row 1), the last write redone with that token's code; the greedy
#     walk over the lattice drafts the reference's drafts
#   - llama-server drafts with it (--spec-type draft-dflash) and writes the same greedy words as without drafts, as
#     chains and as LLAMA_SPEC_TREE=15 trees
#   - the converter turns a DSpineDraftModel checkpoint into that file: the reads and writes split per layer, the
#     codebook and gate, the keys; a version tensor that is not 1 is refused (needs torch and safetensors)
import json, os, re, subprocess, sys, tempfile, time, urllib.request
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: dspine.py <llama.cpp checkout, built> [work folder]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='dspine-')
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
NL = int(tr.fields['qwen3.block_count'].contents())
TT = {t.name: t for t in tr.tensors}
L, FF, H, KV, HD, C, R, K, BLOCK, BEPS = 2, 96, 4, 2, 32, 24, 12, 6, 8, 1e-6
TAPS = [1, NL - 1]

def write_draft(path, seed):
    w = GGUFWriter(path, 'dflash'); P = 'dflash.'
    for k, v in (('context_length', 1024), ('embedding_length', E), ('block_count', L), ('feed_forward_length', FF),
                 ('attention.head_count', H), ('attention.head_count_kv', KV), ('attention.key_length', HD),
                 ('attention.value_length', HD), ('rope.dimension_count', HD), ('block_size', BLOCK), ('selector_top_k', K)):
        w.add_uint32(P + k, v)
    w.add_float32(P + 'attention.layer_norm_rms_epsilon', 1e-6); w.add_float32(P + 'rope.freq_base', 10000.0)
    w.add_float32(P + 'dspine.bridge_eps', BEPS); w.add_bool(P + 'attention.causal', True)
    w.add_array(P + 'target_layers', TAPS)
    for f in tr.fields.values():
        if f.name.startswith('tokenizer.'):
            t = f.types[0]
            w.add_array(f.name, f.contents()) if t == GGUFValueType.ARRAY else w.add_key_value(f.name, f.contents(), t)
    w.add_uint32('tokenizer.ggml.mask_token_id', V - 1)
    g = np.random.default_rng(seed)
    W = {}
    def T(name, *ne, s=0.1, around_one=False):
        shape = tuple(reversed(ne))
        a = (1.0 + g.standard_normal(shape) * 0.1 if around_one else g.standard_normal(shape) * s).astype(np.float32)
        W[name] = a; w.add_tensor(name, a)
    T('fc.weight', len(TAPS) * E, E, s=0.08); T('enc.output_norm.weight', E, around_one=True)
    for i in range(L):
        b = f'blk.{i}.'
        T(b + 'attn_norm.weight', E, around_one=True)
        T(b + 'attn_q.weight', E, H * HD); T(b + 'attn_k.weight', E, KV * HD); T(b + 'attn_v.weight', E, KV * HD)
        T(b + 'attn_output.weight', H * HD, E)
        T(b + 'attn_q_norm.weight', HD, around_one=True); T(b + 'attn_k_norm.weight', HD, around_one=True)
        T(b + 'ffn_norm.weight', E, around_one=True)
        T(b + 'ffn_gate.weight', E, FF); T(b + 'ffn_up.weight', E, FF); T(b + 'ffn_down.weight', FF, E)
        T(b + 'dspine_read.weight', E, C, s=0.3); T(b + 'dspine_write.weight', R, E, s=0.6)
    T('output_norm.weight', E, around_one=True)
    T('dspine_codebook.weight', C, V, s=0.4); T('dspine_gate.weight', C, R, s=0.4); T('dspine_gate.bias', R, s=0.4)
    T('dspine_pred.weight', C, R, s=0.4); T('dspine_prev.weight', C, R, s=0.4)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    return W

draft = os.path.join(WORK, 'dspine.gguf')
W = write_draft(draft, 7)

# ---- 1. one block against the reference -----------------------------------------------------------------------------
exe = os.path.join(WORK, 'dspine-step')
subprocess.run(['c++', '-O2', '-std=c++17', '-I', os.path.join(SRC, 'include'), '-I', os.path.join(SRC, 'ggml', 'include'),
                os.path.join(HERE, 'dspine-step.cpp'), '-L', BIN, '-lllama', '-lggml', '-lggml-base',
                '-Wl,-rpath,' + BIN, '-o', exe], check=True)
f64 = lambda x: np.asarray(x, np.float64)
Wd = {k: f64(v) for k, v in W.items()}
embed = f64(np.array(TT['token_embd.weight'].data)).reshape(V, E)
head = f64(np.array(TT['output.weight'].data)).reshape(V, E) if 'output.weight' in TT else embed
rms = lambda x, w, eps=1e-6: x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w

def rope(t, pos):  # NeoX halves
    o = t.copy(); half = HD // 2
    for r, p in enumerate(pos):
        th = p * 10000.0 ** (-2 * np.arange(half) / HD)
        c, s = np.cos(th), np.sin(th)
        x0, x1 = t[r, :, :half], t[r, :, half:]
        o[r, :, :half], o[r, :, half:] = x0 * c - x1 * s, x0 * s + x1 * c
    return o

def reference(feat, anchor, rows, window=0):
    n_ctx = feat.shape[0]
    g = rms(feat @ Wd['fc.weight'].T, Wd['enc.output_norm.weight'])
    Kc, Vc = [], []
    for i in range(L):
        b = f'blk.{i}.'
        k = rms((g @ Wd[b + 'attn_k.weight'].T).reshape(n_ctx, KV, HD), Wd[b + 'attn_k_norm.weight'])
        Kc.append(rope(k, range(n_ctx))); Vc.append((g @ Wd[b + 'attn_v.weight'].T).reshape(n_ctx, KV, HD))
    toks = [anchor] + [V - 1] * (rows - 1)
    pos = list(range(n_ctx, n_ctx + rows))
    x = embed[toks]
    sq = np.sqrt(C)
    for i in range(L):
        b = f'blk.{i}.'
        h = rms(x, Wd[b + 'attn_norm.weight'])
        q = rope(rms((h @ Wd[b + 'attn_q.weight'].T).reshape(rows, H, HD), Wd[b + 'attn_q_norm.weight']), pos)
        k = rope(rms((h @ Wd[b + 'attn_k.weight'].T).reshape(rows, KV, HD), Wd[b + 'attn_k_norm.weight']), pos)
        v = (h @ Wd[b + 'attn_v.weight'].T).reshape(rows, KV, HD)
        Kall, Vall = np.concatenate([Kc[i], k]), np.concatenate([Vc[i], v])
        att = np.zeros((rows, H, HD))
        for r in range(rows):
            n_keys = n_ctx + r + 1                      # causal: the context and the block up to the row
            first = max(0, n_keys - window) if window else 0   # 0266: positions less than the window before it
            for hh in range(H):
                kvh = hh // (H // KV)
                s = Kall[first:n_keys, kvh] @ q[r, hh] / np.sqrt(HD)
                s = np.exp(s - s.max()); s /= s.sum()
                att[r, hh] = s @ Vall[first:n_keys, kvh]
        x = x + att.reshape(rows, -1) @ Wd[b + 'attn_output.weight'].T
        t = rms(x, Wd[b + 'ffn_norm.weight'])
        gt = t @ Wd[b + 'ffn_gate.weight'].T
        x = x + ((gt / (1 + np.exp(-gt))) * (t @ Wd[b + 'ffn_up.weight'].T)) @ Wd[b + 'ffn_down.weight'].T
        # the code bridge
        rr = np.sqrt((x * x).mean(-1))
        u = (x / (rr + BEPS)[:, None]) @ Wd[b + 'dspine_read.weight'].T
        code = sq * u / (np.linalg.norm(u, axis=-1) + BEPS)[:, None]
        code[0] = sq * Wd['dspine_codebook.weight'][anchor]
        gq = code @ Wd['dspine_gate.weight'].T + Wd['dspine_gate.bias']
        m = np.zeros((rows, R))
        m[1:] = 1 / (1 + np.exp(-(gq[1:] + (code @ Wd['dspine_pred.weight'].T)[:-1]))) * (code @ Wd['dspine_prev.weight'].T)[:-1]
        raw, rms_last, gq_last = x, rr, gq
        x = x + rr[:, None] * (m @ Wd[b + 'dspine_write.weight'].T)
    logits = rms(x, Wd['output_norm.weight']) @ head.T
    write = Wd[f'blk.{L - 1}.dspine_write.weight']
    def score(r, tok, cands):
        e = sq * Wd['dspine_codebook.weight'][tok]
        gate = 1 / (1 + np.exp(-(gq_last[r] + e @ Wd['dspine_pred.weight'].T)))
        xr = raw[r] + rms_last[r] * (write @ (gate * (e @ Wd['dspine_prev.weight'].T)))
        return head[cands] @ rms(xr, Wd['output_norm.weight'])
    cands = [np.argsort(-logits[r], kind='stable')[:K] for r in range(rows)]
    walk, prev = [], anchor
    for r in range(1, rows):
        sc = score(r, prev, cands[r]); prev = int(cands[r][int(np.argmax(sc))]); walk.append(prev)
    return logits, cands, score, walk

ROWS = 6
# the last case: Lamplight 0266's drafter ring (LLAMA_DRAFT_WINDOW=3): each row reads only the 3 positions up to it
for anchor, window in ((5, 0), (77, 0), (77, 3)):
    out = os.path.join(WORK, f'step-{anchor}-{window}.bin')
    env = {**os.environ, 'LLAMA_DRAFT_WINDOW': str(window)} if window else None
    r = subprocess.run([exe, target, draft, out, str(anchor), str(ROWS)], capture_output=True, text=True, env=env)
    if window:
        anchor = f'{anchor}, window {window}'
    check(f'anchor {anchor}: the DSpine file loads and drafts a block', r.returncode == 0, r.stderr[-800:])
    if r.returncode != 0:
        continue
    raw_b = open(out, 'rb').read()
    n_ctx, n_enc, n_embd, rows = np.frombuffer(raw_b[:16], np.int32)
    a = np.frombuffer(raw_b[16:], np.float32)
    feat = f64(a[:n_ctx * n_enc]).reshape(n_ctx, n_enc)
    lat = f64(a[n_ctx * n_enc:]).reshape(rows, n_embd)
    logits, cands, score, walk = reference(feat, int(str(anchor).split(',')[0]), rows, window)
    ok_c = ok_s = 0; worst = 0.0
    for rr_ in range(1, rows):
        got_c = lat[rr_, :K].astype(int)
        ok_c += set(got_c.tolist()) == set(cands[rr_].tolist())
        preds = [int(str(anchor).split(',')[0])] * K if rr_ == 1 else lat[rr_ - 1, :K].astype(int)
        S = lat[rr_, K:K + K * K].reshape(K, K)            # [predecessor p, candidate c]
        want = np.array([score(rr_, int(p), got_c) for p in preds])
        err = np.abs(S - want).max() / max(1.0, np.abs(want).max())   # float32 against float64, relative
        worst = max(worst, err); ok_s += err < 1e-3
    check(f'anchor {anchor}: each row\'s candidates are the head\'s top {K}', ok_c == rows - 1, f'{ok_c}/{rows - 1}')
    check(f'anchor {anchor}: each score is the redone row\'s logit (worst {worst:.2g})', ok_s == rows - 1, f'{ok_s}/{rows - 1}')
    gwalk, p = [], 0
    for rr_ in range(1, rows):
        row = lat[rr_]; S = row[K:K + K * K].reshape(K, K)
        p = int(np.argmax(S[p])); gwalk.append(int(row[p]))
    check(f'anchor {anchor}: the greedy walk drafts the reference\'s drafts', gwalk == walk, f'{gwalk} vs {walk}')

# ---- 2. the server --------------------------------------------------------------------------------------------------
PROMPTS = ['hello world this is', 'one two three four five six seven eight nine ten eleven twelve', 'a b c a b c a b']
port = [19300]
def run(tag, args, env_extra={}):
    port[0] += 1
    log = os.path.join(WORK, f'{tag}.log')
    p = subprocess.Popen([os.path.join(BIN, 'llama-server'), '-m', target, '-c', '1024', '-np', '1', '-t', '2',
                          '--port', str(port[0])] + args, stdout=subprocess.DEVNULL, stderr=open(log, 'w'),
                         env={**os.environ, **env_extra})
    out = None
    try:
        for _ in range(300):
            try:
                urllib.request.urlopen(f'http://127.0.0.1:{port[0]}/health', timeout=1).read(); break
            except Exception:
                if p.poll() is not None: break
                time.sleep(0.3)
        if p.poll() is None:
            out = []
            for pr in PROMPTS:
                body = {'prompt': pr, 'n_predict': 64, 'temperature': 0.0, 'cache_prompt': False, 'n_probs': 2}
                d = json.loads(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port[0]}/completion',
                    json.dumps(body).encode(), {'Content-Type': 'application/json'}), timeout=300).read())
                ids = [c['id'] for c in d.get('completion_probabilities', [])]
                toks = json.loads(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port[0]}/tokenize',
                    json.dumps({'content': pr, 'add_special': True}).encode(), {'Content-Type': 'application/json'}),
                    timeout=60).read())['tokens']
                out.append((d['content'], d.get('timings', {}).get('draft_n_accepted', 0), toks + ids))
    finally:
        p.terminate()
        try: p.wait(timeout=30)
        except subprocess.TimeoutExpired: p.kill(); p.wait()
    return out, open(log).read()

words = lambda o: [c for c, _, _ in o] if o else None
SPEC = ['-md', draft, '--spec-type', 'draft-dflash', '--spec-draft-n-max', '7']
ref, _ = run('ref', [])
check('server: answers without drafts', ref is not None)
chain, log_c = run('chain', SPEC)
check('server: DSpine chains, the same greedy words', chain is not None and words(chain) == words(ref), log_c[-600:])
tree, log_t = run('tree', SPEC, {'LLAMA_SPEC_TREE': '15', 'LLAMA_TRACE': '1'})
n_tree = len(re.findall(r'tree round: 15 guesses', log_t))
check('server: DSpine tree rounds of 15 guesses', n_tree > 0, log_t[-600:])
check('server: DSpine trees, the same greedy words', words(tree) == words(ref), f'{words(tree)} vs {words(ref)}')
truth = os.path.join(WORK, 'truth.txt')
open(truth, 'w').write('\n'.join(' '.join(map(str, ids)) for _, _, ids in ref) + '\n')
deep, log_d = run('tree-deep', SPEC, {'LLAMA_SPEC_TREE': '15', 'LLAMA_TRACE': '1', 'LLAMA_SPEC_TREE_TEST_TRUTH': truth})
kept_n = [int(m) for m in re.findall(r'tree round: \d+ guesses, \d+ after the anchor, (\d+) kept', log_d)]
print(f'  DSpine: chains kept {sum(a for _, a, _ in chain or [])}, tree rounds {n_tree}; planted kept per round {sorted(set(kept_n))}')
check('server: planted DSpine trees keep 2 or more guesses in a round', max(kept_n, default=0) >= 2, log_d[-600:])
check('server: planted DSpine trees, the same greedy words', words(deep) == words(ref))
ring, log_r = run('ring', SPEC + ['-lv', '4'], {'LLAMA_DRAFT_WINDOW': '8'})
check('server: LLAMA_DRAFT_WINDOW=8 makes the drafter\'s memory a ring', 'drafter memory: a ring' in log_r, log_r[-600:])
check('server: DSpine with a ring of 8, the same greedy words', words(ring) == words(ref), log_r[-600:])
# Lamplight 0267: LLAMA_DRAFT_WEIGHTS=q8_0 quantizes the draft once into a cached copy and loads that
cache = os.path.join(WORK, 'draft-cache'); os.makedirs(cache, exist_ok=True)
for f_ in os.listdir(cache): os.remove(os.path.join(cache, f_))
QENV = {'LLAMA_DRAFT_WEIGHTS': 'q8_0', 'LLAMA_DRAFT_WEIGHTS_DIR': cache}
q1, log_q1 = run('q8-first', SPEC + ['-lv', '4'], QENV)
qfile = os.path.join(cache, 'dspine.lamplight-q8_0.gguf')
check('server: LLAMA_DRAFT_WEIGHTS=q8_0 quantizes the draft once', 'quantizing' in log_q1 and os.path.exists(qfile), log_q1[-600:])
if os.path.exists(qfile):
    qt = {t.name: t.tensor_type.name for t in GGUFReader(qfile).tensors}
    check('the copy: matrices Q8_0, the code bridge 16-bit, norms f32', qt.get('blk.0.attn_q.weight') == 'Q8_0' and
          qt.get('fc.weight') == 'Q8_0' and qt.get('dspine_codebook.weight') == 'F16' and
          qt.get('blk.1.dspine_write.weight') == 'F16' and qt.get('output_norm.weight') == 'F32', str(qt))
check('server: the q8_0 draft, the same greedy words', words(q1) == words(ref))
q2, log_q2 = run('q8-again', SPEC + ['-lv', '4'], QENV)
check('server: the second load uses the cached copy', 'using ' + qfile in log_q2 and 'quantizing' not in log_q2, log_q2[-600:])
check('server: the cached q8_0 draft, the same greedy words', words(q2) == words(ref))
bad, log_b = run('q-bad', SPEC + ['-lv', '4'], {'LLAMA_DRAFT_WEIGHTS': 'q9'})
check('server: an unknown type loads the draft as it is', words(bad) == words(ref) and 'is not one of' in log_b, log_b[-400:])

# ---- 3. the converter -----------------------------------------------------------------------------------------------
try:
    import torch
    from safetensors.torch import save_file
except ImportError:
    print('SKIP converter (needs torch and safetensors)')
    torch = None
if torch is not None:
    tgt_dir = os.path.join(WORK, 'hf-target')
    os.makedirs(tgt_dir, exist_ok=True)
    HH, NLT, CC, RR = 64, 4, 16, 8
    json.dump({'architectures': ['Qwen3ForCausalLM'], 'model_type': 'qwen3', 'hidden_size': HH, 'num_hidden_layers': NLT,
               'num_attention_heads': 4, 'num_key_value_heads': 2, 'head_dim': 16, 'intermediate_size': 96, 'vocab_size': V,
               'rms_norm_eps': 1e-6, 'rope_theta': 10000.0}, open(os.path.join(tgt_dir, 'config.json'), 'w'))
    dc = {'block_size': 16, 'mask_token_id': V - 1, 'target_layer_ids': [0, 2], 'draft_block_causal': True,
          'selected_prefix_terminal': False, 'selected_prefix_decode_mode': 'serial', 'selected_prefix_feature_writes': True,
          'selected_prefix_feature_write_mode': 'independent', 'selected_prefix_feature_layers': [1, 2],
          'selected_prefix_last_write_refine': {'kind': 'exact_sender', 'version': 1, 'head_topk': 8, 'weight': 0.5},
          'selected_prefix_code_bridge': {'code_size': CC, 'rank': RR, 'eps': 1e-6, 'kappa': 1.0}}
    cfg = {'architectures': ['DSpineDraftModel'], 'model_type': 'qwen3', 'hidden_size': HH, 'num_hidden_layers': 2,
           'num_attention_heads': 4, 'num_key_value_heads': 2, 'head_dim': 16, 'intermediate_size': 96, 'vocab_size': V,
           'draft_vocab_size': V, 'rms_norm_eps': 1e-6, 'hidden_act': 'silu', 'attention_bias': False,
           'tie_word_embeddings': False, 'block_size': 16, 'num_target_layers': NLT, 'dflash_config': dc,
           'rope_parameters': {'rope_type': 'default', 'rope_theta': 10000.0}, 'rope_theta': 10000.0,
           'max_position_embeddings': 256, 'layer_types': ['full_attention'] * 2, 'use_sliding_window': False}
    gen = torch.Generator().manual_seed(1)
    rnd = lambda *s: torch.randn(*s, generator=gen) * 0.1
    sd = {'fc.weight': rnd(HH, 2 * HH), 'hidden_norm.weight': rnd(HH) + 1, 'norm.weight': rnd(HH) + 1}
    for i in range(2):
        p = f'layers.{i}.'
        sd.update({p + 'input_layernorm.weight': rnd(HH) + 1, p + 'post_attention_layernorm.weight': rnd(HH) + 1,
                   p + 'self_attn.q_proj.weight': rnd(64, HH), p + 'self_attn.k_proj.weight': rnd(32, HH),
                   p + 'self_attn.v_proj.weight': rnd(32, HH), p + 'self_attn.o_proj.weight': rnd(HH, 64),
                   p + 'self_attn.q_norm.weight': rnd(16) + 1, p + 'self_attn.k_norm.weight': rnd(16) + 1,
                   p + 'mlp.gate_proj.weight': rnd(96, HH), p + 'mlp.up_proj.weight': rnd(96, HH),
                   p + 'mlp.down_proj.weight': rnd(HH, 96)})
    B = 'selected_prefix_bridge.'
    sd.update({B + 'read_weight': rnd(CC, HH), B + 'early_read_weights': rnd(1, CC, HH), B + 'feature_write_weights': rnd(2, HH, RR),
               B + 'codebook': rnd(V, CC), B + 'gate.weight': rnd(RR, CC), B + 'gate.bias': rnd(RR),
               B + 'predecessor_gate.weight': rnd(RR, CC), B + 'prev.weight': rnd(RR, CC), B + 'out.weight': torch.zeros(HH, RR),
               'draft_block_causal_version': torch.ones(1), 'last_write_refine_version': torch.ones(1),
               B + 'independent_write_version': torch.ones(1), B + 'terminal_disabled_version': torch.ones(1)})
    shim = ("import sys, runpy; sys.path.insert(0, sys.argv[1]); sys.argv = sys.argv[2:]\n"
            "import conversion.qwen as Q\n"
            "def vocab(self):\n"
            "    self.gguf_writer.add_tokenizer_model('gpt2'); self.gguf_writer.add_tokenizer_pre('default')\n"
            f"    self.gguf_writer.add_token_list([f't{{i}}' for i in range({V})]); self.gguf_writer.add_token_types([1] * {V})\n"
            "Q.Qwen3Model.set_vocab = vocab\n"
            "runpy.run_path(sys.argv[0], run_name='__main__')\n")
    def convert(tag, tensors):
        hf = os.path.join(WORK, 'hf-' + tag)
        os.makedirs(hf, exist_ok=True)
        json.dump(cfg, open(os.path.join(hf, 'config.json'), 'w'))
        save_file(tensors, os.path.join(hf, 'model.safetensors'))
        outf = os.path.join(WORK, tag + '.gguf')
        rc = subprocess.run([sys.executable, '-c', shim, SRC, os.path.join(SRC, 'convert_hf_to_gguf.py'), hf,
                             '--target-model-dir', tgt_dir, '--outfile', outf, '--outtype', 'f32'], capture_output=True, text=True)
        return rc, outf
    rc, outf = convert('converted', sd)
    check('converter: DSpineDraftModel converts', rc.returncode == 0, (rc.stdout + rc.stderr)[-1500:])
    if rc.returncode == 0:
        cr = GGUFReader(outf)
        fld = lambda n: cr.fields[n].contents() if n in cr.fields else None
        T = {t.name: np.array(t.data) for t in cr.tensors}
        check('converter: dflash file, taps = ids + 1', fld('general.architecture') == 'dflash' and list(fld('dflash.target_layers')) == [1, 3])
        check('converter: the keys (walk width, bridge eps, causal)', fld('dflash.selector_top_k') == 8 and
              abs(fld('dflash.dspine.bridge_eps') - 1e-6) < 1e-12 and fld('dflash.attention.causal') is True,
              f"{fld('dflash.selector_top_k')} {fld('dflash.dspine.bridge_eps')} {fld('dflash.attention.causal')}")
        same = lambda n, t: n in T and np.allclose(T[n].reshape(t.shape), t.numpy())
        check('converter: reads split per layer, the last apart', same('blk.0.dspine_read.weight', sd[B + 'early_read_weights'][0]) and
              same('blk.1.dspine_read.weight', sd[B + 'read_weight']))
        check('converter: writes split per layer', same('blk.0.dspine_write.weight', sd[B + 'feature_write_weights'][0]) and
              same('blk.1.dspine_write.weight', sd[B + 'feature_write_weights'][1]))
        check('converter: codebook and gate', same('dspine_codebook.weight', sd[B + 'codebook']) and
              same('dspine_gate.weight', sd[B + 'gate.weight']) and same('dspine_gate.bias', sd[B + 'gate.bias']) and
              same('dspine_pred.weight', sd[B + 'predecessor_gate.weight']) and same('dspine_prev.weight', sd[B + 'prev.weight']))
        check('converter: no version or terminal tensors written', not any('version' in n or n.endswith('out.weight') and 'dspine' in n for n in T))
    bad = dict(sd); bad['draft_block_causal_version'] = torch.full((1,), 2.0)
    rc, _ = convert('bad-version', bad)
    check('converter: a version tensor that is not 1 is refused', rc.returncode != 0 and 'must be 1' in rc.stderr, rc.stderr[-400:])

print('all passed' if fails == 0 else f'{fails} failed')
sys.exit(1 if fails else 0)
