#!/usr/bin/env python3
# Lamplight 0309 + 0311 test: WickBook experts (A2) and one file mixing stock, TRL (0139) and WickBook (0304) parts (A1),
# each against its F32 twin, on a tiny made-up mixture-of-experts brain (qwen3moe, 2 layers, 8 experts, 2 per word,
# random weights).
#   python3 lamplight/tests/quality-mix.py <checkout, built> [work folder]
# Needs llama-simple, llama-perplexity, test-backend-ops and libggml-base.so in <checkout>/build/bin (or QM_BIN and
# QM_GGML_LIB), numpy and the checkout's gguf-py. On a rented card: `Standin-Runs: py=quality-mix`.
# The twins: WickBook parts decoded by this test's own decoder (from wickbook.py, written from FORMAT.md), TRL parts by
# ggml_trellis_dequantize (Nari's reference decode, which test-trellis checks), Q4_K / Q8_0 parts by gguf-py.
# Checks that can see a fault:
#   - A2: every expert WickBook-coded, each with its own books and widths (expert 0's tiles at two widths): same words as
#     the twin and a KLD near zero; swapping two experts' signs in the coded file moves the KLD far up; a tile table
#     that skips bytes between experts is refused;
#   - A1: per layer, dense and expert parts in WickBook, TRL3, Q4_K and Q8_0 (every kind in each layer): loads, same
#     words and a small KLD against the twin with the WickBook and TRL parts in F32 and the stock parts kept (so only
#     the coded parts can differ); against the all-F32 twin the words and KLD are printed for information (the stock
#     parts round their input to 8 bits, and this tiny random brain is touchy);
#   - on a card (when the build has one): the same, and no coded part runs on the processor (GGML_SCHED_DEBUG);
#   - test-backend-ops -o WICKBOOK (experts included) where a second backend exists.
import ctypes, os, re, subprocess, sys, tempfile
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: quality-mix.py <checkout, built> [work folder]')
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='quality-mix-')
HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.environ.get('QM_BIN') or os.path.join(SRC, 'build', 'bin')  # QM_BIN: another build (the stand-in kit's py=)
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType, GGMLQuantizationType as QT
import gguf.quants as gq
src = open(os.path.join(HERE, 'wickbook.py'), encoding='utf-8').read().replace('\r\n', '\n')
exec(src[src.index('def hadamard128'):src.index('def write_pair')])  # hadamard128, pack_bits, code_part, decode_part
os.makedirs(WORK, exist_ok=True)
fails = 0
PROMPT = 'Once upon a time'


def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''), flush=True)
    fails += not ok


# ---- the trellis reference decode (libggml-base) ----
# QM_GGML_LIB: a shared libggml-base of the same checkout, for a static build
GGML = ctypes.CDLL(os.environ.get('QM_GGML_LIB') or os.path.join(BIN, 'libggml-base.so'))
GGML.ggml_trellis_dequantize.restype = ctypes.c_bool
GGML.ggml_trellis_dequantize.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p,
                                         ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                         ctypes.c_int, ctypes.c_void_p]
GGML.ggml_trellis_dequantize_expert.restype = ctypes.c_bool
GGML.ggml_trellis_dequantize_expert.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
                                                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                                ctypes.c_int, ctypes.c_void_p]
GGML_TYPE_TRL3 = 48           # this build's id (files store NariQ's 46, see 0139)
TRL_DESC = np.array([1, 128, 1, 1, 128, 1, 0], np.int32)  # Hadamard 128 on both sides, one part


def trl_part(rng, N, K, E=0):
    """random TRL3 codes and sides; returns (codes uint8 [., N, K*6/16], s16, pre, post, twin [., N, K])"""
    n = max(E, 1)
    codes = rng.integers(0, 256, size=(n, N, K * 6 // 16), dtype=np.uint8)
    s16 = rng.uniform(3e-4, 6e-4, size=(n, K // 16)).astype(np.float16)
    pre = (rng.uniform(0.8, 1.2, size=(n, K)) * rng.choice([-1, 1], size=(n, K))).astype(np.float32)
    post = (rng.uniform(0.8, 1.2, size=(n, N)) * rng.choice([-1, 1], size=(n, N))).astype(np.float32)
    twin = np.zeros((n, N, K), np.float32)
    for e in range(n):
        if E:
            ok = GGML.ggml_trellis_dequantize_expert(GGML_TYPE_TRL3, codes.ctypes.data, K, N, e, s16.ctypes.data, pre.ctypes.data,
                                                     post.ctypes.data, TRL_DESC.ctypes.data, len(TRL_DESC), twin[e].ctypes.data)
        else:
            ok = GGML.ggml_trellis_dequantize(GGML_TYPE_TRL3, codes.ctypes.data, K, N, s16.ctypes.data, pre.ctypes.data,
                                              post.ctypes.data, None, None, TRL_DESC.ctypes.data, len(TRL_DESC), twin[0].ctypes.data)
        assert ok, 'ggml_trellis_dequantize refused the test part'
    if not E:
        return codes[0], s16[0], pre[0], post[0], twin[0]
    return codes, s16, pre, post, twin


def q4k_part(rng, shape):
    """random Q4_K blocks with sane scales; returns (bytes, twin)"""
    *lead, N, K = shape
    b = rng.integers(0, 256, size=(*lead, N, K // 256, 144), dtype=np.uint8)
    b[..., 0:2] = np.frombuffer(np.float16(0.0015).tobytes(), np.uint8)
    b[..., 2:4] = np.frombuffer(np.float16(0.0012).tobytes(), np.uint8)
    b = b.reshape(*lead, N, K // 256 * 144)
    return b, gq.dequantize(b, QT.Q4_K).astype(np.float32)


def wb_experts(rng, E, N, K, shapes_of):
    """one coded expert tensor: each expert coded as its own part, the books and indices joined in expert order"""
    parts = [code_part(rng, N, K, shapes_of(e)) for e in range(E)]
    books, desc, idx, book, bs = [], [], [], [], []
    nb = boff = ioff = 0
    for p in parts:
        t = np.array(p['books']).reshape(-1, 3).copy(); t[:, 2] += boff
        books += t.flatten().tolist()
        d = np.array(p['desc']).reshape(-1, 2).copy(); d[:, 0] += nb; d[:, 1] += ioff
        desc += d.flatten().tolist()
        idx.append(p['idx']); book.append(p['book']); bs.append(p['book_scale'])
        nb += len(p['book_scale']); boff += p['book'].size; ioff += p['idx'].size
    coded = {'idx': np.concatenate(idx), 'book': np.concatenate(book), 'book_scale': np.concatenate(bs),
             'row_scale': np.concatenate([p['row_scale'] for p in parts]), 'sign': np.concatenate([p['sign'] for p in parts]),
             'books': books, 'desc': desc}
    return coded, np.stack([decode_part(p) for p in parts])


def put_wb(w, stem, coded, shape):
    w.add_array(f'wickbook.shape.{stem}', list(shape)); w.add_array(f'wickbook.books.{stem}', coded['books'])
    w.add_array(f'wickbook.desc.{stem}', coded['desc'])
    for suf in ('idx', 'book', 'book_scale', 'row_scale', 'sign'):
        arr = coded[suf].view(np.int8) if suf == 'idx' else coded[suf]
        w.add_tensor(f'{stem}.wb_{suf}', np.ascontiguousarray(arr))


def put_trl(w, stem, part):
    codes, s16, pre, post, _ = part
    w.add_tensor(stem + '.weight', np.ascontiguousarray(codes), raw_dtype=QT.TRL3)
    w.add_tensor(stem + '.trellis_s16', np.ascontiguousarray(s16))
    w.add_tensor(stem + '.trellis_pre', np.ascontiguousarray(pre))
    w.add_tensor(stem + '.trellis_post', np.ascontiguousarray(post))
    w.add_array(f'trellis.desc.{stem}', TRL_DESC.tolist())


E, USED, L, D, H, HKV, HD, FF = 8, 2, 2, 256, 4, 2, 64, 256
OUT_S = float(os.environ.get('QM_OUT_S', '0.5'))


def write_model(out_coded, out_twin, kinds, swap_signs=False, gap=False, out_stock_twin=None):
    """kinds(layer, name) -> 'wb' | 'trl' | 'q4k' | 'q8' | 'f32' for attn_q/k/v/output and ffn_gate/up/down_exps;
    out_stock_twin: a third file, the twin with the stock parts (q4k, q8) kept as they are"""
    vocab = GGUFReader(os.path.join(SRC, 'models', 'ggml-vocab-llama-spm.gguf'))
    writers = [GGUFWriter(out_coded, 'qwen3moe'), GGUFWriter(out_twin, 'qwen3moe')]
    if out_stock_twin:
        writers.append(GGUFWriter(out_stock_twin, 'qwen3moe'))
    n_vocab = 0
    for w in writers:
        w.add_context_length(512); w.add_embedding_length(D); w.add_block_count(L)
        w.add_feed_forward_length(FF); w.add_head_count(H); w.add_head_count_kv(HKV)
        w.add_key_length(HD); w.add_value_length(HD)
        w.add_rope_freq_base(10000.0); w.add_layer_norm_rms_eps(1e-6)
        w.add_expert_count(E); w.add_expert_used_count(USED); w.add_expert_feed_forward_length(FF)
        w.add_file_type(0)
        for f in vocab.fields.values():
            if not f.name.startswith('tokenizer.'): continue
            if f.types[0] == GGUFValueType.ARRAY:
                v = f.contents(); w.add_array(f.name, v); n_vocab = len(v) if f.name == 'tokenizer.ggml.tokens' else n_vocab
            else: w.add_key_value(f.name, f.contents(), f.types[0])
    cw, tw = writers[0], writers[1]
    sw = writers[2] if out_stock_twin else None
    cw.add_uint32('wickbook.version', 1)
    cw.add_uint32('trellis.version', 1)
    rng = np.random.default_rng(11)
    def r(*shape, s=0.08): return (rng.standard_normal(shape) * s).astype(np.float32)
    emb, out = r(n_vocab, D, s=0.5), r(n_vocab, D, s=OUT_S)
    for w in writers:
        w.add_tensor('token_embd.weight', emb); w.add_tensor('output_norm.weight', np.ones(D, np.float32))
        w.add_tensor('output.weight', out)
    dims = {'attn_q': (H * HD, D), 'attn_k': (HKV * HD, D), 'attn_v': (HKV * HD, D), 'attn_output': (D, H * HD),
            'ffn_gate_exps': (FF, D), 'ffn_up_exps': (FF, D), 'ffn_down_exps': (D, FF)}
    wb_shapes = [[(4, 8), (4, 10)], [(2, 9)], [(4, 7), (2, 11)], [(4, 12)]]  # expert 0's two tiles at two widths
    for i in range(L):
        p = f'blk.{i}.'
        for w in writers:
            w.add_tensor(p + 'attn_norm.weight', np.ones(D, np.float32)); w.add_tensor(p + 'ffn_norm.weight', np.ones(D, np.float32))
            w.add_tensor(p + 'attn_q_norm.weight', np.ones(HD, np.float32)); w.add_tensor(p + 'attn_k_norm.weight', np.ones(HD, np.float32))
        gate_inp = r(E, D, s=0.6)
        for w in writers:
            w.add_tensor(p + 'ffn_gate_inp.weight', gate_inp)
        for name, (N, K) in dims.items():
            stem = p + name
            exps = name.endswith('_exps')
            kind = kinds(i, name)
            stock = None  # the raw bytes and type of a stock part, for the stock-kept twin
            if kind == 'wb':
                if exps:
                    coded, twin = wb_experts(rng, E, N, K, lambda e: wb_shapes[e % len(wb_shapes)])
                    if swap_signs and i == 0 and name == 'ffn_gate_exps':
                        s = coded['sign'].copy(); s[:K], s[K:2 * K] = coded['sign'][K:2 * K], coded['sign'][:K]; coded['sign'] = s
                    if gap and i == 1:
                        d = list(coded['desc']); d[2 * ((N + 127) // 128) + 1] += 1; coded['desc'] = d  # expert 1 starts a byte late
                    put_wb(cw, stem, coded, (K, N, E))
                else:
                    pt = code_part(rng, N, K, [(4, 8), (2, 10)])
                    twin = decode_part(pt)
                    put_wb(cw, stem, pt, (K, N))
            elif kind == 'trl':
                part = trl_part(rng, N, K, E if exps else 0)
                put_trl(cw, stem, part); twin = part[4]
            elif kind == 'q4k':
                b, twin = q4k_part(rng, (E, N, K) if exps else (N, K))
                cw.add_tensor(stem + '.weight', b, raw_dtype=QT.Q4_K); stock = (b, QT.Q4_K)
            elif kind == 'q8':
                x = r(E, N, K, s=0.3) if exps else r(N, K)
                b = gq.quantize(x, QT.Q8_0)
                cw.add_tensor(stem + '.weight', b, raw_dtype=QT.Q8_0); twin = gq.dequantize(b, QT.Q8_0).astype(np.float32)
                stock = (b, QT.Q8_0)
            else:
                twin = r(E, N, K, s=0.3) if exps else r(N, K)
                cw.add_tensor(stem + '.weight', twin)
            tw.add_tensor(stem + '.weight', np.ascontiguousarray(twin.astype(np.float32)))
            if sw is not None:
                if stock is not None:
                    sw.add_tensor(stem + '.weight', stock[0], raw_dtype=stock[1])
                else:
                    sw.add_tensor(stem + '.weight', np.ascontiguousarray(twin.astype(np.float32)))
    for w in writers:
        w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


def run_simple(model, ngl, n=24, env=None):
    r = subprocess.run([os.path.join(BIN, 'llama-simple'), '-m', model, '-n', str(n), '-ngl', str(ngl), PROMPT],
                       capture_output=True, timeout=600, env=dict(os.environ, **(env or {})))
    lines = [l for l in r.stdout.splitlines() if PROMPT.encode() in l]
    return r.returncode, (lines[-1].strip() if lines else b''), r.stderr.decode('utf-8', 'replace')


TEXT = os.path.join(WORK, 'text.txt')
with open(TEXT, 'w') as f:
    f.write(' '.join(['The little lamp burned in the window all night, and the travellers on the road saw it and walked on.'] * 40))


def kld(base_model, model, ngl):
    """mean KLD of model against base_model's logits (llama-perplexity, 3 chunks of 128)"""
    base = os.path.join(WORK, f'base-{os.path.basename(base_model)}-{ngl}.kld')
    args = ['-f', TEXT, '-c', '128', '-b', '128', '--chunks', '3', '-ngl', str(ngl), '-t', '4']
    if not os.path.exists(base):
        r = subprocess.run([os.path.join(BIN, 'llama-perplexity'), '-m', base_model, '--kl-divergence-base', base, *args],
                           capture_output=True, text=True, timeout=900)
        if r.returncode != 0:
            return None, r.stderr[-400:]
    r = subprocess.run([os.path.join(BIN, 'llama-perplexity'), '-m', model, '--kl-divergence-base', base, '--kl-divergence', *args],
                       capture_output=True, text=True, timeout=900)
    m = re.search(r'Mean\s+KLD:\s+([-0-9.e+]+)', r.stdout + r.stderr)
    return (float(m.group(1)) if m else None), (r.stdout + r.stderr)[-400:]


def has_card():
    r = subprocess.run([os.path.join(BIN, 'llama-perplexity'), '--list-devices'], capture_output=True, text=True)
    return [l.strip().split(':')[0] for l in (r.stdout + r.stderr).splitlines()
            if l.strip().startswith(('CUDA', 'Vulkan', 'ROCm', 'Metal'))]


cards = has_card()
ngls = [0, 99] if cards else [0]

# ---- A2: WickBook experts ----
a2, a2_twin = os.path.join(WORK, 'a2-wb-experts.gguf'), os.path.join(WORK, 'a2-twin.gguf')
write_model(a2, a2_twin, lambda i, n: 'wb' if n.endswith('_exps') else 'f32')
a2_kld = {}
for ngl in ngls:
    where = 'card' if ngl else 'processor'
    rc0, t0, _ = run_simple(a2_twin, ngl)
    rc1, t1, err = run_simple(a2, ngl)
    check(f'A2 {where}: WickBook experts write the twin\'s words', rc0 == 0 and rc1 == 0 and t0 == t1 and t0 != b'',
          f'twin {t0!r}, coded {t1!r}, {err[-400:]}')
    k, log = kld(a2_twin, a2, ngl)
    a2_kld[ngl] = k
    print(f'     A2 {where}: mean KLD against the twin {k}')
    # a card's product sums in another order (CUDA from 9 tokens rounds the turned input to f16, 0304), so its bar is
    # the A1 one; with a card in the build, -ngl 0 still sends prompt batches to it (op offload)
    bar = 1e-3 if (ngl or cards) else 1e-6
    check(f'A2 {where}: KLD against the twin below {bar:g}', k is not None and k < bar, log)
    if ngl:  # CUDA and Vulkan both run coded experts on the card (0309)
        _, _, dbg = run_simple(a2, ngl, 2, {'GGML_SCHED_DEBUG': '1'})
        cpu = [l for l in dbg.splitlines() if l.startswith('## SPLIT') and ': CPU #' in l and 'CPU # 0 inputs' not in l]
        check('A2 card: no coded expert runs on the processor', '## SPLIT' in dbg and not cpu, '; '.join(cpu[:3]))

bad, bad_twin = os.path.join(WORK, 'a2-swapped.gguf'), os.path.join(WORK, 'a2-swapped-twin.gguf')
write_model(bad, bad_twin, lambda i, n: 'wb' if n.endswith('_exps') else 'f32', swap_signs=True)
k, log = kld(a2_twin, bad, 0)
print(f'     A2: two experts\' signs swapped: mean KLD {k}')
check('A2: swapping two experts\' signs moves the KLD far up (the per-expert tables are read)',
      k is not None and k > 1e-4 and k > 1000 * max(a2_kld.get(0) or 0, 1e-12), log)
gapf = os.path.join(WORK, 'a2-gap.gguf')
write_model(gapf, os.path.join(WORK, 'a2-gap-twin.gguf'), lambda i, n: 'wb' if n.endswith('_exps') else 'f32', gap=True)
rc, _, err = run_simple(gapf, 0, 2)
check('A2: a tile table with a gap between experts is refused', rc != 0 and 'wickbook' in err, err[-300:])

# ---- A1: one file, every kind in every layer ----
MIX = {0: {'attn_q': 'wb', 'attn_k': 'trl', 'attn_v': 'q4k', 'attn_output': 'q8',
           'ffn_gate_exps': 'wb', 'ffn_up_exps': 'trl', 'ffn_down_exps': 'q4k'},
       1: {'attn_q': 'trl', 'attn_k': 'q4k', 'attn_v': 'wb', 'attn_output': 'f32',
           'ffn_gate_exps': 'trl', 'ffn_up_exps': 'q4k', 'ffn_down_exps': 'wb'}}
a1, a1_twin, a1_stock = (os.path.join(WORK, f) for f in ('a1-mix.gguf', 'a1-twin.gguf', 'a1-twin-stock-kept.gguf'))
write_model(a1, a1_twin, lambda i, n: MIX[i][n], out_stock_twin=a1_stock)
for ngl in ngls:
    where = 'card' if ngl else 'processor'
    rc0, t0, _ = run_simple(a1_stock, ngl)
    rc1, t1, err = run_simple(a1, ngl)
    check(f'A1 {where}: the mixed file loads', rc1 == 0, err[-400:])
    check(f'A1 {where}: loader names the WickBook parts', 'WickBook-coded linears' in err)
    # strict: against the twin whose stock parts are the same bytes, so only the WickBook and TRL parts can differ
    check(f'A1 {where}: mixed file writes the words of its twin (WickBook and TRL parts in F32, stock parts kept)',
          rc0 == 0 and t0 == t1 and t0 != b'', f'twin {t0!r}, mixed {t1!r}')
    k, log = kld(a1_stock, a1, ngl)
    print(f'     A1 {where}: mean KLD against that twin {k}')
    # not zero: a coded part's last-bit differences move the stock parts' input rounding (Q8_0 / Q8_K) across a step now
    # and then; each coded kind alone with F32 around it gives 0 (A2 above; TRL alone too), a wrong table gives ~4
    # CUDA's coded products round their input to f16 from 9 tokens (0304, 0139's libtrellis), which the stock parts'
    # rounding then carries further: 0.0069 on an RTX 5090 (Dec 8), 0.0005 on Vulkan; a wrong table gives ~4
    a1_bar = 2e-2 if cards else 1e-3
    check(f'A1 {where}: KLD against that twin below {a1_bar:g}', k is not None and k < a1_bar, log)
    # for information: the whole F32 twin, where the stock parts' input rounding (Q8_0 / Q8_K) shows too; this tiny
    # random brain is touchy (its attention in F16 alone gives a KLD of about 2e-4)
    rc2, t2, _ = run_simple(a1_twin, ngl)
    k2, _ = kld(a1_twin, a1, ngl)
    print(f'     A1 {where}: against the all-F32 twin: same words {t2 == t1}, mean KLD {k2} (information only)')

r = subprocess.run([os.path.join(BIN, 'test-backend-ops'), '-o', 'WICKBOOK'], capture_output=True, text=True, timeout=3600)
out = r.stdout + r.stderr
check('test-backend-ops -o WICKBOOK (experts included)', r.returncode == 0, out[-500:])
print('     test-backend-ops:', ' '.join(l.strip() for l in out.splitlines() if 'tests passed' in l or 'Backend' in l and 'OK' in l)[:300])

print(f'quality-mix: {"all passed" if fails == 0 else f"{fails} failed"} (work folder {WORK})')
sys.exit(1 if fails else 0)
