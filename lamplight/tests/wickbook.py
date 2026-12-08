#!/usr/bin/env python3
# Lamplight 0304 test: WickBook v1 (the Models project's code-book squeeze, FORMAT.md in its handoff). Writes its own
# tiny WickBook brain from the format description (a 2-layer llama, the llama SPM word list from llama.cpp's models/
# folder, random books and indices; every linear coded, several book shapes per part, a short last tile), and its
# twin (every coded part decoded to F32 by this script's own decoder). Checks that can see a fault:
#   - the coded file writes the same words as its twin, greedy, on the processor and (if there is one) on the card;
#   - the op itself matches the processor on every backend (test-backend-ops -o WICKBOOK);
#   - broken files are refused with a clear message (wrong version, a tile table with a gap, a missing tensor);
#   - with --models DIR (the Models project's wickbook/test folder): its tiny-wb.gguf writes the words of expected.txt.
#   python3 lamplight/tests/wickbook.py <checkout, built> [work folder] [--models DIR]
# It needs llama-simple, llama-perplexity (device list) and test-backend-ops in <checkout>/build/bin. Speed and quality on a real brain: unproven in our
# lab, as we have yet to test (a rented card).
import os, subprocess, sys, tempfile
args = [a for a in sys.argv[1:] if not a.startswith('--')]
MODELS = sys.argv[sys.argv.index('--models') + 1] if '--models' in sys.argv else None
if MODELS in args: args.remove(MODELS)
SRC = os.path.abspath(args[0]) if args else sys.exit('usage: wickbook.py <checkout, built> [work folder] [--models DIR]')
WORK = os.path.abspath(args[1]) if len(args) > 1 else tempfile.mkdtemp(prefix='wickbook-')
BIN = os.path.join(SRC, 'build', 'bin')
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType
os.makedirs(WORK, exist_ok=True)
fails = 0
PROMPT = 'The capital of France is'


def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''), flush=True)
    fails += not ok


def hadamard128():
    H = np.array([[1.0]])
    while H.shape[0] < 128:
        H = np.block([[H, H], [H, -H]])
    return H / np.sqrt(128.0)


def pack_bits(vals, bits):
    out = np.zeros((len(vals) * bits + 7) // 8, np.uint8)
    for i, v in enumerate(vals):
        p = i * bits
        for b in range(bits):
            if (int(v) >> b) & 1:
                out[(p + b) >> 3] |= 1 << ((p + b) & 7)
    return out


def code_part(rng, N, K, shapes):
    """random books and indices for a part with K inputs, N outputs; tile t takes shapes[t % len]"""
    used = sorted(set(shapes), key=lambda s: shapes.index(s))
    books, book_bytes, scales, table = [], 0, [], []
    for dim, bits in used:
        e = rng.integers(-127, 128, size=(1 << bits) * dim).astype(np.int8)
        table += [dim, bits, book_bytes]; books.append(e); book_bytes += e.size
        scales.append(np.float32(rng.uniform(0.5, 2.0) / 127.0))
    n_tiles = (N + 127) // 128
    desc, blob, off = [], [], 0
    for t in range(n_tiles):
        dim, bits = shapes[t % len(shapes)]
        rows = min(128, N - t * 128)
        ids = rng.integers(0, 1 << bits, size=rows * (K // dim))
        b = pack_bits(ids, bits)
        desc += [used.index((dim, bits)), off]; blob.append(b); off += b.size
    return {'idx': np.concatenate(blob), 'book': np.concatenate(books), 'book_scale': np.array(scales, np.float32),
            'row_scale': rng.uniform(0.05, 0.1, size=N).astype(np.float16),
            'sign': np.where(rng.integers(0, 2, size=K) == 1, 1, -1).astype(np.int8),
            'books': table, 'desc': desc, 'N': N, 'K': K}


def decode_part(p):
    """W [N, K] = Wr H128 diag(sign), Wr[n] = book entries * book scale * row scale (this script's own decoder)"""
    N, K = p['N'], p['K']; books = np.array(p['books']).reshape(-1, 3); desc = np.array(p['desc']).reshape(-1, 2)
    Wr = np.zeros((N, K), np.float64)
    for t, (b, off) in enumerate(desc):
        dim, bits, eo = (int(v) for v in books[b]); r0, r1 = t * 128, min(N, t * 128 + 128)
        n = (r1 - r0) * (K // dim)
        raw = np.unpackbits(p['idx'][off:off + n * bits // 8], bitorder='little').reshape(n, bits)
        ids = (raw.astype(np.int64) << np.arange(bits)).sum(1)
        ent = p['book'][eo:eo + (1 << bits) * dim].reshape(-1, dim).astype(np.float64)
        Wr[r0:r1] = ent[ids].reshape(r1 - r0, K) * float(p['book_scale'][b]) * p['row_scale'][r0:r1, None].astype(np.float64)
    H = hadamard128()
    W = np.concatenate([Wr[:, k:k + 128] @ H for k in range(0, K, 128)], axis=1) * p['sign'][None, :]
    return W.astype(np.float32)


def write_pair(out_wb, out_twin, version=1, break_desc=False, drop=None, share=False):
    vocab = GGUFReader(os.path.join(SRC, 'models', 'ggml-vocab-llama-spm.gguf'))
    L, D, H, HKV, HD, FF = 2, 256, 4, 1, 64, 640
    rng = np.random.default_rng(7)
    shapes = {'attn_q': [(4, 6), (4, 9)], 'attn_k': [(2, 7)], 'attn_v': [(2, 12)], 'attn_output': [(4, 8), (2, 8)],
              'ffn_gate': [(4, 6), (4, 8), (2, 7)], 'ffn_up': [(4, 10), (4, 7), (4, 11)], 'ffn_down': [(4, 8), (2, 9), (2, 10), (2, 11)]}
    dims = {'attn_q': (H * HD, D), 'attn_k': (HKV * HD, D), 'attn_v': (HKV * HD, D), 'attn_output': (D, H * HD),
            'ffn_gate': (FF, D), 'ffn_up': (FF, D), 'ffn_down': (D, FF)}
    writers = [GGUFWriter(out_wb, 'llama'), GGUFWriter(out_twin, 'llama')]
    n_vocab = 0
    for w in writers:
        w.add_context_length(512); w.add_embedding_length(D); w.add_block_count(L); w.add_feed_forward_length(FF)
        w.add_head_count(H); w.add_head_count_kv(HKV); w.add_rope_dimension_count(HD); w.add_layer_norm_rms_eps(1e-5)
        w.add_file_type(0)
        for f in vocab.fields.values():
            if not f.name.startswith('tokenizer.'): continue
            if f.types[0] == GGUFValueType.ARRAY:
                v = f.contents(); w.add_array(f.name, v); n_vocab = len(v) if f.name == 'tokenizer.ggml.tokens' else n_vocab
            else: w.add_key_value(f.name, f.contents(), f.types[0])
    writers[0].add_uint32('wickbook.version', version)
    emb = (rng.standard_normal((n_vocab, D)) * 0.5).astype(np.float32)
    for w in writers:
        w.add_tensor('token_embd.weight', emb); w.add_tensor('output_norm.weight', np.ones(D, np.float32))
    for i in range(L):
        for w in writers:
            w.add_tensor(f'blk.{i}.attn_norm.weight', np.ones(D, np.float32)); w.add_tensor(f'blk.{i}.ffn_norm.weight', np.ones(D, np.float32))
        group_sign = {}
        for name, (N, K) in dims.items():
            stem = f'blk.{i}.{name}'
            p = code_part(rng, N, K, shapes[name])
            # share: q/k/v keep byte-identical copies of one sign vector, gate/up of another (the Models project's
            # shared-sign files: a copy in every part, no key)
            grp = {'attn_q': 'qkv', 'attn_k': 'qkv', 'attn_v': 'qkv', 'ffn_gate': 'gu', 'ffn_up': 'gu'}.get(name) if share else None
            if grp:
                p['sign'] = group_sign.setdefault(grp, p['sign']).copy()
            writers[1].add_tensor(stem + '.weight', decode_part(p))
            desc = list(p['desc'])
            if break_desc and len(desc) > 2: desc[3] += 1
            wb = writers[0]
            wb.add_array(f'wickbook.shape.{stem}', [K, N]); wb.add_array(f'wickbook.books.{stem}', p['books'])
            wb.add_array(f'wickbook.desc.{stem}', desc)
            for suf in ('idx', 'book', 'book_scale', 'row_scale', 'sign'):
                if drop == suf and i == 1 and name == 'ffn_up': continue
                arr = p[suf].view(np.int8) if suf == 'idx' else p[suf]
                wb.add_tensor(f'{stem}.wb_{suf}', np.ascontiguousarray(arr))
    for w in writers:
        w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


def run_simple(model, ngl, n=24, env=None):
    """(exit code, the output line with the prompt as bytes, stderr); bytes, because random brains write broken UTF-8"""
    r = subprocess.run([os.path.join(BIN, 'llama-simple'), '-m', model, '-n', str(n), '-ngl', str(ngl), PROMPT],
                       capture_output=True, timeout=600, env=dict(os.environ, **(env or {})))
    lines = [l for l in r.stdout.splitlines() if PROMPT.encode() in l]
    return r.returncode, (lines[-1].strip() if lines else b''), r.stderr.decode('utf-8', 'replace')


def has_card():
    r = subprocess.run([os.path.join(BIN, 'llama-perplexity'), '--list-devices'], capture_output=True, text=True)
    return any(l.strip().startswith(('CUDA', 'Vulkan', 'ROCm', 'Metal')) for l in (r.stdout + r.stderr).splitlines())


wb, twin = os.path.join(WORK, 'tiny-wb.gguf'), os.path.join(WORK, 'tiny-twin.gguf')
write_pair(wb, twin)
for ngl in ([0, 99] if has_card() else [0]):
    rc0, t0, _ = run_simple(twin, ngl)
    rc1, t1, err = run_simple(wb, ngl)
    where = 'card' if ngl else 'processor'
    check(f'{where}: coded file writes the twin\'s words', rc0 == 0 and rc1 == 0 and t0 == t1 and t0 != b'',
          f'twin {t0!r}, coded {t1!r}, {err[-300:]}')
    check(f'{where}: loader names the coded linears', 'WickBook-coded linears' in err)
    if ngl:
        # every coded linear must run on the card (only the embedding's split, with no inputs, on the processor): a part left in host memory makes the scheduler split the graph
        # there and run the op on the processor (the first card runs did, at ~200 ms a token on a 4B)
        _, _, dbg = run_simple(wb, ngl, 2, {'GGML_SCHED_DEBUG': '1'})
        cpu = [l for l in dbg.splitlines() if l.startswith('## SPLIT') and ': CPU #' in l and 'CPU # 0 inputs' not in l]
        check('card: no coded part runs on the processor', '## SPLIT' in dbg and not cpu, '; '.join(cpu[:3]))

# a processor-only run with no card visible (a GPU build on a machine without one, the Models project's CPU check): the
# parts must not go to an extra buffer type such as CPU_REPACK (its buffers cannot be read back; the load crashed with
# no message, Dec 8). A copy of the twin made by the stand-in's wb-fake.py, every block linear coded at d4b8.
fake = os.path.join(WORK, 'fake-d4b8.gguf')
r = subprocess.run([sys.executable, '-I', os.path.join(SRC, 'lamplight', 'bench', 'standin', 'wb-fake.py'), twin, fake, 'd4b8',
                    os.path.join(SRC, 'gguf-py')], capture_output=True, text=True, timeout=600)
rc, got, err = run_simple(fake, 0, 4, {'CUDA_VISIBLE_DEVICES': '', 'GGML_VK_VISIBLE_DEVICES': '', 'HIP_VISIBLE_DEVICES': ''})
check('processor only, no card visible: a coded file loads and writes', r.returncode == 0 and rc == 0 and got != b'',
      (r.stderr + err)[-400:])

# shared signs: found at load, and one input turn for each group (LAMPLIGHT_WICKBOOK_SHARED_TURN=1) writes the same words
swb, stwin = os.path.join(WORK, 'tiny-wb-shared.gguf'), os.path.join(WORK, 'tiny-twin-shared.gguf')
write_pair(swb, stwin, share=True)
for ngl in ([0, 99] if has_card() else [0]):
    where = 'card' if ngl else 'processor'
    rc0, t0, _ = run_simple(stwin, ngl)
    for env in ({}, {'LAMPLIGHT_WICKBOOK_SHARED_TURN': '1'}, {'LAMPLIGHT_WICKBOOK_CUDA_GROUP': '1', 'LAMPLIGHT_WICKBOOK_VK_GROUP': '1'}):
        rc1, t1, err = run_simple(swb, ngl, env=env)
        how = ' + one turn a group' if 'LAMPLIGHT_WICKBOOK_SHARED_TURN' in env else ' + parts grouped' if env else ''
        check(f'{where}: shared signs{how}: the twin\'s words', rc0 == 0 and rc1 == 0 and t0 == t1 and t0 != b'',
              f'twin {t0!r}, coded {t1!r}, {err[-300:]}')
    check(f'{where}: loader finds the shared signs (6 parts)', '(6 share another' in err, err[-300:])

r = subprocess.run([os.path.join(BIN, 'test-backend-ops'), '-o', 'WICKBOOK'], capture_output=True, text=True, timeout=1800)
check('test-backend-ops -o WICKBOOK', r.returncode == 0, (r.stdout + r.stderr)[-500:])

for label, kw, want in (('wrong version', {'version': 2}, 'wickbook.version is not 1'),
                        ('tile table with a gap', {'break_desc': True}, 'not in order without gaps'),
                        ('missing row scales', {'drop': 'row_scale'}, 'wb_row_scale is missing')):
    bad = os.path.join(WORK, 'bad.gguf')
    write_pair(bad, os.path.join(WORK, 'bad-twin.gguf'), **kw)
    rc, _, err = run_simple(bad, 0, 2)
    check(f'refused: {label}', rc != 0 and want in err, err[-300:])

if MODELS:
    exp = open(os.path.join(MODELS, 'expected.txt'), 'rb').read().splitlines()
    want = exp[1].strip() if len(exp) > 1 else b''
    for ngl in ([0, 99] if has_card() else [0]):
        rc, got, err = run_simple(os.path.join(MODELS, 'tiny-wb.gguf'), ngl)
        check(f'Models tiny-wb.gguf ({"card" if ngl else "processor"}): words of expected.txt', rc == 0 and got.strip() == want,
              f'got {got!r}, want {want!r}')

print(f'wickbook: {"all passed" if fails == 0 else f"{fails} failed"} (work folder {WORK})')
sys.exit(1 if fails else 0)
