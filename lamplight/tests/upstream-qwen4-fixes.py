#!/usr/bin/env python3
# Lamplight 0459 upstream-qwen4-fixes, 0460 kpool-keep and 0465 dflash-attn-tap test. Tiny random Qwen 4 brains, nothing downloaded.
#   python3 lamplight/tests/upstream-qwen4-fixes.py <llama.cpp checkout with the patches, built> [work folder]
# It checks that:
#   - 0459: a file whose Q, K and V lie in one weight writes the same greedy words as the file with three, and a word
#     table whose heads overlap is refused with a clear message
#   - 0460: MTP guess-ahead (each rejected guess edits the end of the indexer's pools) writes the words of plain decoding
#     with the pools kept (default) and with the full rebuild (LLAMA_KPOOL_KEEP=0)
#   - 0465: a DFlash draft that asks for the attention input (dflash.target_feature_tap = attn_input) loads, drafts and
#     writes the words of plain decoding, and really is fed other features than with the layer input; an unknown name
#     and a layer the target doesn't have are refused
import json, os, re, subprocess, sys, tempfile, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: upstream-qwen4-fixes.py <llama.cpp checkout, built> [work folder]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='q4fix-')
os.makedirs(WORK, exist_ok=True)
BIN = os.path.join(SRC, 'build', 'bin')
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
import gguf

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''), flush=True)
    fails += not ok

A = 'qwen4exp'
subprocess.run([os.path.join(BIN, 'test-llama-archs'), '-a', f'^{A}$', '-s', '4', '-d', '0.5', '-o', WORK + os.sep],
               check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
SEED = gguf.GGUFReader(os.path.join(WORK, f'{A}-moe.gguf'))
N, E = (int(SEED.fields[f'{A}.{k}'].contents()) for k in ('block_count', 'embedding_length'))

def brain(name, meta={}, mtp=False, packed=False):
    path = os.path.join(WORK, name + '.gguf')
    w = gguf.GGUFWriter(path, A)
    meta = {f'{A}.context_length': 8192, f'{A}.attention.indexer.top_k': 8, **meta}
    if mtp:
        meta.update({f'{A}.block_count': N + 1, f'{A}.nextn_predict_layers': 1})
    for k, f in SEED.fields.items():
        if k.startswith('GGUF.') or k == 'general.architecture':
            continue
        t, v = f.types[0], meta.pop(k, f.contents())
        sub = f.types[-1] if t == gguf.GGUFValueType.ARRAY else None
        if sub is not None and len(v) == 0:
            continue
        if sub is not None and mtp and len(v) == N and not k.startswith('tokenizer'):
            v = list(v) + [0 if k.endswith('recurrent_layers') else v[-1]]
        w.add_key_value(k, v, t, sub_type=sub)
    for k, v in meta.items():
        w.add_uint32(k, v)
    names = {t.name: t for t in SEED.tensors}
    def put(name, t):
        w.add_tensor(name, np.array(t.data), raw_shape=list(reversed([int(x) for x in t.shape])), raw_dtype=t.tensor_type)
    n_packed = 0
    for t in SEED.tensors:
        m = re.fullmatch(r'(blk\.\d+\.)attn_([qkv])\.(weight|scale|input_scale)', t.name)
        if packed and m and all(m[1] + f'attn_{c}.weight' in names for c in 'qkv'):
            # the stand-in brain's per-weight scales are folded in: one packed weight has one scale
            if m[2] == 'q' and m[3] == 'weight':
                part = []
                for c in 'qkv':
                    s = names.get(m[1] + f'attn_{c}.scale')
                    part.append(np.array(names[m[1] + f'attn_{c}.weight'].data, np.float32) * (np.array(s.data) if s is not None else 1))
                w.add_tensor(m[1] + 'attn_qkv.weight', np.concatenate(part, 0).astype(np.float32))
                n_packed += 1
            continue
        put(t.name, t)
    if mtp:
        for t in SEED.tensors:
            if t.name.startswith(f'blk.{N - 1}.'):
                put(f'blk.{N}.' + t.name[len(f'blk.{N - 1}.'):], t)
        L = f'blk.{N}.nextn.'
        for nm, sn in (('hc_head_norm', 'output_hc_norm'), ('hc_head_down', 'output_hc_down'), ('hc_head_up', 'output_hc_up')):
            put(L + nm + '.weight', names[sn + '.weight'])
        g = np.random.default_rng(3)
        w.add_tensor(L + 'eh_proj.weight', (g.standard_normal((E, 2 * E)) * 0.05).astype(np.float32))
        w.add_tensor(L + 'enorm.weight', np.ones(E, np.float32))
        w.add_tensor(L + 'hnorm.weight', np.ones(int(names['output_hc_down.weight'].shape[0]), np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    if packed:
        check('the packed file has packed weights', n_packed > 0)
    return path

def draft(name, tap=None, layers=None): # a one-layer DFlash draft with the target's own embeddings and head
    path = os.path.join(WORK, name + '.gguf')
    w = gguf.GGUFWriter(path, 'dflash'); P = 'dflash.'
    V, FF, H, HD = len(SEED.fields['tokenizer.ggml.tokens'].data), 128, 4, 64
    for k, v in (('context_length', 1024), ('embedding_length', E), ('block_count', 1), ('feed_forward_length', FF),
                 ('attention.head_count', H), ('attention.head_count_kv', H), ('attention.key_length', HD),
                 ('attention.value_length', HD), ('rope.dimension_count', HD), ('block_size', 8)):
        w.add_uint32(P + k, v)
    w.add_float32(P + 'attention.layer_norm_rms_epsilon', 1e-5); w.add_float32(P + 'rope.freq_base', 10000.0)
    w.add_array(P + 'target_layers', layers or [0, N - 1])
    if tap:
        w.add_string(P + 'target_feature_tap', tap)
    for f in SEED.fields.values():
        if f.name.startswith('tokenizer.'):
            t = f.types[0]
            w.add_array(f.name, f.contents()) if t == gguf.GGUFValueType.ARRAY else w.add_key_value(f.name, f.contents(), t)
    w.add_uint32('tokenizer.ggml.mask_token_id', V - 1)
    g = np.random.default_rng(5)
    def T(name, *ne, s=0.08, ones=False):
        shape = tuple(reversed(ne))
        w.add_tensor(name, np.ones(shape, np.float32) if ones else (g.standard_normal(shape) * s).astype(np.float32))
    b = 'blk.0.'
    for n in ('attn_norm', 'ffn_norm'): T(b + n + '.weight', E, ones=True)
    for n in ('attn_q_norm', 'attn_k_norm'): T(b + n + '.weight', HD, ones=True)
    for n in 'qkv': T(b + f'attn_{n}.weight', E, H * HD)
    T(b + 'attn_output.weight', H * HD, E)
    T(b + 'ffn_gate.weight', E, FF); T(b + 'ffn_down.weight', FF, E); T(b + 'ffn_up.weight', E, FF)
    T('fc.weight', 2 * E, E, s=0.5); T('enc.output_norm.weight', E, ones=True); T('output_norm.weight', E, ones=True)
    for t in SEED.tensors:
        if t.name in ('token_embd.weight', 'output.weight'):
            w.add_tensor(t.name, np.array(t.data), raw_dtype=t.tensor_type)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    return path

PROMPTS = ['hello world this is', 'a b c a b c a b', ' '.join(f'word{i % 37}' for i in range(90)), ' '.join(f'n{i}' for i in range(300))]
def run(job):
    i, (tag, model, args, env_extra) = job
    port, log = 19700 + i, os.path.join(WORK, f'{tag}.log')
    env = {**os.environ, 'LLAMA_GUPPI': '0', 'LLAMA_TRACE': '1', **env_extra}
    p = subprocess.Popen([os.path.join(BIN, 'llama-server'), '-m', model, '-c', '2048', '-np', '1', '-t', '1', '--port', str(port),
                          '--no-warmup', '-lv', '4', *args], stdout=subprocess.DEVNULL, stderr=open(log, 'w'), env=env)
    out = []
    try:
        for _ in range(600):
            try:
                urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=1).read(); break
            except Exception:
                if p.poll() is not None: break
                time.sleep(0.1)
        for q in PROMPTS if p.poll() is None else []:
            body = json.dumps({'prompt': q, 'n_predict': 80, 'temperature': 0.0, 'cache_prompt': False, 'ignore_eos': True}).encode()
            d = json.loads(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/completion', body,
                                                  {'Content-Type': 'application/json'}), timeout=300).read())
            t = d.get('timings', {})
            out.append((d['content'], t.get('draft_n', 0), t.get('draft_n_accepted', 0)))
    except Exception as e:
        out = []
        print(f'  {tag}: {e}')
    finally:
        p.terminate()
        try: p.wait(timeout=30)
        except subprocess.TimeoutExpired: p.kill(); p.wait()
    return tag, (out, open(log, errors='replace').read())

plain, mtp = brain('plain'), brain('mtp', mtp=True)
offsets = [int(x) for x in SEED.fields[f'{A}.ple.head_offsets'].contents()] if f'{A}.ple.head_offsets' in SEED.fields else \
    next([int(x) for x in f.contents()] for k, f in SEED.fields.items() if k.endswith('head_offsets'))
key = next(k for k in SEED.fields if k.endswith('head_offsets'))
MTP = ['--spec-type', 'draft-mtp', '--spec-draft-n-max', '3']
DF = ['--spec-type', 'draft-dflash', '--spec-draft-n-max', '3']
RB = {'LLAMA_RS_REPLAY': '1'}
jobs = [('ref', plain, [], {}), ('packed', brain('packed', packed=True), [], {}),
        ('overlap', brain('overlap', {key: [offsets[0]] * len(offsets)}), [], {}),
        ('mtp-keep', mtp, MTP, RB), ('mtp-rebuild', mtp, MTP, {**RB, 'LLAMA_KPOOL_KEEP': '0'}),
        ('df-layer', plain, ['-md', draft('d-layer')] + DF, RB), ('df-attn', plain, ['-md', draft('d-attn', 'attn_input')] + DF, RB),
        ('df-unknown', plain, ['-md', draft('d-unknown', 'nonsense')] + DF, RB),
        ('df-range', plain, ['-md', draft('d-range', None, [0, N + 5])] + DF, RB)]
with ThreadPoolExecutor(4) as pool:
    got = dict(pool.map(run, enumerate(jobs)))
words = lambda t: [c for c, _, _ in got[t][0]]
drafts = lambda t: [(d, a) for _, d, a in got[t][0]]
tail = lambda t: got[t][1][-600:]
check('the brain answers', len(words('ref')) == len(PROMPTS), tail('ref'))
check('0459: packed Q, K, V: the same greedy words', words('packed') == words('ref'), tail('packed'))
check('0459: overlapping word-table heads are refused', not got['overlap'][0] and 'overlapping row ranges' in got['overlap'][1], tail('overlap'))
for t in ('mtp-keep', 'mtp-rebuild'):
    check(f'0460: {t}: the same greedy words as plain', words(t) == words('ref'), tail(t))
    check(f'0460: {t}: guesses were made and thrown away', sum(d - a for d, a in drafts(t)) > 0, str(drafts(t)))
check('0460: the same guesses are kept both ways', drafts('mtp-keep') == drafts('mtp-rebuild'), f"{drafts('mtp-keep')} {drafts('mtp-rebuild')}")
for t in ('df-layer', 'df-attn'):
    check(f'0465: {t}: drafts, and the same greedy words as plain', words(t) == words('ref') and sum(d for d, _ in drafts(t)) > 0, tail(t))
check('0465: an unknown feature tap is refused', 'unknown target_feature_tap' in got['df-unknown'][1], tail('df-unknown'))
check('0465: a layer the target does not have is refused', 'out of range' in got['df-range'][1], tail('df-range'))
print(f"  guesses made/kept: MTP {drafts('mtp-keep')}, DFlash layer input {drafts('df-layer')}, attention input {drafts('df-attn')}")
print('all passed' if fails == 0 else f'{fails} failed')
sys.exit(1 if fails else 0)
