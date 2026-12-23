#!/usr/bin/env python3
# Lamplight 0468, 0470-0474 test: small model families ported from newer llama.cpp. Tiny random brains, nothing downloaded.
#   python3 lamplight/tests/upstream-small-models.py <llama.cpp checkout with the patches, built> [work folder] [a newer llama.cpp's build/bin]
# It checks that:
#   - Aion, MiniMax M3 (and M3.1, where some layers past the dense ones have no indexer), MiniCPM5 MoE, Domyn Edge, Quark and
#     Spark 2.5 load and pass test-llama-archs (save and load again, mixed batches), and answer the same when a long
#     prompt is read in one step and in small steps
#   - a Spark 2.5 brain with a DSpark draft of its layout (fc_norm, head gates, no q/k norms, mask rows, gelu) drafts, and
#     writes the same greedy words as without it
#   - given a newer llama.cpp, both write the same words with the same odds, and draft the same number of words
import json, os, subprocess, sys, tempfile, urllib.request, time
from concurrent.futures import ThreadPoolExecutor
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: upstream-small-models.py <llama.cpp checkout, built> [work folder] [newer llama.cpp build/bin]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='small-')
REF = os.path.abspath(sys.argv[3]) if len(sys.argv) > 3 else None
os.makedirs(WORK, exist_ok=True)
BIN = os.path.join(SRC, 'build', 'bin')
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''), flush=True)
    fails += not ok

ARCHS = {'aion': 'dense', 'minimax-m3': 'moe', 'minicpm5_moe': 'moe', 'domynedge': 'dense', 'quark': 'dense', 'spark2_5': 'dense'}
def arch(a):
    env = {**os.environ, 'TMPDIR': tempfile.mkdtemp(dir=WORK)} # the test names its files the same way in every run
    t = subprocess.run([os.path.join(BIN, 'test-llama-archs'), '-a', f'^{a}$'], env=env, capture_output=True, text=True)
    subprocess.run([os.path.join(BIN, 'test-llama-archs'), '-a', f'^{a}$', '-s', '4', '-d', '0.5', '-o', WORK + os.sep], env=env, capture_output=True)
    return a, t.returncode == 0, f'exit {t.returncode} {t.stdout[-300:]} {t.stderr[-300:]}'
with ThreadPoolExecutor(3) as ex:
    for a, ok, out in ex.map(arch, ARCHS): check(f'{a}: test-llama-archs', ok, out)

def copy(src, dst): # newer llama.cpp refuses the "not set" value the test writes
    r = GGUFReader(src); a = r.fields['general.architecture'].contents()
    w = GGUFWriter(dst, a)
    for f in r.fields.values():
        if f.name.startswith('GGUF.') or f.name == 'general.architecture' or f.name.endswith('.pooling_type'): continue
        t = f.types[0]
        w.add_array(f.name, f.contents()) if t == GGUFValueType.ARRAY else w.add_key_value(f.name, f.contents(), t)
    for t in r.tensors:
        w.add_tensor(t.name, np.array(t.data), raw_dtype=t.tensor_type)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    return dst
B = {a: copy(os.path.join(WORK, f'{a}-{k}.gguf'), os.path.join(WORK, f'{a}.gguf')) for a, k in ARCHS.items()}

r = GGUFReader(B['minimax-m3'])
m3_layers = int(r.fields['minimax-m3.block_count'].contents())
m3_idx = sorted({int(t.name.split('.')[1]) for t in r.tensors if '.indexer.' in t.name})
check('minimax-m3: the test brain has sparse layers', len(m3_idx) > 0)
# M3.1: the last two layers once more, the first of them without its indexer
last = f'blk.{m3_layers - 1}.'
def m31(src, dst):
    r = GGUFReader(src); w = GGUFWriter(dst, 'minimax-m3')
    for f in r.fields.values():
        if f.name.startswith('GGUF.') or f.name in ('general.architecture', 'minimax-m3.block_count', 'minimax-m3.attention.indexer.types'): continue
        t = f.types[0]
        w.add_array(f.name, f.contents()) if t == GGUFValueType.ARRAY else w.add_key_value(f.name, f.contents(), t)
    w.add_block_count(m3_layers + 2)
    w.add_array('minimax-m3.attention.indexer.types', [i in m3_idx for i in range(m3_layers)] + [False, True])
    for t in r.tensors:
        w.add_tensor(t.name, np.array(t.data), raw_dtype=t.tensor_type)
        for n in (0, 1):
            if t.name.startswith(last) and not (n == 0 and '.indexer.' in t.name):
                w.add_tensor(t.name.replace(last, f'blk.{m3_layers + n}.'), np.array(t.data), raw_dtype=t.tensor_type)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    return dst
B['minimax-m3.1'] = m31(B['minimax-m3'], os.path.join(WORK, 'm31.gguf'))

def spark_draft(path, target):
    r = GGUFReader(target)
    E = int(r.fields['spark2_5.embedding_length'].contents()); NV = [t for t in r.tensors if t.name == 'token_embd.weight'][0].shape[1]
    L, FF, H, HD, R, BLOCK, taps = 2, 128, 4, 64, 16, 4, [0, 1]
    w = GGUFWriter(path, 'dflash'); A = 'dflash.'
    for k, v in (('context_length', 4096), ('embedding_length', E), ('block_count', L), ('feed_forward_length', FF), ('attention.head_count', H),
                 ('attention.head_count_kv', 2), ('attention.key_length', HD), ('attention.value_length', HD), ('rope.dimension_count', HD),
                 ('block_size', BLOCK), ('attention.sliding_window', 33)):
        w.add_uint32(A + k, v)
    w.add_float32(A + 'attention.layer_norm_rms_epsilon', 1e-5); w.add_float32(A + 'rope.freq_base', 10000.0)
    w.add_array(A + 'target_layers', taps); w.add_array(A + 'attention.sliding_window_pattern', [True] * L)
    w.add_hidden_act('gelu')
    for f in r.fields.values():
        if f.name.startswith('tokenizer.'):
            t = f.types[0]
            w.add_array(f.name, f.contents()) if t == GGUFValueType.ARRAY else w.add_key_value(f.name, f.contents(), t)
    w.add_uint32('tokenizer.ggml.mask_token_id', int(NV) - 1)
    rng = np.random.default_rng(11)
    def T(name, *ne, s=0.2):
        w.add_tensor(name, (rng.standard_normal(tuple(int(n) for n in reversed(ne))) * s + (1 if 'norm' in name else 0)).astype(np.float32))
    for i in range(L):
        b = f'blk.{i}.'
        T(b + 'attn_norm.weight', E); T(b + 'attn_q.weight', E, H * HD); T(b + 'attn_k.weight', E, 2 * HD); T(b + 'attn_v.weight', E, 2 * HD)
        T(b + 'attn_output.weight', H * HD, E); T(b + 'attn_gate.weight', E, H)
        T(b + 'ffn_norm.weight', E); T(b + 'ffn_gate.weight', E, FF); T(b + 'ffn_down.weight', FF, E); T(b + 'ffn_up.weight', E, FF)
    T('fc.weight', len(taps) * E, E); T('fc_norm.weight', E, len(taps)); T('enc.output_norm.weight', E); T('output_norm.weight', E)
    T('mask_embd.weight', E, BLOCK - 1); T('markov_w1.weight', R, NV); T('markov_w2.weight', R, NV, s=0.5)
    T('conf_proj.weight', E + R, 1); T('conf_proj.bias', 1)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    return path
draft = spark_draft(os.path.join(WORK, 'spark-draft.gguf'), B['spark2_5'])

PROMPTS = ['hello world this is', ' '.join(f'word{i % 37}' for i in range(45)), 'a b c a b c']
port = [18800]
def run(j):
    tag, bin_, model, args = j
    port[0] += 1; pt = port[0]
    log = os.path.join(WORK, tag + '.log')
    p = subprocess.Popen([os.path.join(bin_, 'llama-server'), '-m', model, '-c', '2048', '-np', '1', '-t', '2', '-lv', '4', '--port', str(pt), '--no-warmup', *args],
                         stdout=subprocess.DEVNULL, stderr=open(log, 'w'), env={**os.environ, 'LLAMA_GUPPI': '0'})
    words, odds, drafted, kept = [], [], 0, 0
    try:
        for _ in range(300):
            try:
                urllib.request.urlopen(f'http://127.0.0.1:{pt}/health', timeout=1).read(); break
            except Exception:
                if p.poll() is not None: break
                time.sleep(0.1)
        for q in PROMPTS:
            body = json.dumps(dict(prompt=q, n_predict=300 if tag.startswith('spark') else 50, temperature=0, n_probs=5, ignore_eos=True, cache_prompt=False)).encode()
            d = json.loads(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{pt}/completion', body, {'Content-Type': 'application/json'}), timeout=300).read())
            words.append([c['id'] for c in d['completion_probabilities']])
            odds += [t['logprob'] for c in d['completion_probabilities'] for t in c['top_logprobs']]
            drafted += d['timings'].get('draft_n', 0); kept += d['timings'].get('draft_n_accepted', 0)
    except Exception as e:
        words = f'ERROR {e}: ' + open(log, errors='replace').read()[-300:]
    p.kill(); p.wait()
    return words, odds, drafted, kept

DR = ['-md', draft, '--spec-type', 'draft-dspark', '--spec-draft-n-max', '4']
jobs = [(a, BIN, m, []) for a, m in B.items()] + [(a + '-small', BIN, m, ['-ub', '16', '-b', '16']) for a, m in B.items()] + [('spark-plain', BIN, B['spark2_5'], []), ('spark-draft', BIN, B['spark2_5'], DR)]
if REF: jobs += [(a + '-ref', REF, m, []) for a, m in B.items()] + [('spark-draft-ref', REF, B['spark2_5'], DR)]
with ThreadPoolExecutor(2) as ex: res = dict(zip([j[0] for j in jobs], ex.map(run, jobs)))
gap = lambda x, y: max((abs(p - q) for p, q in zip(x[1], y[1])), default=9.0)
for a in B:
    check(f'{a}: answers', isinstance(res[a][0], list), str(res[a][0]))
    check(f'{a}: same words when the prompt is read in small steps', res[a][0] == res[a + '-small'][0], f'{gap(res[a], res[a + "-small"])}')
    if REF: check(f'{a}: same words and odds as the newer llama.cpp (gap {gap(res[a], res[a + "-ref"]):.1e})', res[a][0] == res[a + '-ref'][0] and gap(res[a], res[a + '-ref']) < 1e-3, str(res[a + '-ref'][0])[:300])
d = res['spark-draft']
check(f'spark2_5 with a DSpark draft: drafts ({d[2]} drafted, {d[3]} kept) and same words as without', d[2] > 0 and d[0] == res['spark-plain'][0], str(d[0])[:600])
if REF: check('spark2_5 with a DSpark draft: as many drafted and kept as the newer llama.cpp', d[2:] == res['spark-draft-ref'][2:], f'{d[2:]} {res["spark-draft-ref"][2:]} {str(res["spark-draft-ref"][0])[:300]}')
print('all passed' if fails == 0 else f'{fails} failed')
sys.exit(1 if fails else 0)
