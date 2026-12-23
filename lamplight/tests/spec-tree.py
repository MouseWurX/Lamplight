#!/usr/bin/env python3
# Lamplight 0261 dflash2-trees + 0262 server tree rounds test. Tiny random brains, nothing downloaded.
#   python3 lamplight/tests/spec-tree.py <llama.cpp checkout with the patches, built> [work folder]
# It checks that:
#   - spec_best_first_tree (common/spec-tree.h) keeps FLYX's rule (enwove/flyx, Apache-2.0, ops/draft/ref.h): a
#     Python copy of the rule on random scores gives the same guesses and parents, and the trunk is the greedy chain
#   - the server with a DFlash2 draft and LLAMA_SPEC_TREE=15 checks tree rounds (its log says so), keeps some guesses,
#     and writes the same greedy words as without guess-ahead and as with chains; on an attention brain (qwen3) and on
#     a Qwen 3.5 delta-net brain (LLAMA_RS_REPLAY=1 LLAMA_TREE_GDN=1)
#   - without the key nothing changes: no tree rounds
import json, math, os, random, re, subprocess, sys, tempfile, time, urllib.request
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: spec-tree.py <llama.cpp checkout, built> [work folder]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='spectree-')
os.makedirs(WORK, exist_ok=True)
BIN = os.path.join(SRC, 'build', 'bin')
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''))
    fails += not ok

# ---- 1. the tree rule against a Python copy of FLYX's best_first_tree ----------------------------------------------
def flyx_tree(width, depths, k, score):
    none = -math.inf
    pool = [none] * ((width + 1) * k)
    cidx, depth, value = [0] * (width + 1), [0] * (width + 1), [0.0] * (width + 1)
    drafts, parents = [], []
    trunk = min(width, depths)
    for n in range(width):
        if depth[n] < depths:
            s = [score(cidx[n], depth[n], c) for c in range(k)]
            m = max(s); lz = math.log(sum(math.exp(x - m) for x in s))
            for c in range(k):
                pool[n * k + c] = value[n] + s[c] - m - lz
        frm = n * k if n < trunk else 0
        best = -1
        for i in range(frm, (n + 1) * k):
            if pool[i] != none and (best < 0 or pool[i] > pool[best]):
                best = i
        r = n + 1
        if best < 0:
            parents.append(-1); cidx[r] = 0; value[r] = none; depth[r] = 1
        else:
            u = best // k
            parents.append(u - 1); cidx[r] = best % k; value[r] = pool[best]; depth[r] = depth[u] + 1; pool[best] = none
        drafts.append((depth[r] - 1) * 100 + cidx[r])
    return drafts, parents

cpp = os.path.join(WORK, 'tree-rule.cpp')
open(cpp, 'w').write(r'''
#include "spec-tree.h"
#include <cstdio>
#include <vector>
int main() {
    int width, depths, k;
    while (scanf("%d %d %d", &width, &depths, &k) == 3) {
        std::vector<double> sc((size_t) depths * k * k);
        for (auto & v : sc) scanf("%lf", &v);
        std::vector<int32_t> d(width), p(width);
        spec_best_first_tree(width, depths, k, [](int dd, int c) { return dd * 100 + c; },
            [&](int pp, int dd, int c) { return sc[((size_t) dd * k + pp) * k + c]; }, d.data(), p.data());
        for (int i = 0; i < width; ++i) printf("%d %d ", d[i], p[i]);
        printf("\n");
    }
}
''')
exe = os.path.join(WORK, 'tree-rule')
subprocess.run(['c++', '-O1', '-std=c++17', '-I', os.path.join(SRC, 'common'), cpp, '-o', exe], check=True)
rng = random.Random(5)
cases, want = [], []
for _ in range(300):
    width, depths, k = rng.randint(1, 24), rng.randint(1, 15), rng.choice([1, 2, 3, 8])
    sc = [round(rng.gauss(0, 2), 3) for _ in range(depths * k * k)]
    if rng.random() < 0.2:
        sc = [round(x) for x in sc]  # ties
    cases.append(f'{width} {depths} {k} ' + ' '.join(map(str, sc)))
    want.append(flyx_tree(width, depths, k, lambda p, d, c, sc=sc, k=k: sc[(d * k + p) * k + c]))
got = subprocess.run([exe], input='\n'.join(cases) + '\n', capture_output=True, text=True, check=True).stdout.split('\n')
same = trunk_ok = 0
for (w_d, w_p), line, case in zip(want, got, cases):
    v = list(map(int, line.split()))
    same += v[0::2] == w_d and v[1::2] == w_p
    width, depths, k = map(int, case.split()[:3])
    sc = list(map(float, case.split()[3:]))
    chain, p = [], 0
    for d in range(min(width, depths)):
        row = sc[(d * k + p) * k:(d * k + p) * k + k]
        p = max(range(k), key=lambda c: (row[c], -c)); chain.append(d * 100 + p)
    trunk_ok += v[0::2][:len(chain)] == chain and v[1::2][:len(chain)] == list(range(-1, len(chain) - 1))
check('the tree rule matches FLYX\'s best_first_tree (300 random lattices)', same == len(cases), f'{same}/{len(cases)}')
check('the trunk is the greedy chain', trunk_ok == len(cases), f'{trunk_ok}/{len(cases)}')

# ---- 2. the server ----------------------------------------------------------------------------------------------
for arch in ('qwen3', 'qwen35'):
    subprocess.run([os.path.join(BIN, 'test-llama-archs'), '-a', f'^{arch}$', '-d', '0.5', '-o', WORK + os.sep],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def draft_for(target, path, seed):
    r = GGUFReader(target)
    A = r.fields['general.architecture'].contents()
    E = int(r.fields[f'{A}.embedding_length'].contents())
    V = len(r.fields['tokenizer.ggml.tokens'].data)
    n_layer = int(r.fields[f'{A}.block_count'].contents())
    L, FF, H, HD, R, K, KER, GRP = 1, 128, 4, 64, 16, 15, 3, 64
    w = GGUFWriter(path, 'dflash'); P = 'dflash.'
    for key, v in (('context_length', 1024), ('embedding_length', E), ('block_count', L), ('feed_forward_length', FF),
                   ('attention.head_count', H), ('attention.head_count_kv', H), ('attention.key_length', HD),
                   ('attention.value_length', HD), ('rope.dimension_count', HD), ('block_size', 8),
                   ('conv_kernel_size', KER), ('conv_group_size', GRP), ('selector_rank', R), ('selector_top_k', K)):
        w.add_uint32(P + key, v)
    w.add_float32(P + 'attention.layer_norm_rms_epsilon', 1e-5); w.add_float32(P + 'rope.freq_base', 10000.0)
    w.add_array(P + 'target_layers', [0, n_layer - 1])
    for f in r.fields.values():
        if f.name.startswith('tokenizer.'):
            t = f.types[0]
            w.add_array(f.name, f.contents()) if t == GGUFValueType.ARRAY else w.add_key_value(f.name, f.contents(), t)
    w.add_uint32('tokenizer.ggml.mask_token_id', V - 1)
    g = np.random.default_rng(seed)
    def T(name, *ne, s=0.08, ones=False):
        shape = tuple(reversed(ne))
        w.add_tensor(name, np.ones(shape, np.float32) if ones else (g.standard_normal(shape) * s).astype(np.float32))
    b = 'blk.0.'
    T(b + 'attn_norm.weight', E, ones=True); T(b + 'attn_q.weight', E, H * HD); T(b + 'attn_k.weight', E, H * HD)
    T(b + 'attn_v.weight', E, H * HD); T(b + 'attn_output.weight', H * HD, E)
    T(b + 'attn_q_norm.weight', HD, ones=True); T(b + 'attn_k_norm.weight', HD, ones=True)
    T(b + 'ffn_norm.weight', E, ones=True); T(b + 'ffn_gate.weight', E, FF); T(b + 'ffn_down.weight', FF, E); T(b + 'ffn_up.weight', E, FF)
    for c in ('attn', 'ffn'):
        T(b + f'{c}_conv_base', E, KER, 2); T(b + f'{c}_conv_proj.weight', E, 2 * KER * (E // GRP))
    T('fc.weight', 2 * E, E, s=0.05); T('enc.output_norm.weight', E, ones=True); T('output_norm.weight', E, ones=True)
    T('selector_predecessor.weight', R, V, s=0.5); T('selector_successor.weight', R, V, s=0.5); T('selector_hidden.weight', E, R)
    # the target's own embeddings and head, so the draft's first guess often is the target's word
    for t in r.tensors:
        if t.name in ('token_embd.weight', 'output.weight'):
            w.add_tensor(t.name, np.array(t.data), raw_dtype=t.tensor_type)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

PROMPTS = ['hello world this is', 'one two three four five six seven eight nine ten eleven twelve', 'a b c a b c a b']
port = [18900]
def run(tag, model, args, env_extra):
    port[0] += 1
    log = os.path.join(WORK, f'{tag}.log')
    env = {**os.environ, **env_extra}
    p = subprocess.Popen([os.path.join(BIN, 'llama-server'), '-m', model, '-c', '1024', '-np', '1', '-t', '2',
                          '--port', str(port[0])] + args, stdout=subprocess.DEVNULL, stderr=open(log, 'w'), env=env)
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
                t = d.get('timings', {})
                ids = [c['id'] for c in d.get('completion_probabilities', [])]
                toks = json.loads(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port[0]}/tokenize',
                    json.dumps({'content': pr, 'add_special': True}).encode(), {'Content-Type': 'application/json'}),
                    timeout=60).read())['tokens']
                out.append((d['content'], t.get('draft_n', 0), t.get('draft_n_accepted', 0), toks + ids))
    finally:
        p.terminate()
        try: p.wait(timeout=30)
        except subprocess.TimeoutExpired: p.kill(); p.wait()
    return out, open(log).read()

words = lambda o: [c for c, _, _, _ in o] if o else None
kept = lambda o: sum(a for _, _, a, _ in o) if o else 0
SPEC = ['--spec-type', 'draft-dflash', '--spec-draft-n-max', '3']
for name, rs_env in (('qwen3-dense', {}), ('qwen35-dense', {'LLAMA_RS_REPLAY': '1', 'LLAMA_TREE_GDN': '1'})):
    target = os.path.join(WORK, name + '.gguf')
    draft = os.path.join(WORK, name + '-dflash2.gguf')
    draft_for(target, draft, 3)
    ref, _ = run(f'{name}-ref', target, [], rs_env)
    check(f'{name}: answers without guess-ahead', ref is not None)
    chain, log_c = run(f'{name}-chain', target, ['-md', draft] + SPEC, rs_env)
    check(f'{name}: DFlash2 chains, the same greedy words', chain is not None and words(chain) == words(ref), log_c[-400:])
    check(f'{name}: no key, no tree rounds', 'tree round' not in log_c)
    tree, log_t = run(f'{name}-tree', target, ['-md', draft] + SPEC, {**rs_env, 'LLAMA_SPEC_TREE': '15', 'LLAMA_TRACE': '1'})
    check(f'{name}: LLAMA_SPEC_TREE=15 is taken', 'tree rounds of up to' in log_t, log_t[-600:])
    n_rounds = len(re.findall(r'tree round: 15 guesses', log_t))
    check(f'{name}: tree rounds of 15 guesses are checked', n_rounds > 0, log_t[-600:])
    check(f'{name}: tree rounds, the same greedy words', tree is not None and words(tree) == words(ref),
          f'{words(tree)} vs {words(ref)}')
    print(f'  {name}: guesses kept, chains {kept(chain)}, trees {kept(tree)}; tree rounds {n_rounds}')
    # the answer's next words planted on random paths (tests only): walks keep up to 5 guesses, the words stay the same
    truth = os.path.join(WORK, name + '-truth.txt')
    open(truth, 'w').write('\n'.join(' '.join(map(str, ids)) for _, _, _, ids in ref) + '\n')
    deep, log_d = run(f'{name}-tree-deep', target, ['-md', draft] + SPEC,
                      {**rs_env, 'LLAMA_SPEC_TREE': '15', 'LLAMA_TRACE': '1', 'LLAMA_SPEC_TREE_TEST_TRUTH': truth})
    kept_n = [int(m) for m in re.findall(r'tree round: 15 guesses, \d+ after the anchor, (\d+) kept', log_d)]
    print(f'  {name}: planted rounds {len(kept_n)}, kept per round {sorted(set(kept_n))}, guesses kept {kept(deep)}')
    check(f'{name}: planted trees keep 2 or more guesses in a round', max(kept_n, default=0) >= 2, log_d[-600:])
    check(f'{name}: planted trees, the same greedy words', deep is not None and words(deep) == words(ref),
          f'{words(deep)} vs {words(ref)}')

print('all passed' if fails == 0 else f'{fails} failed')
sys.exit(1 if fails else 0)
