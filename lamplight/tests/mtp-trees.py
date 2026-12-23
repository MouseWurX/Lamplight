#!/usr/bin/env python3
# Lamplight 0413 mtp-trees + 0414 server-tree-slots test. Tiny random brains, nothing downloaded.
#   python3 lamplight/tests/mtp-trees.py <llama.cpp checkout with the patches, built> [work folder]
# It checks that:
#   - spec_tree_calibration (common/spec-tree.h) learns as FLYX's PlattScaler does (enwove/flyx, Apache-2.0; a Python
#     copy on random rounds gives the same slopes and biases), and spec_tree_grower, given beams wide enough, finds the
#     best guesses of the whole candidate tree, a parent before its children and the best chain first
#   - llama-server with a brain's own MTP head and LLAMA_SPEC_TREE=7 checks trees (its log says so) and writes the same
#     greedy words as without guess-ahead and as with chains: Qwen 4 (a tight and an open indexer) and Qwen 3.5 MoE,
#     one chat, and four chats at once whose prompts come in while others' trees are checked
#   - the same with the answer's next words planted in the trees (so that several guesses of a round are kept)
import json, math, os, random, re, subprocess, sys, tempfile, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: mtp-trees.py <llama.cpp checkout, built> [work folder]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='mtptree-')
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

# ---- 1. the rule ------------------------------------------------------------------------------------------------
cpp = os.path.join(WORK, 'tree-grow.cpp')
open(cpp, 'w').write(r'''
#include "spec-tree.h"
#include <cstdio>
#include <vector>
int main() {
    int what;
    while (scanf("%d", &what) == 1) {
        if (what == 0) { // rounds to learn from: n, then parent q kept of each guess, then whether the end was tested
            int rounds; if (scanf("%d", &rounds) != 1) return 1;
            spec_tree_calibration cal;
            while (rounds--) {
                int n, np, end; if (scanf("%d", &n) != 1) return 1;
                std::vector<int32_t> par(n), path; std::vector<float> q(n);
                for (int i = 0; i < n; ++i) if (scanf("%d %f", &par[i], &q[i]) != 2) return 1;
                if (scanf("%d", &np) != 1) return 1;
                path.resize(np); for (auto & p : path) if (scanf("%d", &p) != 1) return 1;
                if (scanf("%d", &end) != 1) return 1;
                cal.observe(par, q, path.data(), np, end != 0);
            }
            for (int d = 0; d < 4; ++d) printf("%.6f %.6f ", cal.depth[d].slope, cal.depth[d].bias);
        } else { // grow: width beam steps k least, then k shares for every possible guess in breadth-first order
            int width, beam, steps, k; float least; if (scanf("%d %d %d %d %f", &width, &beam, &steps, &k, &least) != 5) return 1;
            size_t n = 0, lvl = 1; for (int d = 0; d < steps; ++d) { lvl *= k; n += lvl; }
            std::vector<float> share(n); for (auto & v : share) if (scanf("%f", &v) != 1) return 1;
            spec_tree_calibration cal; spec_tree_grower g; if (least > 0) g.floor = std::log(least);
            // token = the guess's place in the breadth-first order
            auto expand = [&](int32_t node) {
                const long first = node < 0 ? 0 : (long) (g.nodes[node].token + 1)*k;
                for (int c = 0; c < k; ++c) g.add(cal, node, (int32_t) (first + c), share[first + c]);
            };
            expand(-1);
            int ran = 1;
            for (int s = 1; s < steps; ++s) for (int32_t x : g.next(beam, width)) { expand(x); ++ran; }
            std::vector<int32_t> t, p; std::vector<float> q; g.finish(width, t, p, q);
            printf("%d ", ran); for (size_t i = 0; i < t.size(); ++i) printf("%d %d ", t[i], p[i]);
        }
        printf("\n");
    }
}
''')
exe = os.path.join(WORK, 'tree-grow')
subprocess.run(['c++', '-O1', '-std=c++17', '-I', os.path.join(SRC, 'common'), cpp, '-o', exe], check=True)
rng = random.Random(3)
f32 = np.float32

def logit(q):
    q = min(max(q, 0.0), 1.0)
    return -12.0 if q <= 0 else 12.0 if q >= 1 else min(12.0, max(-12.0, math.log(q) - math.log1p(-q)))

class Platt: # FLYX's PlattScaler (core/speculation/confidence.cpp)
    def __init__(self): self.a, self.b, self.h = 1.0, 0.0, [2.0, 0.0, 2.0]
    def observe(self, x, y):
        pk = 1 / (1 + math.exp(-min(20, max(-20, self.b + self.a * x))))
        err, var = y - pk, max(pk * (1 - pk), 0.05)
        self.h = [0.985 * self.h[0] + var, 0.985 * self.h[1] + var * x, 0.985 * self.h[2] + var * x * x]
        a00, a01, a11 = self.h[0] + 2, self.h[1], self.h[2] + 2
        g0, g1 = err - 0.01 * self.b, err * x - 0.01 * (self.a - 1)
        det = a00 * a11 - a01 * a01
        if det <= 1e-6: return
        db, dl = (a11 * g0 - a01 * g1) / det, (a00 * g1 - a01 * g0) / det
        nxt = self.a + dl
        if nxt < 0.05 or nxt > 4:
            lim = min(4, max(0.05, nxt)); db = (g0 - a01 * (lim - self.a)) / a00; self.a = lim
        else:
            self.a = nxt
        self.b = min(4, max(-4, self.b + db))

line, plat = [], [Platt() for _ in range(32)]
rounds = 400
for _ in range(rounds):
    n = rng.randint(1, 15)
    par = [rng.randint(-1, i - 1) for i in range(n)]
    q = [round(rng.random() ** 2, 5) for _ in range(n)]
    path, at = [], -1
    while True:
        kids = [i for i in range(n) if par[i] == at]
        if not kids or rng.random() < 0.35: break
        at = rng.choice(kids); path.append(at)
    end = int(rng.random() < 0.9)
    line += [str(n)] + [f'{p} {x}' for p, x in zip(par, q)] + [str(len(path))] + [str(x) for x in path] + [str(end)]
    depth = {}
    for i in range(n):
        depth[i] = 0 if par[i] < 0 else depth[par[i]] + 1
        if (par[i] >= 0 and par[i] not in path) or (par[i] == at and not end) or q[i] <= 0: continue
        plat[depth[i]].observe(logit(q[i]), float(i in path))
cases, want = [f'0 {rounds} ' + ' '.join(line)], []
for case in range(300): # the last 100: guesses worth less than `least` left out (0415)
    width, steps, k = rng.randint(1, 15), rng.randint(1, 4), rng.choice([2, 3, 4])
    least = 0 if case < 200 else round(rng.uniform(0.02, 0.6), 4)
    total = sum(k ** (d + 1) for d in range(steps))
    share = []
    for _ in range(total // k):
        v = [rng.random() ** 3 + 1e-3 for _ in range(k)]; share += [round(x / sum(v), 6) for x in v]
    cases.append(f'1 {width} 99 {steps} {k} {least} ' + ' '.join(map(str, share)))
    val, par = [], []
    for i in range(total):
        p = i // k - 1
        par.append(p); val.append((val[p] if p >= 0 else 0.0) - math.log1p(math.exp(-logit(share[i]))))
    best = sorted(range(total), key=lambda i: -val[i])[:width]
    best = [i for i in best if least == 0 or val[i] >= math.log(least)]
    want.append((set(best), par, val))
got = subprocess.run([exe], input='\n'.join(cases) + '\n', capture_output=True, text=True, check=True).stdout.strip().split('\n')
fit = list(map(float, got[0].split()))
ref = [x for d in range(4) for x in (plat[d].a, plat[d].b)]
check('the calibration learns as FLYX\'s does (400 random rounds)', max(abs(a - b) for a, b in zip(fit, ref)) < 2e-3, f'{fit} vs {ref}')
ok_set = ok_order = 0
for (best, par, val), l in zip(want, got[1:]):
    v = list(map(int, l.split()))[1:]
    toks, pars = v[0::2], v[1::2]
    ok_set += set(toks) == best
    good = all(p < i and (toks[p] if p >= 0 else -1) == par[t] for i, (t, p) in enumerate(zip(toks, pars)))
    chain, at = [], -1
    while True: # the best child of each, while it is in the tree
        kids = [t for t in toks if par[t] == at]
        if not kids: break
        at = max(kids, key=lambda t: val[t]); chain.append(at)
    ok_order += good and toks[:len(chain)] == chain
check('a grown tree holds the best guesses of all (300 random trees)', ok_set == len(want), f'{ok_set}/{len(want)}')
check('parents first, the best chain in front', ok_order == len(want), f'{ok_order}/{len(want)}')

# ---- 2. the server ----------------------------------------------------------------------------------------------
def add_mtp(src, dst, extra, mtp=True):
    # mtp False: only the changed keys. Else the last block copied as the MTP block, with random mixers (as ctx-change-mtp.py and guppi-mtp.py)
    r = gguf.GGUFReader(src)
    A = r.fields['general.architecture'].contents()
    n, E = int(r.fields[f'{A}.block_count'].contents()), int(r.fields[f'{A}.embedding_length'].contents())
    w = gguf.GGUFWriter(dst, A)
    for k, f in r.fields.items():
        if k.startswith('GGUF.') or k in ('general.architecture', f'{A}.nextn_predict_layers'):
            continue
        t = f.types[0]
        sub = f.types[-1] if t == gguf.GGUFValueType.ARRAY else None
        v = f.contents()
        if sub is not None and len(v) == 0:
            continue
        if k == f'{A}.block_count': v = n + int(mtp)
        elif k in extra: v = extra[k]
        elif mtp and sub is not None and len(v) == n and not k.startswith('tokenizer'):
            v = list(v) + [0 if k.endswith('recurrent_layers') else v[-1]]
        w.add_key_value(k, v, t, sub_type=sub)
    if mtp:
        w.add_uint32(f'{A}.nextn_predict_layers', 1)
    def put(name, t):
        w.add_tensor(name, np.array(t.data), raw_shape=list(reversed([int(x) for x in t.shape])), raw_dtype=t.tensor_type)
    names = {t.name: t for t in r.tensors}
    for t in r.tensors:
        put(t.name, t)
    if mtp:
        for t in r.tensors:
            if t.name.startswith(f'blk.{n - 1}.'):
                put(f'blk.{n}.' + t.name[len(f'blk.{n - 1}.'):], t)
        mtp_extra(w, A, n, E, names, put)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

def mtp_extra(w, A, n, E, names, put):
    L, hnorm = f'blk.{n}.nextn.', E
    if A == 'qwen4exp':
        for nm, sn in [('hc_head_norm', 'output_hc_norm'), ('hc_head_down', 'output_hc_down'), ('hc_head_up', 'output_hc_up')]:
            put(L + nm + '.weight', names[sn + '.weight'])
        hnorm = int(names['output_hc_down.weight'].shape[0])
    g = np.random.default_rng(3)
    w.add_tensor(L + 'eh_proj.weight', (g.standard_normal((E, 2 * E)) * 0.05).astype(np.float32))
    w.add_tensor(L + 'enorm.weight', np.ones(E, np.float32))
    w.add_tensor(L + 'hnorm.weight', np.ones(hnorm, np.float32))

for arch in ('qwen4exp', 'qwen35moe'):
    subprocess.run([os.path.join(BIN, 'test-llama-archs'), '-a', f'^{arch}$', '-s', '4', '-d', '0.5', '-o', WORK + os.sep],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
CTX = {'qwen4exp.context_length': 8192, 'qwen35moe.context_length': 8192}
brains = []
for name, arch, extra in (('q4-k8', 'qwen4exp', {'qwen4exp.attention.indexer.top_k': 8}), ('q4-all', 'qwen4exp', {}), ('q35', 'qwen35moe', {})):
    path = os.path.join(WORK, name + '-mtp.gguf')
    add_mtp(os.path.join(WORK, f'{arch}-moe.gguf'), path, {**CTX, **extra})
    plain = os.path.join(WORK, name + '-plain.gguf')
    add_mtp(os.path.join(WORK, f'{arch}-moe.gguf'), plain, {**CTX, **extra}, mtp=False)
    brains.append((name, path, plain))

PROMPTS = ['hello world this is', 'one two three four five six seven eight nine ten eleven twelve', 'a b c a b c a b',
           ' '.join(f'word{i % 37}' for i in range(90)), 'the end of the story', ' '.join(f'n{i}' for i in range(60))]
def ask(port, path, body):
    req = urllib.request.Request(f'http://127.0.0.1:{port}{path}', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    return json.loads(urllib.request.urlopen(req, timeout=300).read())

def run(tag, port, model, args, env_extra, slots):
    log = os.path.join(WORK, f'{tag}.log')
    env = {**os.environ, 'LLAMA_GUPPI': '0', 'LLAMA_RS_REPLAY': '1', 'LLAMA_TREE_GDN': '1', **env_extra}
    p = subprocess.Popen([os.path.join(BIN, 'llama-server'), '-m', model, '-c', str(1024 * slots), '-np', str(slots), '-t', '2', '--port', str(port),
                          '--no-warmup', *args], stdout=subprocess.DEVNULL, stderr=open(log, 'w'), env=env)
    out = None
    try:
        for _ in range(300):
            try:
                urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=1).read(); break
            except Exception:
                if p.poll() is not None: break
                time.sleep(0.1)
        def one(i):
            time.sleep(0.05 * i if slots > 1 else 0) # prompts come in while others are written
            d = ask(port, '/completion', {'prompt': PROMPTS[i], 'n_predict': 60 + 7 * i, 'temperature': 0.0, 'cache_prompt': False, 'n_probs': 2, 'ignore_eos': True})
            t = d.get('timings', {})
            toks = ask(port, '/tokenize', {'content': PROMPTS[i], 'add_special': True})['tokens']
            return d['content'], t.get('draft_n', 0), t.get('draft_n_accepted', 0), toks + [c['id'] for c in d.get('completion_probabilities', [])]
        if p.poll() is None:
            with ThreadPoolExecutor(slots) as pool:
                out = list(pool.map(one, range(len(PROMPTS))))
    except Exception as e:
        out = None
        print(f'  {tag}: {e}')
    finally:
        p.terminate()
        try: p.wait(timeout=30)
        except subprocess.TimeoutExpired: p.kill(); p.wait()
    return out, open(log, errors='replace').read()

words = lambda o: [c for c, _, _, _ in o] if o else None
kept = lambda o: sum(a for _, _, a, _ in o) if o else 0
MTP = ['--spec-type', 'draft-mtp', '--spec-draft-n-max', '3']

def brain_checks(job):
    b, (name, model, plain) = job
    port, res = 19300 + 20 * b, []
    def add(what, ok, why=''): res.append((f'{name}: {what}', ok, why))
    ref, log = run(f'{name}-ref', port, plain, [], {}, 1)
    add('answers without guess-ahead', ref is not None, log[-600:])
    if ref is None: return res, ''
    truth = os.path.join(WORK, name + '-truth.txt')
    open(truth, 'w').write('\n'.join(' '.join(map(str, ids)) for _, _, _, ids in ref) + '\n')
    note, n_tree = f'  {name}: guesses kept:', 0
    for i, (what, slots, args, env) in enumerate((
            ('chains', 1, MTP, {}),
            ('trees', 1, MTP, {'LLAMA_SPEC_TREE': '7'}),
            ('trees, weak guesses left out', 1, MTP, {'LLAMA_SPEC_TREE': '7', 'LLAMA_SPEC_TREE_MIN': '0.12'}),
            ('trees, GUPPI on', 1, MTP, {'LLAMA_SPEC_TREE': '15', 'LLAMA_SPEC_TREE_TEST_TRUTH': truth, 'LLAMA_GUPPI': '1'}),
            ('trees, on-card sampling', 1, MTP + ['--backend-sampling'], {'LLAMA_SPEC_TREE': '7', 'LLAMA_MTP_TREE': '6x4'}),
            ('planted trees', 1, MTP, {'LLAMA_SPEC_TREE': '15', 'LLAMA_SPEC_TREE_TEST_TRUTH': truth}),
            ('four chats, trees', 4, MTP, {'LLAMA_SPEC_TREE': '7'}),
            ('four chats, planted trees', 4, MTP, {'LLAMA_SPEC_TREE': '15', 'LLAMA_SPEC_TREE_TEST_TRUTH': truth}),
            ('four chats in one memory, planted trees', 4, MTP + ['--kv-unified'], {'LLAMA_SPEC_TREE': '7', 'LLAMA_SPEC_TREE_TEST_TRUTH': truth}))):
        got, log = run(f'{name}-{i}', port + 1 + i, model, args, {**env, 'LLAMA_TRACE': '1'}, slots)
        rounds = [int(k) for k in re.findall(r'tree round: \d+ guesses, \d+ after the anchor, (\d+) kept', log)]
        note += f' {what} {kept(got)} ({len(rounds)} trees);'
        bad = [j for j, (x, y) in enumerate(zip(words(ref), words(got) or [None] * len(ref))) if x != y]
        add(f'{what}: the same greedy words', not bad, f'prompts {bad}; {log[-500:] if got is None else ""}')
        if 'LLAMA_SPEC_TREE_MIN' in env:
            drafted = sum(d for _, d, _, _ in got) if got else 0
            add(f'{what}: fewer guesses drafted', got is not None and 0 < drafted < n_tree, f'{drafted} against {n_tree}')
            note += f' drafted {drafted} against {n_tree};'
        elif 'LLAMA_SPEC_TREE' in env:
            if what == 'trees' and got: n_tree = sum(d for _, d, _, _ in got)
            add(f'{what}: trees were checked', len(rounds) > 20 and 'draft-mtp grows trees' in log, log[-600:])
            if 'planted' in what:
                add(f'{what}: rounds that keep 2 or more guesses', max(rounds, default=0) >= 2)
        else:
            add(f'{what}: no key, no trees', not rounds and got is not None and got[0][1] > 0)
    return res, note

with ThreadPoolExecutor(max(1, (os.cpu_count() or 2) // 2)) as pool:
    for res, note in pool.map(brain_checks, enumerate(brains)):
        for r in res:
            check(*r)
        print(note)
print('all passed' if fails == 0 else f'{fails} failed')
sys.exit(1 if fails else 0)
