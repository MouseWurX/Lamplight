#!/usr/bin/env python3
# Lamplight 0327 test: llama-act-dump --act-tensors in,act,out (what each expert of a MoE layer really sees, per layer and
# per expert files). On a tiny made-up brain (random F32 weights, 16 experts, 4 a word) every row is checked against the
# brain's own weights, worked out here with numpy from the dumped input:
#   - each token's picks are the router's top 4 for that input, and each row's weight is its softmax share
#   - act = silu(gate_e x) * (up_e x) and out = down_e act, for the expert the row is filed under
#   - every token of every asked layer has 4 rows, token numbers follow index.jsonl, the stream files are unchanged
#   - --act-step 1 gives the same rows as one step a prompt (to float rounding)
#   - with expert stand-ins (LLAMA_MOE_STANDIN=rank, the MoE cache on a stand-in card, --act-step 1) some rows filed under a
#     missed expert hold the stand-in's act and out (they no longer match that expert's weights); without them none do
# On a real card (-dev CUDA0 or Vulkan0, LT_BIN = its bin folder) everything runs on the card and the match is looser
# (the card may multiply F32 weights in lower precision).
#   python3 lamplight/tests/act-experts.py <llama.cpp checkout with the patches, built with GGML_RPC=ON> [work folder] [-dev CUDA0]
import json, os, re, subprocess, sys, tempfile, time
ARGS = sys.argv[1:]
DEV = None
if '-dev' in ARGS:
    i = ARGS.index('-dev'); DEV = ARGS[i + 1]; del ARGS[i:i + 2]
SRC = os.path.abspath(ARGS[0]) if ARGS else sys.exit('usage: act-experts.py <llama.cpp checkout, built> [work folder] [-dev CUDA0]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
WORK = os.path.abspath(ARGS[1]) if len(ARGS) > 1 else tempfile.mkdtemp(prefix='actexp-')
# a row matches when its relative error (norm of the gap / norm of the reference) is under REL. A card multiplies F32
# weights with its own rounding (half-precision steps; the npc 5070 Ti: about 1% on CUDA), so it gets a wider bar; a
# stand-in's row is off by about 100%, so the bar still tells it apart. Card runs also fuse steps differently when the tool
# asks for more tensors, and near ties in the router can swap picks: those are counted, not failed, below 3% of tokens.
REL = 1e-4 if DEV is None else 5e-2
HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.environ.get('LT_BIN') or os.path.join(SRC, 'build', 'bin')
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType
src = open(os.path.join(HERE, 'experts-per-word.py'), encoding='utf-8').read().replace('\r\n', '\n')
exec(src[src.index('def make_moe'):src.index("MODEL = ")])
os.makedirs(WORK, exist_ok=True)
brain = os.path.join(WORK, 'moe-k4.gguf')
if not os.path.exists(brain): make_moe(brain, used=4)
E, L, D, FF, K = 16, 4, 64, 32, 4
W = {t.name: np.array(t.data, dtype=np.float32) for t in GGUFReader(brain).tensors}
prompts = os.path.join(WORK, 'prompts.txt')
with open(prompts, 'w') as f:
    f.write('The little shop on the corner sold bread in the morning.\nword1 word2 word3 word4 word5 word6\nA third line, short.\n')
fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''))
    fails += not ok
PORT = 50273
rpc = None
if DEV is None:
    rpc = subprocess.Popen([os.path.join(BIN, 'ggml-rpc-server'), '-p', str(PORT)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.5)
CARD = ['--rpc', f'127.0.0.1:{PORT}'] if DEV is None else ['-dev', DEV]
def dump(out, kinds=None, step=None, layers='all', cache=False, keys=None):
    os.makedirs(out, exist_ok=True)
    args = [os.path.join(BIN, 'llama-act-dump'), '-m', brain, '--act-prompts', prompts, '--act-out', out, '--act-layers', layers,
            '--act-dtype', 'f32', '-t', '2']
    if kinds: args += ['--act-tensors', kinds]
    if step: args += ['--act-step', str(step)]
    if cache: args += [*CARD, '-ngl', '99', '--n-cpu-moe', str(L), '--moe-cache-mib', '1', '--moe-cache-cpu-share', '0']
    elif DEV is not None: args += ['-dev', DEV, '-ngl', '99']
    e = {k: v for k, v in os.environ.items() if not k.startswith('LLAMA_MOE_STANDIN')}
    e.update(keys or {})
    r = subprocess.run(args, capture_output=True, text=True, errors='replace', env=e, timeout=300)
    return r.returncode, r.stdout + r.stderr
def load(out, il, e):
    p = os.path.join(out, 'experts', f'layer-{il}', f'expert-{e}')
    if not os.path.exists(p + '.tok.i32'):
        return None
    g = lambda k, n: np.fromfile(f'{p}.{k}.f32', np.float32).reshape(-1, n) if os.path.exists(f'{p}.{k}.f32') else None
    return dict(tok=np.fromfile(p + '.tok.i32', np.int32), w=np.fromfile(p + '.w.f32', np.float32), x=g('in', D), act=g('act', FF), out=g('out', D))
def silu(v): return v / (1 + np.exp(-v))
def ref(il, e, x):
    a = silu(x @ W[f'blk.{il}.ffn_gate_exps.weight'][e].T) * (x @ W[f'blk.{il}.ffn_up_exps.weight'][e].T)
    return a, a @ W[f'blk.{il}.ffn_down_exps.weight'][e].T
def rel(x, y):
    return np.linalg.norm(x - y, axis=-1) / (np.linalg.norm(y, axis=-1) + 1e-6)
def matches(r, il, e):
    a, o = ref(il, e, r['x'])
    return (rel(r['act'], a) < REL) & (rel(r['out'], o) < REL)
def mismatches(out, il):
    # rows that don't match the expert they are filed under, and of those, how many match another expert (a stand-in)
    bad = 0; rows = 0; other = 0
    for e in range(E):
        r = load(out, il, e)
        if r is None: continue
        m = ~matches(r, il, e)
        bad += int(m.sum()); rows += len(r['tok'])
        if m.any():
            sub = {k: (v[m] if isinstance(v, np.ndarray) and v is not None and len(v) == len(m) else v) for k, v in r.items()}
            hit = np.zeros(int(m.sum()), bool)
            for e2 in range(E):
                if e2 != e: hit |= matches(sub, il, e2)
            other += int(hit.sum())
    return bad, rows, other
try:
    base = os.path.join(WORK, 'stream'); code, log = dump(base)
    check('stream only (as before 0327): runs, no experts folder', code == 0 and not os.path.exists(os.path.join(base, 'experts')), log[-300:])
    out = os.path.join(WORK, 'all'); code, log = dump(out, 'stream,experts')
    check('stream + experts: runs', code == 0, log[-400:])
    idx = [json.loads(l) for l in open(os.path.join(out, 'index.jsonl'))]
    n_tok = sum(x['n'] for x in idx)
    if DEV is None:
        check('stream files unchanged next to the experts', all(open(os.path.join(base, f'layer-{l}.f32'), 'rb').read() == open(os.path.join(out, f'layer-{l}.f32'), 'rb').read() for l in range(L)))
    else:
        gap = max(float(rel(np.fromfile(os.path.join(out, f'layer-{l}.f32'), np.float32).reshape(-1, D), np.fromfile(os.path.join(base, f'layer-{l}.f32'), np.float32).reshape(-1, D)).max()) for l in range(L))
        check(f'stream files next to the experts: the same to the card\'s rounding (largest row gap {gap:.1e}; asking for more tensors changes how a card fuses steps)', gap < REL)
    info = json.load(open(os.path.join(out, 'experts', 'info.json')))
    check('info.json: sizes and kinds', info['n_embd'] == D and info['n_ff'] == FF and info['kinds'] == ['in', 'act', 'out'] and info['rows'] == n_tok * K * L, str(info))
    ok_rows = True; worst = 0.0; n_chk = bad_picks = bad_w = 0
    for il in range(L):
        per_tok = {}
        for e in range(E):
            r = load(out, il, e)
            if r is None: continue
            for t, w, x in zip(r['tok'], r['w'], r['x']): per_tok.setdefault(int(t), []).append((e, float(w), x))
            a, o = ref(il, e, r['x'])
            worst = max(worst, float(rel(r['act'], a).max()), float(rel(r['out'], o).max()))
        ok_rows &= sorted(per_tok) == list(range(n_tok)) and all(len(v) == K for v in per_tok.values())
        for t, v in per_tok.items():
            x = v[0][2]
            logits = W[f'blk.{il}.ffn_gate_inp.weight'] @ x
            p = np.exp(logits - logits.max()); p /= p.sum()
            top = set(np.argsort(-p)[:K].tolist())
            n_chk += 1
            bad_picks += not (top == {e for e, _, _ in v} and all(np.allclose(xx, x) for _, _, xx in v))
            pk = np.array([p[e] for e, _, _ in v]); w = np.array([w for _, w, _ in v])
            wt = 1e-5 if DEV is None else 5e-3
            bad_w += not (np.allclose(w, pk, atol=wt) or np.allclose(w, pk / pk.sum(), atol=wt))
    allow = 0 if DEV is None else int(0.03 * n_chk)
    check('every token has 4 rows in every layer, token numbers 0 to n-1', ok_rows)
    check(f"each token's rows are the router's top 4 for its input, the same input in each ({bad_picks} of {n_chk} differ, {allow} allowed)", bad_picks <= allow)
    check(f'each row carries its router weight, the softmax share ({bad_w} of {n_chk} off, {allow} allowed)', bad_w <= allow)
    check(f'act = silu(gate x) * (up x), out = down act, per expert, from the brain\'s own weights (worst row gap {worst:.2e}, bar {REL:g})', worst < REL)
    one = os.path.join(WORK, 'step1'); code, log = dump(one, 'in,out', step=1, layers='1,3')
    ok = code == 0 and not os.path.exists(os.path.join(one, 'layer-1.f32')) and not os.path.exists(os.path.join(one, 'experts', 'layer-0'))
    diff = 0.0; n_a = n_common = 0
    for il in (1, 3):
        for e in range(E):
            a, b = load(out, il, e), load(one, il, e)
            if a is None or b is None: continue
            ok &= b['act'] is None
            # rows by token: a near tie may move a pick to another expert between the two runs
            ia = {int(t): i for i, t in enumerate(a['tok'])}; ib = {int(t): i for i, t in enumerate(b['tok'])}
            common = sorted(set(ia) & set(ib)); n_a += len(ia); n_common += len(common)
            if common:
                xa = a['out'][[ia[t] for t in common]]; xb = b['out'][[ib[t] for t in common]]
                ya = a['x'][[ia[t] for t in common]]; yb = b['x'][[ib[t] for t in common]]
                diff = max(diff, float(rel(xb, xa).max()), float(rel(yb, ya).max()))
    step_bar = 2e-3 if DEV is None else 0.1  # one step a token reads its f16 chat memory back; a card rounds that differently again
    check(f'--act-step 1, layers 1,3, in,out only: the same rows as one step a prompt, to rounding ({n_common} of {n_a} rows have the same pick, largest row gap {diff:.1e})',
          ok and n_common >= (n_a if DEV is None else 0.97 * n_a) and diff < step_bar, log[-300:])
    code, log = dump(os.path.join(WORK, 'bad'), 'experts,junk')
    check('a bad --act-tensors value is refused', code != 0 and 'is not stream' in log)
    # stand-ins: the cache on the stand-in card, one word a step
    plain = os.path.join(WORK, 'cache-plain'); code, log = dump(plain, 'experts', step=1, cache=True)
    bad, rows, _ = zip(*(mismatches(plain, il) for il in range(L)))
    check(f'cache, no stand-ins: every row matches its expert ({sum(rows)} rows)', code == 0 and sum(bad) == 0 and sum(rows) == n_tok * K * L, log[-300:])
    sp = os.path.join(WORK, 'cache-standin'); code, log = dump(sp, 'experts', step=1, cache=True, keys={'LLAMA_MOE_STANDIN': 'rank', 'LLAMA_MOE_STANDIN_MAX': '2'})
    bad, rows, other = zip(*(mismatches(sp, il) for il in range(L)))
    check(f'stand-ins: {sum(bad)} of {sum(rows)} rows filed under a missed expert hold another expert\'s act and out (the stand-in\'s; {sum(other)} of them match one)',
          code == 0 and 'stand-ins ON' in log and sum(bad) > 0 and sum(other) == sum(bad) and sum(rows) == n_tok * K * L, log[-300:])
    code2, log2 = subprocess.run([os.path.join(BIN, 'llama-act-dump'), '-m', brain, '--act-prompts', prompts, '--act-out', os.path.join(WORK, 'share'),
        '--act-tensors', 'experts', '--act-step', '1', '-t', '2', *CARD, '-ngl', '99', '--n-cpu-moe', str(L),
        '--moe-cache-mib', '1', '--moe-cache-cpu-share', '1'], capture_output=True, text=True, errors='replace', timeout=300).returncode, ''
    check('with a processor share: stops with a message (two expert parts)', code2 != 0)
finally:
    if rpc: rpc.kill()
print('ALL PASS' if fails == 0 else f'{fails} FAILED')
sys.exit(1 if fails else 0)
