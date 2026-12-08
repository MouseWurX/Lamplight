#!/usr/bin/env python3
# Lamplight 0310 test: tables in row tiers (lamplight/row-tiers.py, LAMPLIGHT_ROW_TIERS=1), processor only.
#   python3 lamplight/tests/row-tiers.py <checkout, built> [work folder]
# Needs llama-completion, llama-quantize, llama-perplexity and test-llama-archs in <checkout>/build/bin, numpy and the
# checkout's gguf-py. Checks that can see a fault:
#   - token table (tiny qwen3moe brain, 151,936 rows): 3 tiers in F32 write the same words as the whole table;
#     all tiers Q8_0 the same words as the whole table Q8_0; a wrong row map changes the words; refused without the
#     key; tiers of different types (Q8_0, Q4_0, Q4_1) load and write; a tied table is refused by the tool;
#   - word-pair table (qwen4exp's per_layer_token_embd, the tiny brain of test-llama-archs): 4 tiers give the same
#     odds as the whole table (the KLD and same-top of the whole table against its own stored base, about 1e-6 and up
#     to 100%), many words a batch and one at a time; a wrong map changes them.
import json, os, re, subprocess, sys, tempfile
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: row-tiers.py <checkout, built> [work folder]')
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='row-tiers-')
HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.environ.get('QM_BIN') or os.path.join(SRC, 'build', 'bin')  # QM_BIN: another build (the stand-in kit's py=)
_r = subprocess.run([os.path.join(BIN, 'llama-perplexity'), '--list-devices'], capture_output=True, text=True) \
    if os.path.exists(os.path.join(BIN, 'llama-perplexity')) else None
CARD = _r is not None and any(l.strip().startswith(('CUDA', 'Vulkan', 'ROCm', 'Metal')) for l in (_r.stdout + _r.stderr).splitlines())
TOOL = os.path.join(HERE, '..', 'row-tiers.py')
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType, GGMLQuantizationType
src = open(os.path.join(HERE, 'experts-per-word.py'), encoding='utf-8').read().replace('\r\n', '\n')
exec(src[src.index('def make_moe'):src.index("MODEL = ")])
os.makedirs(WORK, exist_ok=True)
fails = 0


def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''), flush=True)
    fails += not ok


ON = {'LAMPLIGHT_ROW_TIERS': '1'}


def env(extra):
    e = {k: v for k, v in os.environ.items() if k != 'LAMPLIGHT_ROW_TIERS'}
    e.update(extra or {})
    return e


PROMPT = 'The quick brown fox jumps over the lazy dog because'


def write(model, extra=None):
    r = subprocess.run([os.path.join(BIN, 'llama-completion'), '-m', model, '-p', PROMPT, '-n', '48', '-c', '512', '-no-cnv',
                        '--temp', '0', '-t', '2', '--no-warmup', '-lv', '4'], capture_output=True, text=True, errors='replace',
                       env=env(extra), timeout=300)
    return r.returncode, r.stdout, r.stderr


def tool(plan, src_, dst):
    p = os.path.join(WORK, 'tiers.json')
    json.dump(plan, open(p, 'w'))
    return subprocess.run([sys.executable, TOOL, '--plan', p, '--in', src_, '--out', dst], capture_output=True, text=True)


def quantize(src_, dst, ftype, extra_args=(), extra_env=None):
    r = subprocess.run([os.path.join(BIN, 'llama-quantize'), *extra_args, src_, dst, ftype], capture_output=True, text=True,
                       errors='replace', env=env(extra_env), timeout=600)
    return r.returncode, r.stdout + r.stderr


def rewrite(src_, dst, edit):
    """copy a GGUF, changing tensors through edit(name, array) -> array"""
    R = GGUFReader(src_)
    w = GGUFWriter(dst, R.fields['general.architecture'].contents(), use_temp_file=False)
    for f in R.fields.values():
        if f.name.startswith('GGUF.') or f.name == 'general.architecture':
            continue
        if f.types[0] == GGUFValueType.ARRAY and len(f.data) == 0:
            continue
        w.add_key_value(f.name, f.contents(), f.types[0], sub_type=f.types[-1] if f.types[0] == GGUFValueType.ARRAY else None)
    for t in R.tensors:
        w.add_tensor(t.name, edit(t.name, np.array(t.data)), raw_dtype=t.tensor_type)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


def swap_rows(name, a):
    if name.endswith('.tier_map'):
        a = a.copy()
        # move two busy rows each into the other's slot of another tier: points rows at wrong weights
        for r0, r1 in ((785, 1), (279, 0), (3974, 1000)):
            a[r0], a[r1] = a[r1], a[r0]
    return a


# ---- token table ----
whole = os.path.join(WORK, 'moe.gguf')
make_moe(whole)
n_vocab = GGUFReader(whole).tensors[0].data.shape[0]
rng = np.random.default_rng(3)
perm = rng.permutation(n_vocab)
plan = {'token_embd': {'1': perm[:40000].tolist(), '2': perm[40000:120000].tolist()}}
tiered = os.path.join(WORK, 'moe-tiers.gguf')
r = tool(plan, whole, tiered)
check('row-tiers.py writes the tiered brain', r.returncode == 0, r.stderr[-400:])
T = {t.name: t for t in GGUFReader(tiered).tensors}
W = {t.name: t for t in GGUFReader(whole).tensors}
m = np.array(T['token_embd.tier_map'].data)
ok = 'token_embd.weight' not in T and T['token_embd.t1.weight'].data.shape[0] == 40000
for row in (0, 5, int(perm[7]), int(perm[50000]), n_vocab - 1):
    k, s = int(m[row]) & 3, int(m[row]) >> 2
    ok &= np.array_equal(T[f'token_embd.t{k}.weight'].data[s], W['token_embd.weight'].data[row])
check('every row is in its tier at its slot, byte for byte', ok)
code0, base, err0 = write(whole)
check('the whole brain writes', code0 == 0 and len(base) > 20, err0[-300:])
code, out, err = write(tiered)
check('the tiered brain is refused without LAMPLIGHT_ROW_TIERS=1', code != 0 and 'LAMPLIGHT_ROW_TIERS=1' in err, err[-300:])
code, out, err = write(tiered, ON)
check('with the key it says the table is in 3 tiers', 'token_embd.weight in 3 row tiers' in err, err[-500:])
check('3 tiers of F32 write the same words as the whole table', code == 0 and out == base, f'{out[-100:]!r} vs {base[-100:]!r}')
bad = os.path.join(WORK, 'moe-tiers-bad.gguf')
rewrite(tiered, bad, swap_rows)
code, out, err = write(bad, ON)
check('a wrong row map changes the words', code == 0 and out != base, err[-300:])
r = tool({'token_embd': {'1': [3]}}, os.path.join(WORK, 'moe-tiers.gguf'), os.path.join(WORK, 'x.gguf'))
check('a brain already in tiers is refused by the tool', r.returncode != 0)

q_whole = os.path.join(WORK, 'moe-q8.gguf'); q_tier = os.path.join(WORK, 'moe-tiers-q8.gguf')
c1, l1 = quantize(whole, q_whole, 'Q8_0', ('--token-embedding-type', 'q8_0'))
tt = []
for k in range(3):
    tt += ['--tensor-type', fr'token_embd\.t{k}=q8_0']
c2, l2 = quantize(tiered, q_tier, 'Q8_0', tt, ON)
check('both quantize, every tier Q8_0', c1 == 0 and c2 == 0, (l1 + l2)[-400:])
if c1 == 0 and c2 == 0:
    ty = {t.name: t.tensor_type for t in GGUFReader(q_tier).tensors}
    check('the tiers are Q8_0 and the map stays I32', ty['token_embd.t2.weight'] == GGMLQuantizationType.Q8_0
          and ty['token_embd.tier_map'] == GGMLQuantizationType.I32, str(ty.get('token_embd.t2.weight')))
    a = write(q_whole); b = write(q_tier, ON)
    check('Q8_0 tiers write the same words as the whole Q8_0 table', a[0] == 0 and b[0] == 0 and a[1] == b[1],
          f'{b[1][-100:]!r} vs {a[1][-100:]!r}')
mixed = os.path.join(WORK, 'moe-tiers-mixed.gguf')
c, log = quantize(tiered, mixed, 'Q8_0', ('--tensor-type', r'token_embd\.t0=q8_0', '--tensor-type', r'token_embd\.t1=q4_0',
                                          '--tensor-type', r'token_embd\.t2=q4_1'), ON)
check('tiers quantize to different types', c == 0, log[-300:])
if c == 0:
    code, out, err = write(mixed, ON)
    check('the mixed tiers load and write (Q8_0, Q4_0, Q4_1)', code == 0 and len(out) > 20 and '40000 rows q4_0, 80000 rows q4_1' in err, err[-300:])

# ---- the word-pair table (qwen4exp PLE) ----
archs = os.path.join(BIN, 'test-llama-archs')
if not os.path.exists(archs):
    check('test-llama-archs is built (needed for the word-pair table)', False)
else:
    d = os.path.join(WORK, 'archs'); os.makedirs(d, exist_ok=True)
    rr = subprocess.run([archs, '-a', 'qwen4exp', '-o', d], capture_output=True, text=True)
    q4 = os.path.join(d, 'qwen4exp-moe.gguf')
    has = os.path.exists(q4) and any(t.name == 'per_layer_token_embd.weight' for t in GGUFReader(q4).tensors)
    check('a tiny qwen4exp brain with a word-pair table', has, (rr.stdout + rr.stderr)[-300:])
    if has:
        # test-llama-archs writes the conv kernel 3D; real files have it 2D
        flat = os.path.join(WORK, 'q4.gguf')
        rewrite(q4, flat, lambda n, a: a.reshape(a.shape[0], -1) if n.endswith('ple_conv1d.weight') else a)
        rows = [t for t in GGUFReader(flat).tensors if t.name == 'per_layer_token_embd.weight'][0].data.shape[0]
        tr = np.random.default_rng(5).integers(0, 4, rows)
        tr[:4] = [0, 1, 2, 3]
        np.save(os.path.join(WORK, 'ple-tiers.npy'), tr)
        q4t = os.path.join(WORK, 'q4-tiers.gguf')
        r = tool({'per_layer_token_embd': {'tier_of_row': 'ple-tiers.npy'}}, flat, q4t)
        check('the word-pair table goes into 4 tiers', r.returncode == 0, r.stderr[-300:])
        words = ' '.join(f'w{i % 97} x{i % 13}' for i in range(4000))
        text = os.path.join(WORK, 'text.txt'); open(text, 'w').write(words)

        def ppl(model, ub, base, make_base=False, extra=None):
            args = ['-m', model, '-f', text, '-c', '128', '-b', '128', '-ub', str(ub), '--chunks', '3', '-t', '2',
                    '--kl-divergence-base', base]
            if not make_base:
                args.append('--kl-divergence')
            p = subprocess.run([os.path.join(BIN, 'llama-perplexity'), *args], capture_output=True, text=True, env=env(extra))
            out = p.stdout + p.stderr
            kld = re.search(r'Maximum KLD:\s+([-0-9.e]+)', out)
            top = re.search(r'Same top p:\s+([0-9.]+)', out)
            return p.returncode, out, (float(kld.group(1)) if kld else None), (float(top.group(1)) if top else None)

        base_kld = os.path.join(WORK, 'q4.kld')
        c, o, _, _ = ppl(flat, 128, base_kld, True)
        check('the whole word-pair table scores', c == 0 and os.path.exists(base_kld), o[-300:])
        # the floor: the whole table against its own stored logits (the stored base is rounded, about 1e-6)
        # (and a near-tie can flip the stored top word: the same top is measured the same way)
        _, _, floor, floor_top = ppl(flat, 128, base_kld)
        floor = floor if floor is not None else 0.0
        floor_top = floor_top if floor_top is not None else 100.0
        print(f'     whole table against its own base: max KLD {floor}, same top {floor_top}')
        for ub in (128, 1):
            c, o, k, top = ppl(q4t, ub, base_kld, extra=ON)
            # a card sums the tiers' gathers in its own order: max KLD at llama-perplexity's last digit, ties may flip
            ok_odds = (k is not None and k <= max(floor, 1e-5) and top is not None and top >= min(floor_top, 99.0)) if CARD else \
                      (k is not None and k <= floor and top is not None and top >= floor_top)
            check(f'4 tiers: the same odds as the whole table (step {ub})', c == 0 and ok_odds,
                  f'max KLD {k} same top {top} ' + o[-300:])
        q4bad = os.path.join(WORK, 'q4-tiers-bad.gguf')
        def bad_map(n, a):
            if n.endswith('.tier_map'):
                a = a.copy(); a[:] = np.roll(a, 1)
            return a
        rewrite(q4t, q4bad, bad_map)
        c, o, k, top = ppl(q4bad, 128, base_kld, extra=ON)
        check('a wrong word-pair map changes the odds', c == 0 and k is not None and k > 1e-6, f'max KLD {k} ' + o[-300:])

print('ALL PASS' if fails == 0 else f'{fails} FAILED')
sys.exit(1 if fails else 0)
