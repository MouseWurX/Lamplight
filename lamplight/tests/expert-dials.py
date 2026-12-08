#!/usr/bin/env python3
# Lamplight 0307 + 0308 test: expert groups (lamplight/expert-groups.py, LAMPLIGHT_EXPERT_GROUPS=1) and the load-time
# expert skip (LAMPLIGHT_EXPERT_SKIP=keep.json), on a tiny made-up mixture-of-experts brain (16 experts, 2 per word,
# 4 layers, random weights; see experts-per-word.py).
#   python3 lamplight/tests/expert-dials.py <checkout, built> [work folder]
# Needs llama-completion, llama-quantize and llama-server in <checkout>/build/bin, numpy and the checkout's gguf-py.
# Checks that can see a fault:
#   - groups (8, 3, 1 and 2 in the four layers) write the same words as the whole brain, in F32 and in Q8_0;
#     a wrong group table changes the words; the file is refused without the key;
#   - each group takes its own type (Q8_0, Q4_0, Q5_0, Q4_1) and the brain loads and writes;
#   - the grouped imatrix is taken by llama-quantize;
#   - skip: the same words and odds as 0001's live mask (POST /expert-mask) with the same keep list, alone and with
#     groups; the RAM buffer shrinks by the cut experts' bytes; bad keep files are refused with a clear message.
import json, os, re, signal, subprocess, sys, tempfile, time, urllib.request, urllib.error
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: expert-dials.py <checkout, built> [work folder]')
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='expert-dials-')
HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.environ.get('QM_BIN') or os.path.join(SRC, 'build', 'bin')  # QM_BIN: another build (the stand-in kit's py=)
TOOL = os.path.join(HERE, '..', 'expert-groups.py')
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType, GGMLQuantizationType
src = open(os.path.join(HERE, 'experts-per-word.py'), encoding='utf-8').read().replace('\r\n', '\n')
exec(src[src.index('def make_moe'):src.index("MODEL = ")])
os.makedirs(WORK, exist_ok=True)
fails = 0
procs = []


def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''), flush=True)
    fails += not ok


KEYS = ('LAMPLIGHT_EXPERT_GROUPS', 'LAMPLIGHT_EXPERT_SKIP')
GROUPS = {'LAMPLIGHT_EXPERT_GROUPS': '1'}


def env(extra):
    e = {k: v for k, v in os.environ.items() if k not in KEYS}
    e.update(extra or {})
    return e


PROMPT = 'The quick brown fox jumps over the lazy dog because'


def has_card():
    r = subprocess.run([os.path.join(BIN, 'llama-perplexity'), '--list-devices'], capture_output=True, text=True)
    return any(l.strip().startswith(('CUDA', 'Vulkan', 'ROCm', 'Metal')) for l in (r.stdout + r.stderr).splitlines())


CARD = os.path.exists(os.path.join(BIN, 'llama-perplexity')) and has_card()
TEXT = os.path.join(WORK, 'text.txt')
open(TEXT, 'w').write(' '.join(['The little lamp burned in the window all night, and the travellers saw it.'] * 40))


def kld(base_model, model, extra=None, tag='b'):
    """mean KLD of model against base_model (llama-perplexity, 3 chunks of 128)"""
    base = os.path.join(WORK, f'{tag}.kld')
    a = ['-f', TEXT, '-c', '128', '-b', '128', '--chunks', '3', '-t', '2']
    subprocess.run([os.path.join(BIN, 'llama-perplexity'), '-m', base_model, '--kl-divergence-base', base, *a],
                   capture_output=True, text=True, env=env(None), timeout=600)
    r = subprocess.run([os.path.join(BIN, 'llama-perplexity'), '-m', model, '--kl-divergence-base', base, '--kl-divergence', *a],
                       capture_output=True, text=True, env=env(extra), timeout=600)
    m = re.search(r'Mean\s+KLD:\s+([-0-9.e+]+)', r.stdout + r.stderr)
    return float(m.group(1)) if m else None


def write(model, extra=None, args=()):
    r = subprocess.run([os.path.join(BIN, 'llama-completion'), '-m', model, '-p', PROMPT, '-n', '48', '-c', '512', '-no-cnv',
                        '--temp', '0', '-t', '2', '--no-warmup', '-lv', '4', *args], capture_output=True, text=True, errors='replace',
                       env=env(extra), timeout=300)
    return r.returncode, r.stdout, r.stderr


def quantize(src_, dst, ftype, extra_args=(), extra_env=None):
    r = subprocess.run([os.path.join(BIN, 'llama-quantize'), *extra_args, src_, dst, ftype], capture_output=True, text=True,
                       errors='replace', env=env(extra_env), timeout=300)
    return r.returncode, r.stdout + r.stderr


def run_tool(plan, src_, dst, extra=()):
    p = os.path.join(WORK, 'plan.json')
    json.dump(plan, open(p, 'w'))
    return subprocess.run([sys.executable, TOOL, '--plan', p, '--in', src_, '--out', dst, *extra], capture_output=True, text=True)


whole = os.path.join(WORK, 'moe.gguf')
make_moe(whole)
E = 16
# layer 0: 8 groups of 2 (mixed order), layer 1: 3 groups (dict form), layer 2: not listed, layer 3: 2 groups
g0 = [(e * 5) % 8 for e in range(E)]
plan = {'layers': {'0': g0, '1': {'1': [2, 9, 15], '2': [0, 4]}, '3': [0] * 8 + [1] * 8}}
grouped = os.path.join(WORK, 'moe-groups.gguf')
r = run_tool(plan, whole, grouped)
check('expert-groups.py writes the grouped brain', r.returncode == 0 and os.path.exists(grouped), r.stderr[-400:])

R = GGUFReader(grouped)
T = {t.name: t for t in R.tensors}
W = {t.name: t for t in GGUFReader(whole).tensors}
check('the file says lamplight.expert_groups = 1 and has one group key a grouped layer',
      int(R.fields['lamplight.expert_groups'].contents()) == 1 and 'lamplight.expert_group.0' in R.fields
      and 'lamplight.expert_group.2' not in R.fields and list(R.fields['lamplight.expert_group.0'].contents()) == g0)
ok = 'blk.0.ffn_up_exps.g7.weight' in T and 'blk.1.ffn_up_exps.g2.weight' in T and 'blk.1.ffn_up_exps.g3.weight' not in T \
    and 'blk.2.ffn_up_exps.g1.weight' not in T and T['blk.2.ffn_up_exps.weight'].data.shape[0] == 16 \
    and T['blk.1.ffn_up_exps.weight'].data.shape[0] == 11 and T['blk.1.ffn_up_exps.g1.weight'].data.shape[0] == 3
for g in range(8):
    ids = [e for e in range(E) if g0[e] == g]
    name = 'blk.0.ffn_down_exps.weight' if g == 0 else f'blk.0.ffn_down_exps.g{g}.weight'
    ok &= np.array_equal(T[name].data, W['blk.0.ffn_down_exps.weight'].data[ids])
check('each group holds its experts in ascending order, byte for byte; layer 2 left whole', ok)

code0, base, err0 = write(whole)
check('the whole brain writes', code0 == 0 and len(base) > 20, err0[-300:])
code, out, err = write(grouped)
check('the grouped brain is refused without LAMPLIGHT_EXPERT_GROUPS=1', code != 0 and 'LAMPLIGHT_EXPERT_GROUPS=1' in err, err[-300:])
code, out, err = write(grouped, GROUPS)
check('with the key it says how many layers are in groups', '3 layers have their experts in groups (up to 8)' in err, err[-600:])
if not CARD:
    check('the grouped brain writes the same words (F32)', code == 0 and out == base, f'{out[-120:]!r} vs {base[-120:]!r}')
else:
    # on a card the F32 expert product may take another kernel for a group's smaller expert count (tensor-core
    # rounding), and this random brain is touchy, so words are information and the odds are the check
    print(f'     card: the grouped brain writes the same words (F32): {code == 0 and out == base}')
    k = kld(whole, grouped, GROUPS, 'whole-f32')
    print(f'     card: grouped vs whole (F32), mean KLD {k}')
    check('card: the grouped brain gives the whole brain\'s odds (F32, mean KLD below 1e-3)', code == 0 and k is not None and k < 1e-3, f'KLD {k}')

# a wrong group table (two experts' groups swapped in the key, tensors unchanged) must change the words
bad = os.path.join(WORK, 'moe-groups-bad.gguf')
w = GGUFWriter(bad, 'qwen3moe', use_temp_file=False)
for f in R.fields.values():
    if f.name.startswith('GGUF.') or f.name == 'general.architecture':
        continue
    v = f.contents()
    if f.name == 'lamplight.expert_group.3':
        v = [1] + [0] * 7 + [0] + [1] * 7  # expert 0 and 8 swapped
    w.add_key_value(f.name, v, f.types[0], sub_type=f.types[-1] if f.types[0] == GGUFValueType.ARRAY else None)
for t in R.tensors:
    w.add_tensor(t.name, np.array(t.data), raw_dtype=t.tensor_type)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
code, out, err = write(bad, GROUPS)
check('a wrong group table changes the words', code == 0 and out != base, err[-300:])

q_whole = os.path.join(WORK, 'moe-q8.gguf'); q_grp = os.path.join(WORK, 'moe-groups-q8.gguf')
c1, log1 = quantize(whole, q_whole, 'Q8_0')
c2, log2 = quantize(grouped, q_grp, 'Q8_0', extra_env=GROUPS)
check('both quantize to Q8_0', c1 == 0 and c2 == 0, (log1 + log2)[-400:])
if c1 == 0 and c2 == 0:
    a = write(q_whole); b = write(q_grp, GROUPS)
    check('Q8_0: the grouped brain writes the same words', a[0] == 0 and b[0] == 0 and a[1] == b[1], f'{b[1][-120:]!r} vs {a[1][-120:]!r}')

mixed = os.path.join(WORK, 'moe-groups-mixed.gguf')
tt = []
for g, ty in ((1, 'q4_0'), (2, 'q5_0'), (3, 'q4_1'), (5, 'q4_0')):
    for p in ('ffn_up_exps', 'ffn_gate_exps', 'ffn_down_exps'):
        tt += ['--tensor-type', fr'{p}\.g{g}=' + ty]
c, log = quantize(grouped, mixed, 'Q8_0', tt, GROUPS)
check('the groups quantize to different types', c == 0, log[-400:])
if c == 0:
    ty = {t.name: t.tensor_type for t in GGUFReader(mixed).tensors}
    check('group 0 Q8_0, groups 1/2/3 Q4_0/Q5_0/Q4_1', ty['blk.0.ffn_up_exps.weight'] == GGMLQuantizationType.Q8_0
          and ty['blk.0.ffn_up_exps.g1.weight'] == GGMLQuantizationType.Q4_0 and ty['blk.0.ffn_down_exps.g2.weight'] == GGMLQuantizationType.Q5_0
          and ty['blk.1.ffn_gate_exps.g1.weight'] == GGMLQuantizationType.Q4_0 and ty['blk.3.ffn_up_exps.g1.weight'] == GGMLQuantizationType.Q4_0
          and ty['blk.0.ffn_up_exps.g3.weight'] == GGMLQuantizationType.Q4_1,
          str({k: v.name for k, v in ty.items() if 'blk.0.ffn_up' in k}))
    code, out, err = write(mixed, GROUPS)
    check('the mixed brain loads and writes', code == 0 and len(out) > 20, err[-300:])

# a GGUF imatrix in llama-imatrix's layout: <name>.in_sum2 [ne0, n_mat], <name>.counts [1, n_mat], <name>.stats [12]
im = os.path.join(WORK, 'im.gguf'); im_out = os.path.join(WORK, 'im-groups.gguf')
w = GGUFWriter(im, 'qwen3moe'); w.add_string('general.type', 'imatrix'); w.add_array('imatrix.datasets', ['x'])
w.add_uint32('imatrix.chunk_count', 1); w.add_uint32('imatrix.chunk_size', 512)
for il in range(4):
    for part, ne0 in (('ffn_gate_exps', 64), ('ffn_up_exps', 64), ('ffn_down_exps', 32)):
        n = f'blk.{il}.{part}.weight'
        w.add_tensor(n + '.in_sum2', (np.arange(16, dtype=np.float32)[:, None] + 1) * np.ones((16, ne0), np.float32))
        w.add_tensor(n + '.counts', np.arange(16, dtype=np.float32)[:, None] + 100)
        w.add_tensor(n + '.stats', np.zeros(12, np.float32))
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
grouped2 = os.path.join(WORK, 'moe-groups2.gguf')
r = run_tool(plan, whole, grouped2, ('--imatrix', im, '--imatrix-out', im_out))
check('the imatrix is grouped with the brain', r.returncode == 0, r.stderr[-400:])
if r.returncode == 0:
    I = {t.name: np.array(t.data) for t in GGUFReader(im_out).tensors}
    b = I['blk.0.ffn_up_exps.g1.weight.in_sum2']
    ids1 = [e for e in range(E) if g0[e] == 1]
    check('imatrix rows follow their experts', b.shape == (2, 64) and [int(x) for x in b[:, 0]] == [e + 1 for e in ids1]
          and 'blk.0.ffn_up_exps.g1.weight.stats' in I and 'blk.2.ffn_up_exps.g1.weight.in_sum2' not in I, f'{b[:, 0]}')
    q_im = os.path.join(WORK, 'moe-groups-im.gguf')
    c, log = quantize(grouped2, q_im, 'Q4_0', ('--imatrix', im_out), GROUPS)
    check('llama-quantize takes the grouped imatrix (no size mismatch)', c == 0 and 'is different from tensor size' not in log, log[-400:])

# ---- 0308 skip: the same words and odds as 0001's live mask, with fewer bytes loaded ----
SERVER = os.path.join(BIN, 'llama-server')


def start(model, port, extra_env=None, args=()):
    log = open(os.path.join(WORK, f'srv-{port}.log'), 'w')
    p = subprocess.Popen([SERVER, '-m', model, '--port', str(port), '-c', '512', '-np', '1', '-t', '2', '-lm', 'none', '-lv', '4', *args],
                         stdout=subprocess.DEVNULL, stderr=log, env=env(extra_env))
    procs.append(p)
    for _ in range(300):
        if p.poll() is not None:
            return None
        try:
            urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=1).read()
            return p
        except Exception:
            time.sleep(0.2)
    return None


def stop(p):
    if p is not None and p.poll() is None:
        p.send_signal(signal.SIGINT)
        try:
            p.wait(20)
        except subprocess.TimeoutExpired:
            p.kill()


def req(port, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    r = urllib.request.Request(f'http://127.0.0.1:{port}{path}', data=data, headers={'Content-Type': 'application/json'})
    try:
        return json.loads(urllib.request.urlopen(r, timeout=120).read())
    except urllib.error.HTTPError as e:
        return {'_status': e.code, **json.loads(e.read())}


def gen(port):
    r = req(port, '/completion', {'prompt': PROMPT, 'n_predict': 40, 'temperature': 0, 'n_probs': 3, 'cache_prompt': False, 'return_tokens': True})
    return r.get('tokens', r.get('content')), [[t['logprob'] for t in x['top_logprobs']] for x in r.get('completion_probabilities', [])]


def same(a, b, tol=0.0):
    return a[0] == b[0] and len(a[1]) == len(b[1]) and all(abs(x - y) <= tol for ra, rb in zip(a[1], b[1]) for x, y in zip(ra, rb))


def buf_mib(port):
    txt = open(os.path.join(WORK, f'srv-{port}.log')).read()
    # every device's weight buffers (on a card build the experts sit in the card's buffer)
    m = re.findall(r'\S+ model buffer size =\s+([0-9.]+) MiB', txt)
    return (sum(float(x) for x in m) if m else None), txt


if not os.path.exists(SERVER):
    check('llama-server is built (needed for the skip checks)', False)
else:
    keep = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], None, [3, 5, 7, 9], [e for e in range(E) if e not in (8, 15)]]
    keep_path = os.path.join(WORK, 'keep.json')
    json.dump({'keep': keep}, open(keep_path, 'w'))
    n_cut = sum(E - len(k) for k in keep if k is not None)
    pa = start(whole, 18361)
    ref_plain = gen(18361) if pa else None
    r_mask = req(18361, '/expert-mask', {'keep': keep}) if pa else {}
    ref = gen(18361) if pa else None
    full_mib, _ = buf_mib(18361)
    stop(pa)
    check('0001 reference: the live mask changes the words', pa is not None and ref is not None and ref[0] != ref_plain[0], str(r_mask)[:200])
    pb = start(whole, 18362, {'LAMPLIGHT_EXPERT_SKIP': keep_path})
    got = gen(18362) if pb else None
    skip_mib, txt = buf_mib(18362)
    stop(pb)
    check('skip loads and says what it cut', pb is not None and f'{n_cut} experts cut in 3 layers' in txt, txt[-600:])
    check('skip: the same words and odds as 0001 with the same keep list', got is not None and ref is not None and same(got, ref),
          f'{got and got[0][:12]} vs {ref and ref[0][:12]}')
    cut_mib = n_cut * 3 * 32 * 64 * 4 / 1048576.0  # gate, up, down: 32 x 64 F32 each
    check(f'skip: the RAM buffer is smaller by the cut experts ({cut_mib:.3f} MiB)',
          full_mib is not None and skip_mib is not None and abs((full_mib - skip_mib) - cut_mib) < 0.02,
          f'{full_mib} -> {skip_mib}')
    # the plain keep form (one list for every layer) and {"keep": null}
    one = os.path.join(WORK, 'keep-one.json'); json.dump([e for e in range(E) if e % 3], open(one, 'w'))
    c, o, e_ = write(whole, {'LAMPLIGHT_EXPERT_SKIP': one})
    check('a bare list cuts the same experts in every layer', c == 0 and '24 experts cut in 4 layers' in e_, e_[-400:])
    nul = os.path.join(WORK, 'keep-null.json'); open(nul, 'w').write('{"keep": null}')
    c, o, e_ = write(whole, {'LAMPLIGHT_EXPERT_SKIP': nul})
    check('{"keep": null} keeps every expert, same words', c == 0 and o == base, e_[-300:])
    # groups and skip together, against groups and the live mask
    pc = start(grouped, 18363, GROUPS)
    req(18363, '/expert-mask', {'keep': keep}) if pc else None
    ref_g = gen(18363) if pc else None
    stop(pc)
    pd = start(grouped, 18364, {**GROUPS, 'LAMPLIGHT_EXPERT_SKIP': keep_path})
    got_g = gen(18364) if pd else None
    stop(pd)
    check('groups + skip: the same words and odds as groups + 0001', got_g is not None and ref_g is not None and same(got_g, ref_g),
          f'{got_g and got_g[0][:12]} vs {ref_g and ref_g[0][:12]}')
    if not CARD:
        check('groups + live mask match the whole brain + live mask', ref_g is not None and ref is not None and same(ref_g, ref, 1e-4))
    else:  # the F32 note above: information on a card
        print(f'     card: groups + live mask match the whole brain + live mask: {ref_g is not None and ref is not None and same(ref_g, ref, 1e-4)}')
    # refusals
    for name, body, want in (('too few kept', {'keep': [[1]] + [None] * 3}, 'fewer than the 2'),
                             ('an id out of range', {'keep': [0, 1, 16]}, 'integers from 0 to 15'),
                             ('the wrong number of layers', {'keep': [None, None]}, 'has 2 layers, the brain has 4'),
                             ('other keys', {'keep': None, 'x': 1}, 'only "keep" is read')):
        pth = os.path.join(WORK, 'keep-bad.json'); json.dump(body, open(pth, 'w'))
        c, o, e_ = write(whole, {'LAMPLIGHT_EXPERT_SKIP': pth})
        check(f'skip refuses {name}', c != 0 and want in e_, e_[-300:])

for p in procs:
    stop(p)
print('ALL PASS' if fails == 0 else f'{fails} FAILED')
sys.exit(1 if fails else 0)
