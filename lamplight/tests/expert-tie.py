#!/usr/bin/env python3
# Lamplight 0166 test: tied experts (several layers share one set of routed experts, like a looped brain; first aim
# Qwen3.8-Flash-Next). A tiny made-up Flash-Next (qwen4exp: n-gram table, hyper-connections, sparse attention; 8 layers,
# 16 experts, 4 a word) comes from test-llama-archs; its head is made sharper so changed experts show in the odds.
# model-lab/forge/pod/expert_tie.py ties layers 2-7 as a loop (2 stored positions, 3 passes) and writes the tied file
# and its untied twin (the same shared experts copied into every layer). Checks that can see a fault:
#   - tied and twin give exactly the same odds (KLD 0, same top word 100%) on the processor, on the stand-in card
#     (RPC) and with the MoE cache, and once both are squeezed to q8_0; the twin's odds differ from the original's
#     (so the check is not blind) and the tied file is about half the twin's expert bytes smaller
#   - the matcher finds experts that were shuffled: a brain whose layers 4-7 are copies of layers 2-3 with experts and
#     hidden neurons put in a random order (and the routers to match) gets every expert lined up, no drift, and
#     a tied file with the same odds as that brain
#   - bad files are refused with a clear message (wrong length, a tie to a later layer, a tied layer that still has
#     its experts)
# Numbers on a random brain are mechanics only: whether a real tied Flash-Next can be healed comes from a rental.
#   python3 engine/tests/expert-tie.py <llama.cpp checkout with the patches, built with GGML_RPC=ON and LLAMA_BUILD_TESTS=ON> [work folder]
# It needs test-llama-archs, llama-perplexity, llama-quantize and ggml-rpc-server in <checkout>/build/bin.
import json, os, re, subprocess, sys, tempfile, time
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: expert-tie.py <llama.cpp checkout, built> [work folder]')
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='tie-')
HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(SRC, 'build', 'bin')
POD = os.environ.get('EXPERT_TIE_POD') or os.path.normpath(os.path.join(HERE, '..', '..', 'model-lab', 'forge', 'pod'))
TIE = os.path.join(POD, 'expert_tie.py')
if not os.path.exists(TIE): sys.exit(f'expert_tie.py not found in {POD} (set EXPERT_TIE_POD to the folder that has it)')
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType
os.makedirs(WORK, exist_ok=True)
ENV = {**os.environ, 'PYTHONPATH': os.path.join(SRC, 'gguf-py'), 'GGML_RPC_TEST_OFFLOAD': '1'}
fails = 0


def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''), flush=True)
    fails += not ok


def run(*args, ok_codes=(0,), env=None):
    r = subprocess.run([str(a) for a in args], capture_output=True, text=True, errors='replace', timeout=1800, env=env or ENV)
    if r.returncode not in ok_codes: print(r.stdout[-1500:], r.stderr[-1500:])
    return r


def rewrite(src, out, fields=None, tensors=None, drop=()):
    """copy a GGUF, changing keys (name -> (value, type, sub_type) or None to drop) and tensors (name -> array)."""
    fields = fields or {}; tensors = tensors or {}
    r = GGUFReader(src); w = GGUFWriter(out, r.fields['general.architecture'].contents())
    for f in r.fields.values():
        if f.name.startswith('GGUF.') or f.name == 'general.architecture' or f.name in fields: continue
        if f.types[0] == GGUFValueType.ARRAY:
            if len(f.data) == 0: continue
            w.add_key_value(f.name, f.contents(), GGUFValueType.ARRAY, sub_type=f.types[-1])
        else: w.add_key_value(f.name, f.contents(), f.types[0])
    for k, v in fields.items():
        if v is not None: w.add_key_value(k, v[0], v[1], sub_type=v[2] if len(v) > 2 else None)
    for t in r.tensors:
        if t.name in drop: continue
        if t.name in tensors: w.add_tensor(t.name, np.ascontiguousarray(tensors[t.name], np.float32))
        else: w.add_tensor(t.name, np.array(t.data), raw_dtype=t.tensor_type)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


def arr(r, name):
    t = next(t for t in r.tensors if t.name == name)
    return np.array(t.data).astype(np.float32).reshape([int(x) for x in reversed(t.shape)])


# the tiny Flash-Next, made sharper: a bigger head (the made-up one gives nearly even odds) and expert scales of 1
made = os.path.join(WORK, 'qwen4exp-moe.gguf')
if os.path.exists(made): os.remove(made)
run(os.path.join(BIN, 'test-llama-archs'), '-a', 'qwen4exp', '-o', WORK + os.sep,
    env={**ENV, 'TLA_LAYERS': '8', 'TLA_EXPERTS': '16', 'TLA_USED': '4'})
r0 = GGUFReader(made)
sharp = {'output.weight': arr(r0, 'output.weight') * 20}
for t in r0.tensors:
    if t.name.endswith('_exps.scale'): sharp[t.name] = np.ones([int(x) for x in reversed(t.shape)], np.float32)
brain = os.path.join(WORK, 'brain.gguf')
rewrite(made, brain, fields={'qwen4exp.attention.indexer.top_k': (64, GGUFValueType.UINT32),
                             'qwen4exp.context_length': (8192, GGUFValueType.UINT32)}, tensors=sharp)
text = os.path.join(WORK, 'text.txt')
rng = np.random.default_rng(1)
with open(text, 'w') as f: f.write(' '.join(f'word{i}' for i in rng.integers(0, 300, 3000)))

RPORT = 50341
rpc_bin = os.path.join(BIN, 'ggml-rpc-server') if os.path.exists(os.path.join(BIN, 'ggml-rpc-server')) else os.path.join(BIN, 'rpc-server')
rpc = subprocess.Popen([rpc_bin, '-p', str(RPORT)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=ENV)
time.sleep(1.5)
CARD = ['--rpc', f'127.0.0.1:{RPORT}', '-ngl', '99']
CACHE = CARD + ['--n-cpu-moe', '99', '--moe-cache-mib', '8', '--moe-cache-cpu-share', '0', '-lv', '4']


def odds(model, base, compare=False, extra=()):
    """llama-perplexity: writes the base odds, or compares with them; returns (KLD, same top %, log)."""
    args = [os.path.join(BIN, 'llama-perplexity'), '-m', model, '-f', text, '-c', '128', '-b', '128', '-t', '2',
            '--kl-divergence-base', base, *extra] + (['--kl-divergence'] if compare else [])
    r = run(*args, ok_codes=(0, 1))
    log = r.stdout + r.stderr
    kld = re.search(r'Mean\s+KLD:\s+(-?[\d.]+)', log); top = re.search(r'Same top p:\s+([\d.]+)', log)
    return (float(kld.group(1)) if kld else None, float(top.group(1)) if top else None, log)


def tie(src, out_tied, out_twin, init='average', loop='2:8:3'):
    plan = out_tied + '.plan.json'
    p = run(sys.executable, TIE, 'plan', '--gguf', src, '--loop', loop, '--probes', '128', '--out', plan, '--llama-cpp', SRC)
    a = run(sys.executable, TIE, 'apply', '--gguf', src, '--plan', plan, '--init', init, '--out', out_tied, '--twin', out_twin, '--llama-cpp', SRC)
    return (json.load(open(plan)) if p.returncode == 0 else None), p.stdout + a.stdout


# 1. a random brain: tied and twin, same odds everywhere
tied, twin = os.path.join(WORK, 'tied.gguf'), os.path.join(WORK, 'twin.gguf')
plan, out = tie(brain, tied, twin)
check('expert_tie.py plans and writes the tied file and its twin', plan is not None and os.path.exists(tied) and os.path.exists(twin), out[-600:])
check('the loop ties layers 4-7 to 2-3', plan is not None and plan['map'] == [0, 1, 2, 3, 2, 3, 2, 3])
rt = GGUFReader(tied)
names = {t.name for t in rt.tensors}
check('a tied layer has no routed experts in the file, but keeps its router', 'blk.5.ffn_down_exps.weight' not in names and
      'blk.5.ffn_gate_up_exps.weight' not in names and 'blk.5.ffn_gate_inp.weight' in names and 'blk.3.ffn_down_exps.weight' in names)
check('the file says which layer each one uses', list(rt.fields['qwen4exp.expert_tie'].contents()) == [0, 1, 2, 3, 2, 3, 2, 3])
exp_bytes = sum(int(t.n_bytes) for t in GGUFReader(twin).tensors if '_exps.' in t.name)
saved = os.path.getsize(twin) - os.path.getsize(tied)
check(f'the tied file is half the experts smaller ({saved / 2**20:.1f} of {exp_bytes / 2**20:.1f} MiB)', abs(saved - exp_bytes / 2) < 0.01 * exp_bytes)

base_orig, base_twin = os.path.join(WORK, 'orig.kld'), os.path.join(WORK, 'twin.kld')
odds(brain, base_orig)
kld, top, _ = odds(twin, base_orig, True)
check(f'the shared experts change the odds of the original (KLD {kld}, so the next checks are not blind)', kld is not None and kld > 1e-5)
_, _, log = odds(twin, base_twin)
kld, top, log = odds(tied, base_twin, True, extra=('-lv', '4'))
check('the engine says the layers are tied', 'tied experts: 4 of 8 layers' in log, log[-800:])
check(f'tied = twin on the processor (KLD {kld}, same top {top}%)', kld is not None and abs(kld) < 1e-9 and top == 100.0, log[-800:])
base_card = os.path.join(WORK, 'twin-card.kld')
odds(twin, base_card, extra=CARD)
kld, top, log = odds(tied, base_card, True, extra=CARD)
check(f'tied = twin on the stand-in card (KLD {kld}, same top {top}%)', kld is not None and abs(kld) < 1e-9 and top == 100.0, log[-800:])
base_cache = os.path.join(WORK, 'twin-cache.kld')
odds(twin, base_cache, extra=CACHE)
kld, top, log = odds(tied, base_cache, True, extra=CACHE)
check(f'tied = twin with the MoE cache (KLD {kld}, same top {top}%)', kld is not None and abs(kld) < 1e-9 and top == 100.0, log[-800:])
check('the MoE cache counts the shared experts once (72 MiB of host experts, not 144)', 'for 72.00 MiB of host experts' in log, log[-800:])
q8 = {}
for name, f in (('tied', tied), ('twin', twin)):
    q8[name] = os.path.join(WORK, f'{name}.q8_0.gguf')
    # ple_norm stays f32: the made-up brain's 2-D PLE norms would go to q8_0, which a multiply can't take (the same
    # without tied experts; not this patch)
    run(os.path.join(BIN, 'llama-quantize'), '--tensor-type', 'ple_norm=f32', f, q8[name], 'q8_0', ok_codes=(0, 1))
ok = all(os.path.exists(f) for f in q8.values())
check('both squeeze to q8_0, and the tied one keeps its map', ok and 'qwen4exp.expert_tie' in GGUFReader(q8['tied']).fields)
if ok:
    base_q8 = os.path.join(WORK, 'twin-q8.kld')
    odds(q8['twin'], base_q8)
    kld, top, log = odds(q8['tied'], base_q8, True)
    check(f'tied = twin at q8_0 (KLD {kld}, same top {top}%)', kld is not None and abs(kld) < 1e-9 and top == 100.0, log[-800:])

# 2. the matcher: layers 4-7 become copies of layers 2-3 with experts and hidden neurons shuffled (routers to match)
rb = GGUFReader(brain)
E, n_ff2 = 16, arr(rb, 'blk.2.ffn_gate_up_exps.weight').shape[1]
n_ff = n_ff2 // 2
shuffled, truth = {}, {}
for il in range(4, 8):
    s = 2 + (il - 2) % 2
    gu, dn, gi = arr(rb, f'blk.{s}.ffn_gate_up_exps.weight'), arr(rb, f'blk.{s}.ffn_down_exps.weight'), arr(rb, f'blk.{s}.ffn_gate_inp.weight')
    pe = rng.permutation(E)  # new expert e is old expert pe[e]
    ngu, ndn = np.empty_like(gu), np.empty_like(dn)
    for e in range(E):
        pn = rng.permutation(n_ff)
        ngu[e] = np.concatenate([gu[pe[e], :n_ff][pn], gu[pe[e], n_ff:][pn]])
        ndn[e] = dn[pe[e]][:, pn]
    shuffled[f'blk.{il}.ffn_gate_up_exps.weight'], shuffled[f'blk.{il}.ffn_down_exps.weight'] = ngu, ndn
    shuffled[f'blk.{il}.ffn_gate_inp.weight'] = gi[pe]
    truth[str(il)] = pe.tolist()  # tied expert e should line up with shared expert pe[e]
mixed = os.path.join(WORK, 'shuffled.gguf')
rewrite(brain, mixed, tensors=shuffled)
mt, mtw = os.path.join(WORK, 'shuffled-tied.gguf'), os.path.join(WORK, 'shuffled-twin.gguf')
plan, out = tie(mixed, mt, mtw, init='average')
check('the matcher lines up every shuffled expert', plan is not None and all(plan['layers'][k]['perm'] == v for k, v in truth.items()),
      json.dumps({k: plan['layers'][k]['perm'] for k in truth}) if plan else out[-400:])
drift = max(plan['layers'][k]['drift_stepwise'] for k in truth) if plan else None
check(f'and sees no drift (largest {drift})', drift is not None and drift < 1e-4)
base_mixed = os.path.join(WORK, 'shuffled.kld')
odds(mixed, base_mixed)
kld, top, log = odds(mt, base_mixed, True)
# the shared neurons add up in another order, so a near-tie may flip once in a few thousand words
check(f'the tied file keeps the shuffled brain\'s odds (KLD {kld}, same top {top}%)', kld is not None and abs(kld) < 1e-6 and top >= 99.9, log[-800:])
nm = os.path.join(WORK, 'shuffled-nomatch.json')
run(sys.executable, TIE, 'plan', '--gguf', mixed, '--loop', '2:8:3', '--probes', '128', '--no-match', '--out', nm, '--llama-cpp', SRC)
d_nm = max(v['drift_stepwise'] for v in json.load(open(nm))['layers'].values()) if os.path.exists(nm) else None
check(f'without lining up, the same brain drifts a lot (largest {d_nm})', d_nm is not None and d_nm > 0.5)

# 3. bad files
T = GGUFValueType
bad = [('a map of the wrong length', {'qwen4exp.expert_tie': ([0, 1, 2, 3, 2, 3, 2], T.ARRAY, T.INT32)}, (), r'7 entries for 8 layers'),
       ('a tie to a later layer', {'qwen4exp.expert_tie': ([0, 1, 2, 3, 5, 3, 2, 3], T.ARRAY, T.INT32)}, (), r'layer 4 ties to layer 5'),
       ('a tie to a tied layer', {'qwen4exp.expert_tie': ([0, 1, 2, 3, 2, 4, 2, 3], T.ARRAY, T.INT32)}, (), r'layer 5 ties to layer 4')]
for name, fields, drop, want in bad:
    f = os.path.join(WORK, 'bad.gguf')
    rewrite(tied, f, fields=fields, drop=drop)
    _, _, log = odds(f, os.path.join(WORK, 'bad.kld'))
    check(f'refuses {name}', re.search(want, log) is not None, log[-500:])
f = os.path.join(WORK, 'bad.gguf')
rewrite(twin, f, fields={'qwen4exp.expert_tie': ([0, 1, 2, 3, 2, 3, 2, 3], T.ARRAY, T.INT32)})
_, _, log = odds(f, os.path.join(WORK, 'bad.kld'))
check('refuses a tied layer that still has its experts', 'is in the file, but its layer is tied' in log, log[-500:])

rpc.terminate()
print(f'{fails} failed' if fails else 'all passed')
sys.exit(1 if fails else 0)
