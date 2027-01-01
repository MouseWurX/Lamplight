# Lamplight 0658: latent experts behind several down/up pairs (Edge0) against the same brain written out in full.
# A tiny Qwen 4 brain is made and converted by qwen4-hf-match.py; its experts are then replaced by random latent ones in
# 8 pairs. File A holds them as Edge0 does (expert_latent_length / _groups, ffn_latent_down / _up / _group). File B holds
# the same experts multiplied out to full width (gate*D, up*D, U*down), which the plain path runs. Both must give the same
# odds. A third file with the pairs of the experts mixed up must not.
#   python3 lamplight/tests/latent-groups.py <folder with llama-perplexity> [work folder] [more llama-perplexity arguments]
# Needs torch and a transformers with Qwen 4 (see qwen4-hf-match.py).
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'llama.cpp', 'gguf-py'))
import gguf  # noqa: E402

BIN = sys.argv[1]
tmp_own = None if len(sys.argv) > 2 else tempfile.TemporaryDirectory()
WORK = sys.argv[2] if len(sys.argv) > 2 else tmp_own.name
MORE = sys.argv[3:]
ARCH, GROUPS, LATENT = 'qwen4exp', 8, 32
fails = []


def check(ok, what):
    print(('PASS ' if ok else 'FAIL ') + what)
    if not ok:
        fails.append(what)


def write(src, out, tensors, extra):
    w = gguf.GGUFWriter(out, ARCH)
    for k, f in src.fields.items():
        if k.startswith('GGUF.') or k == 'general.architecture':
            continue
        t = f.types[0]
        v = f.contents()
        if t == gguf.GGUFValueType.ARRAY and len(v) == 0:
            continue
        w.add_key_value(k, v, t, sub_type=f.types[-1] if t == gguf.GGUFValueType.ARRAY else None)
    for k, v in extra.items():
        w.add_uint32(k, v)
    for name, data in tensors.items():
        w.add_tensor(name, data)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


def perplexity(model, base, compare, step=256):
    cmd = [os.path.join(BIN, 'llama-perplexity'), '-m', model, '--kl-divergence-base', base, '-c', '256', '-b', '256', '-ub', str(step), '-t', '4'] + MORE
    cmd += ['--kl-divergence'] if compare else ['-f', os.path.join(WORK, 'text.txt')]
    p = subprocess.run(cmd, capture_output=True, text=True)
    out = p.stdout + p.stderr
    if p.returncode != 0:
        print(out[-2500:])
    mx = re.search(r'Maximum KLD:\s+([0-9.e-]+)', out); top = re.search(r'Same top p:\s+([0-9.]+)', out)
    return p.returncode == 0, float(mx.group(1)) if mx else None, float(top.group(1)) if top else None


os.makedirs(WORK, exist_ok=True)
plain = os.path.join(WORK, 'moe.gguf')
if not os.path.exists(plain):
    match = os.path.join(HERE, 'qwen4-hf-match.py')
    subprocess.run([sys.executable, match, BIN, '--make', 'moe', os.path.join(WORK, 'moe')], check=True, capture_output=True)
    subprocess.run([sys.executable, match, BIN, '--convert', os.path.join(WORK, 'moe'), plain], check=True, capture_output=True)
with open(os.path.join(WORK, 'text.txt'), 'w') as f:
    words = 'the lamp light reads a small book of numbers and words while rain falls on seven green roofs'.split()
    rng = np.random.default_rng(3)
    f.write(' '.join(rng.choice(words, 2500)))

src = gguf.GGUFReader(plain)
rng = np.random.default_rng(11)
grouped, full, mixed = {}, {}, {}
n_moe = 0
for t in src.tensors:
    a = np.array(t.data)
    m = re.match(r'blk\.(\d+)\.(ffn_(?:gate_up|gate|up|down)_exps)\.weight$', t.name)
    if not m:
        for d in (grouped, full, mixed):
            d[t.name] = a
        continue
    il, kind = m.groups()
    n_exp = a.shape[0]
    n_embd = a.shape[1] if kind == 'ffn_down_exps' else a.shape[2]
    key = f'blk.{il}.ffn_latent_'
    if key + 'down.weight' not in grouped:
        n_moe += 1
        D = (rng.standard_normal((GROUPS * LATENT, n_embd)) / np.sqrt(n_embd)).astype(np.float32)
        U = (rng.standard_normal((n_embd, GROUPS * LATENT)) / np.sqrt(LATENT)).astype(np.float32)
        group = rng.integers(0, GROUPS, n_exp)
        for d, g in ((grouped, group), (mixed, (group + 1) % GROUPS)):
            d[key + 'down.weight'], d[key + 'up.weight'] = D, U
            d[key + 'group.weight'] = np.eye(GROUPS, dtype=np.float32)[g]
    D, U = grouped[key + 'down.weight'], grouped[key + 'up.weight']
    group = grouped[key + 'group.weight'].argmax(1)
    if kind == 'ffn_down_exps':
        lat = rng.standard_normal((n_exp, LATENT, a.shape[2])).astype(np.float32) * a.std() * 3
        big = np.stack([U[:, g * LATENT:(g + 1) * LATENT] @ lat[e] for e, g in enumerate(group)])
    else:
        lat = rng.standard_normal((n_exp, a.shape[1], LATENT)).astype(np.float32) * a.std() * 10
        big = np.stack([lat[e] @ D[g * LATENT:(g + 1) * LATENT] for e, g in enumerate(group)])
    grouped[t.name] = mixed[t.name] = lat.astype(np.float32)
    full[t.name] = big.astype(np.float32)

keys = {f'{ARCH}.expert_latent_length': LATENT, f'{ARCH}.expert_latent_groups': GROUPS}
paths = {n: os.path.join(WORK, n + '.gguf') for n in ('grouped', 'full', 'mixed')}
write(src, paths['grouped'], grouped, keys); write(src, paths['mixed'], mixed, keys); write(src, paths['full'], full, {})
check(n_moe > 0, f'{n_moe} expert layers rewritten')

base = os.path.join(WORK, 'full.kld')
ok, _, _ = perplexity(paths['full'], base, False)
check(ok, 'written out in full: runs')
ok, mx, top = perplexity(paths['grouped'], base, True)
check(ok and mx is not None and mx < 1e-4 and top >= 99.5, f'8 pairs against written out: max KLD {mx}, same top {top}%')
# one token a step: most steps ask for no words, so the last layer runs without any token
ok, mx, top = perplexity(paths['grouped'], base, True, 1)
check(ok and mx is not None and mx < 1e-4 and top >= 99.5, f'the same one token a step: max KLD {mx}, same top {top}%')
ok, mx, top = perplexity(paths['mixed'], base, True)
check(ok and mx is not None and mx > 1e-3, f'the check sees experts on the wrong pair: max KLD {mx}')
print(f'\n{"all pass" if not fails else str(len(fails)) + " failed"}')
sys.exit(1 if fails else 0)
