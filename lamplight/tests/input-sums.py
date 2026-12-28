#!/usr/bin/env python3
"""Lamplight 0625-0626: llama-input-sums against the same sums worked out the plain way (input-sums-step.cpp).

usage: input-sums.py <folder with llama-input-sums and input-sums-step> <text> <brain.gguf> [more brains]
       [--dev Vulkan0] [--ngl 99] [--ctx 64] [--pieces 3] [--tol 1e-3] [--work DIR]

Every matrix that the plain way sees must be in index.json with the same row counts, and its sums within --tol (the
difference's size over the sums' own). Each brain runs whole, then in several passes with --sums-half, which must give the
same numbers. Small brains: test-llama-archs writes some for every kind of brain.
Build the step with:
  g++ -O2 -std=c++17 -I llama.cpp/include -I llama.cpp/ggml/include lamplight/tests/input-sums-step.cpp -o <bin>/input-sums-step
      -L<bin> -lllama -lggml -lggml-base -Wl,-rpath,<bin>
"""
import argparse, json, os, re, shutil, subprocess, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('bin'); ap.add_argument('text'); ap.add_argument('brains', nargs='+')
ap.add_argument('--dev', default='none'); ap.add_argument('--ngl', default='99'); ap.add_argument('--ctx', type=int, default=64)
ap.add_argument('--pieces', type=int, default=3); ap.add_argument('--tol', type=float, default=1e-3); ap.add_argument('--work', default='input-sums-work')
a = ap.parse_args()


def run(cmd, log):
    with open(log, 'wb') as f:
        return subprocess.run(cmd, stdout=f, stderr=f).returncode


def read(d):
    """{weight: (rows, sums [experts, n, n])} of one run of the tool"""
    idx = json.load(open(f'{d}/index.json'))
    res = {}
    for g in idx['inputs']:
        n, m = g['n'], len(g['rows'])
        v = np.fromfile(f"{d}/{g['file']}", '<f4')
        if idx['form'] == 'lower':
            full = np.zeros((m, n, n), 'f4')
            i, j = np.tril_indices(n)
            full[:, i, j] = v.reshape(m, -1)
            full[:, j, i] = full[:, i, j]
        else:
            full = v.reshape(m, n, n)
        for w in g['weights']:
            res[w] = (g['rows'], full)
    return res


bad = 0
for brain in a.brains:
    name = os.path.basename(brain)
    d = f'{a.work}/{name}'
    shutil.rmtree(d, ignore_errors=True)
    for s in ('ref', 'whole', 'parts'):
        os.makedirs(f'{d}/{s}')
    c, p = str(a.ctx), str(a.pieces)
    if run([f'{a.bin}/input-sums-step', brain, a.text, f'{d}/ref', c, p, a.ngl if a.dev != 'none' else '0'] + ([a.dev] if a.dev != 'none' else []), f'{d}/ref.log'):
        print(f'skip {name}: the plain way does not run it'); continue
    tool = [f'{a.bin}/llama-input-sums', '-m', brain, '-f', a.text, '-c', c, '-b', c, '-ub', c, '--chunks', p, '-dev', a.dev, '-ngl', a.ngl, '-fit', 'off']
    ref = {}
    for line in open(f'{d}/ref/counts.tsv'):
        w, n, *rows = line.rstrip('\n').split('\t')
        ref[w] = ([int(r) for r in rows], np.fromfile(f'{d}/ref/{w}.f64', '<f8').reshape(len(rows), int(n), int(n)))
    why = []
    if run(tool + ['--sums-out', f'{d}/whole'], f'{d}/whole.log'):
        why.append('the tool failed')
    else:
        got = read(f'{d}/whole')
        worst = 0.0
        for w, (rows, xx) in ref.items():
            if w not in got:
                why.append(f'{w} is missing'); continue
            if got[w][0] != rows:
                why.append(f'{w}: rows differ, {sum(got[w][0])} for {sum(rows)}'); continue
            worst = max(worst, float(np.linalg.norm(got[w][1] - xx)/max(np.linalg.norm(xx), 1e-30)))
        if worst > a.tol:
            why.append(f'off by {worst:.1e}')
        # room for about a third of the sums at a time
        size = sum(os.path.getsize(f'{d}/whole/{f}') for f in os.listdir(f'{d}/whole') if f.endswith('.f32'))
        big = max(v[1][0].nbytes for v in got.values())
        mib = max(size//3, 2*big)//1048576 + 1
        if run(tool + ['--sums-out', f'{d}/parts', '--sums-mib', str(mib), '--sums-half'], f'{d}/parts.log'):
            why.append('the tool failed in parts')
        else:
            parts = read(f'{d}/parts')
            passes = re.findall(r'in (\d+) passes', open(f'{d}/parts.log', errors='replace').read())[-1]
            if parts.keys() != got.keys() or any(parts[w][0] != got[w][0] or not np.array_equal(parts[w][1], got[w][1]) for w in got):
                why.append('in parts the numbers differ')
    print(f"{'FAIL' if why else 'ok  '} {name}: {len(ref)} matrices" + (f", {'; '.join(why[:4])}" if why else f', off by {worst:.1e}, again in {passes} passes the same'), flush=True)
    bad += bool(why)
    if not why:
        shutil.rmtree(d)
print('ALL PASS' if not bad else f'{bad} FAILED')
sys.exit(1 if bad else 0)
