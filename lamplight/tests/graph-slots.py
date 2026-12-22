#!/usr/bin/env python3
# Lamplight 0416 graph-slots test. Tiny random brains, nothing downloaded.
#   python3 lamplight/tests/graph-slots.py <llama.cpp checkout with the patches, built> [work folder]
# Runs mtp-trees.py (its brains with MTP heads: chains, trees, planted trees, one chat and four) once with
# LLAMA_GRAPH_SLOTS=0 and once with 8, and checks that:
#   - with the key every case still writes the same greedy words as without guess-ahead
#   - small batches find their graph ready far more often: LLAMA_GRAPH_TIMES=1 logs every graph made
import os, re, subprocess, sys, tempfile
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: graph-slots.py <llama.cpp checkout, built> [work folder]')
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='graph-slots-')
HERE = os.path.dirname(os.path.abspath(__file__))
SMALL = 16

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''), flush=True)
    fails += not ok

made = {}
for slots in (0, 8):
    out = os.path.join(WORK, f'slots{slots}')
    r = subprocess.run([sys.executable, os.path.join(HERE, 'mtp-trees.py'), SRC, out], capture_output=True, text=True,
                       env={**os.environ, 'LLAMA_GRAPH_SLOTS': str(slots), 'LLAMA_GRAPH_TIMES': '1'})
    check(f'mtp-trees.py passes with {slots} ready graphs', r.returncode == 0,
          '\n'.join(l for l in r.stdout.splitlines() if l.startswith('FAIL'))[-2000:] + r.stderr[-500:])
    for f in sorted(os.listdir(out)):
        if not re.search(r'-\d\.log$', f):
            continue
        for ctx, tokens, n, n_made in re.findall(r'graph times \((\w+)\), (\d+) tokens: (\d+) graphs, (\d+) made', open(os.path.join(out, f), errors='replace').read()):
            if int(tokens) <= SMALL:
                a = made.setdefault((f[:-4], ctx), {0: [0, 0], 8: [0, 0]})[slots]
                a[0] += int(n); a[1] += int(n_made)

for (run, ctx), v in sorted(made.items()):
    share = {s: m / max(1, n) for s, (n, m) in v.items()}
    print(f'  {run} {ctx}: of {v[0][0]} / {v[8][0]} small batches, graphs made for {share[0]:.0%} without, {share[8]:.0%} with the key')
def total(slots, ctx):
    rows = [v[slots] for (_, c), v in made.items() if c == ctx]
    return sum(m for _, m in rows) / max(1, sum(n for n, _ in rows))
for ctx in ('main', 'MTP'):
    a, b = total(0, ctx), total(8, ctx)
    check(f'{ctx} context: graphs made at most half as often ({a:.0%} of small batches, now {b:.0%})', 0 < b < 0.5 * a)
print('all passed' if fails == 0 else f'{fails} failed')
sys.exit(1 if fails else 0)
