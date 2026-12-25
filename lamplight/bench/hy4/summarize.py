#!/usr/bin/env python3
"""Lamplight 0491 hy4-bench summary: summarize.py <out folder> -> text on stdout and <out>/summary.json.
First line PASS when every row that ran passed, else CHECK (RUNNING while PARTIAL=1)."""
import json, os, re, sys

out = sys.argv[1] if len(sys.argv) > 1 else sys.exit(__doc__)
STEPS = {'tc': 'kernel and tiny-brain checks, CUDA', 'ks': 'llama.cpp against itself, only the step changed', 'kc': 'odds against llama.cpp, CUDA', 'pc': 'a picture against llama.cpp, CUDA',
         'tv': 'kernel and tiny-brain checks, Vulkan', 'kv': 'odds against llama.cpp, Vulkan'}
SPEED = {'g1': 'Lamplight CUDA, GUPPI', 'gp': 'g1 + the word table read ahead', 'go': 'g1, long reads with their own memory',
         'gb': 'g1, borrowed reading (0048)',
         'sl': 'g1, reading memory lent to the expert cache', 'vl': 'v1, the same lending', 'g0': 'g1, reading memory not lent', 'v0': 'v1, reading memory not lent',
         'l3': 'g1, looks ahead, up to 3', 'l5': 'g1, looks ahead, up to 5', 'l8': 'g1, looks ahead, up to 8',
         'ld': 'l5, two layers ahead too', 'lv': 'v1, looks ahead, up to 5',
         'ga': 'g1, misses copied next to the kernels', 'vf': 'v1, misses copied between waits',
         'n1': 'g1, one chat slot', 's5': 'g1, reading in steps of 512', 'gc': 'g1, missed experts on the processor',
         'v1': 'Lamplight Vulkan, GUPPI', 'v2': "v1, 512 MiB left for the driver", 'vi': 'v2, long reads copy layers', 'vg': 'v2, no lookup in the graph', 'vp': 'v1 + the word table read ahead', 'u1': 'llama.cpp, its own expert cache',
         'd7': 'g1 + its own guesser, 7 guesses', 'd3': 'g1 + its own guesser, 3 guesses', 'dq': 'd7, unsure guesses cut',
         'dv': 'v1 + its own guesser, 7 guesses'}
SAME = {'gp': 'g1', 'g0': 'g1', 'v0': 'v1', 'ga': 'g1', 'vf': 'v1', 'l3': 'g1', 'l5': 'g1', 'l8': 'g1', 'ld': 'g1', 'lv': 'v1', 'vp': 'v1', 'sl': 'g1', 'vl': 'v1', 'go': 'g1', 'gb': 'g1', 'n1': 'g1', 's5': 'g1', 'v2': 'v1', 'vi': 'v1', 'vg': 'v1', 'gc': 'g1', 'v1': 'g1', 'u1': 'g1', 'd7': 'g1', 'd3': 'g1', 'dq': 'g1', 'dv': 'v1'}   # words compared; those in MUST must match
PROFILE = {'pl': 'what the card does for a word, l5', 'pg': 'what the card does for a word, g1', 'pa': 'what the card does for a word, ga', 'pu': 'what the card does for a word, u1'}
MUST = ('gp', 'vp', 'sl', 'vl', 'g0', 'v0', 'ga', 'vf', 'l3', 'l5', 'l8', 'ld', 'lv')


def read(name):
    try:
        with open(os.path.join(out, name), errors='replace') as f:
            return f.read().strip()
    except OSError:
        return ''


partial = os.environ.get('PARTIAL') == '1'
res = {'kit': 'hy4', 'commit': read('lamplight-commit.txt'), 'llama.cpp': read('upstream-commit.txt'), 'gpu': read('gpu.txt').splitlines()[:1], 'rows': {}}
lines, bad, words, rounds = [], [], {}, {}
if read('too-small.txt'):
    bad.append('stopped before the build'); lines.append(read('too-small.txt'))
for r, what in STEPS.items():
    if read(f'{r}.fail.txt'):
        bad.append(r); lines.append(f'{r} NOT RUN {what}: {read(f"{r}.fail.txt")}'); continue
    code = re.search(r'exit (\d+)', read(f'{r}.meta.txt'))
    if not code:
        continue
    keep = [x.strip()[:240] for x in read(f'{r}.log').splitlines() if re.match(r'(PASS|FAIL|     [A-Za-z])', x) or re.search(r'backends passed|Summary:|FAIL', x)]
    if code[1] != '0':
        bad.append(r)
    res['rows'][r] = {'pass': code[1] == '0', 'lines': keep[-20:]}
    lines.append(f'{r} {"pass" if code[1] == "0" else "FAIL"} {what}')
    lines += ['   ' + x for x in keep[-20:]] or ['   ' + x[:240] for x in read(f'{r}.log').splitlines()[-3:]]
lines.append('row  engine                                 write tok/s a/b/c      read tok/s c / 16K   load s   card + RAM after load')
for r, what in SPEED.items():
    try:
        with open(os.path.join(out, f'{r}.json')) as f:
            p = json.load(f)['prompts']
    except (OSError, ValueError, KeyError):
        if read(f'{r}.fail.txt') or (read(f'{r}.meta.txt') and not partial):
            bad.append(r); lines.append(f'{r}   {what:38} NOT RUN: {read(f"{r}.fail.txt") or "no result"}')
        continue
    g = lambda k, f: (p.get(k) or [{}])[-1].get(f) or 0
    words[r] = {k: p[k][-1]['content'] for k in p}
    rounds[r] = p
    res['rows'][r] = {'write': [round(g(k, 'eng_gen_tps'), 1) for k in 'abc'], 'read': [round(g(k, 'eng_pp_tps')) for k in 'cd']}
    load = re.search(r'load_s (\d+)', read(f'{r}.meta.txt'))
    lines.append(f"{r}   {what:38} {'/'.join(f'{x:.1f}' for x in res['rows'][r]['write']):22} {' / '.join(map(str, res['rows'][r]['read'])):20} "
                 f"{load[1] if load else '?':8} {' '.join(read(f'{r}.mem.txt').split())}")
for r in SPEED:
    g = [(k, x[-1].get('draft_acc'), x[-1].get('draft_n')) for k, x in rounds.get(r, {}).items() if x[-1].get('draft_n')]
    if g:
        lines.append(f'{r}: guesses kept ' + ', '.join(f'{k} {a or 0} of {n}' for k, a, n in g))
for r, ref in SAME.items():
    if r in words and ref in words:
        diff = [k for k in words[r] if words[r][k] != words[ref].get(k)]
        lines.append(f"words {r} next to {ref}: " + ('all the same' if not diff else 'different on ' + ', '.join(diff)))
        if diff and r in MUST:
            bad.append(f'{r} words')
for r in SPEED:
    for key in ('guppi: hy_v4_flash', "don't fit free RAM", 'ubatch <= 8', 'looked ahead: ', 'cache size =', 'NOT USED'):
        hit = [x for x in read(f'{r}.notes.txt').splitlines() if key in x]
        if hit:
            lines.append(f'{r}: {hit[-1].strip()[-260:]}')
if read('model-moved.txt'):
    lines.append(read('model-moved.txt'))
for r, what in PROFILE.items():
    if read(f'{r}.fail.txt'):
        bad.append(r); lines.append(f'{r} NOT RUN {what}: {read(f"{r}.fail.txt")}')
    elif read(f'{r}.log'):
        if 'exit 0' not in read(f'{r}.meta.txt'):
            bad.append(r)
        lines.append(f'{r} {what}')
        lines += ['   ' + x[:150] for x in read(f'{r}.log').splitlines()[:26]]
for r in words:
    n = re.findall(r'graphs reused = +(\d+)', read(f'{r}.err.txt'))
    if n:
        lines.append(f'{r}: graphs kept from word to word {max(map(int, n))}')
ok = bool(res['rows']) and not bad
print(('RUNNING' if partial else 'PASS' if ok else 'CHECK') + f" hy4 {res['commit']} next to llama.cpp {res['llama.cpp']} {' '.join(res['gpu'])}" + (f" - {', '.join(bad)}" if bad else ''))
print('\n'.join(lines))
if not partial:
    with open(os.path.join(out, 'summary.json'), 'w') as f:
        json.dump(res, f, indent=1)
