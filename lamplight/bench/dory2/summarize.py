#!/usr/bin/env python3
"""Lamplight 0489 dory2-bench summary: summarize.py <out folder> -> text on stdout and <out>/summary.json.
First line PASS when every row that ran passed, else CHECK (RUNNING while PARTIAL=1)."""
import json, os, re, sys

out = sys.argv[1] if len(sys.argv) > 1 else sys.exit(__doc__)
ROWS = {'tc': 'delta-net kernel checks, CUDA', 'ac': 'tiny random Dory 2.0, CUDA', 'kc': 'odds against the reference, CUDA', 'ic': 'imatrix, CUDA',
        'qc': 'mixed-type file, CUDA', 'wc': 'words and speed, CUDA, GUPPI off', 'gc': 'words and speed, CUDA, GUPPI', 'tv': 'delta-net kernel checks, Vulkan',
        'av': 'tiny random Dory 2.0, Vulkan', 'kv': 'odds against the reference, Vulkan', 'wv': 'words and speed, Vulkan, GUPPI off', 'gv': 'words and speed, Vulkan, GUPPI'}


def read(name):
    try:
        with open(os.path.join(out, name), errors='replace') as f:
            return f.read()
    except OSError:
        return ''


res = {'kit': 'dory2', 'commit': read('lamplight-commit.txt').strip(), 'gpu': read('gpu.txt').splitlines()[:1], 'rows': {}}
lines = []
for r, what in ROWS.items():
    if read(f'{r}.fail.txt'):
        res['rows'][r] = {'pass': False}
        lines.append(f'{r} NOT RUN {what}: {read(f"{r}.fail.txt").strip()}')
        continue
    code = re.search(r'exit (\d+)', read(f'{r}.meta.txt'))
    if code is None:
        continue
    log = read(f'{r}.log')
    keep = [x.rstrip()[:240] for x in log.splitlines() if re.match(r'(PASS|FAIL|     )', x) or re.search(r'tests passed|Summary:|FAIL|not supported', x)]
    ok = code[1] == '0'
    res['rows'][r] = {'pass': ok, 'exit': code[1], 'lines': keep[-40:]}
    lines.append(f'{r} {"pass" if ok else "FAIL"} {what} (exit {code[1]})')
    lines += ['   ' + x.strip() for x in keep[-40:]] or ['   ' + x[:240] for x in log.splitlines()[-3:]]
ok = bool(res['rows']) and all(r['pass'] for r in res['rows'].values())
print(('RUNNING' if os.environ.get('PARTIAL') == '1' else 'PASS' if ok else 'CHECK') + f" dory2 {res['commit']} {' '.join(res['gpu'])}")
print('\n'.join(lines))
with open(os.path.join(out, 'summary.json'), 'w') as f:
    json.dump(res, f, indent=1)
