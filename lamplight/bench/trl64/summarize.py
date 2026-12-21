#!/usr/bin/env python3
"""Lamplight 0410 trl64-bench summary: summarize.py <out folder> -> text on stdout and <out>/summary.json.
First line PASS when every correctness row that ran passed, else CHECK (RUNNING while PARTIAL=1)."""
import json, os, re, sys

out = sys.argv[1] if len(sys.argv) > 1 else sys.exit(__doc__)
partial = os.environ.get('PARTIAL') == '1'
CHECKS = {'tc': 'test-trellis CUDA (card path)', 'th': 'test-trellis CUDA (old host path)', 'ec': 'test-backend-ops TRELLIS CUDA',
          'tv': 'test-trellis Vulkan', 'ev': 'test-backend-ops TRELLIS Vulkan'}
PERF = {'pc': 'CUDA card path', 'ph': 'CUDA old host path', 'pq': 'CUDA Q2_0 experts (stock)',
        'pv': 'Vulkan', 'pa': 'Vulkan, side apart'}


def read(name):
    try:
        with open(os.path.join(out, name), errors='replace') as f:
            return f.read()
    except OSError:
        return None


res = {'kit': 'trl64', 'commit': (read('lamplight-commit.txt') or '').strip(), 'gpu': (read('gpu.txt') or '').splitlines()[:1],
       'checks': {}, 'perf': {}}
ok = True
for r, what in CHECKS.items():
    log = read(f'{r}.log')
    if log is None:
        continue
    meta = read(f'{r}.meta.txt') or ''
    code = re.search(r'exit (\d+)', meta)
    passed = code is not None and code.group(1) == '0' and ('passed' in log) and 'FAIL' not in log
    res['checks'][r] = {'what': what, 'pass': passed, 'exit': code.group(1) if code else None,
                        'tail': log.strip().splitlines()[-3:]}
    ok &= passed
for r, what in PERF.items():
    log = read(f'{r}.log')
    if log is None:
        continue
    rows = []
    for line in log.splitlines():
        m = re.match(r'\s*((?:TRELLIS|MUL_MAT_ID)\(.*\)):\s+(\d+) runs\s+-\s+([0-9.]+) us/run', line)
        if m:
            rows.append({'case': m.group(1), 'us': float(m.group(3))})
        elif 'not supported' in line and ('TRELLIS' in line or 'MUL_MAT_ID' in line):
            rows.append({'case': line.split(':')[0].strip(), 'us': None})
    res['perf'][r] = {'what': what, 'rows': rows}

lines = [('RUNNING' if partial else ('PASS' if ok and res['checks'] else 'CHECK')) + f" trl64 {res['commit']} {' '.join(res['gpu'])}"]
for r, c in res['checks'].items():
    lines.append(f"{r} {'pass' if c['pass'] else 'FAIL'} {c['what']} (exit {c['exit']})")
for r, p in res['perf'].items():
    lines.append(f"{r} {p['what']}:")
    for row in p['rows']:
        lines.append(f"   {row['us'] if row['us'] is not None else 'not supported':>10} us  {row['case']}")
print('\n'.join(lines))
with open(os.path.join(out, 'summary.json'), 'w') as f:
    json.dump(res, f, indent=1)
