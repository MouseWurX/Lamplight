#!/usr/bin/env python3
"""Lamplight batching bench: turn the pod's output folder into summary.txt."""
import csv, glob, json, os, re, statistics, sys

out = sys.argv[1]
P = lambda *x: print(*x)
running = len(sys.argv) > 2 and sys.argv[2] == 'RUNNING'
rows_any = glob.glob(os.path.join(out, 'bb-*.jsonl')) + [f for f in glob.glob(os.path.join(out, 'pf-*.jsonl')) if os.path.getsize(f)]
fails = [os.path.basename(f) for f in glob.glob(os.path.join(out, 'bb-*.jsonl')) if os.path.getsize(f) == 0]
P('Lamplight batching bench: ' + ('RUNNING (so far ' if running else '') + ('CHECK - no rows from ' + ' '.join(sorted(fails)) if fails else 'PASS' if rows_any else 'CHECK - stopped before any bench row, see run.log') + (')' if running else ''))
for f in ('lamplight-commit.txt',):
    if os.path.exists(os.path.join(out, f)): P('Lamplight commit', open(os.path.join(out, f)).read().strip())
if os.path.exists(os.path.join(out, 'CAP_REACHED')): P('!! money cap reached, results may be partial')

P('\n== Engine alone (llama-batched-bench), decode only, tg=128')
P('config/prompt   slots  total t/s  per-slot  ms/step  x vs 1 slot')
for f in sorted(glob.glob(os.path.join(out, 'bb-*.jsonl'))):
    name = os.path.basename(f)[3:-6]
    rows = []
    for src in (f, f[:-6] + '.log'):
        if os.path.exists(src):
            for line in open(src, errors='replace'):
                line = line.strip()
                if line.startswith('{') and '"speed_tg"' in line:
                    try: rows.append(json.loads(line))
                    except ValueError: pass
    if not rows:
        P(f'{name:15s} no results'); continue
    base = next((r['speed_tg'] for r in rows if r['pl'] == 1), None)
    for r in rows:
        x = f"{r['speed_tg']/base:.2f}" if base else '-'
        P(f"{name:15s} {r['pl']:5d}  {r['speed_tg']:9.1f}  {r['speed_tg']/r['pl']:8.1f}  {r['t_tg']*1000/r['tg']:7.2f}  {x}")
    splits = set()
    for src in (f, f[:-6] + '.log'):
        if os.path.exists(src): splits |= set(re.findall(r'graph splits = (\d+)', open(src, errors='replace').read()))
    if splits: P(f'{"":15s} graph splits: {",".join(sorted(splits, key=int))}')

pf = sorted(glob.glob(os.path.join(out, 'pf-ub*.jsonl')))
if pf:
    P('\n== Prefill, one slot (llama-batched-bench -ntg 1)')
    for f in pf:
        for line in open(f, errors='replace'):
            if line.startswith('{'):
                try: j = json.loads(line)
                except ValueError: continue
                P(f"{os.path.basename(f)[3:-6]:8s} prompt {j['pp']:6d}  {j['speed_pp']:8.0f} t/s")

P('\n== Server loop (llama-server, q8_0 KV, per-slot, 2000-token prompts, 256 tokens each; base=temp 0.8, greedy=temp 0, bs=--backend-sampling, nocb=no continuous batching)')
P('engine/slots     total t/s  per-slot  ms/step')
for f in sorted(glob.glob(os.path.join(out, 'srv-*.json')), key=lambda s: (s.rsplit('-', 1)[0], int(s.rsplit('-', 1)[1][:-5]))):
    try: j = json.load(open(f))
    except Exception: P(os.path.basename(f), 'no result'); continue
    P(f"{os.path.basename(f)[4:-5]:22s}  {j.get('total_decode_tps')!s:>9}  {j.get('mean_per_slot_tps')!s:>8}  {j.get('step_ms')!s:>7}"
      + (f"  errors {j['errors']}" if j.get('errors') else ''))

for np_ in ('prefill', 'decode16', 'bench-16', 'server-16'):
    f = os.path.join(out, f'nsys-{np_}_cuda_gpu_kern_sum.csv')
    if not os.path.exists(f): continue
    P(f'\n== nsys top kernels, Lamplight q8_0 per-slot, {np_}')
    rows = list(csv.DictReader(open(f)))
    tot = sum(float(r.get('Total Time (ns)', 0) or 0) for r in rows)
    P(f'card kernel time total: {tot/1e9:.2f} s')
    for r in rows[:15]:
        P(f"{float(r.get('Time (%)', 0)):5.1f}%  n={r.get('Instances','?'):>7}  {r.get('Name','')[:90]}")
    P(f'kernel launches total: {sum(int(r.get("Instances", 0) or 0) for r in rows)}')
    g = os.path.join(out, f'nsys-{np_}_cuda_api_sum.csv')
    if os.path.exists(g):
        for r in list(csv.DictReader(open(g)))[:5]:
            P(f"  api {float(r.get('Time (%)', 0)):5.1f}%  n={r.get('Num Calls','?'):>7}  {r.get('Name','')}")

f = os.path.join(out, 'smi.csv')
if os.path.exists(f):
    pw = []
    for r in csv.reader(open(f)):
        try: pw.append(float(r[1].strip().split()[0]))
        except (ValueError, IndexError): pass
    if pw: P(f'\nGPU power: median {statistics.median(pw):.0f} W, max {max(pw):.0f} W over {len(pw)} s')
