#!/usr/bin/env python3
"""Lamplight 0538 hy4-profile: kernels.py <nsys sqlite> <client json> <out prefix> -> text on stdout.
What the card did for one written word: the last seconds of an nsys CUDA trace, all of them plain writing, one line per kernel.
Also <out prefix>.last.csv.gz: every kernel and copy of the last ~8 words, in order, to compare two engines step by step."""
import csv, gzip, json, re, sqlite3, sys
from collections import defaultdict

db = sqlite3.connect(f'file:{sys.argv[1]}?mode=ro', uri=True)
with open(sys.argv[2]) as f:
    p = json.load(f)['prompts']['b'][-1]
tps, words = p['eng_gen_tps'], p['completion_tokens']
tables = {r[0] for r in db.execute("select name from sqlite_master where type='table'")}
names = dict(db.execute('select id, value from StringIds'))


def rows(table, cols):
    if table not in tables:
        return []
    have = {r[1] for r in db.execute(f'pragma table_info({table})')}
    return db.execute('select ' + ', '.join(c if c in have else 'null' for c in cols) + f' from {table} order by start').fetchall()


def short(n):
    n = re.sub(r'^(static )?void ', '', names.get(n) or str(n))
    n = re.sub(r'\((ggml_type|int|bool|unsigned int)\)', '', n)
    cut = n.find('(')
    return (n[:cut] if cut > 0 else n)[:110]


ev = [(s, e, st, short(n)) for s, e, st, n in rows('CUPTI_ACTIVITY_KIND_KERNEL', ('start', 'end', 'streamId', 'demangledName'))]
kernels = len(ev)
ev += [(s, e, st, f'copy, kind {k}') for s, e, st, k in rows('CUPTI_ACTIVITY_KIND_MEMCPY', ('start', 'end', 'streamId', 'copyKind'))]
ev += [(s, e, st, 'whole graph (not traced by kernel)') for s, e, st in rows('CUPTI_ACTIVITY_KIND_GRAPH_TRACE', ('start', 'end', 'streamId'))]
ev.sort()
if not ev:
    sys.exit('the trace holds no work of the card; tables: ' + ', '.join(sorted(tables)))
end = max(e[1] for e in ev)
span = min(3.0, 0.7*words/tps)*1e9     # inside the reply: its reading and the warm-up are before that
t0 = end - span
n = span/1e9*tps
win = [e for e in ev if e[0] >= t0]

busy = both = 0
last = t0
for s, e, _, _ in win:                 # time with anything running on the card
    if e > last:
        busy += e - max(s, last)
        last = e
print(f'{tps:.1f} tok/s under the trace, {1000/tps:.2f} ms a word; window {span/1e9:.2f} s = {n:.0f} words; {kernels} kernels in the trace')
print(f'card busy {busy/n/1e6:.2f} ms a word, idle {(span - busy)/n/1e6:.2f} ms a word')
tot, cnt = defaultdict(float), defaultdict(int)
streams = defaultdict(float)
for s, e, st, k in win:
    tot[k] += e - s
    cnt[k] += 1
    streams[st] += e - s
print('by stream, ms a word: ' + ', '.join(f'{st}: {t/n/1e6:.2f}' for st, t in sorted(streams.items(), key=lambda x: -x[1])[:6]))
print('ms/word  runs/word  us each  kernel')
for k in sorted(tot, key=lambda k: -tot[k])[:45]:
    print(f'{tot[k]/n/1e6:7.3f} {cnt[k]/n:9.1f} {tot[k]/cnt[k]/1e3:9.1f}  {k}')
api, apin = defaultdict(float), defaultdict(int)
for s, e, nm in rows('CUPTI_ACTIVITY_KIND_RUNTIME', ('start', 'end', 'nameId')):
    if s >= t0 and e is not None:
        api[names.get(nm, nm)] += e - s
        apin[names.get(nm, nm)] += 1
print('host calls, ms/word  calls/word')
for k in sorted(api, key=lambda k: -api[k])[:10]:
    print(f'{api[k]/n/1e6:7.3f} {apin[k]/n:9.1f}  {k}')
t1 = end - 8/tps*1e9
with gzip.open(sys.argv[3] + '.last.csv.gz', 'wt', newline='') as f:
    w = csv.writer(f)
    w.writerow(('start_us', 'us', 'stream', 'kernel'))
    for s, e, st, k in win:
        if s >= t1:
            w.writerow((f'{(s - t1)/1e3:.1f}', f'{(e - s)/1e3:.1f}', st, k))
