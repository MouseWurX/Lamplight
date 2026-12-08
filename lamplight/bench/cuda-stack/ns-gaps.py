#!/usr/bin/env python3
# Lamplight cuda-stack kit: where a profiled reply's wall time goes on the card, from an nsys sqlite export.
# Kernels (graph nodes included with --cuda-graph-trace=node) are merged into busy spans; the idle gaps between them
# are bucketed. Gaps over 20 ms are idle between requests and left out of the "active" span.
#   ns-gaps.py <file.sqlite> <tokens>
import sqlite3, sys
db, tokens = sys.argv[1], max(1, int(sys.argv[2]))
c = sqlite3.connect(db)
rows = c.execute("SELECT start, end FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start").fetchall()
if not rows:
    print("no kernels"); sys.exit(0)
busy = 0; gaps = {"<5us": 0, "5-20us": 0, "20-100us": 0, "100us-1ms": 0, "1-20ms": 0}; ngaps = dict.fromkeys(gaps, 0)
active = 0; cs, ce = rows[0]
def add_gap(g):
    k = "<5us" if g < 5e3 else "5-20us" if g < 2e4 else "20-100us" if g < 1e5 else "100us-1ms" if g < 1e6 else "1-20ms"
    gaps[k] += g; ngaps[k] += 1
for s, e in rows[1:]:
    if s <= ce:
        ce = max(ce, e); continue
    busy += ce - cs; active += ce - cs
    g = s - ce
    if g < 2e7:
        add_gap(g); active += g
    cs, ce = s, e
busy += ce - cs; active += ce - cs
print(f"kernels {len(rows)} ({len(rows)/tokens:.0f} a word), active {active/1e6:.1f} ms, busy {busy/1e6:.1f} ms ({100*busy/max(active,1):.0f}%), "
      f"per word: active {active/1e6/tokens:.2f} ms, busy {busy/1e6/tokens:.2f} ms")
print("idle gaps: " + ", ".join(f"{k} {gaps[k]/1e6:.1f} ms x{ngaps[k]}" for k in gaps))

# what the host did in the card's idle gaps of 100 us to 20 ms: the kernel before the gap and the CUDA calls made in it
try:
    names = dict(c.execute("SELECT id, value FROM StringIds").fetchall())
    krows = c.execute("SELECT start, end, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start").fetchall()
    api = c.execute("SELECT start, end, nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME ORDER BY start").fetchall()
except Exception as ex:
    print("gap detail unavailable:", ex); sys.exit(0)
import bisect, collections
astart = [a[0] for a in api]
by = collections.Counter(); byt = collections.Counter()
ce = krows[0][1]; prev = krows[0][2]
for s, e, nm in krows[1:]:
    if s > ce and 1e5 <= s - ce < 2e7:
        i = bisect.bisect_left(astart, ce); calls = []
        while i < len(api) and api[i][0] < s:
            n = names.get(api[i][2], "?").split("_v")[0]
            if n not in calls: calls.append(n)
            i += 1
        key = f"after {names.get(prev, '?')[:40]} | host: {', '.join(calls[:4]) or 'no CUDA call (CPU work)'}"
        by[key] += 1; byt[key] += s - ce
    if e > ce: ce = e; prev = nm
print("largest idle causes (gaps 100 us - 20 ms):")
for k, t in byt.most_common(8):
    print(f"  {t/1e6:7.1f} ms x{by[k]:<5} {k}")
