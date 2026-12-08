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
