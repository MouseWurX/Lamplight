#!/usr/bin/env python3
# One table: median timed tok/s per prompt (code / explain / summary), kept/drafted, TTFT, and same words as plain.
# Lamplight runs are compared with L-plain, L-plainF and L-plainS (the plain run with the same kernels); FLYX with fx-plain.
import json, os, sys, glob, statistics as st
out = sys.argv[1]
def load(n):
    try: return json.load(open(os.path.join(out, n + ".json")))
    except Exception: return None
def timed(d, k): return [r for r in d["prompts"].get(k, []) if not r.get("warmup")]
def med(rs, key):
    v = [r.get(key) for r in rs if r.get(key)]
    return st.median(v) if v else None
for f in ("builds.txt", "lamplight-commit.txt", "round-rows-off.txt", "round-rows-exact.txt", "round-graph.txt"):
    p = os.path.join(out, f)
    if os.path.exists(p): print(open(p).read().strip())
p = os.path.join(out, "gpu.txt")
if os.path.exists(p): print(next((l.strip() for l in open(p) if "RTX" in l or "NVIDIA" in l and "Driver" not in l), ""))
names = sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(out, "*.json")) if not os.path.basename(p).startswith("ns-"))
names.sort(key=lambda n: (n[0] != "L", "plain" not in n, n))
plains = {n: load(n) for n in ("L-plain", "L-plainF", "L-plainS", "L-plainE", "fx-plain")}
print(f"\n{'run':12} {'code':>7} {'explain':>8} {'summary':>8} {'ttft c':>7} {'cold c':>7}  {'kept/drafted a,b,c':26} same words as plain / plainF / plainS / plainE (a,b,c)")
for n in names:
    d = load(n)
    if not d: continue
    cells, acc, same = [], [], []
    for k in "abc":
        rs = timed(d, k)
        m = med(rs, "eng_gen_tps") or med(rs, "client_gen_tps"); cells.append(f"{m:.1f}" if m else "-")
        acc.append(f"{rs[0]['draft_acc']}/{rs[0]['draft_n']}" if rs and rs[0].get("draft_n") else "-")
        w = rs[0]["content"] if rs else None
        refs = ["fx-plain"] if n.startswith("fx") else ["L-plain", "L-plainF", "L-plainS", "L-plainE"]  # plainE-emb is checked against plainE
        if w is None: same.append("-"); continue
        same.append("".join(("=" if plains[r] and timed(plains[r], k) and timed(plains[r], k)[0]["content"] == w else
                             ("x" if plains[r] else "?")) for r in refs))
        # runs of the same config must agree with each other too
        if len({r["content"] for r in rs}) > 1: same[-1] += "!"
    t = med(timed(d, "c"), "ttft_s"); tc = (d.get("ttft_cold") or {}).get("c")
    print(f"{n:12} {cells[0]:>7} {cells[1]:>8} {cells[2]:>8} {(f'{t:.3f}' if t else '-'):>7} {(f'{tc:.3f}' if tc else '-'):>7}  {', '.join(acc):26} {' '.join(same)}")
print("\nttft c: first token on the summary prompt as timed (an engine may reuse its cache); cold c: on a prompt it has never seen.")
print("'=' same words, 'x' different, '?' no reference, '!' timed runs differ from each other.")
for n in ("L-XEm3", "L-XE", "fx-mtp", "L-plainE", "fx-plain"):
    p = os.path.join(out, f"ns-{n}_cuda_api_sum.csv")
    if os.path.exists(p):
        print(f"\nnsys {n} API:", "; ".join(l.split(",")[-1].strip().strip('"') + " x" + l.split(",")[2] for l in open(p).read().splitlines()[1:7] if l.count(",") > 3))
    k = os.path.join(out, f"ns-{n}_cuda_gpu_kern_sum.csv")
    if os.path.exists(k):
        import csv
        rows = list(csv.reader(open(k)))
        if len(rows) > 1:
            h = rows[0]; ti = next((i for i, c in enumerate(h) if c.startswith("Total Time")), 1); ni = len(h) - 1
            ii = next((i for i, c in enumerate(h) if c.startswith("Instances")), 2)
            tot = sum(float(r[ti]) for r in rows[1:] if len(r) > ti)
            print(f"nsys {n} GPU busy {tot/1e6:.1f} ms; top kernels:", "; ".join(
                f"{r[ni][:48]} {float(r[ti])/1e6:.1f} ms x{r[ii]}" for r in rows[1:9]))
    g = os.path.join(out, f"ns-{n}-gaps.txt")
    if os.path.exists(g):
        print(f"nsys {n} timeline:\n  " + "\n  ".join(l for l in open(g).read().splitlines() if l.strip()))
