#!/usr/bin/env python3
# Summary table: per run, median timed tok/s on code / explain / summary, kept drafts, and whether the words match plain.
import json, os, sys, glob, statistics as st
out = sys.argv[1]
def load(n):
    try: return json.load(open(os.path.join(out, n + ".json")))
    except Exception: return None
def med(runs): 
    v = [r["eng_gen_tps"] or r["client_gen_tps"] for r in runs if not r.get("warmup") and (r["eng_gen_tps"] or r["client_gen_tps"])]
    return st.median(v) if v else None
def words(d, k):
    r = [x for x in d["prompts"].get(k, []) if not x.get("warmup")]
    return r[0]["content"] if r else None
for f in ("gpu.txt", "builds.txt", "lamplight-commit.txt"):
    p = os.path.join(out, f)
    if os.path.exists(p): print(open(p).read().strip())
for f in sorted(os.path.basename(x) for x in glob.glob(os.path.join(out, "test-round-rows*.txt")) + glob.glob(os.path.join(out, "round-diff-capture?.txt"))):
    p = os.path.join(out, f)
    if os.path.exists(p):
        t = open(p, errors="replace").read().strip().splitlines(); print(f, "->", " | ".join(t[-3:]))
print()
print(f"{'run':18} {'code':>7} {'explain':>8} {'summary':>8}   {'kept/drafted a,b,c':24} same words as plain (a,b,c)")
names = sorted({os.path.basename(p)[:-5] for p in glob.glob(os.path.join(out, "*.json"))}, key=lambda n: (n.split('-')[0], n))
for n in names:
    d = load(n)
    if not d: continue
    be = n.split("-")[0]
    refs = [x for x in (load(f"{be}-plain"), load(f"{be}-plain-exact")) if x]
    cells, acc, same = [], [], []
    for k in "abc":
        runs = d["prompts"].get(k, [])
        m = med(runs); cells.append(f"{m:.1f}" if m else "-")
        t = [r for r in runs if not r.get("warmup")]
        acc.append(f"{t[0]['draft_acc']}/{t[0]['draft_n']}" if t and t[0].get("draft_n") else "-")
        w = words(d, k)
        if "plain" in n: same.append("ref")
        else: same.append("/".join(("yes" if w == words(r, k) else "no") for r in refs) if w is not None else "-")
    print(f"{n:18} {cells[0]:>7} {cells[1]:>8} {cells[2]:>8}   {', '.join(acc):24} {', '.join(same)}")
print("\nsame words: first vs plain, second (Vulkan) vs plain with GGML_VK_EXACT_ROUNDS=1")
# MUL_MAT speed by rows (test-backend-ops perf, us/run): one line per type and shape, columns per file
import re
pf = sorted(glob.glob(os.path.join(out, "mm-perf-*.txt")))
if pf:
    tab = {}
    for p in pf:
        tag = os.path.basename(p)[8:-4]
        for line in open(p, errors="replace"):
            m = re.search(r"MUL_MAT\(type_a=(\w+),type_b=f32,m=(\d+),n=(\d+),k=(\d+).*?([\d.]+) us/run", line)
            if m: tab.setdefault((m[1], m[2], m[4], int(m[3])), {})[tag] = float(m[5])
    tags = [os.path.basename(p)[8:-4] for p in pf]
    print("\nMUL_MAT us/run  " + " ".join(f"{t:>9}" for t in tags))
    for k in sorted(tab):
        print(f"{k[0]:8} {k[1]:>5}x{k[2]:<5} n={k[3]:<2} " + " ".join(f"{tab[k].get(t, float('nan')):9.1f}" for t in tags))
