#!/usr/bin/env python3
# Summary of the A/B suites (ab-suites.sh): one line a row, in the order the rows ran. Usage: ab-summary.py <out dir>
# short = prompt a (code, 512 words out): writing tok/s; read = prompt d (~32K tokens): reading tok/s and first word.
# Speeds are the mean of the timed runs (the warm-up is left out). "words" compares a row's answers (a and d, every
# timed run) with its base row: ll-* with ll-g-plain, av-* with av-plain, <suite>-* with <suite>-base
# (<suite>-vk-* with <suite>-vk-base).
# x base = the row's speed over its base's. Lines: rows that failed to start say so.
import glob, json, os, sys

out = sys.argv[1]

def base_of(n):
    if n.startswith("ll-"): return "ll-g-plain"
    if n.startswith("av-"): return "av-plain"
    s, rest = n.split("-", 1) if "-" in n else (n, "")
    if rest.startswith("vk-"): return s + "-vk-base"   # Lamplight 0316: Vulkan rows against the Vulkan base
    return s + "-base"

def load(n):
    try: return json.load(open(os.path.join(out, n + ".json")))
    except Exception: return None

def mean(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return sum(xs) / len(xs) if xs else None

def stats(j):
    r = {}
    for k in "ad":
        runs = [x for x in (j or {}).get("prompts", {}).get(k, []) if not x.get("warmup")]
        r[k] = {"gen": mean(x.get("eng_gen_tps") for x in runs), "pp": mean(x.get("eng_pp_tps") for x in runs),
                "ttft": mean(x.get("ttft_s") for x in runs), "words": [x.get("content") for x in runs],
                "acc": sum((x.get("draft_acc") or 0) for x in runs), "dn": sum((x.get("draft_n") or 0) for x in runs)}
    return r

metas = sorted(glob.glob(os.path.join(out, "*.meta.txt")), key=os.path.getmtime)
names = [os.path.basename(m)[:-len(".meta.txt")] for m in metas]
rows = {}
lines = [f"{'row':24} {'short w t/s':>11} {'x base':>7} {'read t/s':>9} {'x base':>7} {'1st word s':>10} {'kept':>6} {'card MiB':>9} {'long w t/s':>10} {'x base':>7}  words vs base  env/args"]
for n in names:
    j = load(n); s = stats(j); rows[n] = s
    meta = open(os.path.join(out, n + ".meta.txt")).read().replace("\n", " ").replace("env: ", "").replace("args: ", "| ")
    if os.path.exists(os.path.join(out, n + ".fail.txt")) or j is None:
        why = open(os.path.join(out, n + ".fail.txt")).read().strip() if os.path.exists(os.path.join(out, n + ".fail.txt")) else "no result"
        lines.append(f"{n:24} {'FAILED: ' + why:>40}  {meta[:120]}"); continue
    b = base_of(n); bs = rows.get(b) or stats(load(b))
    def x(k, f):
        v, w = s[k][f], (bs or {}).get(k, {}).get(f)
        return f"{v / w:7.2f}" if v and w else f"{'-':>7}"
    words = "base"
    if n != b and bs:
        same = []
        for k in "ad":
            a, c = s[k]["words"], bs[k]["words"]
            if not a or not c: same.append(f"{k}?"); continue
            same.append(k + ("=" if all(w == c[0] for w in a) and all(w == c[0] for w in c) else "X"))
        words = " ".join(same)
    mem = ""
    try: mem = open(os.path.join(out, n + ".mem.txt")).read().split(",")[0].strip().split()[0]
    except Exception: pass
    kept = f"{s['a']['acc']}/{s['a']['dn']}" if s["a"]["dn"] else "-"
    f = lambda v, p=1: f"{v:.{p}f}" if isinstance(v, (int, float)) else "-"
    lines.append(f"{n:24} {f(s['a']['gen']):>11} {x('a','gen')} {f(s['d']['pp'],0):>9} {x('d','pp')} {f(s['d']['ttft'],2):>10} {kept:>6} {mem:>9} {f(s['d']['gen']):>10} {x('d','gen')}  {words:13}  {meta[:140]}")
lines.append("\nlong w t/s: writing speed of the 32 words after the long read (Lamplight 0316).")
lines.append("words: a/d = same answer as the base row in every timed run (=), or not (X). Avalon and Lamplight differ in math, so ll vs av words are not compared here.")
print("\n".join(lines))
