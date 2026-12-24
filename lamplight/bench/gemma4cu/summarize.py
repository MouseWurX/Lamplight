#!/usr/bin/env python3
# gemma4cu: summary.txt (stdout) and summary.json from the rows' <row>.json. PARTIAL=1: first line RUNNING.
import json, os, sys, hashlib
out = sys.argv[1]; ROWS = ["L", "L0", "LP", "LT", "S", "SA", "P1", "P2", "P8", "T2", "T8"]
def rd(p, j=False):
    try:
        with open(os.path.join(out, p), encoding="utf-8", errors="replace") as f: return json.load(f) if j else f.read()
    except Exception: return None
def md5(t): return hashlib.md5((t or "").encode()).hexdigest()[:8]
rows, bad, L = {}, [], []
for r in ROWS:
    j = rd(f"{r}.json", True)
    if j is None:
        if rd(f"{r}.fail.txt"): bad.append(f"{r}: {rd(f'{r}.fail.txt').strip()}")
        continue
    rows[r] = {"meta": (rd(f"{r}.meta.txt") or "").strip(), "steps": j["steps"]}
L.append(("RUNNING (so far) " if os.environ.get("PARTIAL") else "") + ("PASS" if rows and not bad else "CHECK - " + "; ".join(bad or ["no rows"])))
L.append("gemma4cu: Gemma 4 E4B Q4_0 (ggml-org 8903cb40), greedy, 256 tokens. " + (rd("versions.txt") or "").replace("\n", "; "))
L.append("PASS = every row ran; read the replies for broken words.")
for r, x in rows.items():
    L.append(f"\n== {r} ({x['meta']})")
    for s in x["steps"]:
        if "error" in s: L.append(f"  {s['name']}: ERROR {s['error']}"); continue
        L.append(f"  {s['name']} ({s['prompt_n']} in, {s['n']} out, {s['secs']} s, md5 {md5(s['reasoning'] + '|' + s['content'])})")
        L.append("    thinking: " + s["reasoning"][:300].replace("\n", " "))
        L.append("    answer:   " + s["content"][:300].replace("\n", " "))
ops = rd("OPS.short.txt")
if ops: L.append("\n== OPS (position-mask flash attention, CUDA against the processor)\n" + ops)
print("\n".join(L))
json.dump({"kit": "gemma4cu", "rows": rows, "bad": bad}, open(os.path.join(out, "summary.json"), "w"), indent=1)
