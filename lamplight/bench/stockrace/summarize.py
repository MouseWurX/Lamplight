#!/usr/bin/env python3
# Lamplight 0391 stockrace: summary.txt (stdout) and summary.json from the rows' <row>.json and <row>.meta.txt.
# python3 -I summarize.py <out dir>   (PARTIAL=1: a summary so far, first line RUNNING)
import json, os, sys, hashlib
out = sys.argv[1]
ROWS = ["Lc", "Sc", "Lv", "Sv", "Tc", "Tv", "Hc", "Hv", "N4c", "N5c", "N5v", "M1c", "M2c", "M3c", "M1v", "M3v", "M4c", "M5c", "M4v"]
WHAT = {"L": "Lamplight main, GUPPI default (nothing hand-set)", "S": "stock llama.cpp: -c 65536 -np 1, MTP n-max 3, its own fit",
        "T": "stock + -ub 2048 -b 2048 (read tuned)", "H": "Lamplight with stock's flags (LLAMA_GUPPI=0)",
        "N": "Lamplight, GUPPI default, MTP drafts up to N words (LLAMA_GUPPI_MTP_RAM_NMAX)",
        "M": "Lamplight, 8 slots (M1 a KV stream per slot, M2 -kvu, M3 -kvu + LLAMA_IDX_MULTI_SEQ_MAX=256, M4 LLAMA_IDX_SLOT_POOLS=1, M5 M4 + -kvu); read = 8 x ~6K summed, write 1 = 8 x 128 summed"}
def rd(p, j=False):
    try:
        with open(os.path.join(out, p), encoding="utf-8", errors="replace") as f: return json.load(f) if j else f.read()
    except Exception: return None
def md5(t): return hashlib.md5((t or "").encode()).hexdigest()[:8]
rows, bad = {}, []
for r in ROWS:
    j = rd(f"{r}.json", True)
    if j is None:
        if rd(f"{r}.fail.txt"): bad.append(f"{r}: {rd(f'{r}.fail.txt').strip()}")
        continue
    meta = rd(f"{r}.meta.txt") or ""
    st = {s["name"]: s for s in j.get("steps", [])}
    rows[r] = {"what": WHAT[r[0]], "backend": "CUDA" if r[-1] == "c" else "Vulkan", "meta": meta.strip(), "errors": j.get("errors", []),
               "steps": {k: {x: v.get(x) for x in ("read_n", "read_tps", "wrote_n", "write_tps", "draft_n", "draft_kept", "card")} | {"md5": md5(v.get("words"))} for k, v in st.items()}}
    if j.get("errors"): bad.append(f"{r}: {'; '.join(j['errors'])}")
def f(x, d=0): return "-" if x is None else f"{x:.{d}f}"
L = []
L.append(("RUNNING (so far) " if os.environ.get("PARTIAL") else "") + ("PASS" if not bad and rows else "CHECK - " + "; ".join(bad or ["no rows"])))
L.append("Stock race (Lamplight 0391): Qwen 4 35B-A3B GSQ-RCO IQ3_XXS (abliterated, MTP head inside), card held to 15360 MiB free,")
L.append("512-token code write, ~48K read, 3 x 256-token writes in the same chat, greedy. " + (rd("versions.txt") or "").replace("\n", "; "))
L.append("")
L.append("| row | engine | backend | code tok/s | 48K read tok/s | write 1 | write 2 | write 3 | drafts kept (w1-3) | card MB after read | words = L row (code/w1/w2/w3) |")
L.append("|---|---|---|---|---|---|---|---|---|---|---|")
for r, x in rows.items():
    s = x["steps"]; ref = rows.get(("M1" if r[0] == "M" else "L") + r[-1], {}).get("steps", {})
    same = "/".join(("ref" if r in ("Lc", "Lv", "M1c", "M1v") else ("same" if s.get(k, {}).get("md5") == ref.get(k, {}).get("md5") else "DIFF")) if k in s else "-" for k in ("code", "write1", "write2", "write3"))
    dk = " ".join(f"{s[k]['draft_kept']}/{s[k]['draft_n']}" if s.get(k, {}).get("draft_n") else "-" for k in ("write1", "write2", "write3"))
    cm = (s.get("read48k", {}).get("card") or {}).get("used_mb")
    L.append(f"| {r} | {x['what']} | {x['backend']} | {f(s.get('code', {}).get('write_tps'), 1)} | {f(s.get('read48k', {}).get('read_tps'))} | "
             f"{f(s.get('write1', {}).get('write_tps'), 1)} | {f(s.get('write2', {}).get('write_tps'), 1)} | {f(s.get('write3', {}).get('write_tps'), 1)} | {dk} | {f(cm)} | {same} |")
L.append("")
for r, x in rows.items(): L.append(f"{r}: {x['meta'].replace(chr(10), '; ')}")
L.append(""); L.append("Per row: <row>.json (steps, words), <row>.err.txt (server log), <row>.notes.txt, <row>.meta.txt. Pod RAM is bigger than the desktop's 32 GB (gpu.txt).")
print("\n".join(L))
if not os.environ.get("PARTIAL"):
    json.dump({"kit": "stockrace", "pass": not bad and bool(rows), "rows": rows, "problems": bad}, open(os.path.join(out, "summary.json"), "w"), indent=1)
