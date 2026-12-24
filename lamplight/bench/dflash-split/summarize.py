#!/usr/bin/env python3
# Lamplight 0482 dflash-split bench summary: one line per row and the checks. Usage: summarize.py <out dir>.
# PARTIAL=1: the run is still going. Writes <out dir>/summary.json, prints the summary.
# PASS needs: every row answered, every guesser row guessed and had guesses kept. Words that differ are listed, with
# one card's own difference (s1 against s0) beside them: checking 8 words in one pass rounds differently from 1.
import json, os, re, sys
out = sys.argv[1]; part = os.environ.get("PARTIAL") == "1"
def rd(p):
    try: return open(os.path.join(out, p), encoding="utf-8", errors="replace").read().strip()
    except OSError: return ""
NAME = {"s0": "one card, no guesser", "s1": "one card, guesser", "l1": "split by layer, guesser", "t0": "split by tensor, no guesser",
        "ts": "split by tensor, guesser split too", "t1": "split by tensor, guesser on card 0", "tc": "split by tensor, guesser on the processor",
        "tg": "GUPPI default, split by tensor, guesser", "tp": "GUPPI default, split by tensor", "sg": "GUPPI default, one card, guesser", "t0x4": "4 chats, no guesser", "tsx4": "4 chats, guesser split too", "t1x4": "4 chats, guesser on card 0"}
REF = {"s1": "s0", "l1": "s0", "t0": "s0", "ts": "t0", "t1": "t0", "tc": "t0", "tg": "t0", "tp": "t0", "sg": "s0", "t0x4": "t0", "tsx4": "t0", "t1x4": "t0"}
asked = [r for r in rd("rows.txt").split() if r]
rows, bad, lines = {}, [], []
for r in asked:
    try: rows[r] = json.load(open(os.path.join(out, r + ".json")))
    except Exception: pass
def diff(a, b):
    res = []
    for k in b["answers"]:
        x, y = a["answers"][k]["text"], b["answers"][k]["text"]
        if x != y: res.append(f"{k} at letter {next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))} of {len(y)}")
    return res
lines += ["cards: " + rd("gpu.txt").replace("\n", " | "), "commit: " + (rd("lamplight-commit.txt") or "?"), "",
          f"{'row':8} {'what':44} {'write tok/s code/explain/summary/count':40} {'together':>8} {'read, 1st / 2nd':>15} {'kept':>12}  words"]
for r in asked:
    be, key = r.split("-", 1)
    if r not in rows:
        why = rd(r + ".fail.txt")
        if why or not part: bad.append(f"{r}: {why.splitlines()[0] if why else 'did not run'}"); lines.append(f"{r:8} {NAME[key]:44} {why.splitlines()[0] if why else 'did not run'}")
        continue
    j = rows[r]; A = j["answers"]
    dn, dk = sum(a["draft_n"] for a in A.values()), sum(a["draft_kept"] for a in A.values())
    if not key.startswith(("s0", "t0", "tp")) and not (dn and dk): bad.append(f"{r}: {dn} guessed, {dk} kept")
    if any(a["n"] < 20 for a in A.values()): bad.append(f"{r}: an answer under 20 words")
    ref = rows.get(f"{be}-{REF.get(key, '')}"); w = "-"
    if ref: d = diff(j, ref); w = f"= {REF[key]}" if not d else f"not {REF[key]}: " + "; ".join(d)
    if "again" in j and j["again"]["text"] != A["code"]["text"]: w += " (code differs when asked again)"
    lines.append(f"{r:8} {NAME[key]:44} {' / '.join(format(a['write'] or 0, '.1f') for a in A.values()):40} {j['all_tps']:8.1f} {format(A['summary']['read'] or 0, '.0f') + ' / ' + (format(j['again_long']['read'] or 0, '.0f') if 'again_long' in j else '-'):>15} {f'{dk}/{dn}' if dn else '-':>12}  {w}")
    if key in ("tg", "tp", "sg"):   # 0486: GUPPI's plan against what each card holds
        log = rd(r + ".err.txt")
        lines += ["         " + m[:260] for m in re.findall(r"guppi: ((?:\S+: chat \d+ tokens|loaded |the plan measured|  the guesser|  reading step).*)", log)]
        lines.append("         cards hold: " + rd(r + ".mem.txt").replace("\n", " | "))
        if "NOT USED: the brain" in log: bad.append(f"{r}: GUPPI planned nothing")
lines.append("")
for t in ("toy-cu", "toy-vk", "toy-vk32", "arch-cu", "arch-vk"):
    x = rd(t + ".txt")
    if not x: continue
    end = re.search(r"^exit (\d+)$", x, re.M); f = [l for l in x.splitlines() if re.search(r"\bFAIL\b", re.sub(r"\x1b\[[0-9;]*m", "", l))]
    ok = end and end.group(1) == "0"
    lines.append(f"{t}: {'ok' if ok else 'exit ' + (end.group(1) if end else '? (still running or stopped)')}, {len(f)} FAIL lines"); lines += ["  " + l[:300] for l in f[:40]]
    if t.startswith("toy"): lines += ["  " + l.strip()[:200] for l in x.splitlines() if "card against processor" in l and "FAIL" not in l][:24]
    if end and not ok: bad.append(f"{t}: exit {end.group(1)}")
lines += [""] + (["checks: " + b for b in bad] or ["checks: nothing wrong"])
head = "RUNNING (so far)" if part else ("PASS" if rows and not bad else "CHECK")
print(f"Lamplight dflash-split bench: {head}"); print("\n".join(lines))
json.dump({"verdict": head, "checks": bad, "rows": {r: {k: v for k, v in j.items()} for r, j in rows.items()}}, open(os.path.join(out, "summary.json"), "w"))
