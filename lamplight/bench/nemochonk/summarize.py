#!/usr/bin/env python3
# Lamplight 0356 nemochonk-bench summary: one line per row (write speed per prompt, prompt reading, drafts kept, card and
# RAM after load, load time) and the words checks. Usage: summarize.py <out dir>. PARTIAL=1: the run is still going.
import hashlib, json, os, sys
out = sys.argv[1]
ORDER = ["l1", "l2", "r1", "r2", "x2", "d1", "t1", "h1", "h2", "h3", "i1", "i3", "i4", "g2", "gp", "gi", "gb", "p1", "p2", "p3", "i2", "v1", "v2", "gv", "iv", "iw", "u1", "u2", "c1", "c2"]
NAME = {"l": "Lamplight CUDA", "r": "Lamplight CUDA + 0351 route-ahead", "x": "Lamplight CUDA + LLAMA_RS_REPLAY=1",
        "v": "Lamplight Vulkan", "d": "Lamplight CUDA, GUPPI, cache log", "t": "Lamplight CUDA, GUPPI, 8 threads", "g": "Lamplight CUDA, GUPPI, -lm none",
        "h": "Lamplight CUDA, stock's settings by hand", "u": "stock llama.cpp", "c": "chonk.cpp",
        "i1": "h1 + 0366 in-graph lookup", "i2": "g2 + 0366 in-graph lookup", "gv": "Lamplight Vulkan, GUPPI, -lm none", "iv": "gv + 0366 in-graph lookup", "i3": "i1, 8 fill blocks", "i4": "i1, 32 fill blocks", "iw": "iv, 32 fill workgroups", "gp": "Lamplight CUDA, GUPPI default, no 0109", "gi": "GUPPI default, no in-graph lookup", "gb": "GUPPI default, no borrowed steps", "p1": "GUPPI, pinned (register refused)", "p2": "p1 + borrowed steps", "p3": "p1, no in-graph lookup"}
MUST = {"h3": "h1", "l2": "l1", "r1": "l1", "r2": "l2", "x2": "l1", "v1": "l1", "v2": "l1", "i1": "h1", "i2": "g2", "iv": "gv", "i3": "h1", "i4": "h1", "iw": "gv", "gp": "h1"}   # same words required (greedy)
INFO = {"u1": "l1", "u2": "l1", "c1": "l1", "c2": "l1", "d1": "u1", "gi": "d1", "gb": "d1", "p1": "h1", "p2": "p1", "p3": "p1", "t1": "u1", "h1": "u1", "h2": "u1", "g2": "l1", "gv": "v1"}                           # compared, reported only
def rd(p, default=""):
    try: return open(os.path.join(out, p), encoding="utf-8", errors="replace").read().strip()
    except OSError: return default
rows, words = {}, {}
for r in ORDER:
    try: j = json.load(open(os.path.join(out, r + ".json")))
    except Exception: continue
    rows[r] = j["prompts"]; words[r] = {k: v[-1]["content"] for k, v in j["prompts"].items()}
lines, checks = [], []
part = os.environ.get("PARTIAL") == "1"
lines.append(f"Lamplight nemochonk bench: {'RUNNING' if part else 'VERDICT'}")
lines.append("card: " + rd("gpu.txt").replace("\n", " | "))
lines.append("hold: " + rd("hold.txt", "?").splitlines()[0] if rd("hold.txt") else "hold: ?")
lines.append(f"commits: Lamplight {rd('lamplight-commit.txt', '?')}, llama.cpp {rd('upstream-commit.txt', '?')}, chonk.cpp {rd('chonk-commit.txt', '?')}")
if rd("too-small.txt"): lines.append("NOT RUN: " + rd("too-small.txt"))
lines.append("")
lines.append("row  engine                               write tok/s a/b/c        read tok/s c   drafts kept   load s  card+RAM after load")
for r in ORDER:
    fail = rd(r + ".fail.txt")
    meta = rd(r + ".meta.txt"); load = next((l.split()[1] for l in meta.splitlines() if l.startswith("load_s")), "-")
    if r not in rows:
        if fail or meta: lines.append(f"{r:4} {(NAME.get(r) or NAME.get(r[0], r)):36} {('NOT RUN: ' + fail) if fail else 'no result'}  (load {load} s)")
        continue
    p = rows[r]; g = lambda k, f: (p.get(k) or [{}])[-1].get(f)
    w = "/".join(f"{g(k, 'eng_gen_tps'):.1f}" if g(k, "eng_gen_tps") else "-" for k in "abc")
    pp = g("c", "eng_pp_tps"); dn = sum((g(k, "draft_n") or 0) for k in "abc"); da = sum((g(k, "draft_acc") or 0) for k in "abc")
    mem = rd(r + ".mem.txt").replace("\n", " ")
    lines.append(f"{r:4} {(NAME.get(r) or NAME.get(r[0], r)):36} {w:24} {pp or 0:12.0f}   {f'{da}/{dn}' if dn else '-':12}  {load:6}  {mem}")
lines.append("")
def first_diff(a, b):
    aw, bw = a.split(), b.split()
    for i, (x, y) in enumerate(zip(aw, bw)):
        if x != y: return f"word {i + 1}: {x!r} vs {y!r}"
    return f"length {len(aw)} vs {len(bw)} words"
for table, must in ((MUST, True), (INFO, False)):
    for r, ref in table.items():
        if r not in words or ref not in words: continue
        for k in "abc":
            a, b = words[r].get(k), words[ref].get(k)
            if a is None or b is None: continue
            same = a == b
            tag = "same" if same else ("DIFFERENT" if must else "different")
            lines.append(f"words {r} vs {ref} prompt {k}: {tag}" + ("" if same else f" ({first_diff(a, b)})"))
            if must and not same: checks.append(f"{r} words differ from {ref} on prompt {k}")
for r in ORDER:
    n = rd(r + ".notes.txt")
    ra = [l for l in n.splitlines() if "routed ahead" in l]
    if ra: lines.append(f"{r}: {ra[-1].strip()}")
    # each row's key engine lines (with -lv 4), in the live summary too, so a later crash can't take them
    for key in ("MoE cache size", "MoE cache fill:", "in-place long reads", "large batches:", "borrowed reading: reading step",
                "experts in RAM", "LLAMA_MOE_REGISTER_RAM", "ubatch <= 8"):
        hit = [l for l in n.splitlines() if key in l]
        if hit: lines.append(f"{r}: {hit[-1].strip()[-220:]}")
if "l1" not in rows and os.path.exists(os.path.join(out, "l1.meta.txt")): checks.append("l1 (Lamplight plain) gave no result")
if rd("too-small.txt"): checks.append("the pod was too small")
verdict = "RUNNING" if part else ("PASS" if not checks else "CHECK")
lines[0] = f"Lamplight nemochonk bench: {verdict}" + ("" if not checks else " - " + "; ".join(checks))
print("\n".join(lines))
if not part:
    json.dump({"kit": "nemochonk", "verdict": verdict, "checks": checks,
               "rows": {r: {k: {f: v[-1].get(f) for f in ("eng_gen_tps", "eng_pp_tps", "draft_n", "draft_acc", "completion_tokens")}
                            for k, v in rows[r].items()} for r in rows},
               "words_md5": {r: {k: hashlib.md5(v.encode()).hexdigest() for k, v in words[r].items()} for r in words}},
              open(os.path.join(out, "summary.json"), "w"), indent=1)
