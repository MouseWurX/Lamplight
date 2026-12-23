#!/usr/bin/env python3
# Lamplight 0409 cascade3-bench summary: one line per row (write speed per prompt, prompt reading, card and RAM after
# load, load time), the tool-call check, the KLD gauge and the words checks. Usage: summarize.py <out dir>.
# PARTIAL=1: the run is still going.
import hashlib, json, os, re, sys
out = sys.argv[1]
ORDER = ["q2c", "q2v", "n4c"]
NAME = {"q2c": "CUDA, experts Q2_0 (fits)", "q2v": "Vulkan, experts Q2_0 (fits)", "n4c": "CUDA, experts IQ4_NL (spills)"}
INFO = {"q2v": "q2c"}   # compared, reported only (CUDA and Vulkan sum in different orders)
def rd(p, default=""):
    try: return open(os.path.join(out, p), encoding="utf-8", errors="replace").read().strip()
    except OSError: return default
rows, words = {}, {}
for r in ORDER:
    try: j = json.load(open(os.path.join(out, r + ".json")))
    except Exception: continue
    rows[r] = j["prompts"]; words[r] = {k: v[-1]["content"] for k, v in j["prompts"].items()}
part = os.environ.get("PARTIAL") == "1"
lines, checks = ["", "card: " + rd("gpu.txt").replace("\n", " | ")], []
lines.append("hold: " + (rd("hold.txt").splitlines()[0] if rd("hold.txt") else "?"))
lines.append(f"commit: Lamplight {rd('lamplight-commit.txt', '?')}")
lines.append("files: " + " | ".join(l.split()[-1] + " " + l.split()[4] for l in rd("files.txt").splitlines() if len(l.split()) > 5))
lines.append("")
lines.append("row  engine                          write tok/s a/b/c        read tok/s c   load s  card+RAM after load")
for r in ORDER:
    fail = rd(r + ".fail.txt"); meta = rd(r + ".meta.txt")
    load = next((l.split()[1] for l in meta.splitlines() if l.startswith("load_s")), "-")
    if r not in rows:
        if fail or meta: lines.append(f"{r:4} {NAME[r]:31} {('NOT RUN: ' + fail) if fail else 'no result'}  (load {load} s)")
        continue
    p = rows[r]; g = lambda k, f: (p.get(k) or [{}])[-1].get(f)
    w = "/".join(f"{g(k, 'eng_gen_tps'):.1f}" if g(k, "eng_gen_tps") else "-" for k in "abc")
    lines.append(f"{r:4} {NAME[r]:31} {w:24} {g('c', 'eng_pp_tps') or 0:12.0f}   {load:6}  {rd(r + '.mem.txt').replace(chr(10), ' ')}")
lines.append("")
tool = None
try: tool = json.load(open(os.path.join(out, "tool.json")))
except Exception: pass
if tool:
    lines.append("tool call (q2, CUDA, thinking on): " + ("PASS" if tool.get("pass") else "CHECK") + " - " +
                 "; ".join(f"{k}: {'yes' if v else 'NO'}" for k, v in tool["checks"].items()))
    if not tool.get("pass"): checks.append("tool call check failed")
elif os.path.exists(os.path.join(out, "tool.meta.txt")) and not part:
    checks.append("tool call row gave no result")
for f in ("q2", "n4"):
    t = rd(f"kld-{f}.log")
    if not t: continue
    kl = re.search(r"Mean\s+KLD:\s+([0-9.e+-]+)", t); top = re.search(r"Same top p:\s+([0-9.]+)", t); ppl = re.search(r"Mean PPL\(Q\)\s*:\s*([0-9.]+)", t)
    lines.append(f"KLD vs Q8_0 ({f}): mean {kl.group(1) if kl else '?'}, same top {top.group(1) if top else '?'}%, PPL {ppl.group(1) if ppl else '?'} (a gauge only)")
lines.append("")
def first_diff(a, b):
    aw, bw = a.split(), b.split()
    for i, (x, y) in enumerate(zip(aw, bw)):
        if x != y: return f"word {i + 1}: {x!r} vs {y!r}"
    return f"length {len(aw)} vs {len(bw)} words"
for r, ref in INFO.items():
    if r not in words or ref not in words: continue
    for k in "abc":
        a, b = words[r].get(k), words[ref].get(k)
        if a is None or b is None: continue
        lines.append(f"words {r} vs {ref} prompt {k}: " + ("same" if a == b else f"different ({first_diff(a, b)})"))
if not part and "q2c" not in rows: checks.append("q2c (CUDA, fits) gave no result")
verdict = "RUNNING" if part else ("PASS" if not checks else "CHECK")
lines[0] = f"Lamplight cascade3 bench: {verdict}" + ("" if not checks else " - " + "; ".join(checks))
print("\n".join(lines))
if not part:
    json.dump({"kit": "cascade3", "verdict": verdict, "checks": checks, "tool": tool,
               "rows": {r: {k: {f: v[-1].get(f) for f in ("eng_gen_tps", "eng_pp_tps", "completion_tokens")} for k, v in rows[r].items()} for r in rows},
               "words_md5": {r: {k: hashlib.md5(v.encode()).hexdigest() for k, v in words[r].items()} for r in words}},
              open(os.path.join(out, "summary.json"), "w"), indent=1)
