#!/usr/bin/env python3
# Lamplight stand-in bench summary: one table per backend, the words check, the tests, and the desktop estimate.
# Usage: summarize.py <out dir> <calibration.json>. Prints summary.txt's text and writes summary.json beside it.
# Desktop estimate: each row's tok/s times (desktop reference / this pod's cal row) for the same backend, kind
# (plain or MTP) and prompt. The cal rows run in every pod, so the estimate follows the pod's own speed that day.
import glob, json, os, re, statistics as st, sys
out = sys.argv[1]
cal = json.load(open(sys.argv[2])) if len(sys.argv) > 2 and os.path.exists(sys.argv[2]) else {}
P = "abcd"; NAMES = {"a": "code", "b": "explain", "c": "summary", "d": "long read"}

def load(n):
    try: return json.load(open(os.path.join(out, n + ".json")))
    except Exception: return None
def timed(d, k): return [r for r in (d or {}).get("prompts", {}).get(k, []) if not r.get("warmup")]
def med(d, k, f):
    v = [r[f] for r in timed(d, k) if r.get(f)]
    return st.median(v) if v else None
def gen(d, k):
    v = [r.get("eng_gen_tps") or r.get("client_gen_tps") for r in timed(d, k)]
    v = [x for x in v if x]
    return st.median(v) if v else None
def words(d, k):
    t = timed(d, k); return t[0]["content"] if t else None
def text(name):
    p = os.path.join(out, name)
    return open(p, errors="replace").read().strip() if os.path.exists(p) else ""

res = {"rows": {}, "tests": {}, "checks": []}
lines = []
for f in ("gpu.txt", "hold.txt", "lamplight-commit.txt"):
    t = text(f)
    if t: lines.append(t)

rows = sorted({os.path.basename(p)[:-5] for p in glob.glob(os.path.join(out, "*.json"))
               if not p.endswith((".guppi.json", "summary.json"))})
fails = sorted(os.path.basename(p)[:-9] for p in glob.glob(os.path.join(out, "*.fail.txt")))
for be, title in (("cu", "CUDA"), ("vk", "Vulkan")):
    mine = [n for n in rows if n.startswith(be + "-")]
    if not mine and not any(f.startswith(be + "-") for f in fails): continue
    lines.append(f"\n{title}            code  explain  summary   read t/s  1st word s (a / d)   kept a,b,c       words = plain   desktop est. (code/expl/summ)")
    for n in mine:
        d = load(n); grp = "-".join(n.split("-")[:2])             # cu-g, cu-cal, cu-<extra>
        kind = "plain" if n.endswith("plain") else "mtp"
        ref = load(f"{grp}-plain") if kind == "mtp" else None
        if kind == "mtp" and ref is None: ref = load(f"{be}-g-plain")
        g = [gen(d, k) for k in "abc"]
        same = []
        for k in P:
            w = words(d, k)
            if kind == "plain" or w is None: same.append("ref" if kind == "plain" and w is not None else "-")
            else: same.append("yes" if ref and w == words(ref, k) else "NO")
        acc = []
        for k in "abc":
            t = timed(d, k); acc.append(f"{t[0]['draft_acc']}/{t[0]['draft_n']}" if t and t[0].get("draft_n") else "-")
        pp = med(d, "d", "eng_pp_tps") or med(d, "c", "eng_pp_tps")
        tt = (med(d, "a", "ttft_s"), med(d, "d", "ttft_s"))
        calrow = f"{be}-cal-{kind}"
        ref_desk = cal.get(calrow); pod_cal = load(calrow)
        est = []
        for i, k in enumerate("abc"):
            c = gen(pod_cal, k) if pod_cal else None
            est.append(g[i] * ref_desk[i] / c if (g[i] and c and ref_desk) else None)
        fmt = lambda x, p=1: f"{x:.{p}f}" if x else "-"
        lines.append(f"  {n:16} {fmt(g[0]):>5} {fmt(g[1]):>8} {fmt(g[2]):>8}   {fmt(pp,0):>8}  {fmt(tt[0],2):>6} / {fmt(tt[1],2):<8}  {', '.join(acc):16} {','.join(same):14}  "
                     + "/".join(fmt(x, 0) for x in est))
        gp = {}
        try: gp = json.load(open(os.path.join(out, n + ".guppi.json")))
        except Exception: pass
        res["rows"][n] = {"tps": g, "read_tps": pp, "ttft_a": tt[0], "ttft_d": tt[1], "kept": acc, "same_words": same,
                          "desktop_est": est, "guppi_plan": gp.get("plan", gp) if isinstance(gp, dict) else None}
        if kind == "mtp" and "NO" in same: res["checks"].append(f"{n}: words differ from plain ({','.join(same)})")
    for f in fails:
        if f.startswith(be + "-"):
            lines.append(f"  {f:16} server did not start (see {f}.err.txt)"); res["checks"].append(f"{f}: server did not start")
    # GUPPI: the plain and MTP rows should get the same plan for the chat memory (else words can differ for that reason)
    pa, pb = res["rows"].get(f"{be}-g-plain", {}).get("guppi_plan"), res["rows"].get(f"{be}-g-mtp", {}).get("guppi_plan")
    if not pa: lines.append("  GUPPI: no plan answer (this build has no GUPPI, or the server did not answer)")
    elif pb and json.dumps(pa, sort_keys=True) != json.dumps(pb, sort_keys=True):
        lines.append("  GUPPI: plain and MTP rows got different plans (see *.guppi.json)")

lines.append("\nTests")
for l in text("run.log").splitlines():
    if l.strip() in ("CUDA build failed", "Vulkan build failed"): res["checks"].append(l.strip()); lines.append("  " + l.strip())
for f in sorted(glob.glob(os.path.join(out, "rr-*.txt")) + glob.glob(os.path.join(out, "tbo-*.txt"))):
    n = os.path.basename(f)[:-4]; t = text(os.path.basename(f)).splitlines()
    code = next((l.split()[1] for l in reversed(t) if l.startswith("exit ")), "?")
    passed = next((l for l in reversed(t) if re.search(r"\d+/\d+ tests passed|backends passed", l)), "")
    failed = [l.strip() for l in t if "FAIL" in l][:5]
    ok = code == "0"
    res["tests"][n] = {"exit": code, "ok": ok, "line": passed, "fails": failed}
    lines.append(f"  {n:16} {'pass' if ok else 'FAIL (exit ' + code + ')'}  {passed.strip()}")
    for l in failed: lines.append(f"      {l[:160]}")
    if not ok: res["checks"].append(f"{n}: exit {code}" + ("" if code != "124" else " (timed out)"))
# op timings asked for in RUNS_LIST (op=..., perf=...): every case's time a run
perf = sorted(glob.glob(os.path.join(out, "perf-*.txt")))
if perf:
    lines.append("\nOp timings (test-backend-ops perf, us a run)")
    res["perf"] = {}
    for f in perf:
        n = os.path.basename(f)[:-4]; rows = []
        for l in text(os.path.basename(f)).splitlines():
            m = re.match(r"\s*(\S.*?\)):?\s+\d+ runs - +([\d.]+) us/run", l)
            if m: rows.append((m.group(1), float(m.group(2))))
        res["perf"][n] = rows
        lines.append(f"  {n}")
        for case, us in rows: lines.append(f"    {us:12.2f}  {case[:150]}")
# wbprof=... (Lamplight 0304): llama-bench rows of the stock file and its WickBook copies, then the top kernels
wbb = sorted(glob.glob(os.path.join(out, "wbprof-bench-*.txt")))
if wbb or os.path.exists(os.path.join(out, "wbprof-error.txt")):
    lines.append("\nWickBook profile (wbprof): llama-bench, then the top kernels (files wbprof-kernels-*)")
    for extra in ("wbprof-files.txt", "wbprof-error.txt"):
        if os.path.exists(os.path.join(out, extra)): lines += ["  " + l for l in text(extra).splitlines()[:4]]
    for f in wbb:
        rows = [l for l in text(os.path.basename(f)).splitlines() if l.startswith("|") and ("pp" in l or "tg" in l)]
        lines.append(f"  {os.path.basename(f)[:-4]}")
        lines += ["    " + l.strip()[:170] for l in rows]
    for f in sorted(glob.glob(os.path.join(out, "wbprof-kernels-cuda-*.txt"))):
        top = [l for l in text(os.path.basename(f)).splitlines() if re.match(r"\s*[\d.]+\s+[\d,]+", l)][:6]
        lines.append(f"  {os.path.basename(f)[:-4]}")
        lines += ["    " + l.strip()[:170] for l in top]
if os.path.exists(os.path.join(out, "CAP_REACHED")): res["checks"].append("cost cap reached: some rows or tests did not run")

res["verdict"] = "PASS" if not res["checks"] and (res["rows"] or res["tests"] or wbb) else "CHECK"
if os.environ.get("PARTIAL"): res["verdict"] = "RUNNING (so far " + ("no problems" if not res["checks"] else "CHECK") + ")"
lines.insert(0, f"Lamplight stand-in bench: {res['verdict']}" + ("" if not res["checks"] else " - " + "; ".join(res["checks"])))
lines.append("\nwords = plain: a,b,c,d (d = the ~16K-token read). desktop est. = tok/s x desktop reference / this pod's cal row.")
lines.append("Pod numbers are a stand-in: the desktop confirms only when the owner says so.")
print("\n".join(lines))
json.dump(res, open(os.path.join(out, "summary.json"), "w"), indent=1)
