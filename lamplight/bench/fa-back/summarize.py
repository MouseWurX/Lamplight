#!/usr/bin/env python3
# Lamplight fa-back kit summary (0403-0405): PASS when every step that should run passed. Usage: summarize.py <out dir>.
# PARTIAL=1: the run is still going (first line RUNNING).
import json, os, re, sys
out = sys.argv[1]
def rd(p, default=""):
    try: return open(os.path.join(out, p), encoding="utf-8", errors="replace").read()
    except OSError: return default
part = os.environ.get("PARTIAL") == "1"
have_vk = "vulkan device: 1" in rd("gpu.txt")
steps = [("tbo-cu", "backward op vs processor, CUDA0"), ("tbo-vk", "backward op vs processor, Vulkan0"),
         ("grad-cu", "finite differences, CUDA0"), ("check", "fa-back.py: flash vs non-flash and PyTorch"),
         ("perf-cu", "speed, CUDA0 (information)")]
lines, res, ok = [], {}, True
for name, what in steps:
    if name == "tbo-vk" and not have_vk:
        res[name] = "skipped (no Vulkan device)"; continue
    log = rd(name + ".log"); ex = rd(name + ".exit").strip()
    if not ex:
        res[name] = "not run yet" if part else "NOT RUN"; ok = ok and (part or name == "perf-cu"); continue
    if name == "perf-cu":
        res[name] = "; ".join(re.sub(r"\s+", " ", l.strip()) for l in log.splitlines() if "us/run" in l)[:2000] or ex
        continue
    if name == "check":
        good = "ALL PASS" in log
    else:
        good = ex == "exit 0" and "backends passed" in log and not re.search(r"FAIL", log)
    res[name] = ("PASS" if good else "FAIL") + f" ({ex})"
    ok = ok and good
if not os.path.exists(os.path.join(out, "build.ok")) and not part:
    ok = False; res["build"] = "FAILED (build.log)"
lines.append("RUNNING" if part else ("PASS" if ok else "CHECK"))
lines.append("Lamplight fa-back kit (flash attention backward, 0403-0405), commit " + rd("lamplight-commit.txt", "?").strip())
lines.append("card: " + rd("gpu.txt").strip().replace("\n", " | "))
for name, what in steps:
    lines.append(f"{name:8} {what:46} {res.get(name, '-')}")
if "build" in res:
    lines.append("build    " + res["build"])
chk = [l for l in rd("check.log").splitlines() if "torch:" in l or "non-flash" in l or "FAILED" in l or "ALL PASS" in l]
if chk:
    lines.append("")
    lines += chk
print("\n".join(lines))
json.dump({"kit": "fa-back", "verdict": lines[0], "steps": res}, open(os.path.join(out, "summary.json"), "w"), indent=1)
