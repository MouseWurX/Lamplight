#!/usr/bin/env python3
# Lamplight 0302: kernel tables of the pf-35b profiles (ab-suites.sh pf_row). Usage: pf-summary.py <out dir>
# For each row (ll, ll4k, av) and capture (R = ~8K-token read, W = 256 words written): wall time, GPU kernel time and
# busy share, then the kernel families (name up to its template or argument list) by total time, top 15.
import csv, glob, json, os, re, sys

out = sys.argv[1]

def fam(name):
    n = re.sub(r"^void ", "", name)
    n = re.split(r"[<(]", n, maxsplit=1)[0]
    return n.split("::")[-1][:48]

lines = ["== pf-35b: kernel time by family (Nsight Systems), same card and file"]
for k in ("R", "W"):
    lines.append(f"\n-- capture {k} ({'one ~8K-token read, 1 word out' if k == 'R' else 'short prompt, 256 words out'})")
    tables = {}
    for f in sorted(glob.glob(os.path.join(out, f"pf-*-{k}_cuda_gpu_kern_sum.csv"))):
        row = os.path.basename(f)[3:-len(f"-{k}_cuda_gpu_kern_sum.csv")]
        try: j = json.load(open(os.path.join(out, f"pf-{row}-{k}.json")))
        except Exception: j = {}
        fams, total, launches = {}, 0.0, 0
        for r in csv.DictReader(open(f)):
            ns = float(r.get("Total Time (ns)") or 0); n = int(float(r.get("Instances") or 0))
            total += ns; launches += n
            a = fams.setdefault(fam(r.get("Name", "?")), [0.0, 0]); a[0] += ns; a[1] += n
        wall = j.get("wall_s")
        phase_ms = (j.get("pp_ms") or 0) + (j.get("gen_ms") or 0)
        busy = f"{100 * total / 1e6 / phase_ms:.0f}%" if phase_ms else "-"
        lines.append(f"{row:6} wall {wall} s, engine {phase_ms:.0f} ms (read {j.get('pp')} tok, wrote {j.get('gen')}), "
                     f"kernels {total / 1e6:.0f} ms in {launches} launches, GPU busy {busy} of the engine's time")
        tables[row] = fams
        for name, (ns, n) in sorted(fams.items(), key=lambda x: -x[1][0])[:15]:
            lines.append(f"    {ns / 1e6:9.1f} ms {n:7d} x  {name}")
    if not tables:
        lines.append("  (no profile)")
print("\n".join(lines))
