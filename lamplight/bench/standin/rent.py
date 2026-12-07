#!/usr/bin/env python3
# Lamplight stand-in bench: rents the pod, waits for its results, and ALWAYS deletes it. Runs in the GitHub workflow
# (.github/workflows/standin.yml) with RUNPOD_API_KEY from the repo's secrets; the key is never printed.
# Money rules: refuse unless balance - this cap - what is already running for the cap's length stays >= FLOOR_USD;
# refuse any pod over MAX_PRICE; delete at DONE or at the cap, whichever comes first.
# Usage: rent.py <results dir>. Env: CAP_USD, FLOOR_USD (20), MAX_PRICE (2.0), GPU_TYPES (comma list), ART_KIT,
# ART_CUDA, ART_VK, GH_ART_TOKEN, REPO, RUNS_LIST, EXTRA_ROWS, STANDIN_FREE_MIB, RUN_NAME.
import json, os, signal, sys, time, urllib.request, urllib.error
OUTDIR = sys.argv[1]; os.makedirs(OUTDIR, exist_ok=True)
KEY = os.environ.get("RUNPOD_API_KEY", "")
CAP = float(os.environ.get("CAP_USD") or 4); FLOOR = float(os.environ.get("FLOOR_USD") or 20)
MAXP = float(os.environ.get("MAX_PRICE") or 2.0)
GPUS = [g.strip() for g in (os.environ.get("GPU_TYPES") or "NVIDIA GeForce RTX 5090").split(",") if g.strip()]
CAP_MIN = int(CAP / MAXP * 60)          # the pod's life at the highest price we accept: never more than CAP_USD
IMAGE = os.environ.get("IMAGE") or "nvidia/cuda:12.8.1-runtime-ubuntu24.04"
REST = "https://rest.runpod.io/v1"

def log(*a): print(*a, flush=True)
def req(method, url, body=None, headers=None, timeout=60):
    h = {"content-type": "application/json", **(headers or {})}
    r = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None, headers=h, method=method)
    try:
        with urllib.request.urlopen(r, timeout=timeout) as x: return x.status, x.read()
    except urllib.error.HTTPError as e: return e.code, e.read()
    except Exception as e: return 0, str(e).encode()
def rp(method, path, body=None): return req(method, REST + path, body, {"Authorization": "Bearer " + KEY})

def _stop(*_): raise KeyboardInterrupt
signal.signal(signal.SIGTERM, _stop)

if not KEY:
    log("::error::No RUNPOD_API_KEY secret in this repo. Add it once: Settings > Secrets and variables > Actions."); sys.exit(2)

# --cleanup: the workflow's backstop step deletes any pod still named RUN_NAME (a cancelled run)
if len(sys.argv) > 2 and sys.argv[2] == "--cleanup":
    s, b = rp("GET", "/pods")
    try: pods = json.loads(b)
    except Exception: pods = []
    name = (os.environ.get("RUN_NAME") or "lamplight-standin")[:60]
    for p in pods if isinstance(pods, list) else []:
        if p.get("name") == name:
            log(f"backstop: deleting pod {p.get('id')}"); rp("DELETE", f"/pods/{p.get('id')}")
    sys.exit(0)

# 1. the $20 floor
s, b = req("POST", "https://api.runpod.io/graphql", {"query": "query { myself { clientBalance currentSpendPerHr } }"},
           {"Authorization": "Bearer " + KEY})
try:
    me = json.loads(b)["data"]["myself"]; bal = float(me["clientBalance"]); spend = float(me.get("currentSpendPerHr") or 0)
except Exception:
    log(f"::error::Could not read the RunPod balance (HTTP {s}). The key needs read access to the account; refusing to rent."); sys.exit(3)
after = bal - CAP - spend * CAP_MIN / 60
log(f"balance ${bal:.2f}, running now ${spend:.2f}/h, this cap ${CAP:.2f} -> worst case ${after:.2f} left (floor ${FLOOR:.0f})")
if after < FLOOR:
    log(f"::error::Renting could take the balance under ${FLOOR:.0f}. Not renting."); sys.exit(4)

# 2. the pod
start = ("apt-get update -qq && apt-get install -y -qq curl unzip python3 >/dev/null 2>&1; mkdir -p /workspace/kit && cd /workspace/kit && "
         'curl -fsSL --retry 4 -H "Authorization: Bearer $GH_ART_TOKEN" -L "https://api.github.com/repos/$REPO/actions/artifacts/$ART_KIT/zip" -o kit.zip '
         "&& unzip -oq kit.zip && bash start.sh; sleep infinity")
env = {"NVIDIA_DRIVER_CAPABILITIES": "all", "CAP_MIN": str(CAP_MIN)}
for k in ("ART_KIT", "ART_CUDA", "ART_VK", "GH_ART_TOKEN", "REPO", "RUNS_LIST", "EXTRA_ROWS", "STANDIN_FREE_MIB"):
    if os.environ.get(k): env[k] = os.environ[k]
pod = None
for cloud in ("SECURE", "COMMUNITY"):
    body = {"name": (os.environ.get("RUN_NAME") or "lamplight-standin")[:60], "imageName": IMAGE, "gpuTypeIds": GPUS,
            "gpuCount": 1, "cloudType": cloud, "containerDiskInGb": 30, "volumeInGb": 40, "volumeMountPath": "/workspace",
            "ports": ["8000/http"], "env": env, "dockerStartCmd": ["bash", "-c", start]}
    s, b = rp("POST", "/pods", body)
    if s in (200, 201):
        pod = json.loads(b); break
    log(f"{cloud}: no pod (HTTP {s}: {b[:300].decode(errors='replace')})")
if not pod: log("::error::No pod could be rented (no card free or a refused request)."); sys.exit(5)
pid = pod["id"]; price = float(pod.get("costPerHr") or pod.get("adjustedCostPerHr") or 0)
open(os.path.join(OUTDIR, "pod.txt"), "w").write(f"pod {pid}\nprice {price}\ngpu {pod.get('machine', {}).get('gpuTypeId', GPUS)}\n")
log(f"pod {pid} at ${price:.2f}/h, life at most {CAP_MIN} min")

def delete():
    for i in range(6):
        s, b = rp("DELETE", f"/pods/{pid}")
        if s in (200, 204, 404):
            s2, _ = rp("GET", f"/pods/{pid}")
            if s2 == 404 or s2 == 400: log(f"pod {pid} deleted"); return True
            try:
                if json.loads(_).get("desiredStatus") == "TERMINATED": log(f"pod {pid} terminated"); return True
            except Exception: pass
        time.sleep(10 * (i + 1))
    log(f"::error::Pod {pid} may still be running: delete it at runpod.io/console/pods"); return False

rc = 0; t0 = time.time()
try:
    base = f"https://{pid}-8000.proxy.runpod.net"
    if price > MAXP:
        log(f"::error::Pod price ${price:.2f}/h is over MAX_PRICE ${MAXP:.2f}. Deleting."); rc = 6
    seen = ""; last_status = t0
    while rc == 0:
        el = time.time() - t0
        if el > (CAP_MIN + 2) * 60: log("::warning::Cost cap reached: deleting the pod."); rc = 7; break
        s, b = req("GET", base + "/STATUS", timeout=20)
        if s == 200:
            last_status = time.time(); txt = b.decode(errors="replace")
            if txt != seen:
                new = txt[len(seen):] if txt.startswith(seen) else txt
                for l in new.splitlines(): log(f"[{el / 60:5.1f} min] {l}")
                seen = txt
            if req("GET", base + "/DONE", timeout=20)[0] == 200: break
        elif time.time() - last_status > 25 * 60:
            log("::error::The pod gave no status for 25 minutes (start failed?). Deleting."); rc = 8; break
        time.sleep(30)
    if rc in (0, 7):
        for f in ("summary.txt", "summary.json", "out.tgz", "STATUS"):
            s, b = req("GET", f"{base}/{f}", timeout=300)
            if s == 200: open(os.path.join(OUTDIR, f), "wb").write(b)
    if rc == 0 and not os.path.exists(os.path.join(OUTDIR, "summary.txt")): rc = 9
finally:
    mins = (time.time() - t0) / 60; spent = mins / 60 * price
    ok = delete()
    open(os.path.join(OUTDIR, "pod.txt"), "a").write(f"minutes {mins:.1f}\nspent_usd_about {spent:.2f}\ndeleted {ok}\n")
    log(f"about {mins:.0f} min, about ${spent:.2f}")
    if not ok: rc = rc or 10
sys.exit(rc)
