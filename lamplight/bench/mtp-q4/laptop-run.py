# Lamplight Qwen 4 draft-mtp kit, laptop side: rents ONE RunPod card, mirrors the pod's results into a local folder
# every 30 s, and ALWAYS deletes the pod (at DONE, at the cap, on Ctrl+C or on any error).
# usage: python laptop-run.py <results dir>     env: RUNPOD_API_KEY (never printed), CAP_USD (5), MAX_PRICE (2.0),
#        GPU_TYPES ("NVIDIA GeForce RTX 5090,NVIDIA GeForce RTX 4090"), BRANCH, FLOOR_USD (20)
import json, os, re, sys, time, urllib.request, urllib.error
OUTDIR = sys.argv[1]; os.makedirs(OUTDIR, exist_ok=True)
KEY = os.environ.get("RUNPOD_API_KEY", "")
CAP = float(os.environ.get("CAP_USD") or 5); MAXP = float(os.environ.get("MAX_PRICE") or 2.0)
FLOOR = float(os.environ.get("FLOOR_USD") or 20)
GPUS = [g.strip() for g in (os.environ.get("GPU_TYPES") or "NVIDIA GeForce RTX 5090,NVIDIA GeForce RTX 4090").split(",") if g.strip()]
BRANCH = os.environ.get("BRANCH") or "claude/project-thread-ihl2lr"
CAP_MIN = int(CAP / MAXP * 60)
REST = "https://rest.runpod.io/v1"
def log(*a):
    line = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(line, flush=True); open(os.path.join(OUTDIR, "laptop.log"), "a").write(line + "\n")
def req(method, url, body=None, headers=None, timeout=60):
    h = {"content-type": "application/json", **(headers or {})}
    r = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None, headers=h, method=method)
    try:
        with urllib.request.urlopen(r, timeout=timeout) as x: return x.status, x.read()
    except urllib.error.HTTPError as e: return e.code, e.read()
    except Exception as e: return 0, str(e).encode()
def rp(method, path, body=None): return req(method, REST + path, body, {"Authorization": "Bearer " + KEY})
if not KEY: log("no RUNPOD_API_KEY in the environment"); sys.exit(2)
# the $20 floor, when the key can read the balance
s, b = req("POST", "https://api.runpod.io/graphql", {"query": "query { myself { clientBalance currentSpendPerHr } }"},
           {"Authorization": "Bearer " + KEY})
try:
    me = json.loads(b)["data"]["myself"]; bal = float(me["clientBalance"]); spend = float(me.get("currentSpendPerHr") or 0)
    after = bal - CAP - spend * CAP_MIN / 60
    log(f"balance ${bal:.2f}, running ${spend:.2f}/h, cap ${CAP:.2f} -> worst case ${after:.2f} left (floor ${FLOOR:.0f})")
    if after < FLOOR: log("renting could take the balance under the floor: not renting"); sys.exit(4)
except Exception:
    log(f"balance not readable with this key (HTTP {s}); cap ${CAP:.2f} still applies")
raw = f"https://raw.githubusercontent.com/MouseWurX/Lamplight/{BRANCH}/lamplight/bench/mtp-q4/pod.sh"
start = f"apt-get update -qq && apt-get install -y -qq curl python3 >/dev/null 2>&1; curl -fsSL '{raw}' -o /pod.sh && bash /pod.sh; sleep infinity"
env = {"NVIDIA_DRIVER_CAPABILITIES": "all", "CAP_MIN": str(CAP_MIN), "BRANCH": BRANCH}
pod = None
for cloud in ("SECURE", "COMMUNITY"):
    body = {"name": "lamplight-mtp-q4", "imageName": "nvidia/cuda:12.8.1-devel-ubuntu24.04", "gpuTypeIds": GPUS,
            "gpuCount": 1, "cloudType": cloud, "containerDiskInGb": 40, "volumeInGb": 80, "volumeMountPath": "/workspace",
            "ports": ["8000/http"], "env": env, "dockerStartCmd": ["bash", "-c", start]}
    s, b = rp("POST", "/pods", body)
    if s in (200, 201): pod = json.loads(b); break
    log(f"{cloud}: no pod (HTTP {s}: {b[:300].decode(errors='replace')})")
if not pod: log("no pod could be rented"); sys.exit(5)
pid = pod["id"]; price = float(pod.get("costPerHr") or pod.get("adjustedCostPerHr") or 0)
log(f"pod {pid} at ${price:.2f}/h, life at most {CAP_MIN} min")
def delete():
    for i in range(6):
        s, b = rp("DELETE", f"/pods/{pid}")
        s2, b2 = rp("GET", f"/pods/{pid}")
        if s2 in (400, 404): log(f"pod {pid} deleted"); return True
        try:
            if json.loads(b2).get("desiredStatus") == "TERMINATED": log(f"pod {pid} terminated"); return True
        except Exception: pass
        time.sleep(10 * (i + 1))
    log(f"POD {pid} MAY STILL BE RUNNING: delete it at runpod.io/console/pods"); return False
t0 = time.time(); base = f"https://{pid}-8000.proxy.runpod.net"; sizes = {}
try:
    if price > MAXP: raise SystemExit(f"price ${price:.2f}/h over MAX_PRICE")
    while True:
        if time.time() - t0 > (CAP_MIN + 2) * 60: log("cost cap reached"); break
        s, b = req("GET", base + "/", timeout=20)
        if s == 200:
            for f in sorted(set(re.findall(r'href="([^"/?]+)"', b.decode(errors="replace")))):
                s2, d = req("GET", f"{base}/{f}", timeout=120)
                if s2 == 200 and sizes.get(f) != len(d):
                    open(os.path.join(OUTDIR, f), "wb").write(d); sizes[f] = len(d)
            if "DONE" in sizes: log("pod says DONE"); break
        time.sleep(30)
except KeyboardInterrupt:
    log("stopped by hand")
finally:
    mins = (time.time() - t0) / 60; ok = delete()
    log(f"about {mins:.0f} min, about ${mins / 60 * price:.2f}, deleted {ok}")
