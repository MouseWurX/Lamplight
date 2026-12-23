#!/usr/bin/env python3
"""Lamplight 0298 (no data out): llama-server makes no network call of its own.

A stand-in Hub on 127.0.0.1 logs every request. Checks:
  1. -hf with the model already in the HF cache: no request at all (upstream asks the Hub for the file list).
  2. the same with LAMPLIGHT_NET_REFRESH=1: the Hub is asked again (upstream's check is still there when wanted).
  3. the server's media loader (handle_media, behind every image_url / input_audio) given a web address:
     refused, and no request reaches the address.
  4. the same with LAMPLIGHT_REMOTE_MEDIA=1: the fetch is tried.
  5. every request that did go out says User-Agent "Lamplight" (no version, build or system).
  6. a model that isn't on disk yet still downloads (the Hub is asked).
Usage: no-data-out.py <llama-server> [<no-data-out-media> for checks 3-4]
  build no-data-out-media from lamplight/tests/no-data-out-media.cpp against the same build, for example:
  g++ -std=c++17 -Itools/server -Icommon -Iinclude -Iggml/include -Itools/mtmd -Ivendor lamplight/tests/no-data-out-media.cpp \
      -Lbuild/bin -lllama-server-impl -lllama-common -lllama -lmtmd -lggml -lggml-base -Wl,-rpath,$PWD/build/bin -o no-data-out-media
Every process it starts is stopped on exit.
"""
import http.server, json, os, shutil, socket, subprocess, sys, tempfile, threading, time, urllib.request

server_bin = sys.argv[1]
media_bin = sys.argv[2] if len(sys.argv) > 2 else None
tiny = None
log, procs, fails = [], [], []

class Hub(http.server.BaseHTTPRequestHandler):
    def _any(self):
        log.append((self.command, self.path, self.headers.get("User-Agent", "")))
        self.send_response(404); self.end_headers()
    do_GET = do_HEAD = do_POST = _any
    def log_message(self, *a): pass

def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p

hub = http.server.ThreadingHTTPServer(("127.0.0.1", free_port()), Hub)
threading.Thread(target=hub.serve_forever, daemon=True).start()
hub_url = f"http://127.0.0.1:{hub.server_address[1]}/"

tmp = tempfile.mkdtemp(prefix="no-data-out-")
commit = "0123456789abcdef0123456789abcdef01234567"
repo = os.path.join(tmp, "hub", "models--lamplight-test--tiny")
os.makedirs(os.path.join(repo, "refs")); os.makedirs(os.path.join(repo, "snapshots", commit))
open(os.path.join(repo, "refs", "main"), "w").write(commit)
gguf = os.path.join(repo, "snapshots", commit, "tiny-Q8_0.gguf")
if tiny: shutil.copy(tiny, gguf)
else: open(gguf, "wb").write(b"GGUF" + b"\0" * 60)

def env(**extra):
    e = {k: v for k, v in os.environ.items() if not k.startswith(("LAMPLIGHT_", "HF_", "LLAMA_"))}
    e.update(HF_HUB_CACHE=os.path.join(tmp, "hub"), HF_ENDPOINT=hub_url, **extra)
    return e

def run_until_load(extra_env):
    """start llama-server -hf, wait until it has got past the download step, stop it, return its output"""
    p = subprocess.Popen([server_bin, "-hf", "lamplight-test/tiny:Q8_0", "--port", str(free_port()), "-c", "256", "--no-mmproj"],
                         env=env(**extra_env), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    procs.append(p)
    out, t0 = [], time.time()
    for line in p.stdout:
        out.append(line)
        if any(k in line for k in ("llama_model_load", "loading model", "main: model loaded", "failed to load", "error")) or time.time() - t0 > 60:
            break
    p.kill(); p.wait()
    return "".join(out)

def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail and not ok else ""))
    if not ok: fails.append(name)

try:
    log.clear(); out = run_until_load({})
    check("1. model on disk: no request to the Hub", not log, f"{log} / {out[-600:]}")
    check("1. says it started without asking the Hub", "without asking the Hub" in out, out[-600:])

    log.clear(); out = run_until_load({"LAMPLIGHT_NET_REFRESH": "1"})
    check("2. LAMPLIGHT_NET_REFRESH=1 asks the Hub again", any("/api/models/lamplight-test/tiny" in r[1] for r in log), f"{log}")
    check("5. User-Agent is just 'Lamplight'", log and all(r[2] == "Lamplight" for r in log), f"{log}")

    os.rename(os.path.join(tmp, "hub"), os.path.join(tmp, "hub-away"))
    log.clear(); out = run_until_load({})
    check("6. model not on disk yet: the asked-for download still goes to the Hub", any("/api/models/lamplight-test/tiny" in r[1] for r in log), f"{log}")
    os.rename(os.path.join(tmp, "hub-away"), os.path.join(tmp, "hub"))

    if media_bin:
        url = f"http://127.0.0.1:{hub.server_address[1]}/leak.png?q=secret"
        for remote in ("", "1"):
            log.clear()
            e = env(**({"LAMPLIGHT_REMOTE_MEDIA": remote} if remote else {}))
            out = subprocess.run([media_bin, url], env=e, capture_output=True, text=True, timeout=60).stdout.strip()
            fetched = any("leak.png" in r[1] for r in log)
            if remote:
                check("4. LAMPLIGHT_REMOTE_MEDIA=1 tries the fetch", fetched, f"{out} {log}")
            else:
                check("3. image_url at a web address is refused", out.startswith("refused") and "no data out" in out and not fetched,
                      f"{out} {log}")
finally:
    for p in procs:
        if p.poll() is None: p.kill(); p.wait()
    hub.shutdown(); shutil.rmtree(tmp, ignore_errors=True)

print(f"{'ALL PASS' if not fails else str(len(fails)) + ' FAILED'}")
sys.exit(1 if fails else 0)
