#!/usr/bin/env python3
# Lamplight 0303 health-loading: checks /health while the model loads, with and without LAMPLIGHT_HEALTH_LOADING.
# Usage: python3 lamplight/tests/health-loading.py <build>/bin/llama-server <model.gguf> [port]
#   (a tiny model: python3 lamplight/tests/responses-tools-brain.py . models/ggml-vocab-qwen35.gguf tiny.gguf models/templates/Qwen-Qwen2.5-7B-Instruct.jinja)
# Polls /health from launch until ready and records every status seen. Pass when:
#   key off: loading answers 503 (as upstream), ready answers 200
#   key 204: loading answers 204 with an empty body, never 503; ready answers 200; /v1/health the same
#   key 999 (invalid): falls back to 503
# Each run stops its own server, on any outcome.
import os, subprocess, sys, time, http.client

server, model = sys.argv[1], sys.argv[2]
port = int(sys.argv[3]) if len(sys.argv) > 3 else 8131

def probe(path):
    try:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
        c.request("GET", path); r = c.getresponse(); body = r.read(); c.close()
        return r.status, body
    except OSError:
        return None, b""

def run(key, path="/health"):
    env = dict(os.environ)
    env.pop("LAMPLIGHT_HEALTH_LOADING", None)
    if key is not None:
        env["LAMPLIGHT_HEALTH_LOADING"] = key
    # a big context makes the load long enough to see; the tokenizer of 151,936 words also takes a while
    p = subprocess.Popen([server, "-m", model, "--port", str(port), "-c", "8192", "-t", "1"],
                         env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    seen = []  # (status, body) in order, repeats collapsed
    try:
        t0 = time.time()
        while time.time() - t0 < 120:
            if p.poll() is not None:
                break
            st, body = probe(path)
            if st is not None and (not seen or seen[-1][0] != st):
                seen.append((st, body))
            if st == 200:
                break
            time.sleep(0.002)
    finally:
        p.terminate()
        try: p.wait(10)
        except subprocess.TimeoutExpired: p.kill(); p.wait()
    return seen

fails = 0
def check(name, ok, seen):
    global fails
    print(("PASS " if ok else "FAIL ") + name + ": " + " -> ".join(f"{s}{'' if not b else ' ' + b[:60].decode('utf-8', 'replace')}" for s, b in seen))
    fails += 0 if ok else 1

s = run(None)
check("key off, loading 503 then 200", [x[0] for x in s] == [503, 200], s)
for path in ("/health", "/v1/health"):
    s = run("204", path)
    check(f"key 204 {path}, loading 204 (empty) then 200", [x[0] for x in s] == [204, 200] and s[0][1] == b"", s)
s = run("999")
check("key 999 ignored, loading 503 then 200", [x[0] for x in s] == [503, 200], s)
print("ALL PASS" if fails == 0 else f"{fails} FAILED")
sys.exit(1 if fails else 0)
