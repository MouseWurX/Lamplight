#!/usr/bin/env python3
# Lamplight 0391 stockrace: one row's client. python3 -I load.py <name> <port> <out.json> <long text file>
# A 512-token code write, a ~48K-token read (1 token out), then three 256-token writes that only continue the chat
# (token prompts, nothing read again). Greedy. Same steps as the owner's desktop test (guppi-vk-diag test.js).
import json, os, sys, time, urllib.request, subprocess
name, port, out, longf = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
U = f"http://127.0.0.1:{port}"
R = {"name": name, "steps": [], "errors": []}
def save():
    json.dump(R, open(out, "w"), indent=1)
def call(path, body=None, timeout=3600):
    d = json.dumps(body).encode() if body is not None else None
    q = urllib.request.Request(U + path, data=d, headers={"content-type": "application/json"} if d else {})
    with urllib.request.urlopen(q, timeout=timeout) as r:
        t = r.read().decode("utf-8", "replace")
    try: return json.loads(t)
    except Exception: return {"text": t}
def tokens(text):
    t = call("/apply-template", {"messages": [{"role": "user", "content": text}], "reasoning_effort": "off",
                                 "chat_template_kwargs": {"enable_thinking": False}})
    return call("/tokenize", {"content": t["prompt"], "add_special": True, "parse_special": True})["tokens"]
def card():
    try:
        s = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20).stdout.split(",")
        return {"used_mb": float(s[0]), "busy_pct": float(s[1])}
    except Exception: return None
def step(sname, prompt, n, ignore_eos):
    t0 = time.time()
    r = call("/completion", {"prompt": prompt, "n_predict": n, "temperature": 0, "top_k": 1, "seed": 42, "cache_prompt": True,
                             "ignore_eos": ignore_eos, "return_tokens": True, "stream": False})
    T = r.get("timings") or {}
    s = {"name": sname, "read_n": T.get("prompt_n"), "read_tps": T.get("prompt_per_second"), "wrote_n": T.get("predicted_n"),
         "write_tps": T.get("predicted_per_second"), "draft_n": T.get("draft_n"), "draft_kept": T.get("draft_n_accepted"),
         "wall_s": round(time.time() - t0, 2), "card": card(), "words": r.get("content", "")}
    R["steps"].append(s); save()
    print(f"{name} {sname}: read {s['read_n']} at {s['read_tps'] or 0:.0f} tok/s, wrote {s['wrote_n']} at {s['write_tps'] or 0:.1f} tok/s, draft {s['draft_kept']}/{s['draft_n']}", flush=True)
    return r
try:
    step("code", tokens("Write a Python function that parses an ISO 8601 date string without using datetime, with tests."), 512, False)
    src = open(longf, encoding="utf-8", errors="replace").read()
    head = "Here is part of a C++ source file. Explain in detail, part by part, what it does.\n\n"
    # Lamplight 0476: READ_FRAC=0.9 reads 90% of the chat the server holds (n_ctx from /props) instead of 48K
    want = 48000
    frac = float(os.environ.get("READ_FRAC") or 0)
    if frac > 0:
        p = call("/props"); nctx = (p.get("default_generation_settings") or {}).get("n_ctx") or p.get("n_ctx") or 0
        want = int(nctx * frac) - 512 - 3 * 256 if nctx else want
        R["n_ctx"] = nctx
    chars = want * 4
    for _ in range(5):
        text = (src * (chars // max(1, len(src)) + 1))[:chars]
        chat = tokens(head + text)
        if abs(len(chat) - want) < max(1000, want // 50): break
        chars = round(chars * want / len(chat))
    R["read_tokens"] = len(chat)
    r = step("read48k", chat, 1, True); chat = chat + r.get("tokens", [])
    for i in (1, 2, 3):
        r = step(f"write{i}", chat, 256, True); chat = chat + r.get("tokens", [])
except Exception as e:
    R["errors"].append(repr(e)); print(f"{name} ERROR {e!r}", flush=True)
for n in ("code", "read48k", "write1", "write2", "write3"):
    s = next((x for x in R["steps"] if x["name"] == n), None)
    if not s: R["errors"].append(f"{n} missing")
    elif n.startswith("write") and s["wrote_n"] != 256: R["errors"].append(f"{n} wrote {s['wrote_n']} of 256")
    elif n == "read48k" and not (s["read_n"] or 0) > R.get("read_tokens", 48000) * 0.9: R["errors"].append(f"read48k read only {s['read_n']}")
save(); sys.exit(1 if R["errors"] else 0)
