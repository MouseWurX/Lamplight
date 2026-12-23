#!/usr/bin/env python3
# Lamplight 0411 stockrace: the 8-slot rows' client. python3 -I slots.py <name> <port> <out.json> <long text file> [slots]
# Every slot gets its own ~6K-token read (a different slice of the long text) at the same moment, then writes 128 tokens,
# greedy. Steps for summarize.py: "read48k" carries the slots' summed read speed (all prompt tokens over the longest
# slot's read time), "write1" the summed write speed, and words = every slot's words in slot order (for the md5 check).
import hashlib, json, sys, threading, time, urllib.request
name, port, out, longf = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
N = int(sys.argv[5]) if len(sys.argv) > 5 else 8
U = f"http://127.0.0.1:{port}"
R = {"name": name, "slots": N, "steps": [], "errors": [], "per_slot": []}
def call(path, body, timeout=3600):
    q = urllib.request.Request(U + path, data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    with urllib.request.urlopen(q, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))
def tokens(text):
    t = call("/apply-template", {"messages": [{"role": "user", "content": text}], "reasoning_effort": "off",
                                 "chat_template_kwargs": {"enable_thinking": False}})
    return call("/tokenize", {"content": t["prompt"], "add_special": True, "parse_special": True})["tokens"]
try:
    src = open(longf, encoding="utf-8", errors="replace").read()
    head = "Here is part of a C++ source file. Explain what it does, part by part.\n\n"
    prompts = [tokens(head + src[i * 24000:(i + 1) * 24000]) for i in range(N)]
    res = [None] * N
    def one(i):
        try:
            res[i] = call("/completion", {"prompt": prompts[i], "n_predict": 128, "temperature": 0, "top_k": 1, "seed": 42,
                                          "cache_prompt": False, "ignore_eos": True, "stream": False})
        except Exception as e:
            res[i] = {"error": repr(e)}
    t0 = time.time()
    th = [threading.Thread(target=one, args=(i,)) for i in range(N)]
    for t in th: t.start()
    for t in th: t.join()
    wall = time.time() - t0
    for i, r in enumerate(res):
        if "error" in r: R["errors"].append(f"slot {i}: {r['error']}"); continue
        T = r.get("timings") or {}
        R["per_slot"].append({"slot": i, "read_n": T.get("prompt_n"), "read_ms": T.get("prompt_ms"), "wrote_n": T.get("predicted_n"),
                              "write_ms": T.get("predicted_ms"), "md5": hashlib.md5(r.get("content", "").encode()).hexdigest()[:8],
                              "words": r.get("content", "")})
    ps = R["per_slot"]
    if len(ps) == N:
        rn = sum(p["read_n"] or 0 for p in ps); rms = max(p["read_ms"] or 0 for p in ps)
        wn = sum(p["wrote_n"] or 0 for p in ps); wms = max(p["write_ms"] or 0 for p in ps)
        words = "\n".join(p["words"] for p in ps)
        R["steps"].append({"name": "read48k", "read_n": rn, "read_tps": rn / (rms / 1000) if rms else None, "wall_s": round(wall, 2), "words": ""})
        R["steps"].append({"name": "write1", "wrote_n": wn, "write_tps": wn / (wms / 1000) if wms else None, "words": words})
        print(f"{name}: {N} slots read {rn} tokens at {R['steps'][0]['read_tps'] or 0:.0f} tok/s summed, wrote {wn} at "
              f"{R['steps'][1]['write_tps'] or 0:.1f} tok/s summed, wall {wall:.1f} s", flush=True)
        if any(p["wrote_n"] != 128 for p in ps): R["errors"].append("a slot wrote fewer than 128 tokens")
except Exception as e:
    R["errors"].append(repr(e)); print(f"{name} ERROR {e!r}", flush=True)
json.dump(R, open(out, "w"), indent=1)
sys.exit(1 if R["errors"] else 0)
