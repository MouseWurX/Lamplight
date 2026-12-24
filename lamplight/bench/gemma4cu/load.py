#!/usr/bin/env python3
# gemma4cu load.py (the client): three greedy chats (short, ~3.3K, ~6K tokens); saves each reply as it ends.
# python3 -I client.py <port> <out.json>
import json, sys, time, urllib.request
port, out = sys.argv[1], sys.argv[2]
def filler(n): return " ".join(f"Line {i}: the river number {i} flows north past the town of Oldbridge and the mill." for i in range(1, n))
P = [("short", "Name three rivers in Europe and one fact about each."),
     ("long3k", filler(140) + "\n\nIgnore the lines above. In two sentences, explain what a compiler does."),
     ("long6k", filler(260) + "\n\nIgnore the lines above. Which town do the rivers flow past? Then list the numbers of the first three lines.")]
res = {"steps": []}
for name, msg in P:
    t = time.time()
    try:
        body = json.dumps({"messages": [{"role": "user", "content": msg}], "max_tokens": 256, "temperature": 0}).encode()
        r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                             headers={"content-type": "application/json"}), timeout=900))
        m = r["choices"][0]["message"]
        res["steps"].append({"name": name, "prompt_n": r["usage"]["prompt_tokens"], "n": r["usage"]["completion_tokens"],
                             "secs": round(time.time() - t, 1), "reasoning": m.get("reasoning_content") or "", "content": m.get("content") or ""})
    except Exception as e:
        res["steps"].append({"name": name, "error": str(e)[:300]})
    json.dump(res, open(out, "w"), indent=1)
    print(name, "done")
