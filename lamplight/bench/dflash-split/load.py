#!/usr/bin/env python3
# Lamplight 0482 dflash-split bench client: the same greedy prompts to one server, one after the other or several at once.
# Usage: load.py <port> <out.json> <chats> <readme-excerpt.txt>
# With one chat the first and the long prompt are asked twice (does the answer repeat? how fast is a read that isn't the first?). Speed with several chats is all words over the
# wall time. Every answer keeps its words, so summarize.py can compare rows.
import json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
port, out, chats, excerpt = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4]
readme = open(excerpt, encoding="utf-8").read()
PROMPTS = {
    "code": "Write a Python function that parses an ISO 8601 date string without using datetime, with tests.",
    "explain": "Explain how a refrigerator works to a 12 year old, in about 300 words.",
    "summary": readme + "\n\nSummarize this in 10 bullet points.",
    "count": "Write the numbers from 1 to 120 in words, one per line.",
}

def ask(text, n=512):
    body = {"messages": [{"role": "user", "content": text}], "temperature": 0, "top_k": 1, "max_tokens": n,
            "chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": False}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"content-type": "application/json"})
    j = json.loads(urllib.request.urlopen(req, timeout=900).read())
    t, m = j.get("timings", {}), j["choices"][0]["message"]
    return {"text": (m.get("reasoning_content") or "") + (m.get("content") or ""), "n": j["usage"]["completion_tokens"],
            "write": t.get("predicted_per_second"), "read": t.get("prompt_per_second"),
            "draft_n": t.get("draft_n") or 0, "draft_kept": t.get("draft_n_accepted") or 0}

ask("List five fruits and one fact about each.", 64)   # warm-up, not kept
res = {"chats": chats, "answers": {}}
t0 = time.time()
if chats == 1:
    for k, p in PROMPTS.items(): res["answers"][k] = ask(p)
    res["wall"] = time.time() - t0
    res["again"] = ask(PROMPTS["code"])
    res["again_long"] = ask(PROMPTS["summary"])   # the long prompt a second time: the first one can wait for the card's programs to be made
else:
    with ThreadPoolExecutor(chats) as ex:
        res["answers"] = dict(zip(PROMPTS, ex.map(ask, PROMPTS.values())))
    res["wall"] = time.time() - t0
res["all_tps"] = sum(a["n"] for a in res["answers"].values()) / res["wall"]
json.dump(res, open(out, "w"))
print({k: round(a["write"] or 0, 1) for k, a in res["answers"].items()}, "all", round(res["all_tps"], 1))
