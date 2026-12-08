#!/usr/bin/env python3
# Lamplight bench client (CUDA stack kit; from the AMD kit): the npc harness (run.js) in Python. Same 3 prompts, greedy, 512 tokens,
# thinking off, no prompt cache; 1 warm-up + RUNS timed runs per prompt. Writes JSON with the words.
# Usage: client.py <label> <port> <out.json> <readme-excerpt.txt>
import json, os, sys, time, urllib.request
label, port, out, readme_path = sys.argv[1:5]
readme = open(readme_path, encoding="utf-8").read()
PROMPTS = {
    "a": "Write a Python function that parses an ISO 8601 date string without using datetime, with tests.",
    "b": "Explain how a refrigerator works to a 12 year old, in about 300 words.",
    "c": readme + "\n\nSummarize this in 10 bullet points.",
}
RUNS = int(os.environ.get("RUNS", "2")); MAXTOK = int(os.environ.get("MAXTOK", "512"))

def one(text):
    body = {"model": "m", "messages": [{"role": "user", "content": text}], "temperature": 0, "top_k": 1,
            "max_tokens": MAXTOK, "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": False,
            "presence_penalty": 0, "frequency_penalty": 0}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    t0 = time.perf_counter(); first = last = None; content = ""; usage = timings = None; chunks = 0
    with urllib.request.urlopen(req, timeout=900) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"): continue
            d = line[5:].strip()
            if d == "[DONE]": continue
            try: j = json.loads(d)
            except Exception: continue
            usage = j.get("usage") or usage; timings = j.get("timings") or timings
            ch = j.get("choices") or []
            delta = ch[0].get("delta", {}) if ch else {}
            piece = delta.get("content") or delta.get("reasoning_content")
            if piece:
                now = time.perf_counter(); first = first or now; last = now; content += piece; chunks += 1
    ct = (usage.get("completion_tokens") if usage else None) or chunks; pt = usage.get("prompt_tokens") if usage else None
    dec = (last - first) if first and last else 0
    return {"prompt_tokens": pt, "completion_tokens": ct, "ttft_s": (first - t0) if first else None,
            "client_gen_tps": (ct - 1) / dec if ct and dec > 0 else None,
            "eng_pp_tps": timings.get("prompt_per_second") if timings else None,
            "eng_gen_tps": timings.get("predicted_per_second") if timings else None,
            "draft_n": timings.get("draft_n") if timings else None,
            "draft_acc": timings.get("draft_n_accepted") if timings else None, "content": content}

def cold(text):
    # first token on a prompt nothing has seen (a fresh first line): prompt reading without any prompt cache
    body = {"model": "m", "messages": [{"role": "user", "content": f"Request {time.time_ns()}.\n" + text}], "temperature": 0,
            "max_tokens": 1, "stream": False, "chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": False}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=900) as r: r.read()
    return time.perf_counter() - t0

res = {"label": label, "prompts": {}}
if os.environ.get("FRESH") == "1":
    # one timed reply on a fresh server: a short unrelated warm-up first (graphs, caches), then the prompt
    if os.environ.get("APPEND") == "1" and os.path.exists(out):
        try: res = json.load(open(out))
        except Exception: pass
    body = {"model": "m", "messages": [{"role": "user", "content": "Say hello in five words."}], "temperature": 0,
            "max_tokens": 16, "stream": False, "chat_template_kwargs": {"enable_thinking": False}}
    urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                           headers={"content-type": "application/json"}), timeout=900).read()
    for k in os.environ.get("KEYS", "abc"):
        x = one(PROMPTS[k]); x["warmup"] = False
        res["prompts"].setdefault(k, []).append(x)
        if len(res["prompts"][k]) == 1: res.setdefault("ttft_cold", {})[k] = x["ttft_s"]  # a fresh server has seen nothing
        print(f"{label} {k} fresh: ct={x['completion_tokens']} gen={x['eng_gen_tps']} acc={x['draft_acc']}/{x['draft_n']}", flush=True)
    json.dump(res, open(out, "w"), indent=1)
    sys.exit(0)
for k in os.environ.get("KEYS", "abc"):
    runs = []
    for r in range(RUNS + 1):
        x = one(PROMPTS[k]); x["warmup"] = r == 0; runs.append(x)
        print(f"{label} {k} run{r}{'(warm)' if r == 0 else ''}: ct={x['completion_tokens']} gen={x['eng_gen_tps']} acc={x['draft_acc']}/{x['draft_n']}", flush=True)
        res["prompts"][k] = runs
        if r == RUNS: res.setdefault("ttft_cold", {})[k] = cold(PROMPTS[k])
        json.dump(res, open(out, "w"), indent=1)
print("DONE", label)
