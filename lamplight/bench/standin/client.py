#!/usr/bin/env python3
# Lamplight stand-in bench client (from the AMD and Vulkan kits): the owner's desktop harness (run.js) in Python.
# Prompt d (KEYS with d) is a long read (the excerpt repeated to ~LONG_TOKENS tokens, 32 words out) for reading speed
# and first-word time at length. Same 3 prompts, greedy, 512 tokens,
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
LONG = int(os.environ.get("LONG_TOKENS", "16000"))
PROMPTS["d"] = "\n\n".join([f"Part {i + 1}.\n{readme}" for i in range(max(1, LONG // 1000))]) + "\n\nIn one sentence, what is this about?"
RUNS = int(os.environ.get("RUNS", "2")); MAXTOK = int(os.environ.get("MAXTOK", "512"))

def one(text, maxtok):
    body = {"model": "m", "messages": [{"role": "user", "content": text}], "temperature": 0, "top_k": 1,
            "max_tokens": maxtok, "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": False,
            "presence_penalty": 0, "frequency_penalty": 0}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    t0 = time.perf_counter(); first = last = None; content = ""; usage = timings = None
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
                now = time.perf_counter(); first = first or now; last = now; content += piece
    ct = usage.get("completion_tokens") if usage else None; pt = usage.get("prompt_tokens") if usage else None
    dec = (last - first) if first and last else 0
    return {"prompt_tokens": pt, "completion_tokens": ct, "ttft_s": (first - t0) if first else None,
            "client_gen_tps": (ct - 1) / dec if ct and dec > 0 else None,
            "eng_pp_tps": timings.get("prompt_per_second") if timings else None,
            "eng_gen_tps": timings.get("predicted_per_second") if timings else None,
            "draft_n": timings.get("draft_n") if timings else None,
            "draft_acc": timings.get("draft_n_accepted") if timings else None, "content": content}

res = {"label": label, "prompts": {}}
for k in os.environ.get("KEYS", "abc"):
    runs = []
    for r in range(RUNS + 1):
        x = one(PROMPTS[k], 32 if k == "d" else MAXTOK); x["warmup"] = r == 0; runs.append(x)
        print(f"{label} {k} run{r}{'(warm)' if r == 0 else ''}: pt={x['prompt_tokens']} ct={x['completion_tokens']} gen={x['eng_gen_tps']} pp={x['eng_pp_tps']} ttft={x['ttft_s']} acc={x['draft_acc']}/{x['draft_n']}", flush=True)
        res["prompts"][k] = runs
        json.dump(res, open(out, "w"), indent=1)
print("DONE", label)
