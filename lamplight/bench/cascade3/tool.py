#!/usr/bin/env python3
# Lamplight 0409 cascade3-bench: one tool call through Cascade 3's own template (0395), thinking on, greedy.
# Usage: tool.py <port> <out.json>. Turn 1 must call get_weather(city=Edmonton); turn 2 sends the result as a "tool"
# message and must get a plain reply. Writes what came back and pass/fail per check.
import json, sys, urllib.request
port, out = sys.argv[1], sys.argv[2]
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city.",
          "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}}, "required": ["city"]}}}]
def chat(msgs):
    body = {"model": "m", "messages": msgs, "tools": TOOLS, "temperature": 0, "top_k": 1, "max_tokens": 2048,
            "chat_template_kwargs": {"enable_thinking": True}}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())
res = {"checks": {}}
msgs = [{"role": "user", "content": "What's the weather like in Edmonton right now? Use the tool."}]
r1 = chat(msgs); m1 = r1["choices"][0]["message"]; res["turn1"] = m1
calls = m1.get("tool_calls") or []
args = {}
try: args = json.loads(calls[0]["function"]["arguments"]) if calls else {}
except Exception: pass
res["checks"]["called get_weather"] = bool(calls) and calls[0]["function"]["name"] == "get_weather"
res["checks"]["city is Edmonton"] = "edmonton" in str(args.get("city", "")).lower()
res["checks"]["thinking came back as reasoning"] = bool(m1.get("reasoning_content"))
if calls:
    msgs += [{"role": "assistant", "content": m1.get("content") or "", "reasoning_content": m1.get("reasoning_content") or "", "tool_calls": calls},
             {"role": "tool", "tool_call_id": calls[0].get("id", "0"), "content": json.dumps({"city": "Edmonton", "temp_c": -18, "sky": "clear", "wind_kmh": 12})}]
    r2 = chat(msgs); m2 = r2["choices"][0]["message"]; res["turn2"] = m2
    txt = (m2.get("content") or "")
    res["checks"]["final reply, no second call"] = bool(txt.strip()) and not m2.get("tool_calls")
    res["checks"]["reply uses the tool's answer (-18)"] = "-18" in txt or "18" in txt
res["pass"] = all(res["checks"].values()) and len(res["checks"]) >= 5
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res["checks"], indent=1)); print("PASS" if res["pass"] else "CHECK")
