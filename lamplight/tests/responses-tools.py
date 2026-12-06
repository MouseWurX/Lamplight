#!/usr/bin/env python3
# Lamplight 0172 responses-tools, end to end: /v1/responses with Codex's tool shapes against a running llama-server.
# Usage: python3 lamplight/tests/responses-tools-brain.py . models/ggml-vocab-qwen35.gguf tiny.gguf models/templates/Qwen-Qwen2.5-7B-Instruct.jinja
#        LLAMA_RESPONSES_ALL_TOOLS=1 <build>/bin/llama-server -m tiny.gguf --port 8099 -c 8192 --jinja &
#        python3 lamplight/tests/responses-tools.py [http://127.0.0.1:8099]
# The tiny brain plus tool_choice "required" always writes calls, so this checks the plumbing, not a brain.
# Without the key every case fails (the stock server drops grouped tools and refuses the history items).
# Each case sends one kind of tool (grouped, custom, local_shell), plain and streamed, with a history that
# holds that kind's earlier call and output, and checks the call comes back in the client's own shape.
import json, sys, urllib.request

url = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8099").rstrip("/") + "/v1/responses"

def post(body, stream=False):
    body = {**body, "stream": stream, "max_output_tokens": 300, "tool_choice": "required", "temperature": 0}
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        raw = r.read().decode()
    if not stream:
        return json.loads(raw)["output"], []
    events = [json.loads(l[6:]) for l in raw.splitlines() if l.startswith("data: ") and l[6:].strip() not in ("", "[DONE]")]
    done = [e for e in events if e.get("type") == "response.completed"]
    return done[-1]["response"]["output"], events

cases = {
    "grouped": (
        [{"type": "namespace", "name": "mcp__github", "tools": [
            {"type": "function", "name": "close_issue", "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}]}],
        [{"type": "function_call", "namespace": "mcp__github", "name": "close_issue", "call_id": "h1", "arguments": "{}"},
         {"type": "function_call_output", "call_id": "h1", "output": "closed"}],
        lambda it: it["type"] == "function_call" and it.get("namespace") == "mcp__github" and it["name"] == "close_issue"),
    "custom": (
        [{"type": "custom", "name": "apply_patch", "description": "Edit files."}],
        [{"type": "custom_tool_call", "name": "apply_patch", "call_id": "h2", "input": "*** Begin Patch\n*** End Patch"},
         {"type": "custom_tool_call_output", "call_id": "h2", "output": "Done"}],
        lambda it: it["type"] == "custom_tool_call" and it["name"] == "apply_patch" and isinstance(it.get("input"), str)),
    "local_shell": (
        [{"type": "local_shell"}],
        [{"type": "local_shell_call", "call_id": "h3", "status": "completed", "action": {"type": "exec", "command": ["ls"], "env": {}}},
         {"type": "local_shell_call_output", "id": "h3", "output": "a.txt"}],
        lambda it: it["type"] == "local_shell_call" and it["action"]["type"] == "exec" and isinstance(it["action"]["command"], list)),
}

fail = 0; n = 0
for name, (tools, history, ok) in cases.items():
    body = {"model": "x", "tools": tools + [{"type": "web_search"}],
            "input": [{"role": "user", "content": "go"}] + history + [{"role": "user", "content": "again"}]}
    for stream in (False, True):
        n += 1
        try:
            output, events = post(body, stream)
            calls = [o for o in output if o["type"] != "reasoning" and o["type"] != "message"]
            good = len(calls) >= 1 and all(ok(c) for c in calls)
            if stream and good:
                added = [e["item"] for e in events if e.get("type") == "response.output_item.added" and e["item"]["type"] != "message"]
                good = len(added) >= 1 and all(a["type"] == calls[0]["type"] for a in added)
                if calls[0]["type"] != "function_call":  # custom and local_shell: no JSON argument pieces
                    good = good and not any(e.get("type") == "response.function_call_arguments.delta" for e in events)
        except Exception as e:  # noqa: BLE001
            good, calls = False, [repr(e)]
        print(("PASS" if good else "FAIL"), name, "stream" if stream else "plain", json.dumps(calls)[:300])
        fail += 0 if good else 1
print(f"responses-tools end to end: {n - fail} of {n} pass")
sys.exit(1 if fail else 0)
