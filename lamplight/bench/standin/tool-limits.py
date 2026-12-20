#!/usr/bin/env python3
# Lamplight stand-in bench: how big a tool result and how long a reply a brain handles well (the Models project's ask A4).
# Runs against a llama-server that GUPPI set up (LLAMA_GUPPI=1, Turbo off, nothing hand-set), on the card held to 16 GB.
#
# Tool results: an agent chat (system, user ask, assistant tool call, tool result of T tokens, then the answer). The tool
#   result is a log search with 5 planted records (ticket id -> owner and refund code) at 5%, 30%, 50%, 70% and 95% depth.
#   The brain must give all 5 owners and codes (10 facts). Per size: facts found, read tok/s, first-word time,
#   write tok/s, card memory. Sizes past the chat size GUPPI gave are skipped.
# Replies: a request for a long code file, max_tokens R, the brain's own stop allowed (where does it stop?), then one forced
#   run (ignore_eos) at the largest R: write tok/s by quarter, and repeats (share of 8-word runs seen before) by quarter.
# Greedy, thinking off, no prompt cache. Writes <out>.json and prints the table (tl-summary.txt).
# Usage: tool-limits.py <label> <port> <out.json>
# Env: TL_SIZES (tokens, "2000 8000 16000 32000 64000 96000 128000 192000 256000"), TL_REPLIES ("1000 2000 4000 8000 16000"),
#      TL_OK_TTFT (60 s), TL_OK_TPS (30 tok/s), TL_OK_FACTS (9 of 10), TL_OK_REPEAT (0.30).
import json, os, random, re, subprocess, sys, time, urllib.request

label, port, out = sys.argv[1:4]
BASE = f"http://127.0.0.1:{port}"
SIZES = [int(x) for x in os.environ.get("TL_SIZES", "2000 8000 16000 32000 64000 96000 128000 192000 256000").split()]
REPLIES = [int(x) for x in os.environ.get("TL_REPLIES", "1000 2000 4000 8000 16000").split()]
OK_TTFT = float(os.environ.get("TL_OK_TTFT", "60")); OK_TPS = float(os.environ.get("TL_OK_TPS", "30"))
OK_FACTS = int(os.environ.get("TL_OK_FACTS", "9")); OK_REPEAT = float(os.environ.get("TL_OK_REPEAT", "0.30"))

def post(path, body, timeout=3600):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())

def get(path):
    return json.loads(urllib.request.urlopen(BASE + path, timeout=60).read())

def ntok(text):
    return len(post("/tokenize", {"content": text})["tokens"])

def card_mib():
    """llama-server's card memory; on Windows (no per-process numbers) the whole card's used memory."""
    q = lambda a: subprocess.run(["nvidia-smi"] + a, capture_output=True, text=True, timeout=20).stdout
    try:
        r = q(["--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"])
        v = [int(l.rsplit(",", 1)[1]) for l in r.strip().splitlines() if "llama-server" in l and l.rsplit(",", 1)[1].strip().isdigit()]
        if v: return sum(v)
        return int(q(["--query-gpu=memory.used", "--format=csv,noheader,nounits"]).split()[0])
    except Exception:
        return None

# ---- the tool result: seeded fake service logs, 5 planted records
SVC = ["auth", "billing", "search", "cart", "mailer", "images", "ledger", "gateway", "notify", "export"]
LVL = ["INFO", "INFO", "INFO", "DEBUG", "WARN", "ERROR"]
WORDS = ("request handled cache miss retry queued worker pool latency upstream timeout user session token refreshed "
         "batch flushed index rebuilt shard lag write read config reload health check passed failed slow query "
         "connection reset backoff rate limit quota exceeded payload size header missing redirect").split()
FIRST = ["Marisol", "Tobiah", "Ingrid", "Kwame", "Odalys", "Pieter", "Sunniva", "Rafferty", "Yevgenia", "Lucan"]
LAST = ["Pike", "Okonkwo", "Varga", "Lindqvist", "Achterberg", "Moreau", "Haldane", "Quispe", "Tanaka", "Ferreira"]

def needles(seed):
    r = random.Random(seed)
    out = []
    for i in range(5):
        out.append({"ticket": f"QX-{r.randint(1000, 9999)}", "owner": f"{r.choice(FIRST)} {r.choice(LAST)}",
                    "code": f"R-{r.randint(10000, 99999)}"})
    return out

def log_line(r, n):
    return json.dumps({"ts": f"2026-11-{1 + n // 86400 % 28:02d}T{n // 3600 % 24:02d}:{n // 60 % 60:02d}:{n % 60:02d}Z",
                       "svc": f"{r.choice(SVC)}-{r.randint(1, 12)}", "level": r.choice(LVL),
                       "msg": " ".join(r.choice(WORDS) for _ in range(r.randint(6, 16))), "req": f"{r.getrandbits(48):012x}"})

def tool_body(target, nd, seed):
    r = random.Random(seed * 7919 + target)
    lines = []
    # about 45 tokens a line; grow, measure, trim
    n = max(10, target // 45)
    lines = [log_line(r, i * 37) for i in range(n)]
    def build(ls):
        ls = list(ls)
        for d, x in zip((0.05, 0.30, 0.50, 0.70, 0.95), nd):
            at = int(len(ls) * d)
            ls.insert(at, json.dumps({"ts": "2026-11-14T09:12:44Z", "svc": "billing-7", "level": "AUDIT",
                                      "msg": f"ticket {x['ticket']} reassigned; owner is {x['owner']}; refund code {x['code']}",
                                      "req": f"{r.getrandbits(48):012x}"}))
        return "\n".join(ls)
    for _ in range(4):
        t = ntok(build(lines))
        if abs(t - target) < target * 0.02: break
        want = int(len(lines) * target / max(t, 1))
        while len(lines) < want: lines.append(log_line(r, len(lines) * 37))
        lines = lines[:want]
    return build(lines)

TOOLS = [{"type": "function", "function": {"name": "search_logs", "description": "Search the service logs. Returns JSON lines.",
          "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}}]

def chat(messages, maxtok, tools=None, ignore_eos=False):
    body = {"model": "m", "messages": messages, "temperature": 0, "top_k": 1, "max_tokens": maxtok, "stream": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False},
            "cache_prompt": False, "ignore_eos": ignore_eos}
    if tools: body["tools"] = tools
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    t0 = time.perf_counter(); first = None; content = ""; usage = timings = None; finish = None; stamps = []; calls = []
    with urllib.request.urlopen(req, timeout=7200) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"): continue
            d = line[5:].strip()
            if d == "[DONE]": continue
            try: j = json.loads(d)
            except Exception: continue
            usage = j.get("usage") or usage; timings = j.get("timings") or timings
            ch = j.get("choices") or []
            if ch and ch[0].get("finish_reason"): finish = ch[0]["finish_reason"]
            delta = ch[0].get("delta", {}) if ch else {}
            for tc in delta.get("tool_calls") or []:      # the brain called a tool instead of answering
                fn = tc.get("function") or {}; calls.append((fn.get("name") or "") + (fn.get("arguments") or ""))
            piece = delta.get("content") or delta.get("reasoning_content")
            if piece:
                now = time.perf_counter(); first = first or now; content += piece; stamps.append(now)
    t = timings or {}
    return {"prompt_tokens": (usage or {}).get("prompt_tokens") or t.get("prompt_n"),
            "completion_tokens": (usage or {}).get("completion_tokens") or t.get("predicted_n"),
            "ttft_s": (first - t0) if first else None, "read_tps": t.get("prompt_per_second"),
            "write_tps": t.get("predicted_per_second"), "finish": finish, "content": content, "stamps": stamps,
            "tool_call": "".join(calls)[:400] or None}

def ask_tool(body, nd, mode):
    ids = ", ".join(x["ticket"] for x in nd)
    ask = (f"Search the service logs for AUDIT records about tickets {ids}. For each ticket, tell me its owner and refund code. "
           "Answer only with a JSON list of objects with keys ticket, owner, code.")
    sysm = {"role": "system", "content": "You are a careful coding agent. Use tool results to answer."}
    if mode == "tool":
        msgs = [sysm, {"role": "user", "content": ask},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function",
                 "function": {"name": "search_logs", "arguments": json.dumps({"query": "AUDIT"})}}]},
                {"role": "tool", "tool_call_id": "call_1", "content": body}]
        return chat(msgs, 400, TOOLS)
    msgs = [sysm, {"role": "user", "content": ask + "\n\nResult of search_logs(query=\"AUDIT\"):\n" + body}]
    return chat(msgs, 400)

def facts(text, nd):
    n = 0
    for x in nd:
        n += x["owner"] in text
        n += x["code"] in text
    return n

def repeats(text):
    """share of 8-word runs in each quarter already seen earlier in the reply (0 = none, 1 = all)."""
    w = re.findall(r"\S+", text)
    if len(w) < 40: return []
    seen = set(); q = []; L = len(w); cut = [L * i // 4 for i in range(5)]
    for a, b in zip(cut, cut[1:]):
        rep = tot = 0
        for i in range(a, min(b, L - 7)):
            g = tuple(w[i:i + 8]); tot += 1; rep += g in seen; seen.add(g)
        q.append(round(rep / tot, 3) if tot else None)
    return q

def quarters_tps(stamps):
    if len(stamps) < 40: return []
    L = len(stamps); cut = [L * i // 4 for i in range(5)]
    return [round((b - a) / (stamps[b - 1] - stamps[a]), 1) if stamps[b - 1] > stamps[a] else None for a, b in zip(cut, cut[1:])]

res = {"label": label, "props": {}, "guppi": None, "tool": [], "reply": [], "forced": None, "ok_rule": {
    "facts": OK_FACTS, "ttft_s": OK_TTFT, "write_tps": OK_TPS, "repeat": OK_REPEAT}}
try:
    p = get("/props"); res["props"] = {"n_ctx": p.get("default_generation_settings", {}).get("n_ctx"),
                                       "model": p.get("model_path"), "total_slots": p.get("total_slots")}
except Exception as e:
    res["props"] = {"error": str(e)}
try: res["guppi"] = post("/context", {"guppi": True}, 60)
except Exception as e: res["guppi"] = {"error": str(e)}
n_ctx = res["props"].get("n_ctx") or 0
save = lambda: json.dump(res, open(out, "w"), indent=1)
save()
print(f"{label}: chat size from GUPPI {n_ctx}", flush=True)

mode = "tool"
for i, T in enumerate(SIZES):
    if n_ctx and T + 1500 > n_ctx:
        res["tool"].append({"size": T, "skipped": f"over the chat size GUPPI gave ({n_ctx})"}); save()
        print(f"{label} tool {T}: skipped (chat size {n_ctx})", flush=True); continue
    nd = needles(1000 + i); body = tool_body(T, nd, 1000 + i)
    try:
        x = ask_tool(body, nd, mode)
    except Exception as e:
        if mode == "tool" and i == 0:
            mode = "inline"; print(f"tool role refused ({e}); tool result goes in the user message", flush=True)
            x = ask_tool(body, nd, mode)
        else:
            res["tool"].append({"size": T, "error": str(e)}); save(); print(f"{label} tool {T}: error {e}", flush=True); continue
    x.pop("stamps"); x["size"] = T; x["mode"] = mode; x["facts"] = facts(x["content"], nd); x["card_mib"] = card_mib()
    x["ok"] = bool(x["facts"] >= OK_FACTS and (x["ttft_s"] or 1e9) <= OK_TTFT and (x["write_tps"] or 0) >= OK_TPS)
    res["tool"].append(x); save()
    print(f"{label} tool {T}: pt={x['prompt_tokens']} facts={x['facts']}/10 {'CALLED THE TOOL AGAIN ' if x['tool_call'] else ''} read={x['read_tps']} ttft={x['ttft_s']} "
          f"write={x['write_tps']} card={x['card_mib']} ok={x['ok']}", flush=True)

LONG = ("Write a complete, working Python module for a small in-memory SQL database: a tokenizer, a parser for CREATE TABLE, "
        "INSERT, SELECT with WHERE, ORDER BY, GROUP BY and JOIN, UPDATE and DELETE, an executor, indexes, transactions with "
        "rollback, and a full unittest suite. Write all of the code in one file with docstrings and comments. Do not leave "
        "anything out and do not summarize; write every function in full.")
for R in REPLIES:
    try:
        x = chat([{"role": "user", "content": LONG}], R)
    except Exception as e:
        res["reply"].append({"max": R, "error": str(e)}); save(); continue
    st = x.pop("stamps"); x["quarter_tps"] = quarters_tps(st); x["repeat_by_quarter"] = repeats(x["content"]); x["max"] = R
    x["content_tail"] = x["content"][-600:]; x["content"] = x["content"][:600]
    res["reply"].append(x); save()
    print(f"{label} reply max {R}: wrote {x['completion_tokens']} finish={x['finish']} write={x['write_tps']} "
          f"quarters={x['quarter_tps']} repeats={x['repeat_by_quarter']}", flush=True)
    if x["finish"] == "stop": break      # the brain ends on its own before this length; longer asks give the same
if REPLIES:
    R = max(REPLIES)
    try:
        x = chat([{"role": "user", "content": LONG}], R, ignore_eos=True)
        st = x.pop("stamps"); x["quarter_tps"] = quarters_tps(st); x["repeat_by_quarter"] = repeats(x["content"]); x["max"] = R
        x["content_tail"] = x["content"][-600:]; x["content"] = x["content"][:600]; x["card_mib"] = card_mib()
        res["forced"] = x
        print(f"{label} forced {R}: wrote {x['completion_tokens']} write={x['write_tps']} quarters={x['quarter_tps']} "
              f"repeats={x['repeat_by_quarter']}", flush=True)
    except Exception as e:
        res["forced"] = {"max": R, "error": str(e)}
    save()

# ---- the table
L = [f"Tool results and replies ({label}), GUPPI on, Turbo off: chat size {n_ctx}, tool result passed as '{mode}'",
     f"ok = facts >= {OK_FACTS}/10, first word <= {OK_TTFT:.0f} s, write >= {OK_TPS:.0f} tok/s",
     "  tool tokens  prompt  facts  read t/s  1st word s  write t/s  card MiB  ok"]
best = None
for x in res["tool"]:
    if "skipped" in x or "error" in x:
        L.append(f"  {x['size']:>11}  {x.get('skipped') or 'error: ' + x['error'][:80]}"); continue
    f = lambda v, p=1: f"{v:.{p}f}" if isinstance(v, (int, float)) else "-"
    L.append(f"  {x['size']:>11}  {x['prompt_tokens'] or '-':>6}  {x['facts']:>3}/10  {f(x['read_tps'], 0):>8}  {f(x['ttft_s']):>10}  "
             f"{f(x['write_tps']):>9}  {x['card_mib'] or '-':>8}  {'yes' if x['ok'] else 'NO'}"
             + ("  (called the tool again instead of answering)" if x.get("tool_call") else ""))
    if x["ok"] and (best is None or x["size"] > best): best = x["size"]
L.append(f"  largest tool result handled well: {best if best else 'none'} tokens")
L.append("  reply max  wrote  stop    write t/s  t/s by quarter          repeats by quarter")
for x in res["reply"]:
    if "error" in x: L.append(f"  {x['max']:>9}  error {x['error'][:80]}"); continue
    L.append(f"  {x['max']:>9}  {x['completion_tokens'] or '-':>5}  {x['finish'] or '-':6}  {x['write_tps'] or 0:>9.1f}  "
             f"{str(x['quarter_tps']):22}  {x['repeat_by_quarter']}")
fz = res.get("forced") or {}
if fz and "error" not in fz:
    rq = [v for v in fz.get("repeat_by_quarter") or [] if v is not None]
    okr = bool(rq) and max(rq) <= OK_REPEAT and (fz.get("write_tps") or 0) >= OK_TPS
    L.append(f"  forced {fz['max']}: wrote {fz['completion_tokens']}, write {fz.get('write_tps') or 0:.1f} tok/s, by quarter "
             f"{fz['quarter_tps']}, repeats {fz['repeat_by_quarter']} -> {'ok' if okr else 'NOT ok'} (repeats <= {OK_REPEAT})")
    res["forced_ok"] = okr
res["best_tool"] = best
save()
txt = "\n".join(L); open(os.path.join(os.path.dirname(out) or ".", "tl-summary.txt"), "w").write(txt + "\n"); print(txt)
print("DONE", label)
