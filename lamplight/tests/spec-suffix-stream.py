# Lamplight 0153: python3 spec-suffix-stream.py <out.bin> "<glob of Bob held-out runs.jsonl>"
# Turns Bob's held-out job transcripts (runs.jsonl) into a token stream for the suffix-guess simulator.
# Tokens: words, single punctuation marks and whitespace runs, mapped to ids (a stand-in for a real tokenizer).
import json, re, struct, sys, glob
TOK = re.compile(r"\w+|[^\w\s]|\s+")
ids = {}
def toks(s):
    return [ids.setdefault(t, len(ids)) for t in TOK.findall(s or "")]
out = open(sys.argv[1], "wb")
files = sorted(glob.glob(sys.argv[2], recursive=True))
nrun = ngen = nctx = 0
def emit(kind, t):
    global ngen, nctx
    if not t: return
    out.write(struct.pack("<ii", kind, len(t))); out.write(struct.pack("<%di" % len(t), *t))
    if kind == 1: ngen += len(t)
    elif kind == 0: nctx += len(t)
for f in files:
    for line in open(f, encoding="utf-8"):
        try: r = json.loads(line)
        except Exception: continue
        out.write(struct.pack("<ii", 2, 0)); nrun += 1  # a new chat
        emit(0, toks("<|user|>\n" + (r.get("text") or "") + "\n<|assistant|>\n"))
        for s in r.get("steps") or []:
            gen = ""
            if s.get("thinking"): gen += "<think>\n" + s["thinking"] + "\n</think>\n"
            gen += s.get("content") or ""
            calls = s.get("calls") or []
            for c in calls:
                gen += "\n<tool_call>\n" + json.dumps({"name": c.get("name"), "arguments": c.get("args")}, ensure_ascii=False) + "\n</tool_call>"
            emit(1, toks(gen))
            ctx = ""
            for c in calls:
                ctx += "\n<|tool|>\n" + str(c.get("result") or "") + "\n<|assistant|>\n"
            emit(0, toks(ctx))
print(f"files {len(files)} chats {nrun} written tokens {ngen} read tokens {nctx}", file=sys.stderr)
