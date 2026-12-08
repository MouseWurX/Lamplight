# Prints a download URL for a Qwen3.8-27B DFlash2 draft GGUF, or nothing.
# Looks in the model repo first (any folder), then searches Hugging Face.
import json, sys, urllib.request
def get(u):
    try:
        with urllib.request.urlopen(u, timeout=30) as r: return json.load(r)
    except Exception as e:
        print("find-dflash: %s: %s" % (u, e), file=sys.stderr); return None
def pick(repo):
    t = get("https://huggingface.co/api/models/%s/tree/main?recursive=true" % repo) or []
    files = [f["path"] for f in t if f.get("type") == "file" and f["path"].endswith(".gguf") and "dflash" in f["path"].lower()]
    for pref in ("q4_k_m", "q8_0", "q4", "q6", "q5", ""):
        for p in files:
            if pref in p.lower(): return "https://huggingface.co/%s/resolve/main/%s" % (repo, p)
    return None
u = pick("unsloth/Qwen3.8-27B-GGUF")
if not u:
    for m in get("https://huggingface.co/api/models?search=Qwen3.8-27B-DFlash2&limit=20") or []:
        u = pick(m["id"])
        if u: break
if u: print(u)
