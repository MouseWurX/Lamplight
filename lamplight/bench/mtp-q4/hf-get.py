# Downloads every part of one quant of a GGUF repo on Hugging Face. usage: hf-get.py <repo or ""> <quant> <dest dir>
# An empty repo searches for Qwen4-35B-A3B GGUF repos (unsloth first). Prints the first part's path last.
import json, os, sys, urllib.request
repo, quant, dest = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(dest, exist_ok=True)
def get(u): return json.load(urllib.request.urlopen(u, timeout=60))
cands = [repo] if repo else [m["id"] for m in get("https://huggingface.co/api/models?search=Qwen4-35B-A3B-GGUF&limit=50")]
cands.sort(key=lambda r: (not r.lower().startswith("unsloth/"), r))
for r in cands:
    files = [s["rfilename"] for s in get(f"https://huggingface.co/api/models/{r}").get("siblings", [])]
    parts = sorted(f for f in files if f.endswith(".gguf") and quant.lower() in f.lower() and "mmproj" not in f.lower())
    if parts:
        break
else:
    sys.exit(f"no {quant} files in {cands}")
print("repo", r, "parts", parts, flush=True)
for f in parts:
    out = os.path.join(dest, os.path.basename(f))
    if not os.path.exists(out):
        os.system(f"curl -fL --retry 4 -s -o '{out}.part' 'https://huggingface.co/{r}/resolve/main/{f}' && mv '{out}.part' '{out}'")
print(os.path.join(dest, os.path.basename(parts[0])))
