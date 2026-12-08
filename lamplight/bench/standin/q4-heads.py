#!/usr/bin/env python3
# Lamplight stand-in: fetch the old and the new Qwen 4 35B-A3B MTP heads from Qwen's own HF repo (BF16 safetensors),
# check that nothing but the MTP head changed between the two uploads, and lay out one small HF folder per upload
# (config, tokenizer, and only the tensors an MTP-only GGUF needs) for convert_hf_to_gguf.py --mtp.
# Usage: q4-heads.py <work dir> <check file>. Env: Q4H_REPO (Qwen/Qwen4-35B-A3B), Q4H_NEW / Q4H_OLD (full commit ids;
# default: the newest commit whose title starts "Update MTP weights", and the commit before the oldest such one).
# Never stores a whole shard: each needed shard is streamed once, every tensor hashed, only the kept tensors written.
import hashlib, json, os, struct, subprocess, sys, urllib.request

work, check_path = sys.argv[1], sys.argv[2]
REPO = os.environ.get("Q4H_REPO", "Qwen/Qwen4-35B-A3B")
API = f"https://huggingface.co/api/models/{REPO}"
check = open(check_path, "w")
def say(*a):
    print(*a, flush=True); print(*a, file=check, flush=True)
def get_json(url):
    return json.load(urllib.request.urlopen(url, timeout=120))
def resolve(rev, path):
    return f"https://huggingface.co/{REPO}/resolve/{rev}/{path}"

# 1. which two uploads
commits = get_json(f"{API}/commits/main")
# newest first: new = the newest MTP update, old = the upload just before the FIRST one (Qwen pushed the update twice)
ups = [i for i, c in enumerate(commits) if c.get("title", "").startswith("Update MTP weights")]
new = os.environ.get("Q4H_NEW") or commits[ups[0]]["id"]
old = os.environ.get("Q4H_OLD") or commits[ups[-1] + 1]["id"]
title = lambda cid: next((f"{c.get('title')} ({c.get('date')})" for c in commits if c["id"] == cid), "?")
say(f"repo {REPO}\nnew heads: {new[:12]} {title(new)}\nold heads: {old[:12]} {title(old)}")

# 2. files that changed (LFS ids), from the repo listing of each upload
def tree(rev):
    out = {}
    for e in get_json(f"{API}/tree/{rev}?recursive=true&expand=false"):
        if e.get("type") == "file":
            out[e["path"]] = (e.get("lfs") or {}).get("oid") or e.get("oid")
    return out
t_old, t_new = tree(old), tree(new)
changed = sorted(p for p in set(t_old) | set(t_new) if t_old.get(p) != t_new.get(p))
say(f"files changed between the uploads: {len(changed)}: {', '.join(changed)}")

# 3. tensor maps
idx_old = get_json(resolve(old, "model.safetensors.index.json"))["weight_map"]
idx_new = get_json(resolve(new, "model.safetensors.index.json"))["weight_map"]
if set(idx_old) != set(idx_new):
    say(f"tensor NAMES differ: only old {sorted(set(idx_old) - set(idx_new))[:20]}, only new {sorted(set(idx_new) - set(idx_old))[:20]}")
is_mtp = lambda n: n.startswith("mtp.") or ".mtp." in n
SHARED = ("embed_tokens.weight", "lm_head.weight")       # the MTP-only file carries the word table in and out
keep = lambda n: is_mtp(n) or n.endswith(SHARED) and ".layers." not in n and "visual" not in n
mtp_names = sorted(n for n in idx_new if is_mtp(n))
say(f"MTP tensors: {len(mtp_names)} (shards {sorted({idx_new[n] for n in mtp_names})})")

# 4. stream the shards that hold kept tensors or changed, per upload: hash every tensor, keep what the head needs
def stream(rev, shard, keep_dir):
    url = resolve(rev, shard)
    head8 = subprocess.run(["curl", "-fsL", "--retry", "4", "-r", "0-7", url], capture_output=True, check=True).stdout
    n = struct.unpack("<Q", head8)[0]
    hdr = json.loads(subprocess.run(["curl", "-fsL", "--retry", "4", "-r", f"8-{7 + n}", url], capture_output=True, check=True).stdout)
    hdr.pop("__metadata__", None)
    order = sorted(hdr.items(), key=lambda kv: kv[1]["data_offsets"][0])
    hashes, kept = {}, {}
    p = subprocess.Popen(["curl", "-fsL", "--retry", "4", "-r", f"{8 + n}-", url], stdout=subprocess.PIPE, bufsize=1 << 24)
    pos = 0
    data_path = os.path.join(keep_dir, f".{shard}.data")
    with open(data_path, "wb") as data:
        for name, info in order:
            a, b = info["data_offsets"]
            if a > pos: p.stdout.read(a - pos)
            h = hashlib.sha256(); left = b - a; want = keep(name)
            start = data.tell()
            while left:
                chunk = p.stdout.read(min(left, 1 << 24))
                if not chunk: raise SystemExit(f"short read in {shard} at {name}")
                h.update(chunk); left -= len(chunk)
                if want: data.write(chunk)
            pos = b; hashes[name] = h.hexdigest()
            if want: kept[name] = {"dtype": info["dtype"], "shape": info["shape"], "data_offsets": [start, data.tell()]}
    p.stdout.close(); p.wait()
    return hashes, kept, data_path

def fetch(rev, tag):
    d = os.path.join(work, tag); os.makedirs(d, exist_ok=True)
    wm = idx_new if tag == "new" else idx_old
    shards = sorted({wm[n] for n in wm if keep(n)} | {s for s in changed if s.endswith(".safetensors")})
    hashes, kept, parts = {}, {}, []
    for s in shards:
        say(f"{tag}: streaming {s}")
        h, k, dp = stream(rev, s, d); hashes.update(h); parts.append((k, dp))
    # one safetensors file of the kept tensors
    hdr, off = {}, 0
    for k, _ in parts:
        for name, info in k.items():
            a, b = info["data_offsets"]; hdr[name] = {"dtype": info["dtype"], "shape": info["shape"], "data_offsets": [off + a, off + b]}
        off += max([v["data_offsets"][1] for v in k.values()] or [0])
    hb = json.dumps(hdr).encode(); hb += b" " * (-len(hb) % 8)
    with open(os.path.join(d, "model-mtp.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(hb))); f.write(hb)
        for k, dp in parts:
            with open(dp, "rb") as src:
                while chunk := src.read(1 << 24): f.write(chunk)
            os.remove(dp)
    json.dump({"metadata": {}, "weight_map": {n: "model-mtp.safetensors" for n in hdr}}, open(os.path.join(d, "model.safetensors.index.json"), "w"))
    # config, tokenizer and the rest of the small files
    for path in (t_new if tag == "new" else t_old):
        if path.endswith((".safetensors", ".index.json")) or path.startswith("."): continue
        dst = os.path.join(d, path); os.makedirs(os.path.dirname(dst) or d, exist_ok=True)
        subprocess.run(["curl", "-fsL", "--retry", "4", "-o", dst, resolve(rev, path)], check=True)
    say(f"{tag}: {len(hdr)} tensors kept, {off / 2**30:.2f} GiB")
    return hashes

h_new = fetch(new, "new"); h_old = fetch(old, "old")
both = set(h_new) & set(h_old)
diff = sorted(n for n in both if h_new[n] != h_old[n])
diff_main = [n for n in diff if not is_mtp(n)]
say(f"tensors hashed in both uploads: {len(both)}; changed: {len(diff)} (MTP {len(diff) - len(diff_main)}, main {len(diff_main)})")
untouched = sorted(p for p in t_new if p.endswith(".safetensors") and p not in changed)
say(f"weight files with the same LFS id in both uploads (main unchanged there): {len(untouched)}")
if diff_main:
    say("MAIN CHANGED: " + ", ".join(diff_main[:30]))
else:
    say("main model unchanged: every non-MTP tensor in the changed files has the same bytes")
same_mtp = [n for n in mtp_names if n in both and h_new[n] == h_old[n]]
if same_mtp: say(f"MTP tensors with the same bytes in both: {len(same_mtp)} ({', '.join(same_mtp[:10])})")
