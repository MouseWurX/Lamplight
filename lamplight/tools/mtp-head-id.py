#!/usr/bin/env python3
# Lamplight: which MTP head does a GGUF carry? Hashes the head's F32 norm tensors, which every quant keeps as F32 with
# the same bytes (bf16 -> f32 is exact), so one fingerprint covers BF16, Q8_0, UD-Q4_K_XL ... from any converter.
# Usage: mtp-head-id.py <file.gguf | first part of a split>      (local; reads only the header and a few KB)
#        mtp-head-id.py --hf <repo>@<revision>:<part1.gguf>,<part2.gguf> ...   (range reads from HF, to make the table)
# Prints one line per file: the head's name from KNOWN, or "unknown" with the fingerprint, or "no MTP head".
# Exit code: 0 known, 1 unknown, 2 no MTP head.
import glob, hashlib, json, os, re, struct, sys, urllib.request

# fingerprint = sha256 over the names and bytes of the F32 tensors in PROBE that the file has, first 16 hex digits
PROBE = ("nextn.enorm.weight", "nextn.hnorm.weight", "attn_q_norm.weight", "attn_k_norm.weight")
KNOWN = {
    # Qwen/Qwen4-35B-A3B, from .github/workflows/mtp-head-id.yml (Dec 8): the same in UD-Q4_K_XL, Q8_0 and every MTP/ file
    "c0bc38e9c8a1289b": "qwen4-35b-a3b original MTP head (before Dec 7; Unsloth rev 85a5118)",
    "80aa6346046b3bbc": "qwen4-35b-a3b MTP head of Qwen's Dec 7 update (Unsloth from Dec 7, rev 252c8a4)",
}

class Src:
    def __init__(self, where): self.where = where
    def read(self, off, n):
        if self.where.startswith("https://"):
            req = urllib.request.Request(self.where, headers={"Range": f"bytes={off}-{off + n - 1}"})
            return urllib.request.urlopen(req, timeout=120).read()
        with open(self.where, "rb") as f:
            f.seek(off); return f.read(n)

def tensors(src):
    """GGUF tensor infos -> {name: (type, n_elems, absolute offset)}; reads the header in 8 MiB steps."""
    buf = bytearray(); pos = 0
    def need(n):
        while len(buf) < pos + n:
            chunk = src.read(len(buf), max(8 << 20, pos + n - len(buf)))
            if not chunk: raise EOFError("short GGUF header")
            buf.extend(chunk)
    def take(fmt):
        nonlocal pos; n = struct.calcsize(fmt); need(n); v = struct.unpack_from("<" + fmt, buf, pos); pos += n
        return v[0] if len(v) == 1 else v
    def string():
        nonlocal pos; n = take("Q"); need(n); s = bytes(buf[pos:pos + n]).decode("utf-8", "replace"); pos += n; return s
    SC = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    def value(t):
        nonlocal pos
        if t == 8: return string()
        if t == 9:
            et, n = take("I"), take("Q")
            if et in SC:   # skip big arrays without unpacking them
                sz = struct.calcsize(SC[et]) * n; need(sz); pos += sz; return None
            return [value(et) for _ in range(n)]
        return take(SC[t])
    if bytes(src.read(0, 4)) != b"GGUF": raise ValueError("not a GGUF file")
    pos = 4; take("I"); nt, nkv = take("Q"), take("Q")
    align = 32
    for _ in range(nkv):
        k = string(); v = value(take("I"))
        if k == "general.alignment": align = v
    info = {}
    for _ in range(nt):
        name = string(); nd = take("I"); dims = [take("Q") for _ in range(nd)]; typ = take("I"); off = take("Q")
        n = 1
        for d in dims: n *= d
        info[name] = (typ, n, off)
    data = (pos + align - 1) // align * align
    return {k: (t, n, data + o) for k, (t, n, o) in info.items()}

def parts_of(first):
    if first.startswith("https://"): return [first]
    m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", first)
    return sorted(glob.glob(first[:m.start()] + "-*-of-" + m.group(2) + ".gguf")) if m else [first]

def fingerprint(parts):
    h = hashlib.sha256(); got = []
    for p in parts:
        src = Src(p); ts = tensors(src)
        heads = sorted({int(m.group(1)) for k in ts if (m := re.match(r"blk\.(\d+)\.nextn\.", k))})
        for il in heads:
            for suf in PROBE:
                k = f"blk.{il}.{suf}"
                if k in ts and ts[k][0] == 0:   # F32 only
                    _, n, off = ts[k]; b = src.read(off, 4 * n); h.update(k.encode()); h.update(b); got.append(k)
    return (h.hexdigest()[:16], got) if got else (None, got)

def hf_url(spec):
    repo, rest = spec.split("@", 1); rev, path = rest.split(":", 1)
    return f"https://huggingface.co/{repo}/resolve/{rev}/{path}"

def main(argv):
    if argv[:1] == ["--hf"]:
        # <repo>@<rev>:<part1>,<part2>,... : every part of one split file
        items = []
        for s in argv[1:]:
            head, paths = s.rsplit(":", 1)
            items.append((s, [hf_url(f"{head}:{p}") for p in paths.split(",")]))
    else:
        items = [(p, parts_of(p)) for p in argv]
    if not items: print(__doc__ or "usage: mtp-head-id.py <file.gguf>"); return 2
    rc = 0
    for label, parts in items:
        fp, got = fingerprint(parts)
        if fp is None: print(f"{label}: no MTP head (no F32 nextn norms found)"); rc = max(rc, 2); continue
        name = KNOWN.get(fp)
        print(f"{label}: {name or 'unknown'} (fingerprint {fp}, from {len(got)} tensors: {', '.join(got)})")
        if not name: rc = max(rc, 1)
    return rc

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
