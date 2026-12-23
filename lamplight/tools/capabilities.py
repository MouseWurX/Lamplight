#!/usr/bin/env python3
"""Write lamplight/CAPABILITIES.md: every Lamplight patch on top of llama.cpp, one row each.

Run from the repo root:  python3 -I lamplight/tools/capabilities.py [--release TAG] [--guppi-ref REF]

Sources: lamplight/PATCHES.md (what each patch does, its keys and default), ENGINE-MAP.md headings (the
plain-words title), git (which patches are in the release tag and on this branch), the GUPPI branch's
source (which keys GUPPI sets), and the open pull requests list (lamplight/ci/open-prs.txt, optional).
The "tested" column is read from each patch note's own words, so it is a pointer, not a verdict.
"""
import argparse, re, subprocess, sys, collections

ap = argparse.ArgumentParser()
ap.add_argument("--release", default="lamplight-50b12359")
ap.add_argument("--base", default="origin/upstream-b12359")
ap.add_argument("--guppi-ref", default="")
ap.add_argument("--open-prs", default="")
ap.add_argument("--out", default="lamplight/CAPABILITIES.md")
a = ap.parse_args()

def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True).stdout

def nums_in_subjects(rev):
    s = set()
    for line in git("log", "--format=%s", f"{a.base}..{rev}").splitlines():
        m = re.match(r"Lamplight (\d{4})(?:-(\d{4}))?", line)
        if not m or line.startswith("Revert"):
            continue
        lo = int(m.group(1)); hi = int(m.group(2) or lo)
        s.update(f"{n:04d}" for n in range(lo, hi + 1))
    return s

# The first commit carries 0001-0071 squashed (moved over from Bob's repo).
SQUASHED = {f"{n:04d}" for n in range(1, 72)}
rel = nums_in_subjects(a.release) | SQUASHED
nxt = nums_in_subjects("HEAD") | SQUASHED

patches_md = open("lamplight/PATCHES.md", encoding="utf-8").read()
rel_patches_md = git("show", f"{a.release}:lamplight/PATCHES.md")
emap = open("lamplight/ENGINE-MAP.md", encoding="utf-8").read()

entries = collections.OrderedDict()
def take(text, only_missing=False):
    for line in text.splitlines():
        m = re.match(r"- `(\d{4})-([a-z0-9_.-]+?)(?:\.patch)?`(.*)", line)
        if not m:
            continue
        n = m.group(1)
        if n in entries:
            continue
        entries[n] = {"num": n, "name": m.group(2), "text": m.group(3)}
take(patches_md)
take(rel_patches_md)  # patches only in the release (missing from this branch's notes)

titles = {}
for m in re.finditer(r"^###+ (\d{4})-([a-z0-9_.-]+): (.+)$", emap, re.M):
    titles.setdefault(m.group(1), m.group(3).strip())

guppi_keys = set()
if a.guppi_ref:
    diff = git("diff", f"HEAD...{a.guppi_ref}", "--", "tools/server/", "src/", "common/", "llama.cpp/tools/server/", "llama.cpp/src/", "llama.cpp/common/")  # 0452: both layouts
    for l in diff.splitlines():
        if l.startswith("+"):
            guppi_keys.update(re.findall(r"\b((?:LLAMA|GGML|LAMPLIGHT)_[A-Z0-9_]+)\b", l))
    guppi_keys = {k for k in guppi_keys if "GUPPI" not in k and not re.search(r"_TYPE_|LOG|ABORT|STATE_SEQ", k)}

KEY_RE = re.compile(r'\b((?:LLAMA|GGML|LAMPLIGHT)_(?!TYPE_|OP_|LOG_|TENSOR_FLAG)[A-Z0-9_]*[A-Z0-9])(=(?:"[^"]*"|[^`\s,;)"]+))?')
FLAG_RE = re.compile(r"`(--[a-z][a-z0-9-]+)")
ROUTE_RE = re.compile(r"`((?:GET|POST) /[a-z0-9/_-]+)`")

def keys_of(t):
    out = []
    for m in KEY_RE.finditer(t):
        k = m.group(1) + (m.group(2) or "")
        if k.endswith("_"):
            continue
        if k not in out:
            out.append(k)
    for m in FLAG_RE.finditer(t):
        if m.group(1) not in out:
            out.append(m.group(1))
    for m in ROUTE_RE.finditer(t):
        if m.group(1) not in out:
            out.append(m.group(1))
    return out

# Hand overrides where the note doesn't say its default in its first lines (checked by reading the note).
DEFAULT_FIX = {
    **{n: "on" for n in "0004 0011 0012 0014 0047 0100 0102 0103 0104 0126 0127 0203 0204 0212 0213 0221".split()},
    **{n: "follows its parent patch's key" for n in "0044 0045 0051 0052 0055 0056 0058 0063 0110".split()},
    "0002": "on request (route, request field or flag)", "0021": "on request (route, request field or flag)",
    "0171": "on request (route, request field or flag)", "0201": "on request (route, request field or flag)",
    "0006": "off (needs a SCUT key)", "0256": "on", "0025": "off (its key turns it on)", "0260": "off (only 0262's key uses it)",
}

def default_of(t, family=False):
    head = t[:400].lower()
    if "turbo only" in head or "lossy, so turbo" in head or "(lossy" in head and "turbo" in head:
        return "off (Turbo only)"
    if "lab only" in head:
        return "off (lab only)"
    if re.search(r"no (engine change|new feature)", head):
        return "no engine change"
    if re.search(r"\boff unless|\boff by default|\(off\b|: off\b|off \(", head):
        return "off"
    if re.search(r"always on|on by default|: on\b|: on,|^: on|\bon \(", head):
        return "on"
    if "turns 0" in head and "on by default" in t.lower()[:600]:
        return "on"
    if re.search(r"`(get|post) /|\"[a-z_]+\": (true|n|k|\d)|a request(\'s)? (can|with)|`--[a-z]", head):
        return "on request (route, request field or flag)"
    if KEY_RE.search(t[:220]):
        return "off (its key turns it on)"
    if family:
        return "on for that brain's files"
    return "?"

CARD = re.compile(r"5090|5070 ti|5080|4090|3060|l40s|h200|a100|rtx pro|test pc|the pc\b|on the pc|npc|stand-in|rented|handheld|real card|card test|on a card:|legion", re.I)
UNTESTED = re.compile(r"untested|not measured|unproven|speed not measured|compiles here|not run whole|not yet on a card|needs a (graphics )?card to", re.I)
TESTS = re.compile(r"tests?/|\.py\b|lavapipe|processor|checked here|\btest\b", re.I)

# Card results recorded after the patch note was written (project records, Dec 7-8 2026 runs).
CARD_LATER = {
    "0109": "card WIN: +15% write, +62% read (Qwen 4 35B, 5090 held to 16 GB, same words)",
    "0057": "card WIN: +10% write, +33% read (Qwen 4 35B, 5090 held to 16 GB, same words)",
    "0191": "card: maybe a small gain (35B sweep), not proven",
    "0197": "card: no gain (27B sweep)",
    "0133": "card: no gain (27B sweep)",
    "0026": "card: no gain on the 27B (GUPPI still turns it on)",
    "0283": "card: merges fire, no gain (parked)",
}

def tested_of(t):
    c, u = bool(CARD.search(t)), bool(UNTESTED.search(t))
    if c and u:
        return "card (partly; note says some is unmeasured)"
    if c:
        return "card"
    if u:
        return "not on a card yet"
    if TESTS.search(t):
        return "tests only (no card noted)"
    return "? (note says nothing)"

def backend_of(name, t):
    if re.search(r"cuda|flyx|mmq|nvfp4", name):
        return "CUDA"
    if re.search(r"vulkan|vk-", name):
        return "Vulkan"
    if re.search(r"rpc|scut", name):
        return "card sharing"
    return "all"

def source_of(t):
    s = []
    ups = re.findall(r"(?:llama\.cpp\s*)?\[?#(\d{5})", t)
    if re.search(r"upstream", t, re.I) or ups:
        s.append("upstream" + (" #" + ", #".join(dict.fromkeys(ups[:3])) if ups else ""))
    for name in ["FLYX", "Avalon", "ik_llama", "PrismML", "Strata", "exllamav3", "Nari", "Forge", "SJ-KVaRN"]:
        if name.lower() in t.lower():
            s.append(name)
    return ", ".join(s) or "Lamplight"

AREAS = [
    ("Card sharing (RPC, SCUT)", r"rpc|scut"),
    ("Lab: look inside and steer", r"expert-trace|expert-mask|^dials|expert-mass|experts-per-word|cvec|act-dump|prompt-odds|split-timing|overlap-log|trace"),
    ("Brain families and file types", r"raon|inkling|dory|qwen4|qwen-|ergo|ptq1|nariq|trellis|ple-|output-bands|loop|yarn|eagle4|dspine|mrope-text|glm|gemma|iq2|quantize|convert|tokenizer|jinja"),
    ("Guessing ahead (MTP, drafts, n-gram, trees)", r"spec|mtp|draft|dflash|eagle|tree|lookup|ngram|sign-head|gdn-replay|rounds"),
    ("Expert cache and expert memory (MoE)", r"moe|expert|warm|lend|cache-read-layout|doorbell|standins|register|pinned"),
    ("Chat memory (KV cache) and context", r"kv|context|sink|ckpt|rs-in-place|q3|q2|kq-mask|strata"),
    ("Server and API", r"server|tool|grammar|responses|fold-system|reasoning|httplib|session|queue|supersede|documents|health|load-progress|prompt-cache|cache-disk|named|bpe|no-data-out|live-guard|guppi"),
    ("Kernels and backends (CUDA, Vulkan, CPU)", r"cuda|vulkan|vk-|flyx|mmq|fa-|alloc|sched|fuse|mixed-dot|async|upstream"),
    ("Loading, RAM and power", r"load|ram|reserve|power|page|mmap|table-window"),
    ("Tools, maps and test kits", r"bench|map|readme|tidy|audit|msvc|remove|standin|delete"),
]
AREA_FIX = {
    "0320": "Tools, maps and test kits", "0321": "Tools, maps and test kits", "0323": "Tools, maps and test kits", "0357": "Tools, maps and test kits",
    "0028": "Chat memory (KV cache) and context",
    "0181": "Server and API", "0184": "Server and API", "0220": "Server and API", "0296": "Server and API",
    "0217": "Tools, maps and test kits", "0218": "Tools, maps and test kits",
    "0141": "Loading, RAM and power",
    "0263": "Guessing ahead (MTP, drafts, n-gram, trees)", "0265": "Guessing ahead (MTP, drafts, n-gram, trees)",
    "0136": "Brain families and file types", "0137": "Brain families and file types",
}
def area_of(e):
    if e["num"] in AREA_FIX:
        return AREA_FIX[e["num"]]
    key = e["name"]
    for label, rx in AREAS:
        if re.search(rx, key):
            return label
    return "Other"

def short(t, n=170):
    t = re.sub(r"\s+", " ", t).strip()
    return t if len(t) <= n else t[: n - 1].rsplit(" ", 1)[0] + "..."

def cell(s):
    return s.replace("|", "\\|")

REMOVED = {}
for m in re.finditer(r"^\| (\d{4}) ([a-z0-9-]+) \| (.*?) \| (.*?) \| (\w+) \|$", patches_md, re.M):
    REMOVED[m.group(1)] = (m.group(2), m.group(3), m.group(4), m.group(5))

rows = []
for n, e in sorted(entries.items()):
    if n in REMOVED:
        continue
    t = e["text"].lstrip(": ")
    what = titles.get(n) or short(re.sub(r"`", "", t), 140)
    ks = keys_of(t)
    gs = [k for k in ks if k.split("=")[0] in guppi_keys]
    where = ("in 50" if n in rel else "") + (" + next" if n in nxt and n in rel else ("next only" if n in nxt else ""))
    if n in rel and n not in nxt:
        where = "in 50, MISSING on lamplight"
    if n not in rel and n not in nxt:
        where = "not in a commit (notes only)"
    rows.append({
        "n": n, "name": e["name"], "area": area_of(e), "what": what,
        "keys": ks[:5], "more": max(0, len(ks) - 5), "default": DEFAULT_FIX.get(n) or default_of(t, area_of(e).startswith("Brain")),
        "guppi": ", ".join(k.split("=")[0] for k in gs) if gs else "",
        "backend": backend_of(e["name"], t),
        "tested": CARD_LATER.get(n) or tested_of(t), "src": source_of(t), "where": where.strip(),
    })

by_area = collections.OrderedDict((l, []) for l, _ in AREAS)
by_area["Other"] = []
for r in rows:
    by_area[r["area"]].append(r)

open_prs = []
if a.open_prs:
    for line in open(a.open_prs, encoding="utf-8"):
        p = line.rstrip("\n").split("\t")
        if len(p) >= 2:
            open_prs.append(p)

o = []
w = o.append
w("# Lamplight capabilities, patch by patch")
w("")
w("> Made by `lamplight/tools/capabilities.py` from PATCHES.md, ENGINE-MAP.md and git. Re-run it after every merge; don't")
w("> edit the tables by hand. The hand-written part is the short guide at the top.")
w("")
w("Lamplight is llama.cpp b12359 (stock, branch `upstream-b12359`) plus the patches below. Anything not listed here is")
w("plain llama.cpp and works as llama.cpp documents it. Every row is something Lamplight adds or changes on top.")
w("")
w("## Read this first (for Lightsmith and other callers)")
w("")
w("<!-- GUIDE -->")
w("")
w("## How to read the tables")
w("")
w("- **Where**: `in 50` = in the published release lamplight-50b12359. `+ next` = also on lamplight, the main branch (the next")
w("  release). `next only` = merged on lamplight, not released yet. Open pull requests are listed separately below;")
w("  they are in no build.")
w("- **Turn on**: the environment key, flag or route the patch note names (first five; `+N` = more in PATCHES.md).")
w("  An environment key that a build doesn't know is ignored, so a stale key does nothing (it does not fail).")
w("- **Default**: read from the patch note. `on` = always active, `off` = only when its key is set, `?` = the note")
w("  doesn't say plainly (check PATCHES.md).")
w("- **GUPPI sets**: keys that GUPPI in the engine (PR 55, `LLAMA_GUPPI=1`) sets by itself. PR 55 is not merged, so")
w("  today nothing in a release sets these for you; Bob's own GUPPI sets some of them through `POST /context` and env.")
w("- **Tested**: read from the patch note's own words. `card` = the note reports a run on a real graphics card (test PC")
w("  or rented). `tests only` = only the engine's own tests (processor, lavapipe, CI). This is a pointer, not a")
w("  verdict: a card run may have covered only part of the patch.")
w("- **Backend**: from the patch's name only. `CUDA` = a CUDA-named patch (check its note for a Vulkan twin),")
w("  `all` = not backend-specific by name. Not a parity verdict.")
w("- **From**: where the idea or code came from (upstream llama.cpp pull requests by number, FLYX, Avalon, ...).")
w("")
w("## Index by area")
w("")
for label, rs in by_area.items():
    if rs:
        anchor = re.sub(r"[^a-z0-9 -]", "", label.lower()).replace(" ", "-")
        w(f"- [{label}](#{anchor}) ({len(rs)})")
w(f"- [Removed patches](#removed-patches) ({len(REMOVED)})")
w("- [In open pull requests, in no build](#in-open-pull-requests-in-no-build)")
w("")
for label, rs in by_area.items():
    if not rs:
        continue
    w(f"## {label}")
    w("")
    w("| Patch | What it adds over llama.cpp | Turn on | Default | GUPPI sets | Backend | Tested | From | Where |")
    w("|---|---|---|---|---|---|---|---|---|")
    for r in rs:
        ks = ", ".join(f"`{k}`" for k in r["keys"]) + (f" +{r['more']}" if r["more"] else "")
        w(f"| {r['n']} {r['name']} | {cell(r['what'])} | {cell(ks) or '-'} | {r['default']} | {r['guppi'] or '-'} | {r['backend']} | "
          f"{r['tested']} | {cell(r['src'])} | {r['where']} |")
    w("")
w("## Removed patches")
w("")
w("Taken out because a card test showed they lose. Their keys do nothing now; stop sending them.")
w("")
w("| Patch | Keys that no longer do anything | Why |")
w("|---|---|---|")
for n, (name, keys, why, _) in sorted(REMOVED.items()):
    w(f"| {n} {name} | {keys} | {why} |")
w("| 0231 cuda-graph-shape-key | - | reverted on lamplight |")
w("| 0273 cache-disk | - | dropped, 0253 prompt-cache-disk covers it |")
w("")
w("## In open pull requests, in no build")
w("")
w("Built and tested on their branches, but not merged: no release and not on lamplight. Don't rely on them yet.")
w("")
if open_prs:
    w("| PR | Title | Draft |")
    w("|---|---|---|")
    for p in open_prs:
        w(f"| [{p[0]}](https://github.com/MouseWurX/Lamplight/pull/{p[0]}) | {cell(p[2] if len(p) > 2 else '')} | {p[1]} |")
w("")
text = "\n".join(o) + "\n"

# keep the hand-written guide between runs
try:
    old = open(a.out, encoding="utf-8").read()
    g = re.search(r"## Read this first.*?\n\n(.*?)\n## How to read the tables", old, re.S)
    if g and "<!-- GUIDE -->" not in g.group(1):
        text = text.replace("<!-- GUIDE -->\n", g.group(1).rstrip() + "\n")
except FileNotFoundError:
    pass
open(a.out, "w", encoding="utf-8").write(text)
print(f"{len(rows)} patches, {len(REMOVED)} removed, {len(open_prs)} open PRs -> {a.out}", file=sys.stderr)
counts = collections.Counter(r["default"] for r in rows)
print("defaults:", dict(counts), file=sys.stderr)
print("tested:", dict(collections.Counter(r["tested"] for r in rows)), file=sys.stderr)
print("areas:", {k: len(v) for k, v in by_area.items()}, file=sys.stderr)
