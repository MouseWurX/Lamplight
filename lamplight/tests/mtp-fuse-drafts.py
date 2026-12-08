#!/usr/bin/env python3
# Lamplight 0289: 0227's fused catch-up (LLAMA_MTP_FUSE=1) must draft exactly what the separate catch-up drafts.
# A tiny dense Qwen 3.5 brain with an MTP head (tiny-mtp-brain.py ... qwen35), ngram-mod,draft-mtp n7 p-min 0, greedy,
# 3 prompts (the n-gram drafter keeps several rows a round, so the fused step carries more than one held row).
# Compares every round's MTP draft (LLAMA_MTP_TRACE_DRAFTS=1) and the words, with and without backend sampling.
#   python3 -I lamplight/tests/mtp-fuse-drafts.py <build/bin> <mtp brain gguf>
import json, os, re, subprocess, sys, time, urllib.request
BIN, BRAIN = sys.argv[1], sys.argv[2]
PORT = 8197
PROMPTS = ["The cat sat on the mat. The dog sat on the log. " * 6 + " Repeat: The cat sat",
           "1 2 3 4 5 6 7 8 9 10 1 2 3 4 5 6 7 8 9 10 1 2 3", "Hello world, hello world, hello"]

def run(fuse, bs):
    env = {**os.environ, "LLAMA_RS_REPLAY": "1", "LLAMA_MTP_TRACE_DRAFTS": "1"}
    if fuse: env["LLAMA_MTP_FUSE"] = "1"
    log = f"/tmp/mtp-fuse-{int(fuse)}{int(bs)}.log"
    args = [os.path.join(BIN, "llama-server"), "-m", BRAIN, "--port", str(PORT), "-c", "4096", "-np", "1", "-t", "4",
            "--spec-type", "ngram-mod,draft-mtp", "--spec-draft-n-max", "7", "--spec-draft-p-min", "0", "--no-webui"]
    if bs: args.append("--backend-sampling")
    srv = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=open(log, "w"), env=env)
    try:
        for _ in range(120):
            try: urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=1); break
            except Exception: time.sleep(0.5)
        words = []
        for p in PROMPTS:
            b = {"prompt": p, "n_predict": 96, "temperature": 0, "top_k": 1, "cache_prompt": False}
            r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/completion",
                    data=json.dumps(b).encode(), headers={"content-type": "application/json"}), timeout=300))
            words.append(r["content"])
    finally:
        srv.terminate(); srv.wait(timeout=30)
    drafts = [l for l in open(log, errors="replace") if l.startswith("mtp draft ")]
    fused = any("inside the next draft's first step" in l for l in open(log, errors="replace"))
    return words, drafts, fused

bad = 0
for bs in (False, True):
    w0, d0, _ = run(False, bs)
    w1, d1, f1 = run(True, bs)
    ok = f1 and len(d0) > 50 and d0 == d1 and w0 == w1
    bad += not ok
    print(f"backend sampling {bs}: fused on={f1}, {len(d0)} rounds, same drafts {d0 == d1}, same words {w0 == w1}: {'OK' if ok else 'FAIL'}")
print("mtp-fuse-drafts:", "OK" if not bad else f"FAILED ({bad})")
sys.exit(1 if bad else 0)
