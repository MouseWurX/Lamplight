#!/usr/bin/env python3
# Lamplight 0266 drafter-rings test (MTP part; the DSpine/DFlash part is in dspine.py). Tiny random brain, nothing downloaded.
#   python3 lamplight/tests/draft-window.py <llama.cpp checkout with the patches, built> [work folder]
# A tiny qwen35moe brain from tests/test-llama-archs gets one MTP block (as ctx-change-mtp.py). It checks that:
#   - with LLAMA_DRAFT_WINDOW=16 the MTP context's memory is a ring (its log says so) and its cache is smaller
#   - the server writes the same greedy words with the ring as without drafts, past the window (prompts of 40+ words)
#   - without the key nothing changes
import json, os, re, subprocess, sys, tempfile, time, urllib.request
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: draft-window.py <llama.cpp checkout, built> [work folder]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='draftwin-')
os.makedirs(WORK, exist_ok=True)
BIN = os.path.join(SRC, 'build', 'bin')
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
import gguf

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''))
    fails += not ok

def add_mtp(src, dst):  # as ctx-change-mtp.py: the MTP block copies the last (full attention) block
    r = gguf.GGUFReader(src)
    arch = 'qwen35moe'
    n_layer = int(r.fields[f'{arch}.block_count'].contents())
    n_embd = int(r.fields[f'{arch}.embedding_length'].contents())
    w = gguf.GGUFWriter(dst, arch)
    for k, f in r.fields.items():
        if k.startswith('GGUF.') or k == 'general.architecture':
            continue
        t = f.types[0]
        if k == f'{arch}.block_count':
            w.add_uint32(k, n_layer + 1); continue
        if k == f'{arch}.nextn_predict_layers':
            w.add_uint32(k, 1); continue
        sub = f.types[-1] if t == gguf.GGUFValueType.ARRAY else None
        v = f.contents()
        if sub is not None and len(v) == 0:
            continue
        if sub is not None and k.endswith('recurrent_layers') and len(v) == n_layer:
            v = v + [0]
        w.add_key_value(k, v, t, sub_type=sub)
    last = f'blk.{n_layer - 1}.'
    def put(name, t):
        w.add_tensor(name, np.array(t.data), raw_shape=list(reversed([int(x) for x in t.shape])), raw_dtype=t.tensor_type)
    for t in r.tensors:
        put(t.name, t)
    for t in r.tensors:  # only the weights the MTP block loads (the stand-in brain's scales and biases left out)
        if t.name.startswith(last) and t.name.endswith('.weight'):
            put(f'blk.{n_layer}.' + t.name[len(last):], t)
    rng = np.random.default_rng(7)
    L = f'blk.{n_layer}.nextn.'
    w.add_tensor(L + 'eh_proj.weight', (rng.standard_normal((n_embd, 2 * n_embd)) * 0.05).astype(np.float32))
    w.add_tensor(L + 'enorm.weight', np.ones(n_embd, np.float32))
    w.add_tensor(L + 'hnorm.weight', np.ones(n_embd, np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

brain = os.path.join(WORK, 'qwen35moe-mtp.gguf')
if not os.path.exists(brain):
    subprocess.check_call([os.path.join(BIN, 'test-llama-archs'), '-a', 'qwen35moe', '-s', '4', '-o', WORK],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    add_mtp(os.path.join(WORK, 'qwen35moe-moe.gguf'), brain)

PROMPTS = [' '.join(f'w{i % 13}' for i in range(48)), 'one two three four five six seven eight nine ten ' * 4]
port = [19500]
def run(tag, args, env_extra={}):
    port[0] += 1
    log = os.path.join(WORK, f'{tag}.log')
    p = subprocess.Popen([os.path.join(BIN, 'llama-server'), '-m', brain, '-c', '2048', '-np', '1', '-t', '2', '-lv', '4',
                          '--port', str(port[0])] + args, stdout=subprocess.DEVNULL, stderr=open(log, 'w'),
                         env={**os.environ, **env_extra})
    out = None
    try:
        for _ in range(300):
            try:
                urllib.request.urlopen(f'http://127.0.0.1:{port[0]}/health', timeout=1).read(); break
            except Exception:
                if p.poll() is not None: break
                time.sleep(0.3)
        if p.poll() is None:
            out = []
            for pr in PROMPTS:
                body = {'prompt': pr, 'n_predict': 48, 'temperature': 0.0, 'cache_prompt': False}
                d = json.loads(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port[0]}/completion',
                    json.dumps(body).encode(), {'Content-Type': 'application/json'}), timeout=300).read())
                out.append((d['content'], d.get('timings', {}).get('draft_n', 0)))
    finally:
        p.terminate()
        try: p.wait(timeout=30)
        except subprocess.TimeoutExpired: p.kill(); p.wait()
    return out, open(log).read()

MTP = ['--spec-type', 'draft-mtp', '--spec-draft-n-max', '3', '-b', '256', '-ub', '256']
ref, _ = run('ref', [])
check('answers without drafts', ref is not None)
plain, log_p = run('mtp', MTP)
check('MTP drafts, the same greedy words', plain is not None and [c for c, _ in plain] == [c for c, _ in ref], log_p[-500:])
check('no key, no ring', 'drafter memory: a ring' not in log_p)
ring, log_r = run('mtp-ring', MTP, {'LLAMA_DRAFT_WINDOW': '16'})
m = re.search(r'drafter memory: a ring of (\d+) cells, reads the last 16 positions', log_r)
check('LLAMA_DRAFT_WINDOW=16: the MTP memory is a ring', m is not None, log_r[-800:])
check('the ring is smaller than the context', m is not None and int(m.group(1)) < 2048, m.group(0) if m else '')
check('the ring drafts', ring is not None and sum(n for _, n in ring) > 0)
check('MTP with a ring of 16, the same greedy words past the window', ring is not None and [c for c, _ in ring] == [c for c, _ in ref],
      log_r[-500:])
print('all passed' if fails == 0 else f'{fails} failed')
sys.exit(1 if fails else 0)
