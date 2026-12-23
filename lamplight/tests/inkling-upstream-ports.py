#!/usr/bin/env python3
# Lamplight 0207, 0208 and 0210 test, on tiny made-up Inkling 2 brains (test-llama-archs writes an 8-layer inkling2 with
# 32 experts, 4 per word; this script adds the loop: layers 2 to 5 run three times, blocks of 1 and of 2 layers).
#   0207 (graph order, always on): this build gives the same words and odds, bit for bit, as a build without 0207
#   0208 (GGML_CUDA_INKLING_FUSE=1, upstream's graph shapes for the CUDA fused chains): on the processor the same words as
#        the 0090 graph (LLAMA_INKLING_FUSE=0) and odds within rounding; the log says it is on. The CUDA kernels themselves
#        need a real card: test-backend-ops -o SHORT_CONV, DEPTH_MIX, LOOP_CTRL, L2_CLIP, SITU there.
#   0210 (LLAMA_MOE_CACHE_LOOP_TICK_ONCE=1): with the MoE cache, the same words as without it and the log says it is on
#   python3 lamplight/tests/inkling-upstream-ports.py <checkout with the patches, built> <checkout without them, built>
#       [work folder]   (both built with GGML_RPC=ON: llama-server, test-llama-archs, ggml-rpc-server)
import json, os, subprocess, sys, tempfile, time, urllib.request
if len(sys.argv) < 3:
    sys.exit('usage: inkling-upstream-ports.py <checkout with the patches, built> <checkout without them, built> [work folder]')
SRC = os.path.abspath(sys.argv[1])
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
REF = os.path.abspath(sys.argv[2])
WORK = os.path.abspath(sys.argv[3]) if len(sys.argv) > 3 else tempfile.mkdtemp(prefix='ink-ports-')
os.makedirs(WORK, exist_ok=True)
BIN = os.path.join(SRC, 'build', 'bin')
REF_BIN = os.path.join(REF, 'build', 'bin')
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''))
    fails += not ok

plain = os.path.join(WORK, 'inkling2-moe.gguf')
if os.path.exists(plain):
    os.remove(plain)
env = {**os.environ, 'TLA_FF': '64', 'TLA_LAYERS': '8', 'TLA_EXPERTS': '32', 'TLA_USED': '4'}
subprocess.run([os.path.join(BIN, 'test-llama-archs'), '-a', 'inkling2', '-o', WORK + os.sep], env=env, check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def make_loop(BLOCK):
    brain = os.path.join(WORK, f'loop-b{BLOCK}.gguf')
    START, END, RANK = 2, 6, 8
    r = GGUFReader(plain)
    w = GGUFWriter(brain, 'inkling2_loop')
    n_embd = None
    for f in r.fields.values():
        if f.name.startswith('GGUF.') or f.name == 'general.architecture':
            continue
        name = f.name.replace('inkling2.', 'inkling2_loop.', 1) if f.name.startswith('inkling2.') else f.name
        if name == 'inkling2_loop.attn_res.block_size':
            w.add_uint32(name, BLOCK)  # the loop's ends must be whole blocks
            continue
        t = f.types[0]
        if t == GGUFValueType.ARRAY:
            w.add_array(name, f.contents())
        else:
            w.add_key_value(name, f.contents(), t)
        if f.name == 'inkling2.embedding_length':
            n_embd = int(f.contents())
    w.add_uint32('inkling2_loop.loop.start', START)
    w.add_uint32('inkling2_loop.loop.end', END)
    w.add_uint32('inkling2_loop.loop.count', 3)
    w.add_uint32('inkling2_loop.loop.gate_rank', RANK)
    for t in r.tensors:
        w.add_tensor(t.name, np.array(t.data), raw_dtype=t.tensor_type)
    rng = np.random.default_rng(3)
    for il in range(START, END):
        w.add_tensor(f'blk.{il}.loop_msg_query.weight', (rng.standard_normal((4, n_embd)) * 0.1).astype(np.float32))
        for c in ['q', 'k', 'v', 'ffn']:
            w.add_tensor(f'blk.{il}.loop_{c}_ctrl_down.weight', (rng.standard_normal((RANK, 2 * n_embd)) * 0.1).astype(np.float32))
            w.add_tensor(f'blk.{il}.loop_{c}_ctrl_gain.weight', (rng.standard_normal((n_embd, RANK)) * 0.1).astype(np.float32))
            w.add_tensor(f'blk.{il}.loop_{c}_ctrl_forget.weight', (rng.standard_normal((n_embd, RANK)) * 0.1).astype(np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    return brain

RPORT = 50341
def rpc_server(bin_dir, port):
    b = os.path.join(bin_dir, 'ggml-rpc-server')
    if not os.path.exists(b):
        b = os.path.join(bin_dir, 'rpc-server')
    return subprocess.Popen([b, '-p', str(port)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            env={**os.environ, 'GGML_RPC_TEST_OFFLOAD': '1'})

PROMPTS = ['hello world, this is a test',
           'hello world, this is a test of the looped model with a much longer prompt so that the reading step is bigger '
           'than thirty two tokens and the in place path runs too, one two three four five six seven eight nine ten']

def run(bin_dir, brain, tag, args, env=None, port=50342):
    log = os.path.join(WORK, f'{tag}.log')
    cmd = [os.path.join(bin_dir, 'llama-server'), '-m', brain, '-c', '1024', '-np', '1', '-t', '2', '--port', str(port), '-lv', '4'] + args
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=open(log, 'w'), env={**os.environ, 'GGML_RPC_TEST_OFFLOAD': '1', **(env or {})})
    out = None
    try:
        for _ in range(300):
            try:
                urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=1).read(); break
            except Exception:
                if p.poll() is not None: break
                time.sleep(0.3)
        if p.poll() is None:
            out = []
            for pr in PROMPTS:
                req = urllib.request.Request(f'http://127.0.0.1:{port}/completion', data=json.dumps(
                    {'prompt': pr, 'n_predict': 24, 'temperature': 0, 'cache_prompt': False, 'n_probs': 5}).encode(),
                    headers={'Content-Type': 'application/json'})
                d = json.loads(urllib.request.urlopen(req, timeout=300).read())
                out.append((d['content'], [(q.get('id'), q.get('logprob', 0.0), [(t.get('id'), t.get('logprob')) for t in q.get('top_logprobs', [])])
                                           for q in d.get('completion_probabilities', [])]))
    finally:
        p.terminate()
        try:
            p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            p.kill(); p.wait()
    return out, open(log).read()

def words(out):
    return [c for c, _ in out]

def max_diff(a, b):
    m = 0.0
    for (_, pa), (_, pb) in zip(a, b):
        for (ia, la, ta), (ib, lb, tb) in zip(pa, pb):
            if ia != ib:
                return float('inf')
            m = max(m, abs(la - lb))
    return m

rpc_new = rpc_server(BIN, RPORT)
rpc_ref = rpc_server(REF_BIN, RPORT + 2)
time.sleep(1.5)
def card(port):
    return ['--rpc', f'127.0.0.1:{port}', '-ngl', '99', '--n-cpu-moe', '99']

SETUPS = [
    ('processor', lambda port: ['--load-mode', 'none']),
    ('processor, step of 8', lambda port: ['--load-mode', 'none', '-ub', '8', '-b', '8']),
    ('stand-in card', lambda port: card(port)),
    ('stand-in card, MoE cache', lambda port: card(port) + ['--moe-cache-mib', '3', '--moe-cache-cpu-share', '0.5']),
]

brains = [('plain inkling2', plain), ('loop, blocks of 1', make_loop(1)), ('loop, blocks of 2', make_loop(2))]
for bname, brain in brains:
    for sname, args in SETUPS:
        name = f'{bname}, {sname}'
        ref, rlog = run(REF_BIN, brain, 'ref', args(RPORT + 2))
        out, log = run(BIN, brain, 'new', args(RPORT))
        check(f'0207 {name}: loads in both builds', ref is not None and out is not None, (log or '')[-300:] + (rlog or '')[-300:])
        if ref is None or out is None:
            continue
        check(f'0207 {name}: same words and odds as the build without it, bit for bit', out == ref)

        # 0208 graph shapes: compare with the 0090 graph of the same build (the shapes take 0111's fusions off)
        off, _ = run(BIN, brain, 'off', args(RPORT), {'LLAMA_INKLING_FUSE': '0'})
        up, ulog = run(BIN, brain, 'up', args(RPORT), {'GGML_CUDA_INKLING_FUSE': '1'})
        check(f'0208 {name}: loads with GGML_CUDA_INKLING_FUSE=1', up is not None and off is not None, (ulog or '')[-300:])
        if up is not None and off is not None:
            check(f'0208 {name}: the log says the shapes are on', 'upstream graph shapes for the CUDA fused chains' in ulog)
            check(f'0208 {name}: same words as the 0090 graph', words(up) == words(off), f'{words(up)} vs {words(off)}')
            d = max_diff(up, off)
            check(f'0208 {name}: odds within rounding (largest log-odds change {d:.2e})', d < 1e-3)

        if 'MoE cache' in sname and bname.startswith('loop'):
            once, olog = run(BIN, brain, 'once', args(RPORT), {'LLAMA_MOE_CACHE_LOOP_TICK_ONCE': '1'})
            check(f'0210 {name}: loads with LLAMA_MOE_CACHE_LOOP_TICK_ONCE=1', once is not None, (olog or '')[-300:])
            if once is not None:
                check(f'0210 {name}: the log says it is on', 'age their experts once a word' in olog)
                check(f'0210 {name}: same words', words(once) == words(out))
                d = max_diff(once, out)
                check(f'0210 {name}: odds within rounding (largest log-odds change {d:.2e})', d < 1e-3)
                check(f'0210 {name}: off by default (no line without the key)', 'age their experts once a word' not in log)

rpc_new.terminate(); rpc_ref.terminate()
print('all passed' if not fails else f'{fails} FAILED')
sys.exit(1 if fails else 0)
