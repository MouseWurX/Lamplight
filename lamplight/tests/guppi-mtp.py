#!/usr/bin/env python3
# Lamplight 0287 test: GUPPI (LLAMA_GUPPI=1) with an MTP guesser. The rival bench (Dec 6, a rented 4090) crashed before
# load with GUPPI and a 27B whose MTP head came in its own file (-md): GUPPI measured that file as a whole brain
# (qwen35 build_qkvz on a tensor the MTP-only file doesn't have). A tiny qwen35moe from tests/test-llama-archs gets one
# MTP block (as ctx-change-mtp.py), then is split into a trunk-only and an MTP-only file. On a stand-in card
# (ggml-rpc-server) each way must load, count the guesser in the plan, and draft:
#   MTP head in the brain's file; MTP head in its own file (-md); a draft brain (-md the whole file, no MTP).
#   python3 lamplight/tests/guppi-mtp.py <llama.cpp checkout, built with GGML_RPC=ON and LLAMA_BUILD_TESTS=ON> [work folder]
import json, os, subprocess, sys, tempfile, time, urllib.request
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: guppi-mtp.py <llama.cpp checkout, built> [work folder]')
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='gmtp-')
BIN = os.path.join(SRC, 'build', 'bin')
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
sys.path.insert(0, os.path.join(SRC, 'lamplight', 'tests'))
import numpy as np
import gguf
os.makedirs(WORK, exist_ok=True)

def add_mtp(src, dst):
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
    for t in r.tensors:
        if t.name.startswith(last):
            put(f'blk.{n_layer}.' + t.name[len(last):], t)
    rng = np.random.default_rng(7)
    L = f'blk.{n_layer}.nextn.'
    w.add_tensor(L + 'eh_proj.weight', (rng.standard_normal((n_embd, 2 * n_embd)) * 0.05).astype(np.float32))
    w.add_tensor(L + 'enorm.weight', np.ones(n_embd, np.float32))
    w.add_tensor(L + 'hnorm.weight', np.ones(n_embd, np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

def split(src, dst, keep):
    r = gguf.GGUFReader(src)
    w = gguf.GGUFWriter(dst, 'qwen35moe')
    for k, f in r.fields.items():
        if k.startswith('GGUF.') or k == 'general.architecture':
            continue
        t = f.types[0]
        sub = f.types[-1] if t == gguf.GGUFValueType.ARRAY else None
        v = f.contents()
        if sub is not None and len(v) == 0:
            continue
        w.add_key_value(k, v, t, sub_type=sub)
    for t in r.tensors:
        if keep(t.name):
            w.add_tensor(t.name, np.array(t.data), raw_shape=list(reversed([int(x) for x in t.shape])), raw_dtype=t.tensor_type)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

brain = os.path.join(WORK, 'q35-mtp.gguf')
if not os.path.exists(brain):
    subprocess.check_call([os.path.join(BIN, 'test-llama-archs'), '-a', 'qwen35moe', '-s', '4', '-o', WORK],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    add_mtp(os.path.join(WORK, 'qwen35moe-moe.gguf'), brain)
n_layer = int(gguf.GGUFReader(brain).fields['qwen35moe.block_count'].contents()) - 1
mtp_only = os.path.join(WORK, 'q35-mtp-only.gguf')
if not os.path.exists(mtp_only):
    split(brain, mtp_only, lambda n: not (n.startswith('blk.') and int(n.split('.')[1]) < n_layer))

def widen(src, dst, ctx=262144, vocab=65536):
    # a long native chat and a big vocabulary: a step's rows of scores are what the 5090 sweep (Dec 7) found GUPPI
    # over-counting (a 27B with its MTP file got 4K of chat)
    r = gguf.GGUFReader(src)
    w = gguf.GGUFWriter(dst, 'qwen35moe')
    for k, f in r.fields.items():
        if k.startswith('GGUF.') or k == 'general.architecture':
            continue
        t = f.types[0]
        sub = f.types[-1] if t == gguf.GGUFValueType.ARRAY else None
        v = f.contents()
        if sub is not None and len(v) == 0:
            continue
        if k == 'qwen35moe.context_length': v = ctx
        if k.endswith('vocab_size'): v = vocab
        if k == 'tokenizer.ggml.tokens': v = list(v) + [f'<x{i}>' for i in range(len(v), vocab)]
        if k == 'tokenizer.ggml.token_type': v = list(v) + [1] * (vocab - len(v))
        if k == 'tokenizer.ggml.scores': v = list(v) + [0.0] * (vocab - len(v))
        w.add_key_value(k, v, t, sub_type=sub)
    rng = np.random.default_rng(1)
    for t in r.tensors:
        a = np.array(t.data)
        if t.name in ('token_embd.weight', 'output.weight'):
            a = np.concatenate([a, (rng.standard_normal((vocab - a.shape[0], a.shape[1])) * 0.02).astype(a.dtype)])
            w.add_tensor(t.name, a)
            continue
        w.add_tensor(t.name, a, raw_shape=list(reversed([int(x) for x in t.shape])), raw_dtype=t.tensor_type)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

wide, wide_mtp = os.path.join(WORK, 'wide-mtp.gguf'), os.path.join(WORK, 'wide-mtp-only.gguf')
if not os.path.exists(wide_mtp):
    widen(brain, wide); widen(mtp_only, wide_mtp)

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''), flush=True)
    fails += not ok
def post(port, path, body, timeout=120):
    req = urllib.request.Request(f'http://127.0.0.1:{port}{path}', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())

RPC = 50297
rpc = subprocess.Popen([os.path.join(BIN, 'ggml-rpc-server'), '-H', '127.0.0.1', '-p', str(RPC)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(1)
procs = []
def run(name, port, extra, model=None, card_kib='4000000'):
    log = os.path.join(WORK, f'{name}.log')
    env = {**os.environ, 'LLAMA_GUPPI': '1', 'LLAMA_GUPPI_MARGIN_MIB': '0', 'LLAMA_GUPPI_TEST_CARD_KIB': card_kib, 'LLAMA_RS_REPLAY': '1'}
    p = subprocess.Popen([os.path.join(BIN, 'llama-server'), '-m', model or brain, '--port', str(port), '-t', '2', '-np', '1',
                          '--rpc', f'127.0.0.1:{RPC}', *extra], stdout=subprocess.DEVNULL, stderr=open(log, 'w'), env=env)
    procs.append(p)
    up = False
    for _ in range(300):
        if p.poll() is not None:
            break
        try:
            urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=1).read(); up = True; break
        except Exception:
            time.sleep(0.2)
    plan, drafted = {}, 0
    if up:
        plan = post(port, '/context', {'guppi': True}).get('plan') or {}
        r = post(port, '/completion', {'prompt': 'a b c d e f g h', 'n_predict': 32, 'temperature': 0, 'ignore_eos': True})
        drafted = (r.get('timings') or {}).get('draft_n') or 0
    p.terminate()
    try: p.wait(timeout=20)
    except subprocess.TimeoutExpired: p.kill(); p.wait()
    t = open(log, errors='replace').read()
    check(f'{name}: loads (no crash)', up, f'exit {p.returncode}: ' + t[-1200:])
    check(f'{name}: the plan counts the guesser', plan.get('guesser') is True and plan.get('guesser_mib', 0) > 0, plan)
    check(f'{name}: drafts', drafted > 0, drafted)
    return plan, t
try:
    run('MTP head in the file', 18797, ['--spec-type', 'draft-mtp'])
    run('MTP head in its own file (-md)', 18798, ['-md', mtp_only, '--spec-type', 'draft-mtp'])
    run('draft brain (-md)', 18799, ['-md', brain])
    # a 1 GB stand-in card, a 256K native chat and a 64K vocabulary, MTP head in its own file: the plan's measure must
    # match the loaded buffers and the chat must use the card (before the fix: 232K of 256K, the step's score rows counted)
    name = 'wide vocabulary, MTP file'
    plan, t = run(name, 18800, ['-md', wide_mtp, '--spec-type', 'draft-mtp'], model=wide, card_kib='1000000')
    pn, ln = plan.get('plan_need_mib', -1), plan.get('load_need_mib', -1)
    check(f'{name}: the plan measured what the load holds', pn > 0 and ln > 0 and abs(pn - ln) <= 16, (pn, ln))
    check(f'{name}: the whole native chat fits', plan.get('n_ctx') == 262144, plan.get('n_ctx'))
    check(f'{name}: the log says plan vs load', 'the plan measured' in t, t[-800:])
finally:
    for p in procs:
        if p.poll() is None: p.kill()
    rpc.terminate()
    try: rpc.wait(timeout=10)
    except subprocess.TimeoutExpired: rpc.kill()
print(f'{fails} failed' if fails else 'all passed')
sys.exit(1 if fails else 0)
