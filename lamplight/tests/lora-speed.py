#!/usr/bin/env python3
# Lamplight 0598/0599: how much a LoRA on every expert slows writing, where the time goes, and whether the words stay the same.
# Makes three random rank-2 LoRAs for a real mixture-of-experts brain (all: every attention, linear-attention, shared-expert and
# routed-expert weight; experts: the routed experts only; rest: everything else), then writes with one chat and with two at once,
# GUPPI off, for each row: no LoRA, each LoRA with the keys off (as before) and on, and with all experts on the card if they fit.
#   python3 lamplight/tests/lora-speed.py <folder with llama-server> <brain.gguf> <work folder> <cuda|vk|cpu> [--ncmoe N, 13]
#       [--rank R, 2] [--type f16|f32, f16] [--tokens N, 200] [--rows a,b,...] [extra server args...]
# PASS/FAIL covers the words (keys on = keys off, one chat). The speeds are for reading.
import argparse, hashlib, json, os, subprocess, sys, threading, time, urllib.request
ap = argparse.ArgumentParser()
ap.add_argument('bin'); ap.add_argument('brain'); ap.add_argument('work'); ap.add_argument('kind', choices=['cuda', 'vk', 'cpu'])
ap.add_argument('--ncmoe', type=int, default=13); ap.add_argument('--rank', type=int, default=2); ap.add_argument('--type', default='f16')
ap.add_argument('--tokens', type=int, default=200); ap.add_argument('--rows', default=''); ap.add_argument('--port', type=int, default=50492)
A, EXTRA = ap.parse_known_args()
BIN, BRAIN, WORK = (os.path.abspath(p) for p in (A.bin, A.brain, A.work))
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'llama.cpp', 'gguf-py'))
import numpy as np
from gguf import GGUFReader, GGUFWriter
os.makedirs(WORK, exist_ok=True)
DT = {'f16': np.float16, 'f32': np.float32}[A.type]
PARTS = ('attn_', 'ssm_in', 'ssm_out', 'ssm_beta', 'ssm_alpha', 'ffn_gate', 'ffn_up', 'ffn_down', 'indexer')

def make_loras():
    r = GGUFReader(BRAIN); arch = r.fields['general.architecture'].contents(); rng = np.random.default_rng(7); files = {}
    for kind in ('all', 'experts', 'rest'):
        path = os.path.join(WORK, f'made-up-{kind}-r{A.rank}-{A.type}.gguf')
        w = GGUFWriter(path, arch); w.add_type('adapter'); w.add_string('adapter.type', 'lora'); w.add_float32('adapter.lora.alpha', float(A.rank))
        n = size = 0
        for t in r.tensors:
            part = t.name.split('.')[2] if t.name.startswith('blk.') and t.name.count('.') > 2 else ''
            exps = part.endswith('_exps')
            if not t.name.endswith('.weight') or not part.startswith(PARTS) or 'norm' in part or 'inp' in part or len(t.shape) != (3 if exps else 2): continue
            if kind == 'experts' and not exps or kind == 'rest' and exps: continue
            shape = [int(x) for x in t.shape]; lead = shape[2:]
            a = (rng.standard_normal((*lead, A.rank, shape[0]), dtype=np.float32) / shape[0] ** 0.5).astype(DT)
            b = (rng.standard_normal((*lead, shape[1], A.rank), dtype=np.float32) * 0.02).astype(DT)
            w.add_tensor(t.name + '.lora_a', a); w.add_tensor(t.name + '.lora_b', b); n += 1; size += a.nbytes + b.nbytes
        w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close(); files[kind] = path
        print(f'LoRA {kind}: {n} weights, rank {A.rank}, {A.type}, {size/1048576:.0f} MiB, {arch}', flush=True)
        if not n: sys.exit(f'FAIL no weights for the {kind} LoRA')
    return files

TASKS = ['Write a Python function that reads a CSV file of orders and prints the total for each customer, then explain it in a few sentences.\n',
         'Explain step by step how a bicycle stays upright while it rolls, and what the rider does to turn it.\n']
def post(body):
    q = urllib.request.Request(f'http://127.0.0.1:{A.port}/completion', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    return json.loads(urllib.request.urlopen(q, timeout=900).read())
def ask(i): return post({'prompt': TASKS[i], 'n_predict': A.tokens, 'temperature': 0, 'ignore_eos': True, 'cache_prompt': False, 'return_tokens': True})
def speed(g): return g['timings']['predicted_per_second']

KEYS = ('GGML_CUDA_LORA_EXPERTS', 'GGML_CUDA_LORA_TAIL', 'GGML_VK_LORA_TAIL')
def row(name, lora, env, ncmoe):
    e = {k: v for k, v in os.environ.items() if k not in KEYS}; e.setdefault('LLAMA_GUPPI', '0'); e.update(env)
    cmd = [os.path.join(BIN, 'llama-server' + ('.exe' if os.name == 'nt' else '')), '-m', BRAIN, '--port', str(A.port), '-np', '2', '-c', '8192', '-ngl', '99',
           '-ncmoe', str(ncmoe), *(('--lora', lora) if lora else ()), *EXTRA]
    log = os.path.join(WORK, name + '.log'); p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=open(log, 'w'), env=e)
    try:
        for _ in range(1200):
            try:
                if urllib.request.urlopen(f'http://127.0.0.1:{A.port}/health', timeout=2).status == 200: break
            except Exception: pass
            if p.poll() is not None: break
            time.sleep(0.5)
        if p.poll() is not None: print(f'  {name:16} did not start (see {name}.log)', flush=True); return None
        post({'prompt': TASKS[1], 'n_predict': 16, 'temperature': 0, 'cache_prompt': False}) # warm up: kernels, graphs
        one = ask(0); two = [None, None]
        def run(i): two[i] = ask(i)
        th = [threading.Thread(target=run, args=(i,)) for i in (0, 1)]; [t.start() for t in th]; [t.join() for t in th]
        md5 = hashlib.md5(json.dumps(one['tokens']).encode()).hexdigest()[:8]
        print(f"  {name:16} one chat {speed(one):6.1f} tok/s | two chats {speed(two[0]):6.1f} + {speed(two[1]):6.1f} | words {md5} {json.dumps(one['content'][:50])}", flush=True)
        return one['tokens']
    except Exception as ex: print(f'  {name:16} failed: {ex}', flush=True); return None
    finally: p.kill(); p.wait()

F = make_loras(); N = A.ncmoe
OFF = {'GGML_CUDA_LORA_EXPERTS': '0', 'GGML_CUDA_LORA_TAIL': '0', 'GGML_VK_LORA_TAIL': '0'}
ROWS = [('none', None, {}, N), ('all-old', 'all', OFF, N), ('all-new', 'all', {}, N), ('experts-old', 'experts', OFF, N), ('experts-new', 'experts', {}, N),
        ('rest-old', 'rest', OFF, N), ('rest-new', 'rest', {}, N), ('card-none', None, {}, 0), ('card-all-old', 'all', OFF, 0), ('card-all-new', 'all', {}, 0),
        ('guppi-none', None, {'LLAMA_GUPPI': '1'}, 0), ('guppi-all-old', 'all', {**OFF, 'LLAMA_GUPPI': '1'}, 0), ('guppi-all-new', 'all', {'LLAMA_GUPPI': '1'}, 0)]
if A.kind == 'cuda': ROWS.insert(3, ('all-experts-key', 'all', {'GGML_CUDA_LORA_TAIL': '0'}, N))
if A.kind == 'vk': ROWS += [('perf-none', None, {'GGML_VK_PERF_LOGGER': '1'}, N), ('perf-all-old', 'all', {**OFF, 'GGML_VK_PERF_LOGGER': '1'}, N), ('perf-all-new', 'all', {'GGML_VK_PERF_LOGGER': '1'}, N)]
pick = [x for x in A.rows.split(',') if x]; words = {}; fails = 0
for name, lora, env, ncmoe in ROWS:
    if pick and name not in pick: continue
    words[name] = row(name, F[lora] if lora else None, env, ncmoe)
def check(name, ok):
    global fails; print(('PASS ' if ok else 'FAIL ') + name, flush=True); fails += not ok
for name in [n for n in words if n.endswith('-old') and not n.startswith(('perf', 'guppi'))]:
    new = name[:-3] + 'new'
    if words.get(name) and words.get(new): check(f'{new}: the words of {name}', words[new] == words[name])
if words.get('none') and words.get('all-new'): check('the LoRA changes the words (else the checks above say nothing)', words['none'] != words['all-new'])
need = [n for n in ('none', 'all-old', 'all-new') if n in words and not words[n]]
check('the main rows ran', not need)
print('ALL PASS' if not fails else f'{fails} FAILED'); sys.exit(1 if fails else 0)
