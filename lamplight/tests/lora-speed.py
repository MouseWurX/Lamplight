#!/usr/bin/env python3
# Lamplight 0598/0599: how much a LoRA on every expert slows writing, where the time goes, and whether the words stay the same.
# Makes three random rank-2 LoRAs for a real mixture-of-experts brain (all: every attention, linear-attention, shared-expert and
# routed-expert weight; experts: the routed experts only; rest: everything else), then writes with one chat and with two at once,
# GUPPI off, for each row: no LoRA, each LoRA with the keys off (as before) and on, and with all experts on the card if they fit.
#   python3 lamplight/tests/lora-speed.py <folder with llama-server> <brain.gguf> <work folder> <cuda|vk|cpu> [--ncmoe N, 13]
#       [--rank R, 2] [--type f16|f32, f16] [--tokens N, 200] [--rows a,b,...] [extra server args...]
# GUPPI's rows guess ahead (MTP and the repeat guesser), so their rounds differ in size from run to run and so may a real card's
# words: they are for speed only. The words of the other rows are compared, after checking that a row repeats itself.
# --kld <text file> [--chunks N, 6 of 256 words]: on CUDA the old way rounds each expert's F16 product to 16 bits and the new way adds up in 32, so words can part.
# This measures the odds one word at a time (llama-perplexity): both ways must agree when all float products run in 32 bits (0624),
# and the new way must not be further from that than the old way is. A squeezed brain can turn a last-bit change into other odds by
# itself, so the same text is also read with the LoRA at a 1,000th and a 10,000th of its strength against no LoRA at all.
import argparse, hashlib, json, os, re, subprocess, sys, threading, time, urllib.request
ap = argparse.ArgumentParser()
ap.add_argument('bin'); ap.add_argument('brain'); ap.add_argument('work'); ap.add_argument('kind', choices=['cuda', 'vk', 'cpu'])
ap.add_argument('--ncmoe', type=int, default=13); ap.add_argument('--rank', type=int, default=2); ap.add_argument('--type', default='f16')
ap.add_argument('--tokens', type=int, default=200); ap.add_argument('--rows', default=''); ap.add_argument('--kld', default=''); ap.add_argument('--chunks', default='6'); ap.add_argument('--port', type=int, default=50492)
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
    num = lambda key: int(r.fields[f'{arch}.{key}'].contents()) if f'{arch}.{key}' in r.fields else 0
    body = num('block_count') - num('nextn_predict_layers') # the MTP head's layers are only there when it guesses
    for kind in ('all', 'experts', 'rest'):
        path = os.path.join(WORK, f'made-up-{kind}-r{A.rank}-{A.type}.gguf')
        w = GGUFWriter(path, arch); w.add_type('adapter'); w.add_string('adapter.type', 'lora'); w.add_float32('adapter.lora.alpha', float(A.rank))
        n = size = 0
        for t in r.tensors:
            part = t.name.split('.')[2] if t.name.startswith('blk.') and t.name.count('.') > 2 else ''
            exps = part.endswith('_exps')
            if not t.name.endswith('.weight') or not part.startswith(PARTS) or 'norm' in part or 'inp' in part or int(t.name.split('.')[1]) >= body or len(t.shape) != (3 if exps else 2): continue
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

repeats = {}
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
        one = ask(0); again = ask(0); two = [None, None]; repeats[name] = one['tokens'] == again['tokens']
        def run(i): two[i] = ask(i)
        th = [threading.Thread(target=run, args=(i,)) for i in (0, 1)]; [t.start() for t in th]; [t.join() for t in th]
        md5 = hashlib.md5(json.dumps(one['tokens']).encode()).hexdigest()[:8]
        print(f"  {name:16} one chat {speed(one):6.1f} tok/s | two chats {speed(two[0]):6.1f} + {speed(two[1]):6.1f} | words {md5}{'' if repeats[name] else ' (does not repeat)'} {json.dumps(one['content'][:50])}", flush=True)
        return one['tokens']
    except Exception as ex: print(f'  {name:16} failed: {ex}', flush=True); return None
    finally: p.kill(); p.wait()

F = make_loras(); N = A.ncmoe
OFF = {'GGML_CUDA_LORA_EXPERTS': '0', 'GGML_CUDA_LORA_TAIL': '0', 'GGML_VK_LORA_TAIL': '0'}
ROWS = [('none', None, {}, N), ('all-old', 'all', OFF, N), ('all-new', 'all', {}, N), ('experts-old', 'experts', OFF, N), ('experts-new', 'experts', {}, N),
        ('rest-old', 'rest', OFF, N), ('rest-new', 'rest', {}, N), ('card-none', None, {}, 0), ('card-all-old', 'all', OFF, 0), ('card-all-new', 'all', {}, 0),
        ('guppi-none', None, {'LLAMA_GUPPI': '1'}, 0), ('guppi-all-old', 'all', {**OFF, 'LLAMA_GUPPI': '1'}, 0), ('guppi-all-new', 'all', {'LLAMA_GUPPI': '1'}, 0)]
if A.kind == 'cuda': ROWS.insert(3, ('all-experts-key', 'all', {'GGML_CUDA_LORA_TAIL': '0'}, N))
if A.kind == 'vk': ROWS += [('guppi-none-nofuse', None, {'LLAMA_GUPPI': '1', 'LLAMA_GUPPI_VK_MOE_FUSE': '0'}, 0), # a LoRA keeps an expert layer out of its two merged kernels: what that costs alone
    ('perf-none', None, {'GGML_VK_PERF_LOGGER': '1'}, N), ('perf-all-old', 'all', {**OFF, 'GGML_VK_PERF_LOGGER': '1'}, N), ('perf-all-new', 'all', {'GGML_VK_PERF_LOGGER': '1'}, N)]
pick = [x for x in A.rows.split(',') if x]; words = {}; fails = 0
for name, lora, env, ncmoe in ROWS:
    if pick and name not in pick: continue
    words[name] = row(name, F[lora] if lora else None, env, ncmoe)
def check(name, ok):
    global fails; print(('PASS ' if ok else 'FAIL ') + name, flush=True); fails += not ok
for name in [n for n in words if n.endswith('-old') and not n.startswith(('perf', 'guppi'))]:
    new = name[:-3] + 'new'; a, b = words.get(name), words.get(new)
    if not a or not b: continue
    first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    if not repeats[name] or not repeats[new]: print(f'  INFO {new}: a row does not repeat itself, its words prove nothing', flush=True)
    elif first is None or A.kind != 'cuda': check(f'{new}: the words of {name}', first is None)
    else: print(f'  INFO {new}: other words than {name} from word {first} on; the odds below judge it', flush=True)
if words.get('none') and words.get('all-new'): check('the LoRA changes the words (else the checks above say nothing)', words['none'] != words['all-new'])
def odds(base, lora, env, save=False, scale=1):
    e = {k: v for k, v in os.environ.items() if k not in KEYS}; e.update({'LLAMA_GUPPI': '0', **env})
    cmd = [os.path.join(BIN, 'llama-perplexity' + ('.exe' if os.name == 'nt' else '')), '-m', BRAIN, '-f', A.kld, '-c', '256', '--chunks', A.chunks, '-b', '1', '-ub', '1', '-ngl', '99',
           '-ncmoe', str(N), *((('--lora', lora) if scale == 1 else ('--lora-scaled', f'{lora}:{scale}')) if lora else ()), *EXTRA, '--kl-divergence-base', base, *(() if save else ('--kl-divergence',))]
    p = subprocess.run(cmd, capture_output=True, text=True, errors='replace', env=e, timeout=1200); out = p.stdout + p.stderr
    kld = re.findall(r'Mean\s+KLD:\s*([-\d.e]+)', out); top = re.findall(r'Same top p:\s*([\d.]+)', out)
    if p.returncode or (not save and not kld): print('  odds failed:', out[-600:], flush=True); return None
    return True if save else (float(kld[-1]), float(top[-1]) if top else 0.0)
if A.kld:
    A.kld = os.path.abspath(A.kld); F32 = {'GGML_FLOAT_MUL_F32': '1'}; K = {}
    # the last two rows ask how far any nudge in the last bits moves this brain: the LoRA at a 10,000th and a 1,000th of its strength
    NUDGE = {'nudge 1e-4': 1e-4, 'nudge 1e-3': 1e-3}
    for base, env, rows in (('32-bit', {**OFF, **F32}, [('old, 32-bit', 'all', {**OFF, **F32}), ('new, 32-bit', 'all', F32), ('old', 'all', OFF), ('new', 'all', {})]),
                            ('old', OFF, [('old', 'all', OFF), ('new', 'all', {}), ('no LoRA', None, {})]),
                            ('plain', OFF, [('plain', None, {}), *((n, 'all', {}) for n in NUDGE)])):
        f = os.path.join(WORK, 'odds.kld')
        if not odds(f, None if base == 'plain' else F['all'], env, save=True): continue
        for name, lora, e in rows:
            K[base, name] = odds(f, F[lora] if lora else None, e, scale=NUDGE.get(name, 1))
            if K[base, name]: print(f'  odds against {base:6} {name:12} mean KLD {K[base, name][0]:.7f} | same top word {K[base, name][1]:.2f}%', flush=True)
        os.remove(f)
    if len(K) == 10 and all(K.values()):
        floor = max(abs(K['32-bit', 'old, 32-bit'][0]), 1e-6); effect = K['old', 'no LoRA'][0]
        check('odds: old and new are the same sum in 32 bits (within 10 times the floor)', K['32-bit', 'new, 32-bit'][0] <= 10 * floor)
        check('odds: new is no further from 32 bits than old', K['32-bit', 'new'][0] <= 1.1 * K['32-bit', 'old'][0] + floor)
        nudge = max(K['plain', n][0] for n in NUDGE); moved = K['old', 'new'][0]
        check(f'odds: new against old ({moved:.5f}) is under 2% of what the LoRA does ({effect:.5f}), or no more than a nudge in the last bits does to this brain ({nudge:.5f}, up to 1.5 times)', moved < max(0.02 * effect, 1.5 * nudge))
    else: check('odds: every row ran', False)
need = [n for n in ('none', 'all-old', 'all-new') if n in words and not words[n]]
check('the main rows ran', not need)
print('ALL PASS' if not fails else f'{fails} FAILED'); sys.exit(1 if fails else 0)
