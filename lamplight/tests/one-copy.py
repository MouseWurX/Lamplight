#!/usr/bin/env python3
# Lamplight 0669-0671 one-copy: a Qwen 4 brain whose file holds the same layers three times (Agnes 3.1 Flash) answers the
# same with one copy of them (LLAMA_ONE_COPY=1) as with all three, and takes less memory.
#   python3 lamplight/tests/one-copy.py <checkout, built with GGML_RPC=ON> [work folder]
# A tiny made-up brain of 16 layers: test-llama-archs writes a 2-layer qwen4exp, and this script makes layers 2-5, 6-9 and
# 10-13 the same four. The stand-in card is ggml-rpc-server; ONE_COPY_DEV=Vulkan0 (or CUDA0) uses a real device instead
# (software Vulkan: GGML_VK_VISIBLE_DEVICES=0 GGML_VK_ALLOW_CPU=1). Each setup runs with the key off and on: words, odds
# and the memory the brain takes.
import json, os, re, socket, subprocess, sys, tempfile, time, urllib.request
if len(sys.argv) < 2: sys.exit('usage: one-copy.py <checkout, built> [work folder]')
SRC = os.path.abspath(sys.argv[1])
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='one-copy-')
os.makedirs(WORK, exist_ok=True)
BIN = os.environ.get('LAMPLIGHT_BIN', os.path.join(SRC, 'build', 'bin'))
DEV = os.environ.get('ONE_COPY_DEV', '')
TOOL = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools', 'one-rounding.py')
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType, GGMLQuantizationType as Q
from gguf.quants import quantize

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why else ''), flush=True)
    fails += not ok

N, FIRST, BLOCK, REPEATS = 16, 2, 4, 8  # 16 layers; 2-5 again as 6-9 and 10-13
def source(il): return FIRST + (il - FIRST) % BLOCK if FIRST <= il < FIRST + 3*BLOCK else il

seed = os.path.join(WORK, 'qwen4exp-moe.gguf')
subprocess.run([os.path.join(BIN, 'test-llama-archs'), '-a', '^qwen4exp$', '-s', '7', '-o', WORK + os.sep], check=True,
               env={**os.environ, 'TLA_EXPERTS': '32', 'TLA_USED': '4'}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

# differ: the repeats' experts are rounded apart (one changed byte each), as makers' files have them
def make(path, differ=False):
    r, w = GGUFReader(seed), GGUFWriter(path, 'qwen4exp')
    for f in r.fields.values():
        if f.name.startswith('GGUF.') or f.name == 'general.architecture': continue
        v, t = f.contents(), f.types[0]
        sub = f.types[-1] if t == GGUFValueType.ARRAY else None
        if f.name == 'qwen4exp.block_count': v = N
        elif f.name == 'qwen4exp.context_length': v = 4096
        elif sub is not None and isinstance(v, list) and len(v) == 2 and not f.name.startswith('tokenizer'): v = v * (N//2)
        elif sub is not None and len(v) == 0: continue
        w.add_key_value(f.name, v, t, sub_type=sub)
    blocks = [{}, {}]
    for t in r.tensors:
        m = re.match(r'blk\.(\d)\.(.+)', t.name)
        if m: blocks[int(m[1])][m[2]] = np.array(t.data)
        else: w.add_tensor(t.name, np.array(t.data), raw_dtype=t.tensor_type)
    for il in range(N):
        rng = np.random.default_rng(100 + source(il))
        for name, a in blocks[il % 2].items():
            if name.startswith('ple_') and il > 0: continue
            if name.endswith('scale'): continue
            if a.ndim > 1: a = (a + rng.standard_normal(a.shape)*a.std()).astype(np.float32)
            if '_exps' in name:
                a = quantize(a, Q.Q4_0)
                if differ and source(il) != il and name.startswith('ffn_down'): a = a.copy(); a.reshape(-1)[-1] ^= 1
                w.add_tensor(f'blk.{il}.{name}', a, raw_dtype=Q.Q4_0)
            else: w.add_tensor(f'blk.{il}.{name}', a)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
brain, apart, rounded = (os.path.join(WORK, f'{n}.gguf') for n in ('same', 'apart', 'rounded'))
make(brain); make(apart, True)
if os.path.exists(rounded): os.remove(rounded)
out = subprocess.run([sys.executable, TOOL, apart, rounded], capture_output=True, text=True).stdout
check('one-rounding.py finds the repeats and gives them one rounding', '6 is 2' in out and '13 is 5' in out and open(rounded, 'rb').read() == open(brain, 'rb').read(), out.splitlines()[0] if out else 'no output')

def port():
    with socket.socket() as s: s.bind(('127.0.0.1', 0)); return s.getsockname()[1]
cards = []
def card():
    p = port()
    cards.append(subprocess.Popen([os.path.join(BIN, 'ggml-rpc-server'), '-d', 'CPU', '-p', str(p), '-t', '2'], stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL, env={**os.environ, 'GGML_RPC_TEST_OFFLOAD': '1'}))
    return f'127.0.0.1:{p}'
if DEV: CARD, TWO = ['--device', DEV], None
else:
    a, b = card(), card()
    CARD, TWO = ['--rpc', a, '--device', 'RPC0'], ['--rpc', f'{a},{b}', '--device', 'RPC0,RPC1', '-ts', '1,1']
    time.sleep(1.5)

PROMPTS = [list(range(5, 17)), [(i*37 + 11) % 120 + 3 for i in range(150)]]
def run(tag, model, args, env):
    p, log = port(), os.path.join(WORK, re.sub(r'\W+', '-', tag) + '.log')
    with open(log, 'w') as lf:
        s = subprocess.Popen([os.path.join(BIN, 'llama-server'), '-m', model, '-c', '1024', '-np', '1', '-t', '2', '--port', str(p), '-lv', '4', '--no-warmup', *args],
                             stdout=subprocess.DEVNULL, stderr=lf, env={**os.environ, 'GGML_RPC_TEST_OFFLOAD': '1', 'LLAMA_GUPPI': '0', **env})
        res = None
        try:
            for _ in range(600):
                try: urllib.request.urlopen(f'http://127.0.0.1:{p}/health', timeout=1).read(); break
                except Exception:
                    if s.poll() is not None: raise RuntimeError('the server stopped')
                    time.sleep(0.1)
            res = []
            for pr in PROMPTS:
                q = urllib.request.Request(f'http://127.0.0.1:{p}/completion', headers={'Content-Type': 'application/json'}, data=json.dumps(
                    {'prompt': pr, 'n_predict': 24, 'temperature': 0, 'ignore_eos': True, 'cache_prompt': False, 'n_probs': 3}).encode())
                d = json.loads(urllib.request.urlopen(q, timeout=300).read())
                res.append([[(x['id'], x['logprob']) for x in t['top_logprobs']] for t in d['completion_probabilities']])
        except Exception as e: res = None; lf.write(f'\n{e}\n')
        finally:
            s.terminate()
            try: s.wait(timeout=30)
            except Exception: s.kill(); s.wait()
    return res, open(log, errors='replace').read()

def weights(log):  # the last load's: a measuring pass may come first. RAM weights may come in several pieces
    return sum(float(x) for x in re.findall(r'model buffer size = +([\d.]+) MiB', log[max(0, log.rfind('offloading')):]))

MOE = ['-ngl', '99', '--n-cpu-moe', '99', '--moe-cache-mib', '8', '--no-repack', '--moe-cache-cpu-share', '0']
setups = [
    ('processor only', ['-ngl', '0', *CARD], {}),
    ('all on the card', ['-ngl', '99', *CARD], {}),
    ('card, file not mapped', ['-ngl', '99', '--load-mode', 'none', *CARD], {}),
    ('experts in RAM', ['-ngl', '99', '--n-cpu-moe', '99', *CARD], {}),
    ('experts in RAM, expert cache', [*MOE, *CARD], {}),
    ('expert cache, half the misses on the processor', [*MOE[:-1], '0.5', *CARD], {}),
    ('expert cache, look-ahead', [*MOE, *CARD], {'LLAMA_MOE_LOOKAHEAD': '4'}),
    ('expert cache, drive tier', [*MOE, *CARD], {'LLAMA_MOE_DRIVE': '1', 'LLAMA_MOE_DRIVE_ALL': '1', 'LLAMA_MOE_RAM_CACHE_MIB': '8', 'LLAMA_MOE_RAM_CACHE_CHUNK_MIB': '1'}),
    ('some layers on the card', ['-ngl', '8', *CARD], {}),
    ('one kind of expert weight of one layer in RAM', ['-ngl', '99', '-ot', r'blk\.7\.ffn_down_exps=CPU', *CARD], {}),
]
if TWO: setups += [('two cards', ['-ngl', '99', *TWO], {}), ('two cards, expert cache', [*MOE, *TWO], {}),
                    ('two cards, expert cache, step of 8', [*MOE, *TWO, '-ub', '8', '-b', '8'], {})]
ONLY = os.environ.get('ONE_COPY_ONLY', '')
for name, args, env in setups:
    if ONLY and not re.search(ONLY, name): continue
    off, l0 = run(name + ' off', brain, args, env)
    on,  l1 = run(name + ' on',  brain, args, {**env, 'LLAMA_ONE_COPY': '1'})
    if 'expert cache' in name: check(f'the cache runs: {name}', 'MoE cache is disabled' not in l1 and 'moe_cache' in l1)
    same = off is not None and off == on
    if DEV and 'half the misses' in name and off and on and not same:
        # which misses the processor computes follows what the cache holds, and its odds differ from the card's in the last digits
        a, b = sum(off, []), sum(on, [])
        same = [x[0][0] for x in a] == [x[0][0] for x in b] and max(abs(x[0][1] - y[0][1]) for x, y in zip(a, b)) < 1e-3
    a, b = weights(l0), weights(l1)
    check(f'same words and odds, less memory: {name}', same and 'use an earlier layer' in l1 and b < a, f'{a:.1f} -> {b:.1f} MiB')
    if off != on and off and on: print('  first difference', next((i, x[:1], y[:1]) for i, (x, y) in enumerate(zip(sum(off, []), sum(on, []))) if x != y))

off, l0 = run('apart off', apart, [*MOE, *CARD], {})
on,  l1 = run('apart on',  apart, [*MOE, *CARD], {'LLAMA_ONE_COPY': '1'})
check('experts rounded apart stay apart, the rest is shared', off is not None and off == on and 'but for its experts' in l1 and weights(l1) < weights(l0), f'{weights(l0):.1f} -> {weights(l1):.1f} MiB')
on, l1 = run('no repeats', seed, ['-ngl', '0', *CARD], {'LLAMA_ONE_COPY': '1'})
check('a brain without repeats loads as before', on is not None and 'no layer of this brain repeats' in l1)

# an adapter on a shared layer is refused, and one elsewhere works
def adapter(path, il):
    w = GGUFWriter(path, 'qwen4exp'); w.add_type('adapter'); w.add_string('adapter.type', 'lora'); w.add_float32('adapter.lora.alpha', 4.0)
    rng, n = np.random.default_rng(1), f'blk.{il}.ffn_gate_shexp.weight'
    w.add_tensor(n + '.lora_a', rng.standard_normal((4, 256)).astype(np.float32)); w.add_tensor(n + '.lora_b', rng.standard_normal((192, 4)).astype(np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
la, lb = os.path.join(WORK, 'lora3.gguf'), os.path.join(WORK, 'lora15.gguf')
adapter(la, 3); adapter(lb, 15)
on, l1 = run('adapter on a shared layer', brain, ['-ngl', '99', *CARD, '--lora', la], {'LLAMA_ONE_COPY': '1'})
check('an adapter on a shared layer is refused with the reason', on is None and 'shares between passes' in l1)
off, _ = run('adapter elsewhere off', brain, ['-ngl', '99', *CARD, '--lora', lb], {})
on, _ = run('adapter elsewhere on', brain, ['-ngl', '99', *CARD, '--lora', lb], {'LLAMA_ONE_COPY': '1'})
check('an adapter on another layer works the same', off is not None and off == on)

# GUPPI counts the repeats once
g = ['-fit', 'off', *CARD]
_, l0 = run('guppi off', brain, g, {'LLAMA_GUPPI': '1'})
_, l1 = run('guppi on', brain, g, {'LLAMA_GUPPI': '1', 'LLAMA_ONE_COPY': '1'})
if TWO:
    _, l2 = run('guppi two cards', brain, ['-fit', 'off', *TWO], {'LLAMA_GUPPI': '1', 'LLAMA_ONE_COPY': '1'})
    check('GUPPI plans two cards with one copy', 'use an earlier layer' in l2 and 'all slots are idle' in l2)
check('GUPPI counts the repeats once', 'MiB less to place' in l1 and 'MiB less to place' not in l0 and 'use an earlier layer' in l1)

for c in cards: c.kill()
print('all passed' if not fails else f'{fails} failed')
sys.exit(fails > 0)
