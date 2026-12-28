#!/usr/bin/env python3
# Lamplight 0643-0644 test: long reads on brains with a sliding window, and the expert trace after a read that had to be split
# (handoffs #182; the repeat is Models'). GUPPI's step tuner (0287) and borrowed reading (0048) went past the step the window was
# made for, so every long read failed first and was then read in smaller pieces, and expert_trace came back empty.
#   python3 lamplight/tests/window-step.py <llama.cpp checkout, built with GGML_RPC=ON> [work folder]
# Tiny brains from test-llama-archs, given 24 experts; ggml-rpc-server stands in for the card.
# LAMPLIGHT_BIN=<folder> picks the build. WINDOW_STEP_CARD=vulkan uses the build's own Vulkan card instead (software Vulkan too).
# For each brain, eight prompts of 3,500 tokens, one after the other:
#   (0643) no read is split, one long read goes in one step past the plan's own, and the words are those of the smaller step;
#   (0644) a trace comes back for every prompt and counts every token; with LLAMA_KV_WINDOW_STEP=0 (the window as before, reads
#     are split again) the traces still come and are the same; a request that ran beside another says why it has none.
import json, os, random, re, subprocess, sys, tempfile, threading, time, urllib.request
if len(sys.argv) < 2:
    sys.exit('usage: window-step.py <llama.cpp checkout, built> [work folder]')
SRC = os.path.abspath(sys.argv[1])
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='window-step-')
BIN = os.environ.get('LAMPLIGHT_BIN') or os.path.join(SRC, 'build', 'bin')
VK = os.environ.get('WINDOW_STEP_CARD') == 'vulkan'
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
import gguf
os.makedirs(WORK, exist_ok=True)
E, USED, RPC, LONG = 24, 6, 18791, 3500
exe = lambda n: os.path.join(BIN, n + ('.exe' if os.name == 'nt' else ''))

def widen(src, dst, arch):
    r, w = gguf.GGUFReader(src), gguf.GGUFWriter(dst, arch)
    for k, f in r.fields.items():
        if k.startswith('GGUF.') or k == 'general.architecture': continue
        v = f.contents()
        if isinstance(v, list) and not v: continue
        v = {arch + '.expert_count': E, arch + '.expert_used_count': USED, arch + '.context_length': 65536}.get(k, v)
        w.add_key_value(k, v, f.types[0], sub_type=f.types[-1] if f.types[0] == gguf.GGUFValueType.ARRAY else None)
    rng = np.random.default_rng(7)
    for t in r.tensors:
        d = np.array(t.data)
        if '_exps.' in t.name and 'scale' in t.name:
            d = np.ones(E, d.dtype)
        elif '_exps.' in t.name or 'ffn_gate_inp.' in t.name or 'exp_probs_b' in t.name:
            d = rng.normal(0, d.std() or 0.1, (E,) + d.shape[1:]).astype(d.dtype)
        w.add_tensor(t.name, d, raw_dtype=t.tensor_type)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''), flush=True)
    fails += not ok

port = 18650
# GUPPI only borrows for a brain too big for the card; the smaller ones are started by hand with the same keys
HAND = ['-c', '65536', '-fit', 'off', '-ngl', '99', '-ub', '256', '-b', '4096', '--n-cpu-moe', '99', '--moe-cache-mib', '48', '--moe-cache-cpu-share', '0']
def serve(model, env, asks, hand=False):
    global port
    port += 1
    log = os.path.join(WORK, f'srv-{port}.log')
    G = {'LLAMA_GUPPI_TEST_CARD_KIB': str(2000*1024), **({'GGML_VK_VISIBLE_DEVICES': os.environ.get('GGML_VK_VISIBLE_DEVICES', '0')} if VK else {'LLAMA_GUPPI_TEST_BACKEND': 'CUDA', 'GGML_VK_VISIBLE_DEVICES': '', 'CUDA_VISIBLE_DEVICES': ''})}
    p = subprocess.Popen([exe('llama-server'), '-m', model, '-t', '4', '-np', '3', '--port', str(port), '-lv', '4', *(HAND if hand else []),
                          *(['-dev', 'Vulkan0'] if VK else ['--rpc', f'127.0.0.1:{RPC}'])], env={**os.environ, **G, **({'LLAMA_GUPPI': '0', 'LLAMA_MOE_CACHE_BORROW': '1', 'LLAMA_MOE_CACHE_BORROW_SPARE_MIB': '0'} if hand else {}), **env}, stdout=open(log, 'w'), stderr=subprocess.STDOUT)
    def post(ids, n):
        q = urllib.request.Request(f'http://127.0.0.1:{port}/completion', headers={'Content-Type': 'application/json'}, data=json.dumps(
            {'prompt': ids, 'n_predict': n, 'temperature': 0, 'cache_prompt': False, 'ignore_eos': True, 'return_tokens': True, 'expert_trace': True}).encode())
        return json.load(urllib.request.urlopen(q, timeout=900))
    try:
        for _ in range(480):
            try:
                urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2).read()
                break
            except Exception:
                if p.poll() is not None: break
                time.sleep(0.25)
        out = asks(post)
    except Exception as e:
        out = repr(e)
    finally:
        p.terminate(); p.wait()
    return out, open(log, errors='replace').read()

rnd = random.Random(3)
prompts = [[rnd.randrange(3, 120) for _ in range(LONG)] for _ in range(8)]
in_a_row = lambda post: [post(x, 8) for x in prompts]
def beside(post):
    got = [None, None]
    def go(i): got[i] = post(prompts[i], 48)
    th = [threading.Thread(target=go, args=(i,)) for i in range(2)]
    for t in th: t.start()
    for t in th: t.join()
    return got
words  = lambda out: [r.get('tokens') for r in out] if isinstance(out, list) else out
traces = lambda out: [(r.get('expert_trace') or {}).get('layers') for r in out] if isinstance(out, list) else []
def full(out, arch): # a layer with a router counted each token read; the last layer (exaone-moe's only one here) is computed only where words come out
    t = traces(out)
    return len(t) == len(prompts) and all(l and max(sum(x) for x in l if x) >= (USED if arch == 'exaone-moe' else LONG*USED) for l in t)
split = lambda log: log.count('retrying with smaller')

rpc = None if VK else subprocess.Popen([exe('ggml-rpc-server'), '-H', '127.0.0.1', '-p', str(RPC)], stdout=open(os.path.join(WORK, 'rpc.log'), 'w'), stderr=subprocess.STDOUT)
try:
    time.sleep(1)
    for arch in (os.environ.get('WINDOW_STEP_ARCHS') or 'deepseek41,gpt-oss,exaone-moe').split(','):
        m = os.path.join(WORK, arch + '-wide.gguf')
        if not os.path.exists(m):
            subprocess.run([exe('test-llama-archs'), '-a', arch, '-s', '1', '-o', WORK + os.sep], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            widen(os.path.join(WORK, arch + '-moe.gguf'), m, arch)
        hand = VK or arch != 'deepseek41' # GUPPI doesn't lend on Vulkan (LLAMA_GUPPI_VK_LEND=1 does)
        o, l = serve(m, {}, in_a_row, hand)
        steps = [int(x) for x in re.findall(r'borrowed reading: reading step (\d+)', l)]
        own   = [int(x) for x in re.findall(r'borrowed reading: reading step \d+ \(own (\d+)\)', l)]
        window = re.findall(r'SWA KV cache, size = +(\d+) cells', l)
        print(f'  {arch}: reading step {steps[-1:]} (own {own[-1:]}), window cells {window[-1:]}, split reads {split(l)}, traces {sum(1 for x in traces(o) if x)} of {len(prompts)}', flush=True)
        check(f'{arch}: no long read fails and is split', isinstance(o, list) and split(l) == 0, f'{split(l)} {str(o)[:200] if isinstance(o, str) else ""}')
        check(f'{arch}: the reading step still grows past the own step', bool(steps) and steps[-1] > own[-1], f'{steps} {own}')
        check(f'{arch}: every prompt has its trace, all tokens counted', full(o, arch))
        s, ls = serve(m, {'LLAMA_MOE_CACHE_BORROW': '0'} if hand else {'LLAMA_GUPPI_STEP_TUNE': '0'}, in_a_row, hand)
        check(f'{arch}: the same words as at the own step', words(s) == words(o) and split(ls) == 0, f'{split(ls)} split; {words(o)} {words(s)}'[:400])
        old, lo = serve(m, {'LLAMA_KV_WINDOW_STEP': '0'}, in_a_row, hand)
        print(f'  {arch}: LLAMA_KV_WINDOW_STEP=0: split reads {split(lo)}, traces {sum(1 for x in traces(old) if x)} of {len(prompts)}', flush=True)
        check(f'{arch}: with the window as before reads are split, and the traces still come', split(lo) > 0 and full(old, arch))
        # pieces of another length can round a near tie between two experts the other way (seen on Vulkan), so counts may differ by a few
        ta, tb = traces(o), traces(old)
        off = max((abs(x - y) for a, b in zip(ta, tb) if a and b for la, lb in zip(a, b) if la and lb for x, y in zip(la, lb)), default=0)
        same = words(old) == words(o)
        check(f'{arch}: ... with the same words, and counts at most 0.5% of the tokens apart (here {off} of {LONG})', same and off <= LONG*0.005, f'words the same: {same}')
    two, _ = serve(m, {}, beside)
    why = [r.get('expert_trace_why') for r in two if not r.get('expert_trace')] if isinstance(two, list) else []
    check('two requests at once: the reply says why a trace is missing', len(why) > 0 and all(why), str(two)[:300])
finally:
    if rpc: rpc.terminate(); rpc.wait()
print('all passed' if not fails else f'{fails} failed')
sys.exit(1 if fails else 0)
