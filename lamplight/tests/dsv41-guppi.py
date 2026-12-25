#!/usr/bin/env python3
# Lamplight 0523-0526, 0537 test: DeepSeek V4.1 under GUPPI and the expert cache, on a tiny made-up brain. test-llama-archs writes
# it (2 experts); this script gives it 16 experts and a longer chat and cuts it in 3 files, the first with no weights.
#   python3 lamplight/tests/dsv41-guppi.py <llama.cpp checkout with the patches> [work folder]
# LAMPLIGHT_BIN=<folder> picks the build (default <checkout>/build/bin): llama-server, test-llama-archs, llama-gguf-split
# and ggml-rpc-server (GGML_RPC=ON; it stands in for the card).
# Checks:
#   (0523) a processor-only load with automatic placement works. Only a processor with AMX could fail it;
#   (0525) GUPPI sees the experts of a brain in several files and sends them to RAM with the expert cache on; the plan is the
#     same as for the one-file brain; with LLAMA_GUPPI_SPLIT_FILES=0 it is the old one that saw none;
#   (0537) a guesser from a file of its own is left out when too few of the brain's experts fit the card (the share is raised
#     here, the brain being tiny), the plan is then the one without it, and LLAMA_GUPPI_GUESSER_RAM_SHARE=0 keeps it;
#   the same words with every expert on the card, from the expert cache, and from the drive tier with a small RAM cache.
import json, os, re, subprocess, sys, tempfile, time, urllib.request
if len(sys.argv) < 2:
    sys.exit('usage: dsv41-guppi.py <llama.cpp checkout, built> [work folder]')
SRC = os.path.abspath(sys.argv[1])
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='dsv41-guppi-')
BIN = os.environ.get('LAMPLIGHT_BIN') or os.path.join(SRC, 'build', 'bin')
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
import gguf
os.makedirs(WORK, exist_ok=True)
E, RPC = 16, 18790
exe = lambda n: os.path.join(BIN, n + ('.exe' if os.name == 'nt' else ''))

def widen(src, dst):
    r = gguf.GGUFReader(src)
    w = gguf.GGUFWriter(dst, 'deepseek41')
    for k, f in r.fields.items():
        if k.startswith('GGUF.') or k == 'general.architecture': continue
        v = f.contents()
        if isinstance(v, list) and not v: continue
        if k == 'deepseek41.expert_count': v = E
        if k == 'deepseek41.context_length': v = 131072
        w.add_key_value(k, v, f.types[0], sub_type=f.types[-1] if f.types[0] == gguf.GGUFValueType.ARRAY else None)
    rng = np.random.default_rng(7)
    for t in r.tensors:
        d = np.array(t.data)
        if '_exps.' in t.name:                                   # [experts, rows, cols]
            d = np.concatenate([d[i % d.shape[0]][None] for i in range(E)])
            d = (d + rng.standard_normal(d.shape)*0.05).astype(d.dtype)
        elif 'ffn_gate_inp.' in t.name or 'exp_probs_b' in t.name: # one row, or one number, per expert
            d = (rng.standard_normal((E,) + d.shape[1:])*0.1).astype(d.dtype)
        w.add_tensor(t.name, d, raw_dtype=t.tensor_type)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

one = os.path.join(WORK, 'dsv41-tiny.gguf')
parts = os.path.join(WORK, 'dsv41-tiny-parts')
if not os.path.exists(parts + '.ok'):
    subprocess.run([exe('test-llama-archs'), '-a', 'deepseek41', '-s', '1', '-o', WORK + os.sep], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    widen(os.path.join(WORK, 'deepseek41-moe.gguf'), one)
    subprocess.run([exe('llama-gguf-split'), '--split', '--no-tensor-first-split', '--split-max-tensors', '150', one, parts], check=True, stdout=subprocess.DEVNULL)
    open(parts + '.ok', 'w').close()
first = sorted(f for f in os.listdir(WORK) if f.startswith('dsv41-tiny-parts-00001-of-'))[0]
split = os.path.join(WORK, first)

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''), flush=True)
    fails += not ok

port = 18600
def serve(model, env, args=(), card=True, ask=True):
    global port
    port += 1
    log = os.path.join(WORK, f'srv-{port}.log')
    p = subprocess.Popen([exe('llama-server'), '-m', model, '-t', '2', '-np', '1', '--port', str(port), '-lv', '4', '--no-warmup',
                          *(['--rpc', f'127.0.0.1:{RPC}'] if card else []), *args],
                         env={**os.environ, 'GGML_VK_VISIBLE_DEVICES': '', 'CUDA_VISIBLE_DEVICES': '', **env}, stdout=open(log, 'w'), stderr=subprocess.STDOUT)
    outs = []
    def post(ids, n):
        q = urllib.request.Request(f'http://127.0.0.1:{port}/completion', headers={'Content-Type': 'application/json'}, data=json.dumps(
            {'prompt': ids, 'n_predict': n, 'temperature': 0, 'cache_prompt': False, 'ignore_eos': True, 'return_tokens': True}).encode())
        return json.load(urllib.request.urlopen(q, timeout=300))['tokens']
    try:
        for _ in range(240):
            try:
                urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2).read()
                break
            except Exception:
                if p.poll() is not None: break
                time.sleep(0.25)
        if ask:
            outs = [post([5 + i % 90 for i in range(9)], 32), post([5 + (i*7) % 101 for i in range(400)], 32), post([5 + i % 90 for i in range(9)], 32)]
    except Exception as e:
        outs = [repr(e)]
    finally:
        p.terminate(); p.wait()
    return outs, open(log, errors='replace').read()

good = lambda o: len(o) == 3 and all(isinstance(x, list) and len(x) == 32 for x in o)
rpc = subprocess.Popen([exe('ggml-rpc-server'), '-H', '127.0.0.1', '-p', str(RPC)], stdout=open(os.path.join(WORK, 'rpc.log'), 'w'), stderr=subprocess.STDOUT)
try:
    time.sleep(1)
    out, log = serve(split, {}, card=False)
    check('0523: a processor-only load with automatic placement writes', good(out), str(out)[:200])

    plan = lambda log: re.findall(r'guppi: deepseek41: (.*?); planned in', log)
    G = {'LLAMA_GUPPI_MARGIN_MIB': '0', 'LLAMA_GUPPI_CHAT_FLOOR': '2048', 'LLAMA_GUPPI_WHOLE_CHAT_MIN': '2048', 'LLAMA_GUPPI_TEST_CARD_KIB': '260000'}
    a = plan(serve(one, G, ask=False)[1]); b = plan(serve(split, G, ask=False)[1])
    old = plan(serve(split, {**G, 'LLAMA_GUPPI_SPLIT_FILES': '0'}, ask=False)[1])
    check('0525: the experts of a brain in several files go to RAM with the expert cache', bool(b) and 'experts in RAM, the expert cache' in b[0], str(b))
    check('0525: the same plan as the one-file brain', bool(a) and a[:1] == b[:1], f'{a} {b}')
    check('0525: LLAMA_GUPPI_SPLIT_FILES=0 is the old plan, which saw no experts', bool(old) and 'the whole brain on the card' in old[0], str(old))

    left = 'the guesser is left out'
    md = ['-md', one, '--spec-type', 'draft-simple', '--spec-draft-n-max', '4']
    o1, l1 = serve(split, {**G, 'LLAMA_GUPPI_SPILL_MIB': '100000', 'LLAMA_GUPPI_GUESSER_RAM_SHARE': '1000'}, md)
    check('0537: a guesser is left out when too few experts fit the card, and it writes', left in l1 and plan(l1)[:1] == b[:1] and good(o1), f'{plan(l1)} {b} {str(o1)[:200]}')
    l2 = serve(split, {**G, 'LLAMA_GUPPI_GUESSER_RAM_SHARE': '0'}, md, ask=False)[1]
    check('0537: LLAMA_GUPPI_GUESSER_RAM_SHARE=0 keeps it', left not in l2 and 'the guesser (draft brain) counted' in l2, str(plan(l2)))

    H = {'LLAMA_GUPPI': '0'}
    base = ['-c', '2048', '-fit', 'off', '-ngl', '99', '-ub', '128', '-b', '128']
    home = [*base, '--n-cpu-moe', '99', '--moe-cache-mib', '60', '--moe-cache-cpu-share', '0']
    whole, _ = serve(split, H, base)
    cache, lc = serve(split, H, home)
    drive, ld = serve(split, {**H, 'LLAMA_MOE_DRIVE': '1', 'LLAMA_MOE_RAM_CACHE_MIB': '64'}, home)
    check('the whole brain on the card writes', good(whole), str(whole)[:200])
    check('the expert cache is on', 'moe' in lc.lower() and 'cache' in lc.lower())
    check('the same words from the expert cache', good(cache) and cache == whole, str(cache)[:200])
    check('the drive tier and its RAM cache are on', 'drive tier on' in ld and 'RAM cache on' in ld,
          '; '.join(l for l in ld.splitlines() if 'DRIVE' in l)[:300])
    check('the same words from the drive tier', good(drive) and drive == whole, str(drive)[:200])
finally:
    rpc.terminate(); rpc.wait()
print('all passed' if not fails else f'{fails} failed')
sys.exit(1 if fails else 0)
