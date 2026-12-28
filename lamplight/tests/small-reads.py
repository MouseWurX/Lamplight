#!/usr/bin/env python3
# Lamplight 0578 test: small prompt pieces with experts bigger than RAM.
#   python3 lamplight/tests/small-reads.py <llama.cpp checkout, built with GGML_RPC=ON> [work folder]
# LAMPLIGHT_BIN=<folder> picks the build (default <checkout>/build/bin): llama-server, ggml-rpc-server, test-llama-archs.
# Part 1, a made-up brain with wide experts on a stand-in card (GGML_RPC_TEST_OFFLOAD=1: it takes expert products from RAM as
# a real card does). A 27-token prompt needs more experts than the card's slots hold:
#   off, the processor works them out through the memory map (no layer copies);
#   GGML_MOE_OFFLOAD_MIN_BATCH=2, the card does, and the drive tier reads them; same words, with two chats at once too
# Part 2, a tiny DeepSeek V4.1 with a real vocabulary (it can only go back to saved points), chats with a short system text:
#   off, the prompt is cut after the few tokens before the question; LLAMA_CKPT_MIN_PIECE=64, it isn't; a long system text
#   is still cut there; a later question reads at most 64 tokens more
import importlib.util, json, os, re, subprocess, sys, tempfile, threading, time, urllib.request
if len(sys.argv) < 2:
    sys.exit('usage: small-reads.py <llama.cpp checkout, built> [work folder]')
SRC = os.path.abspath(sys.argv[1])
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='small-reads-')
BIN = os.environ.get('LAMPLIGHT_BIN') or os.path.join(SRC, 'build', 'bin')
os.makedirs(WORK, exist_ok=True)
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType
exe = lambda n: os.path.join(BIN, n + ('.exe' if os.name == 'nt' else ''))
vocab = GGUFReader(os.path.join(SRC, 'models', 'ggml-vocab-qwen2.gguf'))

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''), flush=True)
    fails += not ok

def put(w, key, field):
    arr = field.types[0] == GGUFValueType.ARRAY
    w.add_key_value(key, field.contents(), field.types[0], sub_type=field.types[-1] if arr else None)

def finish(w):
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

def n_vocab():
    return len(vocab.fields['tokenizer.ggml.tokens'].data)

def make_wide(out):
    E, L, D, H, HKV, HD, FF, used = 32, 4, 256, 4, 2, 64, 512, 4
    w = GGUFWriter(out, 'qwen3moe')
    w.add_context_length(4096); w.add_embedding_length(D); w.add_block_count(L)
    w.add_feed_forward_length(FF); w.add_head_count(H); w.add_head_count_kv(HKV); w.add_key_length(HD); w.add_value_length(HD)
    w.add_rope_freq_base(10000.0); w.add_layer_norm_rms_eps(1e-6)
    w.add_expert_count(E); w.add_expert_used_count(used); w.add_expert_feed_forward_length(FF); w.add_file_type(1)
    for k, f in vocab.fields.items():
        if k.startswith('tokenizer.'): put(w, k, f)
    rng = np.random.default_rng(7)
    def r(*shape, s=0.08, dt=np.float16): return (rng.standard_normal(shape) * s).astype(dt)
    w.add_tensor('token_embd.weight', r(n_vocab(), D, s=0.5)); w.add_tensor('output.weight', r(n_vocab(), D, s=0.5))
    w.add_tensor('output_norm.weight', np.ones(D, np.float32))
    for i in range(L):
        p = f'blk.{i}.'
        for n in ('attn_norm', 'ffn_norm'): w.add_tensor(p+n+'.weight', np.ones(D, np.float32))
        for n in ('attn_q_norm', 'attn_k_norm'): w.add_tensor(p+n+'.weight', np.ones(HD, np.float32))
        w.add_tensor(p+'attn_q.weight', r(H*HD, D)); w.add_tensor(p+'attn_k.weight', r(HKV*HD, D)); w.add_tensor(p+'attn_v.weight', r(HKV*HD, D))
        w.add_tensor(p+'attn_output.weight', r(D, H*HD))
        w.add_tensor(p+'ffn_gate_inp.weight', r(E, D, s=0.6, dt=np.float32))
        for n, shape in (('gate', (E, FF, D)), ('up', (E, FF, D)), ('down', (E, D, FF))): w.add_tensor(p+f'ffn_{n}_exps.weight', r(*shape, s=0.3))
    finish(w)

def make_deepseek(out):
    subprocess.run([exe('test-llama-archs'), '-a', 'deepseek41', '-s', '1', '-o', WORK + os.sep], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    r = GGUFReader(os.path.join(WORK, 'deepseek41-moe.gguf'))
    w, V = GGUFWriter(out, 'deepseek41'), n_vocab()
    for k, f in r.fields.items():
        if k.startswith(('GGUF.', 'tokenizer.')) or k == 'general.architecture': continue
        v = f.contents()
        if k.endswith('vocab_size'): v = V
        elif k.endswith('.context_length'): v = 16384
        elif k.endswith('engram.token_map'): v = [i % 128 for i in range(V)]
        if isinstance(v, list) and not v: continue
        w.add_key_value(k, v, f.types[0], sub_type=f.types[-1] if f.types[0] == GGUFValueType.ARRAY else None)
    for k, f in vocab.fields.items():
        if k.startswith('tokenizer.'): put(w, k, f)
    for t in r.tensors:
        d = np.array(t.data)
        if t.name in ('token_embd.weight', 'output.weight'):
            d = np.resize(d, (V, d.shape[1])).astype(d.dtype)
            d = d + np.random.default_rng(1).standard_normal(d.shape).astype(d.dtype)*.05
        w.add_tensor(t.name, d, raw_dtype=t.tensor_type)
    finish(w)

port = 18800
def serve(args, env, talks):
    """each talk is a list of (path, body), sent one after another; the talks run side by side"""
    global port
    port += 1
    log = os.path.join(WORK, f'srv-{port}.log')
    with open(log, 'w') as f:
        p = subprocess.Popen([exe('llama-server'), '-t', '2', '--port', str(port), '-lv', '4', '--no-warmup', '--no-webui', '--cache-ram', '0', '-np', str(len(talks)), *args],
                             env={**os.environ, 'LLAMA_GUPPI': '0', 'GGML_VK_VISIBLE_DEVICES': '', 'CUDA_VISIBLE_DEVICES': '', **env}, stdout=f, stderr=subprocess.STDOUT)
    out = [[] for _ in talks]
    def talk(c):
        for path, body in talks[c]:
            q = urllib.request.Request(f'http://127.0.0.1:{port}{path}', headers={'Content-Type': 'application/json'}, data=json.dumps({'temperature': 0, 'id_slot': c, **body}).encode())
            out[c].append(json.load(urllib.request.urlopen(q, timeout=300)))
    try:
        for _ in range(240):
            try:
                urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2).read()
                break
            except Exception:
                if p.poll() is not None: break
                time.sleep(0.25)
        ts = [threading.Thread(target=talk, args=(c,)) for c in range(len(talks))]
        for t in ts: t.start()
        for t in ts: t.join()
    finally:
        p.terminate()
        try: p.wait(timeout=20)
        except Exception: p.kill(); p.wait()
    text = open(log, errors='replace').read()
    if any(len(o) != len(t) for o, t in zip(out, talks)): sys.exit(f'FAIL a request failed, see {log}')
    return out, text

# part 1
wide = os.path.join(WORK, 'moe-wide.gguf')
if not os.path.exists(wide): make_wide(wide)
RPORT = 50291
rpc = subprocess.Popen([exe('ggml-rpc-server'), '-p', str(RPORT)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    time.sleep(1.5)
    card = ['-m', wide, '--rpc', f'127.0.0.1:{RPORT}', '-ngl', '99', '--n-cpu-moe', '4', '--moe-cache-mib', '24', '--moe-cache-cpu-share', '0', '-c', '4096', '-b', '512', '-ub', '64']
    base = {'GGML_RPC_TEST_OFFLOAD': '1', 'LLAMA_MOE_CACHE_LOG_EVERY': '10'}
    drive = {**base, 'LLAMA_MOE_DRIVE': '1', 'LLAMA_MOE_DRIVE_ALL': '1', 'LLAMA_MOE_RAM_CACHE_MIB': '16'}
    small = lambda c: [('/completion', {'prompt': [1000 + (i*37 + c*11 + k*5) % 900 for i in range(27)], 'n_predict': 24, 'ignore_eos': True, 'cache_prompt': False}) for k in range(3)]
    copied = lambda t: sum(int(n) for n in re.findall(r'layer copies read (\d+) runs from the drive', t)[-1:])
    words = lambda o: [[r['content'] for r in c] for c in o]
    plain, _  = serve(card, base, [small(0)])
    off, loff = serve(card, drive, [small(0)])
    on, lon   = serve(card, {**drive, 'GGML_MOE_OFFLOAD_MIN_BATCH': '2'}, [small(0)])
    check('off: a 27-token prompt goes past the drive tier', copied(loff) == 0, str(copied(loff)))
    check('on: the drive tier reads its experts', copied(lon) > 0, str(copied(lon)))
    check('same words plain, off and on', words(plain) == words(off) == words(on))
    two, ltwo = serve(card, {**drive, 'GGML_MOE_OFFLOAD_MIN_BATCH': '2'}, [small(0), small(1)])
    alone, _  = serve(card, base, [small(1)])
    check('two chats at once: same words as each alone', words(two) == [words(plain)[0], words(alone)[0]])
finally:
    rpc.kill(); rpc.wait()

# part 2
ds = os.path.join(WORK, 'deepseek-vocab.gguf')
if not os.path.exists(ds): make_deepseek(ds)
S = lambda n: {'role': 'system', 'content': ' '.join(f'Rule {i}: be kind to fox number {i}.' for i in range(n))}
U = lambda s: {'role': 'user', 'content': s}
A = {'role': 'assistant', 'content': 'It is four.'}
F = ' '.join(f'Fact {i}: the shelf {i} is blue.' for i in range(60))
def chats(n):
    return [('/v1/chat/completions', {'max_tokens': 8, 'messages': [S(n), U(F + ' What is two plus two?')]}),
            ('/v1/chat/completions', {'max_tokens': 8, 'messages': [S(n), U(F + ' What is two plus two?'), A, U('And three plus three?')]}),
            ('/v1/chat/completions', {'max_tokens': 8, 'messages': [S(n), U('Something else: what is five plus five?')]})]
args = ['-m', ds, '-c', '8192', '-ub', '2048', '-b', '2048', '--jinja', '--chat-template', 'chatml']
cuts  = lambda t: [int(n) for n in re.findall(r'created context checkpoint \d+ of \d+ \(pos_min = -?\d+, pos_max = -?\d+, n_tokens = (\d+)', t)]
reads = lambda o: [r['timings']['prompt_n'] for r in o[0]]
for n, name in ((1, 'short'), (40, 'long')):
    off, loff = serve(args, {}, [chats(n)])
    on, lon   = serve(args, {'LLAMA_CKPT_MIN_PIECE': '64'}, [chats(n)])
    print(f'  {name} system text: saved points off {cuts(loff)}, on {cuts(lon)}; tokens read off {reads(off)}, on {reads(on)}')
    if n == 1:
        check('short system text, off: the prompt is cut within 64 tokens', cuts(loff)[0] < 64, str(cuts(loff)))
        check('short system text, on: it is not', len(cuts(lon)) > 0 and cuts(loff)[0] not in cuts(lon), str(cuts(lon)))
    else:
        check('long system text: still cut at the question', cuts(lon)[:1] == cuts(loff)[:1] and cuts(lon)[0] >= 64, f'{cuts(lon)} {cuts(loff)}')
    check(f'{name} system text: later questions read at most 64 tokens more', all(b <= a + 64 for a, b in zip(reads(off), reads(on))), f'{reads(off)} {reads(on)}')
print('all passed' if not fails else f'{fails} failed')
sys.exit(1 if fails else 0)
