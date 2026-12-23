#!/usr/bin/env python3
# Lamplight 0339 test: Vulkan uploads from plain RAM through a host ring without a wait per piece
# (GGML_VK_UPLOAD_RING_MIB), and 0057's pinned ring on Vulkan (LLAMA_MOE_PINNED_UPLOAD=1 with LLAMA_MOE_PINNED_UPLOAD_VK=1).
# 0354: Vulkan's op timer (GGML_VK_PERF_LOGGER) runs next to the pinned ring.
# Runs on any Vulkan device (in the cloud: Mesa's llvmpipe, VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json).
# A wide tiny MoE brain keeps its experts in RAM (--n-cpu-moe) with the MoE cache, so writing uploads misses from RAM
# and long reads upload whole layers of experts. It checks that:
#   - off (no keys): no ring lines, the plain words
#   - the upload ring alone: uploads go through it, the same words; a tiny 1 MiB ring (many wraps) the same words
#   - the pinned ring on Vulkan: it turns on with pinned memory, long reads go through it, the same words
#   - both together: the same words
#   python3 lamplight/tests/vk-upload-ring.py <checkout> <folder with llama-server built with GGML_VULKAN=ON> [work folder]
import json, os, re, subprocess, sys, tempfile, time, urllib.request
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 2 else sys.exit('usage: vk-upload-ring.py <checkout> <bin folder> [work folder]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
BIN = os.path.abspath(sys.argv[2])
WORK = os.path.abspath(sys.argv[3]) if len(sys.argv) > 3 else tempfile.mkdtemp(prefix='vkring-')
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType

def make_moe(out):
    vocab = GGUFReader(os.path.join(SRC, 'models', 'ggml-vocab-qwen2.gguf'))
    E, L, D, H, HKV, HD, FF, used = 32, 4, 256, 4, 2, 64, 512, 4
    w = GGUFWriter(out, 'qwen3moe')
    w.add_context_length(4096); w.add_embedding_length(D); w.add_block_count(L)
    w.add_feed_forward_length(FF); w.add_head_count(H); w.add_head_count_kv(HKV)
    w.add_key_length(HD); w.add_value_length(HD)
    w.add_rope_freq_base(10000.0); w.add_layer_norm_rms_eps(1e-6)
    w.add_expert_count(E); w.add_expert_used_count(used); w.add_expert_feed_forward_length(FF)
    w.add_file_type(1)
    n_vocab = 0
    for f in vocab.fields.values():
        if not f.name.startswith('tokenizer.'): continue
        t = f.types[0]
        if t == GGUFValueType.ARRAY:
            vals = f.contents(); w.add_array(f.name, vals)
            if f.name == 'tokenizer.ggml.tokens': n_vocab = len(vals)
        else:
            w.add_key_value(f.name, f.contents(), t)
    rng = np.random.default_rng(7)
    def r(*shape, s=0.08, dt=np.float16): return (rng.standard_normal(shape) * s).astype(dt)
    w.add_tensor('token_embd.weight', r(n_vocab, D, s=0.5))
    w.add_tensor('output_norm.weight', np.ones(D, np.float32))
    w.add_tensor('output.weight', r(n_vocab, D, s=0.5))
    for i in range(L):
        p = f'blk.{i}.'
        w.add_tensor(p+'attn_norm.weight', np.ones(D, np.float32))
        w.add_tensor(p+'attn_q.weight', r(H*HD, D)); w.add_tensor(p+'attn_k.weight', r(HKV*HD, D)); w.add_tensor(p+'attn_v.weight', r(HKV*HD, D))
        w.add_tensor(p+'attn_output.weight', r(D, H*HD))
        w.add_tensor(p+'attn_q_norm.weight', np.ones(HD, np.float32)); w.add_tensor(p+'attn_k_norm.weight', np.ones(HD, np.float32))
        w.add_tensor(p+'ffn_norm.weight', np.ones(D, np.float32))
        w.add_tensor(p+'ffn_gate_inp.weight', r(E, D, s=0.6, dt=np.float32))
        w.add_tensor(p+'ffn_gate_exps.weight', r(E, FF, D, s=0.3)); w.add_tensor(p+'ffn_up_exps.weight', r(E, FF, D, s=0.3)); w.add_tensor(p+'ffn_down_exps.weight', r(E, D, FF, s=0.3))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

os.makedirs(WORK, exist_ok=True)
brain = os.path.join(WORK, 'moe-wide.gguf')
if not os.path.exists(brain): make_moe(brain)
P1 = ' '.join(f'apple{i} river{i % 7}' for i in range(500))
P2 = ' '.join(f'stone{i % 13} cloud{i}' for i in range(450))
fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''))
    fails += not ok
def serve(tag, env, ub='512', cache='24', port=50262):
    log = os.path.join(WORK, f'{tag}.log')
    args = [os.path.join(BIN, 'llama-server'), '-m', brain, '-dev', 'Vulkan0', '-ngl', '99', '--n-cpu-moe', '4',
            '-c', '4096', '-np', '1', '-t', '2', '-b', '2048', '-ub', ub, '--port', str(port), '-lv', '4', '--no-warmup']
    if cache: args += ['--moe-cache-mib', cache, '--moe-cache-cpu-share', '0']
    base = {k: v for k, v in os.environ.items() if not k.startswith(('LLAMA_', 'GGML_VK_UPLOAD'))}
    p = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=open(log, 'w'), env={**base, **env})
    for _ in range(600):
        try:
            urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=1).read(); break
        except Exception:
            if p.poll() is not None: break
            time.sleep(0.3)
    words = []
    try:
        for prompt in (P1, P2):
            body = json.dumps({'prompt': prompt, 'n_predict': 40, 'temperature': 0, 'cache_prompt': False}).encode()
            req = urllib.request.Request(f'http://127.0.0.1:{port}/completion', data=body, headers={'Content-Type': 'application/json'})
            words.append(json.loads(urllib.request.urlopen(req, timeout=600).read())['content'])
    except Exception as e:
        words.append(f'ERROR {e}')
    p.terminate()
    try: p.wait(timeout=30)
    except Exception: p.kill()
    return words, open(log, errors='replace').read()
def upring(err):
    m = re.findall(r'upload ring \(0339\): ([\d.]+) MiB in (\d+) uploads without a wait, (\d+) wraps', err)
    return (float(m[-1][0]), int(m[-1][1]), int(m[-1][2])) if m else (0.0, 0, 0)
def pinring(err):
    m = re.findall(r'llama_pinned_upload: ([\d.]+) MiB in (\d+) pieces', err)
    return (float(m[-1][0]), int(m[-1][1])) if m else (0.0, 0)
RING = {'GGML_VK_UPLOAD_RING_MIB': '64'}
PIN = {'LLAMA_MOE_PINNED_UPLOAD': '1', 'LLAMA_MOE_PINNED_UPLOAD_VK': '1'}
plain, perr = serve('plain', {})
check('a plain run answers', len(plain) == 2 and not any(w.startswith('ERROR') for w in plain), f'{plain} {perr[-300:]}')
check('off: no upload ring', upring(perr)[1] == 0 and 'host ring without waiting' not in perr)
on, err = serve('ring', RING)
mib, n, wraps = upring(err)
check('the upload ring turns on and uploads go through it', 'through a 64 MiB host ring without waiting (0339)' in err and n > 0, f'{mib} MiB, {n} uploads; {err[-400:]}')
check('upload ring: the same words as a plain run', on == plain, f'{on} vs {plain}')
tiny, terr = serve('ring-1mib', {'GGML_VK_UPLOAD_RING_MIB': '1'})
tmib, tn, twraps = upring(terr)
check('a 1 MiB ring: wraps, the same words', twraps > 0 and tiny == plain, f'{tn} uploads, {twraps} wraps, {tiny}')
nu, nerr = serve('pinned-off', {'LLAMA_MOE_PINNED_UPLOAD': '1'})
check('the pinned ring without its Vulkan key: NOT USED, plain words', 'pinned upload NOT USED' in nerr and nu == plain, nerr[-300:])
pin, pe = serve('pinned', PIN)
pmib, pn = pinring(pe)
check('the pinned ring turns on with Vulkan pinned memory', 'of pinned memory' in pe and 'llama_pinned_upload: long reads upload from RAM' in pe, pe[-400:])
check('long reads go through the pinned ring', pn > 0, f'{pmib} MiB, {pn} pieces')
check('pinned ring: the same words as a plain run', pin == plain, f'{pin} vs {plain}')
# 0354: Vulkan's op timer (GGML_VK_PERF_LOGGER) with the pinned ring: the ring leaves its uploads queued before a graph,
# which tripped the timer's assert; now it times the graph after them. Same words (the timer only waits more).
perf, pfe = serve('pinned-perf', {**PIN, 'GGML_VK_PERF_LOGGER': '1', 'GGML_VK_PERF_LOGGER_FREQUENCY': '4'})
check('0354: the op timer runs next to the pinned ring (no assert, timings printed)', 'Vulkan Timings:' in pfe and 'GGML_ASSERT' not in pfe and pinring(pfe)[1] > 0, pfe[-400:])
check('0354: op timer + pinned ring: the same words as a plain run', perf == plain, f'{perf} vs {plain}')
both, be = serve('both', {**RING, **PIN})
check('both: the same words as a plain run', both == plain, f'{both} vs {plain}')
print(f'info: upload ring {mib:.1f} MiB in {n} uploads ({wraps} wraps); 1 MiB ring {tn} uploads ({twraps} wraps); pinned ring {pmib:.1f} MiB in {pn} pieces')
print('ALL PASS' if fails == 0 else f'{fails} FAILED')
sys.exit(1 if fails else 0)
