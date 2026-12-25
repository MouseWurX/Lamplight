#!/usr/bin/env python3
# Lamplight 0061 test: the cache fills the card (LLAMA_MOE_CACHE_FILL=1): the MoE cache grows into the card memory
# still free after the weights and the chat memory, less a spare. The stand-in card (ggml-rpc-server) says it has this
# machine's free memory, so a spare of 0 grows the cache and a spare bigger than any machine keeps the size asked for.
# It checks that the cache grows, the words stay a plain run's, and a huge spare keeps the size. 0072: the first
# reserve measures the working memory and, on a card with no room left for it, shrinks the cache by that much. 0536: a brain
# whose experts have no fast batch kernel on CUDA leaves the scratch of such a read free too (needs llama-quantize).
#   python3 lamplight/tests/moe-cache-fill.py <llama.cpp checkout with the patches, built with GGML_RPC=ON> [work folder]
import json, os, re, subprocess, sys, tempfile, time, urllib.request
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: moe-cache-fill.py <llama.cpp checkout, built> [work folder]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='fill-')
BIN = os.path.join(SRC, 'build', 'bin')
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType

def make_moe(out):
    # wide experts, so the cache is big next to the working memory, as on a real brain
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
P1 = ' '.join(f'apple{i} river{i % 7}' for i in range(300))
P2 = ' '.join(f'stone{i % 13} cloud{i}' for i in range(400))
RPORT = 50281
rpc = subprocess.Popen([os.path.join(BIN, 'ggml-rpc-server'), '-p', str(RPORT)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(1.5)
fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''))
    fails += not ok
def serve(tag, env, extra=(), port=50282, model=None):
    log = os.path.join(WORK, f'{tag}.log')
    p = subprocess.Popen([os.path.join(BIN, 'llama-server'), '-m', model or brain, '--rpc', f'127.0.0.1:{RPORT}', '-ngl', '99', '--n-cpu-moe', '4',
                          '--moe-cache-mib', '24', '--moe-cache-cpu-share', '0', '-c', '4096', '-np', '1', '-t', '2',
                          '-b', '2048', '-ub', '64', '--port', str(port), '-lv', '4', '--no-warmup', *extra],
                         stdout=subprocess.DEVNULL, stderr=open(log, 'w'),
                         env={**os.environ, 'LLAMA_GUPPI': '0', 'LLAMA_MOE_CACHE_LOG_EVERY': '200', **env})  # the engine alone (GUPPI is on by default)
    for _ in range(300):
        try:
            urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=1).read(); break
        except Exception:
            if p.poll() is not None: break
            time.sleep(0.3)
    words = []
    try:
        for prompt, n in ((P1, 40), (P2, 120)):
            body = json.dumps({'prompt': prompt, 'n_predict': n, 'temperature': 0, 'cache_prompt': False, 'ignore_eos': True}).encode()
            req = urllib.request.Request(f'http://127.0.0.1:{port}/completion', data=body, headers={'Content-Type': 'application/json'})
            words.append(json.loads(urllib.request.urlopen(req, timeout=600).read())['content'])
    except Exception as e:
        words.append(f'ERROR {e}')
    p.terminate()
    try: p.wait(timeout=20)
    except Exception: p.kill()
    return words, open(log, errors='replace').read()
def runs(err):
    r = re.findall(r'drive tier: (\d+) runs read from the drive \(([\d.]+) MiB, [\d.]+ MiB/s while reading\), (\d+) misses were in RAM, (\d+) ring waits', err)
    return [tuple(int(float(x)) for x in t) for t in r]
try:
    plain, _ = serve('plain', {})
    check('the plain run answers', len(plain) == 2 and not any(w.startswith('ERROR') for w in plain), f'{plain}')
    on, err = serve('fill', {'LLAMA_MOE_CACHE_FILL': '1', 'LLAMA_MOE_CACHE_FILL_SPARE_MIB': '0'})
    m = re.search(r'MoE cache fills the card: (\d+) MiB instead of (\d+)', err)
    check('the cache grows into the free card memory', m is not None and int(m.group(1)) > int(m.group(2)), err[-600:])
    check('the words of a plain run', on == plain, f'{on} vs {plain}')
    # Lamplight 0072: the first reserve measures the working memory and checks it fits beside the filled cache
    check('the working memory is measured beside the filled cache', re.search(r'MoE cache fill: the working memory \((\d+) MiB\) (fits|doesn)', err) is not None, err[-600:])
    # a card that turns out to have no room left for the working memory: the cache shrinks by that much, same words
    sh, serr = serve('fill-shrink', {'LLAMA_MOE_CACHE_FILL': '1', 'LLAMA_MOE_CACHE_FILL_SPARE_MIB': '0', 'LLAMA_MOE_CACHE_FILL_TEST_FREE_MIB': '0'}, ('-ub', '512'))
    ms = re.search(r'the working memory \((\d+) MiB\) doesn.t fit beside the cache, so the cache shrinks from (\d+) to (\d+) MiB', serr)
    check('a card with no room left shrinks the cache by the working memory', ms is not None and int(ms.group(3)) < int(ms.group(2))
          and int(ms.group(3)) >= 24 and int(ms.group(2)) - int(ms.group(3)) >= int(ms.group(1)) - 1, serr[-600:])
    check('the shrunk cache gives the words of a plain run', sh == plain, f'{sh} vs {plain}')
    # Lamplight 0085: borrowed reading is checked too (its own step's working memory), and a bigger fill step leaves room for it
    bs, berr = serve('fill-borrow-shrink', {'LLAMA_MOE_CACHE_FILL': '1', 'LLAMA_MOE_CACHE_FILL_SPARE_MIB': '0', 'LLAMA_MOE_CACHE_FILL_TEST_FREE_MIB': '0',
                                            'LLAMA_MOE_CACHE_BORROW': '1'}, ('-ub', '512'))
    mb = re.search(r'the working memory \((\d+) MiB\) doesn.t fit beside the cache, so the cache shrinks from (\d+) to (\d+) MiB', berr)
    check('with borrowed reading too: the cache shrinks, borrowing still runs, the same words as plain',
          mb is not None and int(mb.group(3)) < int(mb.group(2)) and 'borrowed reading NOT USED' not in berr and bs == plain, berr[-600:])
    w1 = re.search(r'the working memory \((\d+) MiB\)', serr)
    st, sterr = serve('fill-step', {'LLAMA_MOE_CACHE_FILL': '1', 'LLAMA_MOE_CACHE_FILL_SPARE_MIB': '0', 'LLAMA_MOE_CACHE_FILL_TEST_FREE_MIB': '0',
                                    'LLAMA_MOE_CACHE_FILL_STEP': '2048'}, ('-ub', '512'))
    w2 = re.search(r'the working memory \((\d+) MiB\)', sterr)
    check('LLAMA_MOE_CACHE_FILL_STEP=2048 at -ub 512 measures the bigger step, the same words', w1 is not None and w2 is not None and
          int(w2.group(1)) > int(w1.group(1)) and st == plain, f'{w1 and w1.group(1)} vs {w2 and w2.group(1)}')
    # Lamplight 0503: a step whose working memory would take more than half of the cache halves once (GUPPI's key)
    hv, herr = serve('fill-halve', {'LLAMA_MOE_CACHE_FILL': '1', 'LLAMA_MOE_CACHE_FILL_SPARE_MIB': '0', 'LLAMA_MOE_CACHE_FILL_TEST_FREE_MIB': '0',
                                    'LLAMA_MOE_CACHE_FILL_HALVE_STEP': '1'}, ('-ub', '2048', '--moe-cache-mib', '2'))
    mh = re.search(r'MoE cache fill: reading step (\d+) -> (\d+), so the cache keeps (\d+) MiB instead of (\d+)', herr)
    check('0503: the step halves when its working memory would take more than half of the cache, and the cache keeps more',
          mh is not None and int(mh.group(2)) * 2 == int(mh.group(1)) and int(mh.group(3)) > int(mh.group(4)) and not any(w.startswith('ERROR') for w in hv), herr[-900:])
    hn, hnerr = serve('fill-halve-off', {'LLAMA_MOE_CACHE_FILL': '1', 'LLAMA_MOE_CACHE_FILL_SPARE_MIB': '0', 'LLAMA_MOE_CACHE_FILL_TEST_FREE_MIB': '0'},
                      ('-ub', '2048', '--moe-cache-mib', '2'))
    check('0503: without the key the step stays', 'reading step 2048 ->' not in hnerr and re.search(r'doesn.t fit beside the cache', hnerr) is not None, hnerr[-600:])
    # Lamplight 0536: TQ1_0, like IQ1_M, has no batch kernel on CUDA. The stand-in card is not CUDA, so the key turns the count on
    slow = os.path.join(WORK, 'moe-wide-tq1.gguf')
    if not os.path.exists(slow):
        subprocess.run([os.path.join(BIN, 'llama-quantize'), brain, slow, 'TQ1_0'], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    full = {'LLAMA_MOE_CACHE_FILL': '1', 'LLAMA_MOE_CACHE_FILL_SPARE_MIB': '0', 'LLAMA_MOE_CACHE_FILL_TEST_FREE_MIB': '0'}
    def shrunk(e):
        m = re.search(r'the working memory \((\d+) MiB\) doesn.t fit beside the cache, so the cache shrinks from (\d+) to (\d+) MiB', e)
        return [int(x) for x in m.groups()] if m else [0, 0, 0]
    n0, e0 = serve('slow-off', full, ('-ub', '512'), model=slow)
    n1, e1 = serve('slow-on', {**full, 'LLAMA_MOE_CACHE_FILL_SCRATCH': '1'}, ('-ub', '512'), model=slow)
    want = (512*4*(256 + 512)*4 + 2*512*4*4 + (256*512 + 512*(256 + 512))*2) / 1048576
    check('0536: experts without a fast batch kernel: the fill leaves their scratch too, same words',
          'leaves' not in ''.join(x for x in e0.splitlines() if 'cache fill' in x) and shrunk(e1)[0] > 0 and abs(shrunk(e1)[0] - shrunk(e0)[0] - want) <= 1.5
          and n0 == n1 and not any(w.startswith('ERROR') for w in n0), f'{shrunk(e0)} {shrunk(e1)} want +{want:.1f}')
    _, e2 = serve('fast-on', {**full, 'LLAMA_MOE_CACHE_FILL_SCRATCH': '1'}, ('-ub', '512'))
    check('0536: experts with a fast batch kernel: nothing more is left', shrunk(e2) == shrunk(serr) and shrunk(e2)[0] > 0, f'{shrunk(serr)} {shrunk(e2)}')
    kept, kerr = serve('fill-kept', {'LLAMA_MOE_CACHE_FILL': '1', 'LLAMA_MOE_CACHE_FILL_SPARE_MIB': '100000000'})
    check('a spare bigger than the card keeps the size asked for, same words', 'MoE cache fill: no more card memory free' in kerr and kept == plain, kerr[-400:])
finally:
    rpc.kill()
print('ALL PASS' if fails == 0 else f'{fails} FAILED')
sys.exit(1 if fails else 0)
