#!/usr/bin/env python3
# Lamplight 0048 test: borrowed reading (LLAMA_MOE_CACHE_BORROW=1). Reading steps bigger than -ub borrow the MoE
# cache's coldest slots for working memory; nothing is freed or allocated at a switch. The cache needs a card, so a
# stand-in card runs on this machine (ggml-rpc-server; build the checkout with GGML_RPC=ON). It checks that:
#   - it turns on, measures each step and picks a bigger reading step than -ub
#   - a second long read after writing moves the hot experts out of the lent slots (or drops them) and says so
#   - the words are the same as a plain run that owns that bigger step's working memory (same step, same words),
#     over two long reads with writing in between
#   - it stays on next to the CPU share (0058) and refuses (NOT USED) next to the old lend switch, and the words are those of a plain run
#   - 0346: after 0339's split every run lends (all groups), LLAMA_MOE_CACHE_BORROW_ALL_GROUPS=0 keeps one
#   - 0348: groups that can't be laid out slot by slot are left out of the lending and the rest still lend; same words
#   - 0339: past a Vulkan shader's span it lends the first bank only, and LLAMA_MOE_CACHE_GROUP_MAX_MIB splits the cache so
#     it lends every bank again; same words (GUPPI is off and Vulkan cards hidden: the stand-in card is the only card)
#   python3 lamplight/tests/moe-borrow.py <llama.cpp checkout with the patches, built with GGML_RPC=ON> [work folder]
import json, os, re, subprocess, sys, tempfile, time, urllib.request
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: moe-borrow.py <llama.cpp checkout, built> [work folder]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='borrow-')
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
P1 = ' '.join(f'apple{i} river{i % 7}' for i in range(500))
P2 = ' '.join(f'stone{i % 13} cloud{i}' for i in range(450))
RPORT = 50241
rpc = subprocess.Popen([os.path.join(BIN, 'ggml-rpc-server'), '-p', str(RPORT)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(1.5)
fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''))
    fails += not ok
def serve(tag, env, ub, b='2048', share='0', cache='24', port=50242, model=None):
    log = os.path.join(WORK, f'{tag}.log')
    p = subprocess.Popen([os.path.join(BIN, 'llama-server'), '-m', model or brain, '--rpc', f'127.0.0.1:{RPORT}', '-ngl', '99', '--n-cpu-moe', '4',
                          '--moe-cache-mib', cache, '--moe-cache-cpu-share', share, '-c', '4096', '-np', '1', '-t', '2',
                          '-b', b, '-ub', str(ub), '--port', str(port), '-lv', '4', '--no-warmup'] + (['--no-repack'] if model else []),
                         stdout=subprocess.DEVNULL, stderr=open(log, 'w'), env={**os.environ, 'LLAMA_GUPPI': '0', 'GGML_VK_VISIBLE_DEVICES': '', **env})
    for _ in range(300):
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
            words.append(json.loads(urllib.request.urlopen(req, timeout=300).read())['content'])
    except Exception as e:
        words.append(f'ERROR {e}')
    p.terminate()
    try: p.wait(timeout=20)
    except Exception: p.kill()
    return words, open(log, errors='replace').read()
try:
    on, err = serve('borrow', {'LLAMA_MOE_CACHE_BORROW': '1'}, 64)
    step = re.findall(r'borrowed reading: reading step (\d+) \(own (\d+)\)', err)
    check('borrowing turns on', 'borrowed reading on' in err, err[-400:])
    check('it measures the steps', 'borrowed reading: step    64 needs' in err)
    big = int(step[-1][0]) if step else 0
    check('it picks a reading step bigger than -ub 64', big > 64, f'{step}')
    check('a region is made with the cache behind the working memory', 'borrowed reading: region' in err)
    moved = re.findall(r'MiB lent \((\d+) slots\): (\d+) experts moved on the card, (\d+) dropped', err)
    check('the second long read empties the lent slots (moves or drops) and says so', len(moved) > 0 and any(int(m[1]) + int(m[2]) > 0 for m in moved), f'{moved}')
    rw = re.findall(r'rewarm put back (\d+) of (\d+) dropped experts', err)
    check('0056: the experts a read dropped are put back before writing', any(int(a) > 0 for a, _ in rw) or not any(int(m[2]) > 0 for m in moved), f'{rw} {moved}')
    check('both answers came back', len(on) == 2 and not any(w.startswith('ERROR') for w in on), f'{on}')
    plain, perr = serve('plain-big', {}, big if big else 64, cache='24')
    check('the same words as a plain run reading at that step', on == plain, f'{on} vs {plain}')
    norw, _ = serve('borrow-norewarm', {'LLAMA_MOE_CACHE_BORROW': '1', 'LLAMA_MOE_CACHE_REWARM': '0'}, 64)
    check('0056: rewarm changes no words (same as with it off)', norw == on, f'{norw} vs {on}')
    _, err2 = serve('borrow-share', {'LLAMA_MOE_CACHE_BORROW': '1'}, 64, share='0.5')
    check('0058: next to the CPU share it stays on (moe-borrow-doorbell.py checks its words)', 'borrowed reading on' in err2 and 'LLAMA_MOE_CACHE_BORROW NOT USED' not in err2)
    w3, err3 = serve('borrow-lend', {'LLAMA_MOE_CACHE_BORROW': '1', 'LLAMA_MOE_CACHE_LEND': '48'}, 64)
    w3p, _ = serve('plain-lend', {'LLAMA_MOE_CACHE_LEND': '48'}, 64)
    check('next to LLAMA_MOE_CACHE_LEND it says NOT USED and answers as the lend run', 'LLAMA_MOE_CACHE_BORROW NOT USED' in err3 and w3 == w3p, f'{w3} vs {w3p}')
    # 0052: banks of different types (Q4_K gates, Q8_0 downs, 144 and 34 byte blocks). The card's kernels take the
    # expert stride in blocks of each type, so the striped slot is padded to whole blocks; the words stay the same.
    mixed = os.path.join(WORK, 'moe-wide-q4k-q8down.gguf')
    if not os.path.exists(mixed):
        subprocess.run([os.path.join(BIN, 'llama-quantize'), '--tensor-type', 'ffn_down_exps=q8_0', brain, mixed, 'Q4_K_M'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    mon, merr = serve('borrow-mixed', {'LLAMA_MOE_CACHE_BORROW': '1'}, 64, cache='12', model=mixed)
    mstep = re.findall(r'borrowed reading: reading step (\d+) \(own (\d+)\)', merr)
    check('mixed block types: every bank is lent, padded to whole blocks', 'every bank, laid out slot by slot, padded to whole blocks' in merr, merr[-600:])
    mbig = int(mstep[-1][0]) if mstep else 64
    mplain, _ = serve('plain-mixed', {}, mbig, cache='12', model=mixed)
    check('mixed block types: the same words as a plain run at that step', mbig > 64 and mon == mplain and len(mon) == 2 and not any(w.startswith('ERROR') for w in mon), f'{mon} vs {mplain}')
    w4, _ = serve('plain-own', {}, 64)
    # 0066: no step bigger than the own one fits (here: not allowed past 64), so borrowing turns itself off, unstriped
    w5, err5 = serve('borrow-nogrow', {'LLAMA_MOE_CACHE_BORROW': '1', 'LLAMA_MOE_CACHE_BORROW_UB': '64'}, 64)
    check('0066: with no bigger step, borrowing turns itself off and the words are a plain -ub 64 run\'s', 'so borrowing is turned off' in err5 and 'borrowed reading off:' in err5 and 'borrowed reading: region' in err5 and w5 == w4, f'{w5} vs {w4} {err5[-500:]}')
    # 0339: on Vulkan a striped bank spans its whole group, and a shader reads at most 4 GiB of one tensor. The test key
    # LLAMA_MOE_CACHE_BORROW_TEST_VK_SPAN=N (bytes) puts that limit on the stand-in card. Past it, the first bank alone is
    # lent; LLAMA_MOE_CACHE_GROUP_MAX_MIB splits the cache into runs of whole layers so every bank can be lent again.
    w6, err6 = serve('borrow-span', {'LLAMA_MOE_CACHE_BORROW': '1', 'LLAMA_MOE_CACHE_BORROW_TEST_VK_SPAN': '1'}, 64)
    s6 = re.findall(r'borrowed reading: reading step (\d+) \(own (\d+)\)', err6)
    p6, _ = serve('plain-span', {}, int(s6[-1][0]) if s6 else 64)
    check('0339: past the Vulkan span it lends the first bank only, same words as a plain run at its step',
          'lends the first bank only: laid out slot by slot a bank would span' in err6 and len(w6) == 2 and w6 == p6, f'{w6} vs {p6}')
    w7, err7 = serve('borrow-split', {'LLAMA_MOE_CACHE_BORROW': '1', 'LLAMA_MOE_CACHE_BORROW_TEST_VK_SPAN': str(12 << 20), 'LLAMA_MOE_CACHE_GROUP_MAX_MIB': '8'}, 64)
    s7 = re.findall(r'borrowed reading: reading step (\d+) \(own (\d+)\)', err7)
    p7, _ = serve('plain-split', {}, int(s7[-1][0]) if s7 else 64)
    check('0339: LLAMA_MOE_CACHE_GROUP_MAX_MIB splits the cache and every bank of the lent run is lent again',
          'is split into' in err7 and 'lends the first bank only' not in err7 and 'borrowed reading: region' in err7 and s7 and int(s7[-1][0]) > 64, err7[-600:])
    check('0339: split, the same words as a plain run at its step', len(w7) == 2 and not any(w.startswith('ERROR') for w in w7) and w7 == p7, f'{w7} vs {p7}')
    check('0346: after the split every run lends (all groups)', 'borrowed reading lends from all' in err7, err7[-600:])
    w8, err8 = serve('borrow-split-one', {'LLAMA_MOE_CACHE_BORROW': '1', 'LLAMA_MOE_CACHE_BORROW_TEST_VK_SPAN': str(12 << 20), 'LLAMA_MOE_CACHE_GROUP_MAX_MIB': '8',
                                          'LLAMA_MOE_CACHE_BORROW_ALL_GROUPS': '0'}, 64)
    check('0346: LLAMA_MOE_CACHE_BORROW_ALL_GROUPS=0 keeps one run lending', 'is split into' in err8 and 'borrowed reading lends from all' not in err8, err8[-400:])
    # 0348: a brain whose layers differ in block types (downs Q8_0 in layers 0-1, Q6_K in layers 2-3, Q4_K gates and ups):
    # the Q6_K layers' slot can't be laid out slot by slot without too much padding. They are left out of the lending
    # and the other groups still lend (before: the first group alone), with the same words as a plain run at that step.
    layers = os.path.join(WORK, 'moe-wide-layers.gguf')
    if not os.path.exists(layers):
        subprocess.run([os.path.join(BIN, 'llama-quantize'), '--tensor-type', r'blk\.[01]\.ffn_down_exps=q8_0', '--tensor-type', r'blk\.[23]\.ffn_down_exps=q6_k',
                        '--tensor-type', 'ffn_gate_exps=q4_k', '--tensor-type', 'ffn_up_exps=q4_k', brain, layers, 'Q4_K_M'],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    w9, err9 = serve('borrow-skip', {'LLAMA_MOE_CACHE_BORROW': '1', 'LLAMA_MOE_CACHE_GROUP_MAX_MIB': '4'}, 64, model=layers)
    s9 = re.findall(r'borrowed reading: reading step (\d+) \(own (\d+)\)', err9)
    l9 = re.findall(r'up to ([0-9.]+) MiB lent', err9)
    w10, err10 = serve('borrow-noskip', {'LLAMA_MOE_CACHE_BORROW': '1', 'LLAMA_MOE_CACHE_GROUP_MAX_MIB': '4', 'LLAMA_MOE_CACHE_BORROW_SKIP_GROUPS': '0'}, 64, model=layers)
    l10 = re.findall(r'up to ([0-9.]+) MiB lent', err10)
    check('0348: groups that can\'t be laid out slot by slot are left out, the rest lend (all groups)',
          'out of the lending' in err9 and 'borrowed reading lends from all' in err9 and 'ALL_GROUPS NOT USED' not in err9, err9[-600:])
    check('0348: it lends more than the first group alone (LLAMA_MOE_CACHE_BORROW_SKIP_GROUPS=0)',
          bool(l9) and bool(l10) and float(l9[0]) > float(l10[0]) and 'ALL_GROUPS NOT USED' in err10, f'{l9} vs {l10}')
    p9, _ = serve('plain-skip', {}, int(s9[-1][0]) if s9 else 64, model=layers)
    check('0348: the same words as a plain run at its step', len(w9) == 2 and not any(w.startswith('ERROR') for w in w9) and w9 == p9 and s9 and int(s9[-1][0]) > 64, f'{w9} vs {p9} {s9}')
    w11, err11 = serve('borrow-skip-one', {'LLAMA_MOE_CACHE_BORROW': '1', 'LLAMA_MOE_CACHE_BORROW_ALL_GROUPS': '1'}, 64, model=layers)
    s11 = re.findall(r'borrowed reading: reading step (\d+) \(own (\d+)\)', err11)
    p11, _ = serve('plain-skip-one', {}, int(s11[-1][0]) if s11 else 64, model=layers)
    check('0348: one group left that can be laid out slot by slot lends alone, same words as a plain run at its step',
          'lends one group, laid out slot by slot' in err11 and w11 == p11 and len(w11) == 2 and not any(w.startswith('ERROR') for w in w11), f'{w11} vs {p11}')
    print(f'info: reading step {big}; borrowed words same as -ub 64 plain: {w4 == on}')
finally:
    rpc.kill()
print('ALL PASS' if fails == 0 else f'{fails} FAILED')
sys.exit(1 if fails else 0)
