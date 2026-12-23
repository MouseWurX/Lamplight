#!/usr/bin/env python3
# Lamplight 0466 share-work test (LLAMA_SHARE_COMPUTE_BUFFERS=1): a guesser's graphs run in the main brain's working
# memory. Tiny random brains, nothing downloaded; a stand-in card runs on this machine (ggml-rpc-server; build the checkout
# with GGML_RPC=ON). It checks that:
#   - a draft brain beside a brain with experts writes the same greedy words with the key and without, plain, with ready
#     graphs (LLAMA_GRAPH_SLOTS=8), and while long reads borrow the expert cache's slots (0048), and says it shares
#   - the guesser stays inside what the working memory owns when it borrows; one that needs more keeps its own buffers,
#     says NOT SHARED, and writes the same words
#   - without the key nothing changes
#   python3 lamplight/tests/share-work.py <llama.cpp checkout with the patches, built with GGML_RPC=ON> [work folder]
# With an MTP head: run mtp-trees.py, draft-window.py and upstream-qwen4-fixes.py with the key set.
import json, os, re, subprocess, sys, tempfile, time, urllib.request
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: share-work.py <llama.cpp checkout, built> [work folder]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='share-')
os.makedirs(WORK, exist_ok=True)
BIN = os.path.join(SRC, 'build', 'bin')
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''), flush=True)
    fails += not ok

VOCAB = GGUFReader(os.path.join(SRC, 'models', 'ggml-vocab-qwen2.gguf'))
def make(out, L, E): # E experts (0: a dense brain); the draft is the brain's first layers without experts, same words and head
    D, H, HKV, HD, FF, used = 256, 4, 2, 64, 512, 4
    w = GGUFWriter(out, 'qwen3moe' if E else 'qwen3')
    w.add_context_length(4096); w.add_embedding_length(D); w.add_block_count(L)
    w.add_feed_forward_length(FF); w.add_head_count(H); w.add_head_count_kv(HKV)
    w.add_key_length(HD); w.add_value_length(HD)
    w.add_rope_freq_base(10000.0); w.add_layer_norm_rms_eps(1e-6)
    if E:
        w.add_expert_count(E); w.add_expert_used_count(used); w.add_expert_feed_forward_length(FF)
    w.add_file_type(1)
    n_vocab = 0
    for f in VOCAB.fields.values():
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
        if E:
            w.add_tensor(p+'ffn_gate_inp.weight', r(E, D, s=0.6, dt=np.float32))
            w.add_tensor(p+'ffn_gate_exps.weight', r(E, FF, D, s=0.3)); w.add_tensor(p+'ffn_up_exps.weight', r(E, FF, D, s=0.3)); w.add_tensor(p+'ffn_down_exps.weight', r(E, D, FF, s=0.3))
        else:
            w.add_tensor(p+'ffn_gate.weight', r(FF, D)); w.add_tensor(p+'ffn_up.weight', r(FF, D)); w.add_tensor(p+'ffn_down.weight', r(D, FF))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    return out

brain, draft = make(os.path.join(WORK, 'brain.gguf'), 4, 32), make(os.path.join(WORK, 'draft.gguf'), 1, 0)
PROMPTS = [' '.join(f'apple{i} river{i % 7}' for i in range(500)), 'one two three four', ' '.join(f'stone{i % 13} cloud{i}' for i in range(450))]
RPORT, PORT = 50261, 50262
rpc = subprocess.Popen([os.path.join(BIN, 'ggml-rpc-server'), '-p', str(RPORT)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(1.5)

def run(tag, guess, env):
    log = os.path.join(WORK, f'{tag}.log')
    args = ['-md', draft, '--spec-type', 'draft-simple', '--spec-draft-n-max', '4', '-ngld', '99'] if guess else []
    p = subprocess.Popen([os.path.join(BIN, 'llama-server'), '-m', brain, '--rpc', f'127.0.0.1:{RPORT}', '-ngl', '99', '--n-cpu-moe', '4',
                          '--moe-cache-mib', '24', '-c', '4096', '-np', '1', '-t', '2', '-b', '2048', '-ub', '64', '--port', str(PORT), '-lv', '4',
                          '--no-warmup', *args], stdout=subprocess.DEVNULL, stderr=open(log, 'w'),
                         env={**os.environ, 'LLAMA_GUPPI': '0', 'GGML_VK_VISIBLE_DEVICES': '', 'LLAMA_SHARE_COMPUTE_BUFFERS': '0', **env})
    words, drafted = [], 0
    try:
        for _ in range(300):
            try:
                urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health', timeout=1).read(); break
            except Exception:
                if p.poll() is not None: break
                time.sleep(0.2)
        for q in PROMPTS:
            body = json.dumps({'prompt': q, 'n_predict': 40, 'temperature': 0, 'cache_prompt': False, 'ignore_eos': True}).encode()
            d = json.loads(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{PORT}/completion', data=body,
                                                  headers={'Content-Type': 'application/json'}), timeout=300).read())
            words.append(d['content']); drafted += d.get('timings', {}).get('draft_n', 0)
    except Exception as e:
        words.append(f'ERROR {e}')
    p.terminate()
    try: p.wait(timeout=20)
    except Exception: p.kill(); p.wait()
    return words, drafted, open(log, errors='replace').read()

SHARE, BORROW = {'LLAMA_SHARE_COMPUTE_BUFFERS': '1'}, {'LLAMA_MOE_CACHE_BORROW': '1'}
ON, OFF = "runs in the main brain's working memory", 'NOT SHARED'
try:
    for name, base in (('own step', {}), ('ready graphs', {'LLAMA_GRAPH_SLOTS': '8'}), ('borrowed reads', BORROW),
                       ('borrowed reads, ready graphs', {**BORROW, 'LLAMA_GRAPH_SLOTS': '8'})):
        tag = re.sub(r'\W+', '-', name)
        ref, _, _ = run(tag + '-ref', False, base)
        off, n_off, log_off = run(tag + '-off', True, base)
        on, n_on, log_on = run(tag + '-on', True, {**base, **SHARE})
        check(f'{name}: answers', len(ref) == 3 and not any(w.startswith('ERROR') for w in ref), str(ref)[-300:])
        check(f'{name}: without the key nothing is shared, same words as without a guesser', ON not in log_off and off == ref and n_off > 0, log_off[-300:])
        check(f'{name}: with the key it shares', ON in log_on and OFF not in log_on, log_on[-300:])
        check(f'{name}: same words, guesses made', on == ref and n_on == n_off, f'{on} vs {ref}, {n_on} {n_off}')
        if base.get('LLAMA_MOE_CACHE_BORROW'):
            check(f'{name}: reads did borrow', 'MiB lent' in log_on)
    small, n, log = run('too-big', True, {**BORROW, **SHARE, 'LLAMA_SHARE_TEST_MAX_KIB': '64'})
    check("a guesser that doesn't fit keeps its own buffers and says so", OFF in log and n > 0, log[-300:])
    check('and writes the same words', small == ref, f'{small} vs {ref}')
finally:
    rpc.terminate()
print('all passed' if fails == 0 else f'{fails} failed')
sys.exit(1 if fails else 0)
