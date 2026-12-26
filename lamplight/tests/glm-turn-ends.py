#!/usr/bin/env python3
# Lamplight 0169 test: a tiny brain with GLM's tokenizer ("glm4") whose file names <|user|> as its end-of-turn token
# but says nothing about <|observation|>, as GLM-4.6V Flash's file seems to (Nov 30: it kept talking after tool calls).
# Off (no LLAMA_GLM_TURN_ENDS): only <|endoftext|> and <|user|> end a turn. LLAMA_GLM_TURN_ENDS=1: <|observation|> too.
#   python3 lamplight/tests/glm-turn-ends.py <llama.cpp checkout with the patches, built> [work folder]
import os, subprocess, sys, tempfile, time
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: glm-turn-ends.py <llama.cpp checkout, built> [work folder]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='glmturn-')
BIN = os.path.join(SRC, 'build', 'bin')
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
import gguf

def byte_vocab():
    bs = list(range(ord('!'), ord('~') + 1)) + list(range(ord('¡'), ord('¬') + 1)) + list(range(ord('®'), ord('ÿ') + 1)); cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    return [chr(c) for c in cs]

def make(out, L=2, E=128, H=4, KV=1, FF=256):
    HD = E // H
    toks = byte_vocab() + ['ĠĠ', '<|endoftext|>', '[gMASK]', '<sop>', '<|system|>', '<|user|>', '<|assistant|>', '<|observation|>']
    w = gguf.GGUFWriter(out, 'phi3')  # any small dense shape will do: the tokenizer decides the end-of-turn tokens
    w.add_context_length(4096); w.add_embedding_length(E); w.add_feed_forward_length(FF); w.add_block_count(L)
    w.add_head_count(H); w.add_head_count_kv(KV); w.add_layer_norm_rms_eps(1e-5); w.add_rope_dimension_count(HD); w.add_rope_freq_base(10000.0)
    w.add_uint32('phi3.rope.scaling.original_context_length', 4096); w.add_uint32('phi3.attention.sliding_window', 0)
    w.add_tokenizer_model('gpt2'); w.add_tokenizer_pre('glm4'); w.add_token_list(toks); w.add_token_types([1] * 257 + [3] * 7); w.add_token_merges(['Ġ Ġ'])
    w.add_eos_token_id(257); w.add_uint32('tokenizer.ggml.eot_token_id', 261)
    r = np.random.default_rng(0); f = lambda *s: (r.standard_normal(s) * 0.02).astype(np.float32); V = len(toks)
    w.add_tensor('token_embd.weight', f(V, E)); w.add_tensor('output_norm.weight', np.ones(E, np.float32)); w.add_tensor('output.weight', f(V, E))
    for i in range(L):
        w.add_tensor(f'blk.{i}.attn_norm.weight', np.ones(E, np.float32)); w.add_tensor(f'blk.{i}.attn_qkv.weight', f(E + 2 * KV * HD, E))
        w.add_tensor(f'blk.{i}.attn_output.weight', f(E, E)); w.add_tensor(f'blk.{i}.ffn_norm.weight', np.ones(E, np.float32))
        w.add_tensor(f'blk.{i}.ffn_up.weight', f(2 * FF, E)); w.add_tensor(f'blk.{i}.ffn_down.weight', f(E, FF))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

def eog(model, env):
    e = dict(os.environ); e.pop('LLAMA_GLM_TURN_ENDS', None); e.update(env)
    log = os.path.join(WORK, f"server-{env.get('LLAMA_GLM_TURN_ENDS', 'off')}.log")
    p = subprocess.Popen([os.path.join(BIN, 'llama-server'), '-m', model, '--port', '18941', '-ngl', '0', '-c', '512', '--verbose'],
                         stdout=open(log, 'w'), stderr=subprocess.STDOUT, env=e)
    names = set()
    for _ in range(60):  # until the load log has printed the end-of-turn list
        time.sleep(1)
        names = {l.split("'")[1] for l in open(log, encoding='utf-8', errors='replace') if 'EOG token' in l and "'" in l}
        if names or p.poll() is not None: break
    p.kill(); p.wait()
    return names

passed = failed = 0
def check(name, ok):
    global passed, failed
    passed += ok; failed += not ok
    print(('PASS ' if ok else 'FAIL ') + name)

os.makedirs(WORK, exist_ok=True)
model = os.path.join(WORK, 'glm-tiny.gguf')
make(model)
off, on = eog(model, {}), eog(model, {'LLAMA_GLM_TURN_ENDS': '1'})
check('off: <|user|> ends a turn, <|observation|> does not (as before)', '<|user|>' in off and '<|observation|>' not in off)
check('LLAMA_GLM_TURN_ENDS=1: <|user|> and <|observation|> both end a turn', {'<|user|>', '<|observation|>'} <= on)
print(f'{passed} pass, {failed} fail')
sys.exit(1 if failed else 0)
