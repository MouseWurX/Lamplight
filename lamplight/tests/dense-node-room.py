#!/usr/bin/env python3
# Lamplight 0168 test: a Phi-4-shaped brain (phi3, 40 layers, fused qkv and gate+up: 243 tensors) loads with flash
# attention and a q8_0 KV cache, 3 slots, 96K, all on the processor. Before 0168 the scheduler's node table filled up
# while reserving the graph (ggml-impl.h "fatal error" in ggml_hash_insert), the same crash Phi-4 reasoning plus hit
# on a rented card (Nov 30). Also checks it answers, and that f16 KV, and flash attention off with a q8_0 K, still load.
#   python3 lamplight/tests/dense-node-room.py <llama.cpp checkout with the patches, built> [work folder]
import json, os, subprocess, sys, tempfile, time, urllib.request
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: dense-node-room.py <llama.cpp checkout, built> [work folder]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='noderoom-')
BIN = os.path.join(SRC, 'build', 'bin')
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
import gguf

def byte_vocab():
    bs = list(range(ord('!'), ord('~') + 1)) + list(range(ord('¡'), ord('¬') + 1)) + list(range(ord('®'), ord('ÿ') + 1)); cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    return [chr(c) for c in cs]

def make_phi3(out, L=40, E=512, H=4, KV=1, FF=1024):
    HD = E // H  # 128, as Phi-4 (q8_0 needs a multiple of 32)
    toks = byte_vocab() + ['ĠĠ', '<|endoftext|>', '<|im_start|>', '<|im_sep|>', '<|im_end|>']
    w = gguf.GGUFWriter(out, 'phi3')
    w.add_context_length(32768); w.add_embedding_length(E); w.add_feed_forward_length(FF); w.add_block_count(L)
    w.add_head_count(H); w.add_head_count_kv(KV); w.add_layer_norm_rms_eps(1e-5); w.add_rope_dimension_count(HD); w.add_rope_freq_base(500000.0)
    w.add_uint32('phi3.rope.scaling.original_context_length', 32768); w.add_uint32('phi3.attention.sliding_window', 0)
    w.add_tokenizer_model('gpt2'); w.add_tokenizer_pre('dbrx'); w.add_token_list(toks); w.add_token_types([1] * 257 + [3] * 4); w.add_token_merges(['Ġ Ġ'])
    w.add_bos_token_id(257); w.add_eos_token_id(260)
    w.add_chat_template("{% for m in messages %}<|im_start|>{{ m['role'] }}<|im_sep|>{{ m['content'] }}<|im_end|>{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant<|im_sep|>{% endif %}")
    r = np.random.default_rng(0); f = lambda *s: (r.standard_normal(s) * 0.02).astype(np.float32)
    V = len(toks)
    w.add_tensor('token_embd.weight', f(V, E)); w.add_tensor('output_norm.weight', np.ones(E, np.float32)); w.add_tensor('output.weight', f(V, E))
    for i in range(L):
        w.add_tensor(f'blk.{i}.attn_norm.weight', np.ones(E, np.float32)); w.add_tensor(f'blk.{i}.attn_qkv.weight', f(E + 2 * KV * HD, E))
        w.add_tensor(f'blk.{i}.attn_output.weight', f(E, E)); w.add_tensor(f'blk.{i}.ffn_norm.weight', np.ones(E, np.float32))
        w.add_tensor(f'blk.{i}.ffn_up.weight', f(2 * FF, E)); w.add_tensor(f'blk.{i}.ffn_down.weight', f(E, FF))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

def serve(model, flags, port=18931):
    log = open(os.path.join(WORK, f'server-{port}.log'), 'w')
    p = subprocess.Popen([os.path.join(BIN, 'llama-server'), '-m', model, '--port', str(port), '-ngl', '0', '--fit', 'off'] + flags, stdout=log, stderr=subprocess.STDOUT)
    while True:
        if p.poll() is not None: return p, False
        try:
            urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2); return p, True
        except Exception: time.sleep(1)

passed = failed = 0
def check(name, ok):
    global passed, failed
    passed += ok; failed += not ok
    print(('PASS ' if ok else 'FAIL ') + name)

os.makedirs(WORK, exist_ok=True)
model = os.path.join(WORK, 'phi3-40.gguf')
make_phi3(model)
for name, flags in [('flash attention + q8_0 KV, 3 slots, 96K (the crash)', ['-fa', 'on', '-ctk', 'q8_0', '-ctv', 'q8_0', '-c', '98304', '-np', '3']),
                    ('flash attention + f16 KV', ['-fa', 'on', '-c', '98304', '-np', '3']),
                    ('flash attention off + q8_0 K', ['-fa', 'off', '-ctk', 'q8_0', '-c', '32768', '-np', '1'])]:
    p, up = serve(model, flags)
    check(f'loads: {name}', up)
    if up and 'crash' in name:
        req = urllib.request.Request('http://127.0.0.1:18931/v1/chat/completions', data=json.dumps({'messages': [{'role': 'user', 'content': 'hi'}], 'max_tokens': 8}).encode(), headers={'content-type': 'application/json'})
        out = json.load(urllib.request.urlopen(req, timeout=600))
        check('and answers', out['usage']['completion_tokens'] > 0)
    if p.poll() is None: p.terminate(); p.wait()
print(f'\n{passed} passed, {failed} failed')
sys.exit(1 if failed else 0)
