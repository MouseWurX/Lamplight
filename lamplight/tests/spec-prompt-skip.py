#!/usr/bin/env python3
# Lamplight 0584 spec-prompt-skip test. Tiny random brains, nothing downloaded.
#   python3 lamplight/tests/spec-prompt-skip.py <build>/bin [work folder]
# A DFlash draft whose layers all read the last WINDOW positions follows one chat over several requests on llama-server:
# a short prompt, a longer one with the same start, two more turns, back to the short prompt, then the long one again
# (the requests that gave Avalon HTTP 500 before its 77baff8). Checked with LLAMA_SPEC_PROMPT_SKIP off and on, with
# prompts read in steps of 64 and of 12 (smaller than the window), with one chat and with two at once:
#   - every request is answered, with the words of plain decoding
#   - the guesses are the same with the key off and on, one by one: the rows left out are rows the draft can't see
#     (not when a request goes back to a shorter prompt that needs no reading: see below)
#   - with the key on, the draft reads fewer rows; a draft without a window reads all of them
import json, os, re, subprocess, sys, tempfile, threading, time, urllib.request
BIN = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: spec-prompt-skip.py <build>/bin [work folder]')
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='spec-prompt-skip-')
os.makedirs(WORK, exist_ok=True)
SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(SRC, 'llama.cpp', 'gguf-py'))
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''), flush=True)
    fails += not ok

subprocess.run([os.path.join(BIN, 'test-llama-archs'), '-a', '^qwen3$', '-d', '0.5', '-o', WORK + os.sep],
               check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
target = os.path.join(WORK, 'qwen3-dense.gguf')
tr = GGUFReader(target)
E = int(tr.fields['qwen3.embedding_length'].contents())
V = len(tr.fields['tokenizer.ggml.tokens'].data)
NL = int(tr.fields['qwen3.block_count'].contents())
L, FF, H, KV, HD, BLOCK, WINDOW = 2, 96, 4, 2, 32, 8, 16

def write_draft(path, window):
    w = GGUFWriter(path, 'dflash'); P = 'dflash.'
    for k, v in (('context_length', 4096), ('embedding_length', E), ('block_count', L), ('feed_forward_length', FF),
                 ('attention.head_count', H), ('attention.head_count_kv', KV), ('attention.key_length', HD),
                 ('attention.value_length', HD), ('rope.dimension_count', HD), ('block_size', BLOCK)):
        w.add_uint32(P + k, v)
    w.add_float32(P + 'attention.layer_norm_rms_epsilon', 1e-6); w.add_float32(P + 'rope.freq_base', 10000.0)
    w.add_array(P + 'target_layers', [1, NL - 1])
    if window:
        w.add_uint32(P + 'attention.sliding_window', window)
        w.add_array(P + 'attention.sliding_window_pattern', [True] * L)
    for f in tr.fields.values():
        if f.name.startswith('tokenizer.'):
            t = f.types[0]
            w.add_array(f.name, f.contents()) if t == GGUFValueType.ARRAY else w.add_key_value(f.name, f.contents(), t)
    w.add_uint32('tokenizer.ggml.mask_token_id', V - 1)
    g = np.random.default_rng(7)
    def T(name, *ne, s=0.1, one=False):
        shape = tuple(reversed(ne))
        w.add_tensor(name, ((1.0 if one else 0.0) + g.standard_normal(shape) * s).astype(np.float32))
    T('fc.weight', 2 * E, E, s=0.08); T('enc.output_norm.weight', E, one=True)
    for i in range(L):
        b = f'blk.{i}.'
        T(b + 'attn_norm.weight', E, one=True); T(b + 'attn_q.weight', E, H * HD); T(b + 'attn_k.weight', E, KV * HD)
        T(b + 'attn_v.weight', E, KV * HD); T(b + 'attn_output.weight', H * HD, E)
        T(b + 'attn_q_norm.weight', HD, one=True); T(b + 'attn_k_norm.weight', HD, one=True)
        T(b + 'ffn_norm.weight', E, one=True)
        T(b + 'ffn_gate.weight', E, FF); T(b + 'ffn_up.weight', E, FF); T(b + 'ffn_down.weight', FF, E)
    T('output_norm.weight', E, one=True)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

windowed, whole = os.path.join(WORK, 'windowed.gguf'), os.path.join(WORK, 'whole.gguf')
write_draft(windowed, WINDOW); write_draft(whole, 0)

g = np.random.default_rng(3)
def text(n): return [int(t) for t in g.integers(1, V - 2, n)]
CHATS = []
for _ in range(2):
    short = text(30); long = short + text(110); turn1 = long + text(12); turn2 = turn1 + text(50)   # the brain holds 256
    CHATS.append([short, long, turn1, turn2, short, long])

port = [19500]
def run(tag, args, env_extra={}, chats=1):
    """-> [status, words] of every request, the log"""
    port[0] += 1
    log = os.path.join(WORK, f'{tag}.log')
    url = f'http://127.0.0.1:{port[0]}/'
    p = subprocess.Popen([os.path.join(BIN, 'llama-server'), '-m', target, '-c', str(256 * chats), '-np', str(chats), '-t', '2',
                          '-lv', '6', '--port', str(port[0])] + args, stdout=subprocess.DEVNULL, stderr=open(log, 'w'),
                         env={**os.environ, 'LLAMA_GUPPI': '0', **env_extra})
    out = [[] for _ in range(chats)]
    def talk(c):
        for pr in CHATS[c]:
            body = {'prompt': pr, 'n_predict': 24, 'temperature': 0.0, 'cache_prompt': True, 'id_slot': c, 'ignore_eos': True,
                    'return_tokens': True}
            try:
                d = json.loads(urllib.request.urlopen(urllib.request.Request(url + 'completion', json.dumps(body).encode(),
                    {'Content-Type': 'application/json'}), timeout=300).read())
                out[c].append((200, d['tokens'], d['timings'].get('draft_n'), d['timings'].get('draft_n_accepted')))
            except urllib.error.HTTPError as e:
                out[c].append((e.code, e.read().decode()[:200], None, None))
    try:
        for _ in range(300):
            try: urllib.request.urlopen(url + 'health', timeout=1).read(); break
            except Exception:
                if p.poll() is not None: break
                time.sleep(0.3)
        if p.poll() is None:
            ts = [threading.Thread(target=talk, args=(c,)) for c in range(chats)]
            [t.start() for t in ts]; [t.join() for t in ts]
    finally:
        p.terminate()
        try: p.wait(timeout=30)
        except subprocess.TimeoutExpired: p.kill(); p.wait()
    return out, open(log, errors='replace').read()

# every guess of the draft, with its odds as printed, one list per request
guesses = lambda log: [re.findall(r'(seq_id \d+, draft candidate +\d+, pos +\d+: +\d+ \( *[\d.]+\))', part)
                       for part in re.split(r'processing task, is_child', log)[1:]]
words = lambda out: [[r[1] for r in c] for c in out]
for chats in (1, 2):
    plain, log = run(f'plain{chats}', [], chats=chats)
    check(f'{chats} chat(s): plain decoding answers', all(r[0] == 200 for c in plain for r in c) and all(len(c) == 6 for c in plain), log[-500:])
    for name, draft in (('windowed', windowed), ('whole', whole)):
        for ub in (64, 12):
            SPEC = ['-md', draft, '--spec-type', 'draft-dflash', '--spec-draft-n-max', '5', '-b', str(ub), '-ub', str(ub)]
            t = f'{chats} chat(s), {name} draft, steps of {ub}'
            off, log_off = run(f'{name}{chats}-{ub}-off', SPEC, {'LLAMA_SPEC_PROMPT_SKIP': '0'}, chats)
            on,  log_on  = run(f'{name}{chats}-{ub}-on',  SPEC, {'LLAMA_SPEC_PROMPT_SKIP': '1'}, chats)
            check(f'{t}: every request answered, key off', all(r[0] == 200 for c in off for r in c), str(off)[:300])
            check(f'{t}: every request answered, key on', all(r[0] == 200 for c in on for r in c), str(on)[:300])
            if chats == 1:   # two chats share their steps by chance of timing, and random brains are near ties
                check(f'{t}: the words of plain decoding, key off and on', words(off) == words(plain) and words(on) == words(plain))
                ga, gb = guesses(log_off), guesses(log_on)
                # Request 5 goes back to a prompt that is wholly in the brain's memory: nothing is read again, and the draft has
                # only what its window still held of it, which is chance with the key off and less with it on
                same = [a == b for a, b in zip(ga, gb)]
                check(f'{t}: the same guesses one by one in requests 1-4 and 6', len(ga) == 6 and min(map(len, ga)) > 50 and
                      all(same[:4]) and same[5], f'{same}, {[len(a) for a in ga]}')
            left = sum(int(n) for n in re.findall(r': (\d+) of \d+ prompt rows left out', log_on))
            check(f'{t}: {left} prompt rows left out, only with the key and a window', (left > 0) == (name == 'windowed') and
                  'prompt rows left out' not in log_off)
            said = 'the draft reads the last' in log_on
            check(f'{t}: the log names the window' if name == 'windowed' else f'{t}: no window named', said == (name == 'windowed'))
print('all passed' if not fails else f'{fails} FAILED')
sys.exit(1 if fails else 0)
