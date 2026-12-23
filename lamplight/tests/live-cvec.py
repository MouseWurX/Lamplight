#!/usr/bin/env python3
# Lamplight 0315 live-cvec + act-dump test (lab-only features, both off unless asked).
#   python3 lamplight/tests/live-cvec.py <llama.cpp checkout with the patches, built (llama-server, llama-act-dump)> [work folder] [extra server args...]
# A tiny made-up brain (8 layers, random weights). Checks, all with greedy words:
#   off:  GET/POST /control-vector answer an error and nothing changes (words = plain)
#   on:   words = plain until set; a direction file set live gives the words of the same file given at load
#         (--control-vector-scaled); entries work; {} clears back to the plain words exactly; bad bodies are refused
#         and leave the vector as it was; POST /context (a remade context) keeps the vector
#   act-dump: rows, index and info match the prompts; with a vector at load the stream after its first layer moves by
#         exactly the vector there and the layer before it does not move; a prompt list runs twice the same
# Extra args go to every llama-server and llama-act-dump (e.g. -dev CUDA0 -ngl 99 on a card). Every server is stopped on any outcome.
# Env: LT_BIN = folder with llama-server and llama-act-dump (default <checkout>/build/bin); LT_MODEL = a real model instead
# of the tiny one (a random direction is made for its size; whether it changes the words is then only reported).
import json, os, subprocess, sys, tempfile, time, urllib.error, urllib.request
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: live-cvec.py <checkout, built> [work] [server args]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='livecvec-')
EXTRA = sys.argv[3:]
BIN = os.environ.get('LT_BIN') or os.path.join(SRC, 'build', 'bin')
REAL = os.environ.get('LT_MODEL', '')
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
import gguf

L, D = 8, 256

def make_dense(out, H=4, F=512):
    toks = ['<unk>', '<s>', '</s>'] + [f'<0x{i:02X}>' for i in range(256)] + [chr(ord('a') + i % 26) * (1 + i // 26) for i in range(64)]
    w = gguf.GGUFWriter(out, 'llama')
    w.add_name('live-cvec-test'); w.add_context_length(2048); w.add_embedding_length(D); w.add_block_count(L)
    w.add_feed_forward_length(F); w.add_head_count(H); w.add_head_count_kv(H); w.add_rope_dimension_count(D // H)
    w.add_layer_norm_rms_eps(1e-5); w.add_file_type(1)
    w.add_tokenizer_model('llama'); w.add_token_list(toks); w.add_token_scores([0.0] * len(toks))
    w.add_token_types([2, 3, 3] + [6] * 256 + [1] * 64); w.add_bos_token_id(1); w.add_eos_token_id(2); w.add_unk_token_id(0)
    rng = np.random.default_rng(0)
    t = lambda name, shape: w.add_tensor(name, (rng.standard_normal(shape) * 0.05).astype(np.float16))
    t('token_embd.weight', (len(toks), D)); w.add_tensor('output_norm.weight', np.ones(D, dtype=np.float32)); t('output.weight', (len(toks), D))
    for i in range(L):
        w.add_tensor(f'blk.{i}.attn_norm.weight', np.ones(D, dtype=np.float32)); w.add_tensor(f'blk.{i}.ffn_norm.weight', np.ones(D, dtype=np.float32))
        for n in ['attn_q', 'attn_k', 'attn_v', 'attn_output']: t(f'blk.{i}.{n}.weight', (D, D))
        t(f'blk.{i}.ffn_gate.weight', (F, D)); t(f'blk.{i}.ffn_up.weight', (F, D)); t(f'blk.{i}.ffn_down.weight', (D, F))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

def make_cvec(out, seed, scale=float(os.environ.get('LT_CVEC_SCALE', '0.5'))):
    # the format llama-cvector-generator writes: arch "controlvector", one f32 "direction.<il>" per layer 1..n_layer-1
    w = gguf.GGUFWriter(out, 'controlvector')
    w.add_string('controlvector.model_hint', 'llama'); w.add_int32('controlvector.layer_count', L - 1)
    rng = np.random.default_rng(seed)
    dirs = {}
    for il in range(1, L):
        v = (rng.standard_normal(D) * scale).astype(np.float32); dirs[il] = v
        w.add_tensor(f'direction.{il}', v)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    return dirs

os.makedirs(WORK, exist_ok=True)
if REAL:
    brain = REAL
    rd = gguf.GGUFReader(brain)
    arch = bytes(rd.fields['general.architecture'].parts[-1]).decode()
    L = int(rd.fields[f'{arch}.block_count'].parts[-1][0]); D = int(rd.fields[f'{arch}.embedding_length'].parts[-1][0])
    if f'{arch}.nextn_predict_layers' in rd.fields:  # MTP layers sit at the end of the file's blocks; the engine's n_layer leaves them out
        L -= int(rd.fields[f'{arch}.nextn_predict_layers'].parts[-1][0])
    del rd
    print(f'real model {os.path.basename(brain)}: {arch}, {L} layers, n_embd {D}', flush=True)
else:
    brain = os.path.join(WORK, 'dense-8.gguf'); make_dense(brain)
cvf = os.path.join(WORK, 'dir.gguf'); dirs = make_cvec(cvf, 1)

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''), flush=True)
    fails += not ok

def call(port, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f'http://127.0.0.1:{port}{path}', data, {'Content-Type': 'application/json'})
    try:
        return json.loads(urllib.request.urlopen(req, timeout=300).read())
    except urllib.error.HTTPError as e:
        b = e.read().decode(errors='replace')
        return {'http_error': e.code, 'body': b}

procs = []
def serve(port, extra=()):
    log = os.path.join(WORK, f'srv-{port}.log')
    p = subprocess.Popen([os.path.join(BIN, 'llama-server'), '-m', brain, '--port', str(port), '-c', '1024', '-np', '1', '-t', '2',
                          *EXTRA, *extra], stdout=subprocess.DEVNULL, stderr=open(log, 'w'))
    procs.append(p)
    for _ in range(600):
        try:
            urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=1).read(); break
        except Exception: time.sleep(0.1)
    return p
def stop(p):
    p.terminate()
    try: p.wait(15)
    except subprocess.TimeoutExpired: p.kill(); p.wait()

PROMPTS = (['Write a Python function that checks whether a number is prime.', 'Explain why the sky is blue in two sentences.',
            'Summarize: the meeting moved to Tuesday because the room was booked.'] if REAL else ['abc def ghi', 'zz yy xx ww vv', 'hello there'])
def words(port):
    out = []
    for pr in PROMPTS:
        r = call(port, '/completion', {'prompt': pr, 'n_predict': 24, 'temperature': 0, 'top_k': 1, 'seed': 1, 'cache_prompt': False})
        out.append(r.get('content', r))
    return out

try:
    # plain server: the reference words; with the feature off the routes refuse
    p = serve(8341)
    plain = words(8341)
    g = call(8341, '/control-vector'); s = call(8341, '/control-vector', {'file': cvf, 'scale': 1})
    check('off: GET and POST refused', g.get('http_error') == 501 and s.get('http_error') == 501, f'{g} {s}')
    check('off: words unchanged after a refused POST', words(8341) == plain)
    stop(p)

    # the same vector given at load: the words a live set must match
    p = serve(8342, ['--control-vector-scaled', f'{cvf}:1.0'])
    at_load = words(8342)
    stop(p)
    if REAL:
        print(f'  (info) the random direction {"changes" if at_load != plain else "does not change"} the real model\'s words', flush=True)
    else:
        check('the vector changes the words (else the test proves nothing)', at_load != plain)

    p = serve(8343, ['--live-control-vector'])
    check('on, unset: words = plain', words(8343) == plain)
    g = call(8343, '/control-vector')
    check('on: GET reads none', g.get('control_vector') is None and g.get('n_layer') == L and g.get('n_embd') == D, str(g))
    r = call(8343, '/control-vector', {'file': cvf, 'scale': 1.0})
    check('set from a file', r.get('control_vector', {}).get('file') == cvf, str(r))
    live = words(8343)
    check('live set = same file at load (words)', live == at_load, f'{live} vs {at_load}')
    for bad in ({'file': '/nonexistent.gguf'}, {'file': cvf, 'scale': 'x'}, {'file': cvf, 'start': 0},
                {'file': cvf, 'end': L}, {'entries': [{'layer': 1, 'index': D, 'value': 1}]}, {'entries': []},
                {'file': cvf, 'entries': [{'layer': 1, 'index': 0, 'value': 1}]}, {'nonsense': 1}):
        r = call(8343, '/control-vector', bad)
        check(f'refused {json.dumps(bad)[:60]}', r.get('http_error') == 400, str(r))
    check('a refused body keeps the vector', words(8343) == at_load)
    r = call(8343, '/context', {'n_ctx': 2048})
    check('POST /context remakes the context', 'http_error' not in r, str(r)[:300])
    check('the vector survives a remade context', words(8343) == at_load)
    r = call(8343, '/control-vector', {})
    check('{} clears', r.get('control_vector') is None, str(r))
    check('cleared: words = plain exactly', words(8343) == plain)
    # entries: the same direction given value by value, layers 1..L-1 = the file
    ents = [{'layer': il, 'index': i, 'value': float(dirs[il][i])} for il in dirs for i in range(D)]
    r = call(8343, '/control-vector', {'entries': ents})
    check('set from entries', r.get('control_vector', {}).get('entries') == len(ents), str(r)[:200])
    check('entries of the same direction = the file (words)', words(8343) == at_load)
    r = call(8343, '/control-vector', {'file': cvf, 'scale': 1.0, 'start': 3, 'end': 5})
    check('a layer range is kept', r.get('control_vector', {}).get('start') == 3 and r.get('control_vector', {}).get('end') == 5, str(r))
    ranged = words(8343)
    stop(p)
    p = serve(8344, ['--control-vector-scaled', f'{cvf}:1.0', '--control-vector-layer-range', '3', '5'])
    check('live layer range 3-5 = the same range at load (words)', ranged == words(8344))
    stop(p)
    p = serve(8345, ['--live-control-vector', '--control-vector-scaled', f'{cvf}:1.0'])
    g = call(8345, '/control-vector')
    check('a vector given at load shows as at_load', g.get('at_load') is True, str(g))
    call(8345, '/control-vector', {'clear': True})
    check('clearing live also clears one given at load', words(8345) == plain)
    stop(p)

    # act-dump
    pf = os.path.join(WORK, 'prompts.txt')
    open(pf, 'w').write(('The capital of France is\n\nline one\\nline two\nfor i in range(10):\n') if REAL else 'abc def ghi\n\nzz yy\\nxx ww\nhello there\n')
    def dump(name, extra=(), layers='all'):
        d = os.path.join(WORK, name); os.makedirs(d, exist_ok=True)
        r = subprocess.run([os.path.join(BIN, 'llama-act-dump'), '-m', brain, '--act-prompts', pf, '--act-out', d,
                            '--act-layers', layers, '--act-dtype', 'f32', '-t', '2', *EXTRA, *extra], capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stderr[-1500:])
        return d, r.returncode
    d0, rc = dump('act-plain')
    info = json.load(open(os.path.join(d0, 'info.json'))) if rc == 0 else {}
    idx = [json.loads(l) for l in open(os.path.join(d0, 'index.jsonl'))] if rc == 0 else []
    check('act-dump runs', rc == 0)
    check('act-dump info', info.get('n_embd') == D and info.get('n_layer') == L and info.get('layers') == list(range(L)) and info.get('prompts') == 3, str(info))
    ntok = sum(x['n'] for x in idx)
    rows = lambda d, il: np.fromfile(os.path.join(d, f'layer-{il}.f32'), dtype=np.float32).reshape(-1, D)
    check('act-dump rows = tokens on every layer (the last too)', all(rows(d0, il).shape[0] == ntok for il in range(L)) and ntok == info.get('tokens'))
    check('act-dump index has the new line of prompt 2', '\n' in ''.join(idx[1]['tokens']) if len(idx) > 1 else False, str(idx[1:2])[:200])
    d0b, _ = dump('act-plain-again')
    check('act-dump runs the same twice', all(np.array_equal(rows(d0, il), rows(d0b, il)) for il in range(L)))
    d1, rc = dump('act-cvec', ['--control-vector-scaled', f'{cvf}:1.0', '--control-vector-layer-range', '3', '5'])
    ok = rc == 0
    if ok:
        a2, a3 = rows(d0, 2), rows(d0, 3)
        diff2 = np.abs(rows(d1, 2) - a2).max()
        diff3 = np.abs((rows(d1, 3) - a3) - dirs[3][None, :]).max()
        diff6 = np.abs(rows(d1, 6) - rows(d0, 6)).max()
        tol3 = 1e-6 * (np.abs(a3).max() + np.abs(dirs[3]).max()) * 4 + 1e-6  # (a + v) - a in f32: a few roundings of the larger one
        print(f'  layer 2 moved {diff2:.2e}; layer 3 moved by the vector to within {diff3:.2e} (allowed {tol3:.1e}); layer 6 moved {diff6:.2e}')
        ok = diff2 == 0 and diff3 <= tol3 and diff6 > 1e-3
    check('act-dump reads the stream after the vector (layer 2 still, layer 3 = +vector, later layers move)', ok)
    d2 = os.path.join(WORK, 'act-f16'); os.makedirs(d2, exist_ok=True)
    r = subprocess.run([os.path.join(BIN, 'llama-act-dump'), '-m', brain, '--act-prompts', pf, '--act-out', d2, '--act-layers', f'0,{L - 1}', '-t', '2', *EXTRA], capture_output=True, text=True)
    h = np.fromfile(os.path.join(d2, f'layer-{L - 1}.f16'), dtype=np.float16).reshape(-1, D) if r.returncode == 0 else None
    check('act-dump f16 (the default, as the Forge reads it) = f32 rounded', h is not None and np.array_equal(h, rows(d0, L - 1).astype(np.float16)))
    r = subprocess.run([os.path.join(BIN, 'llama-act-dump'), '-m', brain, '--act-prompts', pf, '--act-out', d2, '--act-layers', str(L)], capture_output=True, text=True)
    check('act-dump refuses a layer the model does not have', r.returncode != 0 and 'not a layer' in r.stderr)
finally:
    for p in procs:
        if p.poll() is None: stop(p)

print('ALL PASS' if fails == 0 else f'{fails} FAILED')
sys.exit(1 if fails else 0)
