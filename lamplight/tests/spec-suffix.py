#!/usr/bin/env python3
# Lamplight 0556 spec-suffix test: the repeat guesser (--spec-type ngram-suffix). Tiny random brains, nothing downloaded.
#   python3 lamplight/tests/spec-suffix.py <llama.cpp checkout with the patches, built> [work folder]
# It checks that:
#   - the store (common/ngram-suffix.*) does what it should: lamplight/tests/spec-suffix-store.cpp
#   - llama-server writes the same greedy words with it as without guess-ahead, alone and beside a brain's own MTP head, for
#     Qwen 4 and Qwen 3.5 MoE (delta nets that roll back by states or by replay) and a dense brain, one chat and four at once
#   - a chat that repeats another chat gets its guesses from there
#   - beside MTP it takes the rounds of text that repeats and leaves the others to MTP
import json, os, re, subprocess, sys, tempfile, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: spec-suffix.py <llama.cpp checkout, built> [work folder]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='suffix-')
os.makedirs(WORK, exist_ok=True)
BIN = os.path.join(SRC, 'build', 'bin')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
import gguf

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''), flush=True)
    fails += not ok

# ---- 1. the store -----------------------------------------------------------------------------------------------
exe = os.path.join(WORK, 'spec-suffix-store')
subprocess.run(['c++', '-std=c++17', '-O2', '-I', os.path.join(SRC, 'common'), os.path.join(HERE, 'spec-suffix-store.cpp'),
                os.path.join(SRC, 'common', 'ngram-suffix.cpp'), '-o', exe], check=True)
r = subprocess.run([exe], capture_output=True, text=True)
check('the store (spec-suffix-store.cpp)', r.returncode == 0, r.stdout[-800:])

# ---- 2. the server ----------------------------------------------------------------------------------------------
def make(src, dst, mtp):
    # the brain with a longer chat; mtp: its last block copied as an MTP block with random mixers (as mtp-trees.py)
    rd = gguf.GGUFReader(src)
    A = rd.fields['general.architecture'].contents()
    n, E = int(rd.fields[f'{A}.block_count'].contents()), int(rd.fields[f'{A}.embedding_length'].contents())
    w = gguf.GGUFWriter(dst, A)
    for k, f in rd.fields.items():
        if k.startswith('GGUF.') or k in ('general.architecture', f'{A}.nextn_predict_layers'):
            continue
        t = f.types[0]
        sub = f.types[-1] if t == gguf.GGUFValueType.ARRAY else None
        v = f.contents()
        if sub is not None and len(v) == 0:
            continue
        if k == f'{A}.block_count': v = n + int(mtp)
        elif k == f'{A}.context_length': v = 8192
        elif mtp and sub is not None and len(v) == n and not k.startswith('tokenizer'):
            v = list(v) + [0 if k.endswith('recurrent_layers') else v[-1]]
        w.add_key_value(k, v, t, sub_type=sub)
    def put(name, t):
        w.add_tensor(name, np.array(t.data), raw_shape=list(reversed([int(x) for x in t.shape])), raw_dtype=t.tensor_type)
    names = {t.name: t for t in rd.tensors}
    for t in rd.tensors:
        put(t.name, t)
    if mtp:
        w.add_uint32(f'{A}.nextn_predict_layers', 1)
        for t in rd.tensors:
            if t.name.startswith(f'blk.{n - 1}.'):
                put(f'blk.{n}.' + t.name[len(f'blk.{n - 1}.'):], t)
        L, hnorm = f'blk.{n}.nextn.', E
        if A == 'qwen4exp':
            for nm, sn in [('hc_head_norm', 'output_hc_norm'), ('hc_head_down', 'output_hc_down'), ('hc_head_up', 'output_hc_up')]:
                put(L + nm + '.weight', names[sn + '.weight'])
            hnorm = int(names['output_hc_down.weight'].shape[0])
        g = np.random.default_rng(3)
        w.add_tensor(L + 'eh_proj.weight', (g.standard_normal((E, 2 * E)) * 0.05).astype(np.float32))
        w.add_tensor(L + 'enorm.weight', np.ones(E, np.float32))
        w.add_tensor(L + 'hnorm.weight', np.ones(hnorm, np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

brains = []
for name, arch, kind, has_mtp in (('q4', 'qwen4exp', 'moe', True), ('q35', 'qwen35moe', 'moe', True), ('dense', 'llama', 'mlp', False)):
    subprocess.run([os.path.join(BIN, 'test-llama-archs'), '-a', f'^{arch}$', '-s', '4', '-d', '0.5', '-o', WORK + os.sep],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    src = next(p for p in (os.path.join(WORK, f'{arch}-{k}.gguf') for k in (kind, 'moe', 'mlp')) if os.path.exists(p))
    plain, mtp = os.path.join(WORK, name + '-plain.gguf'), os.path.join(WORK, name + '-mtp.gguf')
    make(src, plain, False)
    if has_mtp: make(src, mtp, True)
    brains.append((name, plain, mtp if has_mtp else None))

P = ['hello world this is', ' '.join(f'word{i % 37}' for i in range(90)), 'one two three four five six seven eight nine ten eleven twelve', ' '.join(f'n{i}' for i in range(60))]
PROMPTS = P + P  # the second half repeats the first: other chats, the same words
def ask(port, path, body):
    req = urllib.request.Request(f'http://127.0.0.1:{port}{path}', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    return json.loads(urllib.request.urlopen(req, timeout=300).read())

def run(tag, port, model, args, env_extra, slots):
    log = os.path.join(WORK, f'{tag}.log')
    env = {**os.environ, 'LLAMA_GUPPI': '0', 'LLAMA_TRACE': '1', **env_extra}
    p = subprocess.Popen([os.path.join(BIN, 'llama-server'), '-m', model, '-c', str(1024 * slots), '-np', str(slots), '-t', '1', '--port', str(port),
                          '--no-warmup', '-lv', '4', *args], stdout=subprocess.DEVNULL, stderr=open(log, 'w'), env=env)
    out = None
    try:
        for _ in range(300):
            try:
                urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=1).read(); break
            except Exception:
                if p.poll() is not None: break
                time.sleep(0.1)
        def one(i):
            time.sleep(0.05 * (i % slots) if slots > 1 else 0) # prompts come in while others are written
            d = ask(port, '/completion', {'prompt': PROMPTS[i], 'n_predict': 60 + 7 * (i % 4), 'temperature': 0.0, 'cache_prompt': i % 2 == 0, 'ignore_eos': True})
            t = d.get('timings', {})
            return d['content'], t.get('draft_n', 0), t.get('draft_n_accepted', 0)
        if p.poll() is None:
            with ThreadPoolExecutor(slots) as pool:
                out = list(pool.map(one, range(len(PROMPTS))))
    except Exception as e:
        out = None
        print(f'  {tag}: {e}')
    finally:
        p.terminate()
        try: p.wait(timeout=30)
        except subprocess.TimeoutExpired: p.kill(); p.wait()
    return out, open(log, errors='replace').read()

def rounds_of(log):  # the last statistics line: {guesses taken: rounds}
    m = re.findall(r"\(0 = the others'\):([^;]*);", log)
    return {int(a): int(b) for a, b in re.findall(r' (\d+):(\d+)x', m[-1])} if m else {}

def brain_checks(job):
    b, (name, plain, mtp) = job
    port, res = 19500 + 20 * b, []
    def add(what, ok, why=''): res.append((f'{name}: {what}', ok, why))
    ref, log = run(f'{name}-ref', port, plain, [], {}, 1)
    add('answers without guess-ahead', ref is not None, log[-600:])
    if ref is None: return res, ''
    note = f'  {name}: guesses drafted/kept:'
    S, M = ['--spec-type', 'ngram-suffix'], ['--spec-type', 'ngram-suffix,draft-mtp', '--spec-draft-n-max', '3']
    R, A = {'LLAMA_RS_REPLAY': '1'}, {'LLAMA_SPEC_SUFFIX_ALWAYS': '1'}
    cases = [('alone', 1, plain, S, {}), ('alone, always', 1, plain, S, A), ('alone, replay', 1, plain, S, {'LLAMA_RS_REPLAY': '1'}), ('four chats, alone', 4, plain, S, A)]
    if mtp:
        cases += [('with MTP', 1, mtp, M, R), ('with MTP, always', 1, mtp, M, {**R, **A}), ('with MTP, no replay, always', 1, mtp, M, A),
                  ('four chats with MTP', 4, mtp, M, R), ('four chats with MTP in one memory, always', 4, mtp, M + ['--kv-unified'], {**R, **A}),
                  ('with MTP, ready graphs', 1, mtp, M, {**R, 'LLAMA_GRAPH_SLOTS': '8'})]
    if name == 'q4':
        cases += [('GUPPI', 1, mtp, [], {'LLAMA_GUPPI': '1'}), ('GUPPI, MTP by hand', 1, mtp, ['--spec-type', 'draft-mtp', '--spec-draft-n-max', '1'], {'LLAMA_GUPPI': '1'}), ('GUPPI, off', 1, mtp, [], {'LLAMA_GUPPI': '1', 'LLAMA_GUPPI_REPEAT': '0'})]
    for i, (what, slots, model, args, env) in enumerate(cases):
        got, log = run(f'{name}-{i}', port + 1 + i, model, args, env, slots)
        bad = [j for j, (x, y) in enumerate(zip(ref, got or [('', 0, 0)] * len(ref))) if x[0] != y[0]]
        add(f'{what}: the same greedy words', got is not None and not bad, f'prompts {bad}; {log[-500:] if got is None else ""}')
        if got is None: continue
        if what == 'GUPPI, off':
            add('LLAMA_GUPPI_REPEAT=0 turns it off', 'repeat guesser' not in log, log[-600:])
            continue
        rd = rounds_of(log)
        note += f' {what} {sum(g[1] for g in got)}/{sum(g[2] for g in got)} {rd or ""};'
        add(f'{what}: guesses are kept', sum(g[2] for g in got) > 0)
        most = 3 if 'no replay' in what else 15
        add(f'{what}: rounds of at most {most} guesses', slots > 1 or (max(rd, default=0) <= most and max(rd, default=0) >= min(most, 7)), str(rd))
        if what == 'alone, always':
            add('a chat another one wrote before is guessed from it', all(g[2] >= 0.6 * (60 + 7 * (j % 4)) for j, g in enumerate(got[4:])), str(got[4:]))
        if what in ('GUPPI', 'GUPPI, MTP by hand'):
            add(f'{what}: GUPPI says that it is on', 'the repeat guesser is on beside MTP' in log, log[-600:])
        if what == 'with MTP':
            add('MTP writes too', rd.get(0, 0) > 0, str(rd))
    return res, note

with ThreadPoolExecutor(max(1, (os.cpu_count() or 2) - 1)) as pool:
    for res, note in pool.map(brain_checks, enumerate(brains)):
        for r in res:
            check(*r)
        print(note)
print('all passed' if fails == 0 else f'{fails} failed')
sys.exit(1 if fails else 0)
