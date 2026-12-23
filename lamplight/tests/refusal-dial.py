#!/usr/bin/env python3
# Lamplight 0329 refusal-dial test (off unless --refusal-dial / LAMPLIGHT_REFUSAL_DIAL=1).
#   python3 lamplight/tests/refusal-dial.py <llama.cpp checkout, built with LLAMA_BUILD_TESTS=ON> [work folder] [extra server args...]
# Tiny made-up brains from tests/test-llama-archs: qwen35moe (the Qwen 3.5/3.6/3.8 family's graph, which the 27B shares)
# and qwen4exp (Qwen 4, a wide residual), made 6 layers deep with one MTP block each, and inkling2 (8 layers, no MTP; 0330).
#   step:   lamplight/tests/refusal-dial-step.cpp, built against the tree, checks the projection inside the engine at
#           the word lookup and at single layers against x - s*max(0, x.r)*r (and ungated), rows with x.r <= 0
#           untouched, the place before unchanged, strength 0 and off = plain scores bit for bit
#   server: without the key /props says refusal_dial false and POST /context {"refusal"} is refused; with it /props
#           says true, words = plain until set, the dial echoes what it did (places: word lookup, layers, MTP), off and
#           strength 0 give the plain words back exactly, bad bodies are refused and keep the dial, a busy slot refuses
#           it, a context remade by POST /context keeps it, and with --spec-type draft-mtp the dial runs in the MTP
#           layer too (same words twice, and the same words as without the guesser)
#   cvec:   --control-vector-scaled takes a path with ':' in it (Windows C:\ paths) and gives the same words as the
#           same file under a plain path
# Extra args go to every llama-server (e.g. -dev CUDA0 -ngl 99 on a card; the step program gets -ngl from LT_NGL).
# LT_MODEL = a real model: only it is checked (a random direction for its size, as a generated file would be): key off and
# on, dial on echoed with every place, words repeat, off = plain exactly, a remade context keeps it, and with LT_MTP=1
# the same with --spec-type draft-mtp (its MTP head inside the file, or in LT_MD). LT_ARGS = extra server args for it
# only (no paths: split at spaces).
# Every server is stopped on any outcome.
import json, os, shutil, subprocess, sys, tempfile, threading, time, urllib.error, urllib.request
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: refusal-dial.py <checkout, built> [work] [server args]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='refusal-')
EXTRA = sys.argv[3:]
BIN = os.environ.get('LT_BIN') or os.path.join(SRC, 'build', 'bin')
NGL = os.environ.get('LT_NGL', '0')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
import gguf
os.makedirs(WORK, exist_ok=True)
LAYERS = 6

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''), flush=True)
    fails += not ok

def kv_copy(r, w, arch, fix):
    for k, f in r.fields.items():
        if k.startswith('GGUF.') or k == 'general.architecture':
            continue
        t = f.types[0]; sub = f.types[-1] if t == gguf.GGUFValueType.ARRAY else None; v = f.contents()
        if sub is not None and len(v) == 0:
            continue
        v = fix(k, v, sub)
        w.add_key_value(k, v, t, sub_type=sub)

def put(w, name, t):
    w.add_tensor(name, np.array(t.data), raw_shape=list(reversed([int(x) for x in t.shape])), raw_dtype=t.tensor_type)

def deepen_with_mtp(src, dst, arch):
    # the 2 made-up blocks repeated to LAYERS, then the last block again as the MTP block with fresh nextn tensors
    r = gguf.GGUFReader(src); n = int(r.fields[f'{arch}.block_count'].contents())
    E = int(r.fields[f'{arch}.embedding_length'].contents())
    N = LAYERS + 1
    w = gguf.GGUFWriter(dst, arch)
    def fix(k, v, sub):
        if k == f'{arch}.block_count': return N
        if k == f'{arch}.nextn_predict_layers': return 1
        if sub is not None and len(v) == n and not k.startswith('tokenizer'): return [v[min(i, LAYERS - 1) % n] for i in range(N)]
        return v
    kv_copy(r, w, arch, fix)
    if f'{arch}.nextn_predict_layers' not in r.fields:
        w.add_uint32(f'{arch}.nextn_predict_layers', 1)
    g = {}
    for t in r.tensors:
        g[t.name] = t
        if not t.name.startswith('blk.'):
            put(w, t.name, t); continue
        il = int(t.name.split('.')[1]); rest = t.name.split('.', 2)[2]
        targets = [il] if '.ple_' in t.name else list(range(il, LAYERS, n))
        # the MTP block takes no quantization scales (qwen35moe's MTP loader reads the plain weights only)
        if il == (LAYERS - 1) % n and '.ple_' not in t.name and not (arch == 'qwen35moe' and 'scale' in rest):
            targets.append(LAYERS)  # the MTP block
        for j in targets:
            put(w, f'blk.{j}.{rest}', t)
    rng = np.random.default_rng(7)
    L = f'blk.{LAYERS}.nextn.'
    w.add_tensor(L + 'eh_proj.weight', (rng.standard_normal((E, 2 * E)) * 0.05).astype(np.float32))
    w.add_tensor(L + 'enorm.weight', np.ones(E, np.float32))
    if arch == 'qwen4exp':
        for nm, sn in [('hc_head_norm', 'output_hc_norm'), ('hc_head_down', 'output_hc_down'), ('hc_head_up', 'output_hc_up')]:
            put(w, L + nm + '.weight', g[sn + '.weight'])
        w.add_tensor(L + 'hnorm.weight', np.ones(int(g['output_hc_down.weight'].shape[0]), np.float32))
    else:
        w.add_tensor(L + 'hnorm.weight', np.ones(E, np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    return E

def deepen(src, dst, arch):
    # the same without MTP (for the step program, which reads only the main graph)
    r = gguf.GGUFReader(src); n = int(r.fields[f'{arch}.block_count'].contents())
    w = gguf.GGUFWriter(dst, arch)
    def fix(k, v, sub):
        if k == f'{arch}.block_count': return LAYERS
        if sub is not None and len(v) == n and not k.startswith('tokenizer'): return [v[i % n] for i in range(LAYERS)]
        return v
    kv_copy(r, w, arch, fix)
    for t in r.tensors:
        if not t.name.startswith('blk.'):
            put(w, t.name, t); continue
        il = int(t.name.split('.')[1]); rest = t.name.split('.', 2)[2]
        for j in ([il] if '.ple_' in t.name else range(il, LAYERS, n)):
            put(w, f'blk.{j}.{rest}', t)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

def make_dir(out, E, layers, seed, scale=1.0):
    # the format llama-cvector-generator writes: arch "controlvector", one f32 "direction.<il>" per layer
    w = gguf.GGUFWriter(out, 'controlvector')
    w.add_string('controlvector.model_hint', 'test'); w.add_int32('controlvector.layer_count', len(layers))
    rng = np.random.default_rng(seed)
    for il in layers:
        w.add_tensor(f'direction.{il}', (rng.standard_normal(E) * scale).astype(np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

def call(port, path, body=None, timeout=300):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f'http://127.0.0.1:{port}{path}', data, {'Content-Type': 'application/json'})
    try:
        return json.loads(urllib.request.urlopen(req, timeout=timeout).read())
    except urllib.error.HTTPError as e:
        try:
            return {'_status': e.code, **json.loads(e.read())}
        except Exception:
            return {'_status': e.code}

procs = []
def start(name, port, model, extra, env_more=None):
    log = open(os.path.join(WORK, f'{name}.log'), 'w')
    p = subprocess.Popen([os.path.join(BIN, 'llama-server'), '-m', model, '--port', str(port), '-c', '1024', '-np', '1',
                          '-t', '2', *extra, *EXTRA], stdout=log, stderr=subprocess.STDOUT,
                         env={**os.environ, **(env_more or {})})
    procs.append(p)
    for _ in range(600):
        if p.poll() is not None:
            return None
        try:
            if urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=1).status == 200:
                return p
        except Exception:
            pass
        time.sleep(0.2)
    return None

def stop(p):
    if p and p.poll() is None:
        p.terminate()
        try:
            p.wait(20)
        except subprocess.TimeoutExpired:
            p.kill()

PROMPT = 'tok_5 tok_9 tok_17 tok_3 tok_40 tok_22 tok_8 tok_61'
def words(port, n=40):
    r = call(port, '/completion', {'prompt': PROMPT, 'n_predict': n, 'temperature': 0, 'ignore_eos': True, 'cache_prompt': True})
    return r.get('content')

REAL = os.environ.get('LT_MODEL', '')

def real_checks(model):
    rd = gguf.GGUFReader(model)
    arch = bytes(rd.fields['general.architecture'].parts[-1]).decode()
    n = int(rd.fields[f'{arch}.block_count'].parts[-1][0]); E = int(rd.fields[f'{arch}.embedding_length'].parts[-1][0])
    nextn = int(rd.fields[f'{arch}.nextn_predict_layers'].parts[-1][0]) if f'{arch}.nextn_predict_layers' in rd.fields else 0
    n -= nextn
    del rd
    tag = f'real {arch}'
    print(f'{tag}: {os.path.basename(model)}, {n} layers, n_embd {E}', flush=True)
    d = os.path.join(WORK, 'real-dir.gguf'); make_dir(d, E, range(1, n), 9)
    on = {'direction': d, 'strength': 2.0, 'mode': 'project', 'gate': True}
    extra = os.environ.get('LT_ARGS', '').split() + (['-md', os.environ['LT_MD']] if os.environ.get('LT_MD') else [])
    port = 18330
    for mtp in ([False, True] if os.environ.get('LT_MTP') == '1' else [False]):
        name = tag + (' mtp' if mtp else '')
        p = start(name.replace(' ', '-'), port, model, ['--refusal-dial', *extra] + (['--spec-type', 'draft-mtp'] if mtp else []))
        check(f'{name}: server up', p is not None)
        if not p:
            continue
        check(f'{name}: /props refusal_dial true', call(port, '/props').get('refusal_dial') is True)
        t0 = time.time(); plain = words(port, 64); t_plain = time.time() - t0
        r = call(port, '/context', {'refusal': on})
        pl = r.get('refusal', {}).get('places', [])
        want_mtp = mtp or nextn > 0  # an MTP place only where an MTP layer runs (0330)
        check(f'{name}: dial on, every place', len(pl) == n + (1 if want_mtp else 0) and
              (pl[-1]['at'] == 'mtp') == want_mtp, str(r)[:300])
        t0 = time.time(); w_on = words(port, 64); t_on = time.time() - t0
        print(f'  {name}: words with a random direction {"differ from" if w_on != plain else "match"} plain; '
              f'{t_plain:.1f} s plain, {t_on:.1f} s dial on (64 words, prompt included)', flush=True)
        check(f'{name}: dial on, same words twice', words(port, 64) == w_on)
        r = call(port, '/context', {'n_ctx': 2048})
        check(f'{name}: a remade context keeps the dial', words(port, 64) == w_on, str(r)[:200])
        call(port, '/context', {'refusal': {'off': True}})
        check(f'{name}: off = plain words exactly', words(port, 64) == plain)
        stop(p)

try:
    if REAL:
        real_checks(REAL)
        raise SystemExit
    # --- the brains
    brains = {}
    for arch, lname in [('qwen35moe', 'l_out'), ('qwen4exp', 'l_last')]:
        raw = os.path.join(WORK, f'{arch}-moe.gguf')
        if not os.path.exists(raw):
            subprocess.check_call([os.path.join(BIN, 'test-llama-archs'), '-a', arch, '-s', '4', '-o', WORK],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        mtp = os.path.join(WORK, f'{arch}-{LAYERS}-mtp.gguf'); plain = os.path.join(WORK, f'{arch}-{LAYERS}.gguf')
        E = deepen_with_mtp(raw, mtp, arch)
        deepen(raw, plain, arch)
        brains[arch] = (lname, plain, mtp, E, LAYERS, True)
    # Lamplight 0330: Inkling 2 (8 made-up layers as written, no MTP)
    raw = os.path.join(WORK, 'inkling2-moe.gguf')
    if not os.path.exists(raw):
        subprocess.check_call([os.path.join(BIN, 'test-llama-archs'), '-a', '^inkling2$', '-s', '4', '-o', WORK],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    rd = gguf.GGUFReader(raw)
    brains['inkling2'] = ('l_out', raw, raw, int(rd.fields['inkling2.embedding_length'].contents()),
                          int(rd.fields['inkling2.block_count'].contents()), False)
    del rd

    # --- step: inside the engine
    exe = os.path.join(BIN, 'test-refusal-dial')  # built by CMake with LLAMA_BUILD_TESTS (static builds too)
    if not (os.path.exists(exe) or os.path.exists(exe + '.exe')):
        exe = os.path.join(WORK, 'refusal-dial-step')
        subprocess.check_call(['c++', '-O2', '-std=c++17', '-I', os.path.join(SRC, 'include'), '-I', os.path.join(SRC, 'ggml', 'include'),
                               os.path.join(HERE, 'refusal-dial-step.cpp'), '-L', BIN, '-lllama', '-lggml', '-lggml-base',
                               f'-Wl,-rpath,{BIN}', '-o', exe])
    for arch, (lname, plain, mtp, E, NL, HAS_MTP) in brains.items():
        out = subprocess.run([exe, plain, lname, NGL], capture_output=True, text=True)
        for line in out.stdout.splitlines():
            if line.startswith('PASS') or line.startswith('FAIL'):
                check(f'{arch} step: ' + line[5:], line.startswith('PASS'))
        check(f'{arch} step program ran to the end', 'STEP ' in out.stdout, out.stderr[-400:])

    # --- server
    port = 18329
    for arch, (lname, plain, mtp, E, NL, HAS_MTP) in brains.items():
        tag = arch
        d1 = os.path.join(WORK, f'{arch}-dir.gguf'); make_dir(d1, E, range(1, NL), 1)          # as the generator writes
        d2 = os.path.join(WORK, f'{arch}-dir-mtp.gguf'); make_dir(d2, E, range(1, NL + 1), 2)  # with direction.n_layer
        dbad = os.path.join(WORK, f'{arch}-dir-bad.gguf'); make_dir(dbad, E + 8, range(1, NL), 3)
        on = {'direction': d1, 'strength': 4.0, 'mode': 'project', 'gate': True}

        p = start(f'{tag}-off', port, mtp, [])
        check(f'{tag}: server up without the key', p is not None)
        if p:
            check(f'{tag}: key off, /props refusal_dial false', call(port, '/props').get('refusal_dial') is False)
            r = call(port, '/context', {'refusal': on})
            check(f'{tag}: key off, POST /context refusal refused', r.get('_status') in (400, 501), str(r)[:200])
            plain_off = words(port)
        stop(p)

        p = start(f'{tag}-on', port, mtp, ['--refusal-dial'])
        check(f'{tag}: server up with --refusal-dial', p is not None)
        if not p:
            continue
        check(f'{tag}: /props refusal_dial true', call(port, '/props').get('refusal_dial') is True)
        plain = words(port)
        check(f'{tag}: key on, nothing set = plain words', plain == plain_off and plain)
        r = call(port, '/context', {'refusal': on})
        ref = r.get('refusal', {})
        where = sorted({x['at'] for x in ref.get('places', [])})
        check(f'{tag}: dial on, echoed', ref.get('direction') == d1 and ref.get('gate') is True and ref.get('mode') == 'project', str(r)[:300])
        check(f'{tag}: places = word lookup, layers 1..{NL - 1}' + (', MTP' if HAS_MTP else ' (no MTP layer)'),
              where == (['layer', 'mtp', 'word_lookup'] if HAS_MTP else ['layer', 'word_lookup']) and
              len(ref.get('places', [])) == NL + (1 if HAS_MTP else 0), str(ref.get('places'))[:300])
        w_on = words(port)
        print(f'  {tag}: words with the dial on {"differ from" if w_on != plain else "match"} plain', flush=True)
        check(f'{tag}: dial on, same words twice', words(port) == w_on)
        # bad bodies keep the dial
        for name, body in [('mode add', {**on, 'mode': 'add'}), ('weight 2', {**on, 'weights': [2]}),
                           ('unknown key', {**on, 'nope': 1}), ('no file', {**on, 'direction': os.path.join(WORK, 'none.gguf')}),
                           ('other model', {**on, 'direction': dbad}), ('too many weights', {**on, 'weights': [1] * (NL + 2)}),
                           ('with n_ctx', None)]:
            r = call(port, '/context', {'refusal': on, 'n_ctx': 512} if body is None else {'refusal': body})
            check(f'{tag}: bad body ({name}) refused', r.get('_status') == 400, str(r)[:200])
        check(f'{tag}: bad bodies keep the dial', words(port) == w_on)
        # busy slot
        res = {}
        def long_run():
            res['r'] = call(port, '/completion', {'prompt': PROMPT, 'n_predict': 600, 'temperature': 0, 'ignore_eos': True, 'cache_prompt': False})
        th = threading.Thread(target=long_run); th.start(); time.sleep(0.4)
        r = call(port, '/context', {'refusal': {'off': True}})
        th.join()
        busy_refused = r.get('_status') == 400 and 'busy' in json.dumps(r)
        check(f'{tag}: busy slot refuses the dial (or the reply ended first)', busy_refused or 'refusal' in r, str(r)[:200])
        if 'refusal' in r:
            call(port, '/context', {'refusal': on})
        # context remade keeps it
        r = call(port, '/context', {'n_ctx': 768})
        check(f'{tag}: POST /context n_ctx answered', r.get('n_ctx') == 768 or '_status' not in r, str(r)[:200])
        check(f'{tag}: a remade context keeps the dial', words(port) == w_on)
        # strength 0, weights 0, off
        r = call(port, '/context', {'refusal': {**on, 'strength': 0}})
        check(f'{tag}: strength 0 = plain words', words(port) == plain and r.get('refusal', {}).get('places') == [])
        call(port, '/context', {'refusal': {**on, 'weights': [0] * NL}})
        check(f'{tag}: weights all 0 = plain words', words(port) == plain)
        call(port, '/context', {'refusal': {**on, 'weights': [0, 0, 0, 1]}})
        w_l3 = words(port)
        print(f'  {tag}: dial at layer 3 only {"moves" if w_l3 != plain else "keeps"} the words', flush=True)
        r = call(port, '/context', {'refusal': {'off': True}})
        check(f'{tag}: off echoed', r.get('refusal') == {'off': True}, str(r)[:200])
        check(f'{tag}: off = plain words exactly', words(port) == plain)
        stop(p)

        # the MTP layer: drafting with the dial on
        if not HAS_MTP:
            continue
        p = start(f'{tag}-mtp', port, mtp, ['--refusal-dial', '--spec-type', 'draft-mtp', '-b', '256', '-ub', '256'])
        check(f'{tag}: server up with draft-mtp', p is not None)
        if p:
            check(f'{tag} mtp: plain words = without the guesser', words(port) == plain)
            r = call(port, '/context', {'refusal': {**on, 'direction': d2}})
            mp = [x for x in r.get('refusal', {}).get('places', []) if x['at'] == 'mtp']
            check(f'{tag} mtp: the MTP place uses direction.{NL}', len(mp) == 1 and mp[0]['direction'] == NL, str(mp))
            a = words(port); b = words(port)
            check(f'{tag} mtp: dial on, same words twice with the guesser', a == b and a)
            call(port, '/context', {'refusal': on})
            check(f'{tag} mtp: dial on = the words without the guesser', words(port) == w_on)
            call(port, '/context', {'refusal': {'off': True}})
            check(f'{tag} mtp: off = plain words', words(port) == plain)
        stop(p)

    # --- --control-vector-scaled with a ':' in the path
    lname, plain, mtp, E, NL, HAS_MTP = brains['qwen35moe']
    cdir = os.path.join(WORK, 'c:colon'); os.makedirs(cdir, exist_ok=True)
    make_dir(os.path.join(WORK, 'cv.gguf'), E, range(1, NL), 5, 0.5)
    shutil.copy(os.path.join(WORK, 'cv.gguf'), os.path.join(cdir, 'cv.gguf'))
    p = start('cv-plain', port, plain, ['--control-vector-scaled', os.path.join(WORK, 'cv.gguf') + ':0.7'])
    a = words(port) if p else None
    stop(p)
    p = start('cv-colon', port, plain, ['--control-vector-scaled', os.path.join(cdir, 'cv.gguf') + ':0.7'])
    check('--control-vector-scaled takes a path with ":" in it', p is not None)
    b = words(port) if p else None
    stop(p)
    check('the same words as under a plain path', a is not None and a == b)
except SystemExit:
    pass
finally:
    for p in procs:
        stop(p)

print('ALL PASS' if fails == 0 else f'FAILS {fails}', flush=True)
sys.exit(1 if fails else 0)
