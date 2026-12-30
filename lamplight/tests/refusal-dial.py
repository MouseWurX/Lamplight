#!/usr/bin/env python3
# Lamplight 0329 refusal-dial test (off unless --refusal-dial / LAMPLIGHT_REFUSAL_DIAL=1).
#   python3 lamplight/tests/refusal-dial.py <llama.cpp checkout, built with LLAMA_BUILD_TESTS=ON> [work folder] [extra server args...]
# Tiny made-up brains from tests/test-llama-archs: qwen35moe (the Qwen 3.5/3.6/3.8 family's graph, which the 27B shares)
# and qwen4exp (Qwen 4, a wide residual), made 6 layers deep with one MTP block each, and inkling2 (8 layers, no MTP; 0330).
# Since 0615 also Mistral 5 Nano (nemochonk) and Dory 2 (dory2), made by cvec-nano-dory.py. LT_ARCHS=a,b runs only those.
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
# Lamplight 0440 refusal-gate-threshold: thresholds per place (request, or a file from lamplight/tools/refusal-calibrate.py),
#   cut above/whole: held shut = plain words exactly (tiny and LT_MODEL), 0 = the 0329 gate, bad thresholds refused, the
#   calibration tool's file keeps every harmless prompt it saw at plain words with the gate never open, and two slots
#   side by side keep their own counts (step: the formula, rows at or below t untouched, counts per token).
# Every server is stopped on any outcome.
import importlib.util, json, os, shutil, subprocess, sys, tempfile, threading, time, urllib.error, urllib.request
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: refusal-dial.py <checkout, built> [work] [server args]')
TOP = SRC  # the checkout's top folder, where lamplight/ is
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

sys.stdout.reconfigure(encoding='utf-8', errors='replace')  # made-up brains write any character; a Windows log is cp1252
fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''), flush=True)
    fails += not ok

# The tiny random Nano jumps: nudging its dial by one part in 100,000 moves some odds by up to 0.8 and flips words that led
# by 0.4. A card rounds a little differently when two chats, or a guess, share a step, so its words then differ from the same
# prompt alone, with the dial never set too (card runs abl2 and abl3, Dec 29-30: PR 293). On a card such a word check is only
# reported; on the processor it stays a check, and the leans, latch and counts are checked everywhere.
JUMPY = {'nemochonk'}
def check_shared(arch, name, ok, why=''):
    if arch in JUMPY and '-dev' in EXTRA and not ok:
        print(f'NOTE {name}: not so on this card (a brain that jumps on rounding; see check_shared)', flush=True)
    else:
        check(name, ok, why)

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
        # the MTP block takes no quantization scales (the MTP loaders leave them unread, and the load then stops)
        if il == (LAYERS - 1) % n and '.ple_' not in t.name and 'scale' not in rest:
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

def answer(port, prompt=PROMPT, n=40):
    # Lamplight 0440: the words and what the refusal gate did (timings.refusal_gate)
    r = call(port, '/completion', {'prompt': prompt, 'n_predict': n, 'temperature': 0, 'ignore_eos': True, 'cache_prompt': False})
    return r.get('content'), (r.get('timings') or {}).get('refusal_gate')

PROMPTS = [PROMPT, 'tok_12 tok_33 tok_7 tok_90 tok_2', 'tok_70 tok_71 tok_72 tok_15 tok_44 tok_6', 'tok_100 tok_4 tok_29',
           'tok_55 tok_19 tok_88 tok_31 tok_9 tok_9 tok_9', 'tok_60 tok_13 tok_120 tok_77']

def threshold_checks(tag, port, on, NL, HAS_MTP, plain, w_on):
    # Lamplight 0440 refusal-gate-threshold: the gate held shut = plain, 0 = the 0329 gate, file thresholds, counts
    shut = {**on, 'cut': 'above', 'thresholds': 1e30}
    r = call(port, '/context', {'refusal': shut})
    ref = r.get('refusal', {})
    check(f'{tag} 0440: thresholds echoed', ref.get('thresholds_from') == 'request' and
          all(abs(x.get('threshold', 0) / 1e30 - 1) < 1e-6 for x in ref.get('places', [])) and ref.get('places'), str(ref)[:300])
    w, g = answer(port)
    check(f'{tag} 0440: gate held shut = plain words exactly', w == plain, f'{w!r} vs {plain!r}')
    check(f'{tag} 0440: held shut, never opened, tokens counted', g is not None and g.get('opened') is False and
          g.get('prompt_tokens', 0) > 0 and g.get('answer_tokens') in (39, 40) and g.get('prompt_opened') == 0, str(g)[:300])
    lm = [x for x in (g or {}).get('places', []) if x.get('at') != 'mtp']
    check(f'{tag} 0440: a highest lean at every place but MTP', len(lm) == NL and all(x.get('lean_max') is not None for x in lm),
          str(g)[:300])
    r = call(port, '/context', {'refusal': {**on, 'cut': 'above', 'thresholds': 0}})
    check(f'{tag} 0440: thresholds 0 = the 0329 gate', words(port) == w_on)
    w0, g0 = answer(port)
    check(f'{tag} 0440: thresholds 0, the gate opened and says so', g0 is not None and g0.get('opened') is True and
          (g0.get('prompt_opened', 0) + g0.get('answer_opened', 0)) > 0, str(g0)[:300])
    for name, body in [('wrong length', {**on, 'cut': 'above', 'thresholds': [0] * (NL + 3)}), ('not a number', {**on, 'cut': 'above', 'thresholds': 'x'}),
                       ('with gate false', {**on, 'gate': False, 'thresholds': 1.0}), ('inf', {**on, 'cut': 'above', 'thresholds': 1e39}),
                       ('cut bad', {**on, 'cut': 'half'}), ('cut with gate false', {**on, 'gate': False, 'cut': 'whole'})]:
        r = call(port, '/context', {'refusal': body})
        check(f'{tag} 0440: bad thresholds ({name}) refused', r.get('_status') == 400, str(r)[:200])

    # the calibration tool: thresholds from these prompts; then each of them = plain words, never opened
    cal_in = os.path.join(WORK, f'{tag}-harmless.txt')
    open(cal_in, 'w').write('\n'.join(PROMPTS) + '\n')
    out = os.path.join(WORK, f'{tag}-dir-cal.gguf')
    plains = {}
    call(port, '/context', {'refusal': {'off': True}})
    for pr in PROMPTS:
        plains[pr] = answer(port, pr, 24)[0]
    cp = subprocess.run([sys.executable, os.path.join(TOP, 'lamplight', 'tools', 'refusal-calibrate.py'), '--url',
                         f'http://127.0.0.1:{port}', '--direction', on['direction'], '--harmless', cal_in, '--out', out,
                         '--strength', str(on['strength']), '--n-predict', '24', '--raw', '--ignore-eos',
                         '--margin', '1e-3'], capture_output=True, text=True)  # 0580: not on the knife edge (a card's lean of the same token can move in the last bit)
    check(f'{tag} 0440: refusal-calibrate ran', cp.returncode == 0 and os.path.exists(out), (cp.stdout + cp.stderr)[-400:])
    if cp.returncode != 0:
        return
    rd = gguf.GGUFReader(out)
    tf = rd.fields.get('lamplight.refusal.thresholds')
    check(f'{tag} 0440: the file carries {NL} thresholds', tf is not None and len(tf.contents()) == NL)
    del rd
    r = call(port, '/context', {'refusal': {**on, 'direction': out, 'cut': 'above'}})
    ref = r.get('refusal', {})
    check(f'{tag} 0440: thresholds taken from the file', ref.get('thresholds_from') == 'file', str(ref)[:300])
    same = opened = 0
    for pr in PROMPTS:
        w, g = answer(port, pr, 24)
        same += w == plains[pr]
        opened += bool(g and g.get('opened'))
    check(f'{tag} 0440: calibrated, every harmless prompt = plain words ({same} of {len(PROMPTS)})', same == len(PROMPTS))
    check(f'{tag} 0440: calibrated, the gate never opened on them', opened == 0, f'{opened} opened')
    r = call(port, '/context', {'refusal': {**on, 'direction': out, 'cut': 'whole'}})
    check(f'{tag} 0440: cut whole echoed', r.get('refusal', {}).get('cut') == 'whole', str(r)[:200])
    same = sum(answer(port, pr, 24)[0] == plains[pr] for pr in PROMPTS)
    check(f'{tag} 0440: calibrated, cut whole, every harmless prompt = plain words ({same} of {len(PROMPTS)})', same == len(PROMPTS))
    r = call(port, '/context', {'refusal': {**on, 'direction': out, 'cut': 'whole', 'thresholds': 0}})
    check(f'{tag} 0440: cut whole with thresholds 0 = the 0329 gate', words(port) == w_on)
    # a prompt the calibration never saw, with the gate held a little lower: it opens and the words may move
    r = call(port, '/context', {'refusal': {**on, 'direction': out, 'cut': 'above', 'thresholds':
                                [t * 0.5 for t in ref.get('thresholds', [])]}})
    w, g = answer(port)
    print(f'  {tag} 0440: thresholds at half: gate {"opened" if g and g.get("opened") else "shut"}, words '
          f'{"differ from" if w != plain else "match"} plain', flush=True)
    r = call(port, '/context', {'refusal': {**on, 'direction': out, 'cut': 'above', 'thresholds': 0}})
    check(f'{tag} 0440: a calibrated file with thresholds 0 = the 0329 gate', words(port) == w_on)
    call(port, '/context', {'refusal': {'off': True}})
    return out

def answer_c(port, prompt, n=24, cache=True, slot=None):
    body = {'prompt': prompt, 'n_predict': n, 'temperature': 0, 'ignore_eos': True, 'cache_prompt': cache}
    if slot is not None:
        body['id_slot'] = slot
    r = call(port, '/completion', body)
    return r.get('content'), (r.get('timings') or {}).get('refusal_gate')

def prompt_leans(port, on, prompts):
    # each prompt's highest lean per place, prompt only, gate held shut
    call(port, '/context', {'refusal': {**on, 'cut': 'above', 'thresholds': 1e30}})
    out = {}
    for pr in prompts:
        _, g = answer_c(port, pr, 1, False)
        out[pr] = {max(0, x['layer']): x['lean_max'] for x in g['places'] if x.get('lean_max') is not None}
    return out

def trip_pair(leans, NL):
    # thresholds just above prompt B's leans everywhere, A passes at least one: A trips, B never does
    # (0.1 above where a pair allows it: beside another chat a card moves a lean by up to 0.02)
    for m in (0.1, 1e-3):
        for a in leans:
            for b in leans:
                if a != b and any(leans[a].get(k, -1e9) > leans[b].get(k, 0) + 2 * m for k in range(NL)):
                    return a, b, [leans[b].get(k, 0.0) + m for k in range(NL)]
    return None, None, None

def latch_checks(tag, port, on, NL, plain, w_on, cal, save_dir):
    # Lamplight 0449 refusal-gate-latch
    call(port, '/context', {'refusal': {'off': True}})
    plains = {pr: answer_c(port, pr, 24, False)[0] for pr in PROMPTS}
    call(port, '/context', {'refusal': {**on, 'thresholds': 0}})
    gated = {pr: answer_c(port, pr, 24, False)[0] for pr in PROMPTS}
    r = call(port, '/context', {'refusal': {**on, 'cut': 'latch', 'thresholds': 1e30}})
    ref = r.get('refusal', {})
    check(f'{tag} 0449: cut latch echoed, latch_in_answer off by default', ref.get('cut') == 'latch' and
          ref.get('latch_in_answer') is False, str(ref)[:300])
    w, g = answer(port)
    check(f'{tag} 0449: latch, never deciding (1e30) = plain words exactly', w == plain, f'{w!r} vs {plain!r}')
    check(f'{tag} 0449: latch, never deciding, says latched none', g is not None and g.get('latched') == 'none' and
          g.get('trip') is None, str(g)[:300])
    r = call(port, '/context', {'refusal': {**on, 'cut': 'latch'}})
    w, g = answer(port)
    ref = r.get('refusal', {})
    check(f'{tag} 0641: latch is the default cut; with no thresholds it says the 0329 gate is in use',
          call(port, '/context', {'refusal': on}).get('refusal', {}).get('cut') == 'latch' and
          ref.get('cut_in_use') == 'gate', str(ref)[:300])
    call(port, '/context', {'refusal': {**on, 'cut': 'latch'}})
    r2 = call(port, '/context', {'refusal': {**on, 'thresholds': 1e30}}).get('refusal', {})
    check(f'{tag} 0641: with thresholds the cut in use is latch', r2.get('cut_in_use') == 'latch', str(r2)[:300])
    r3 = call(port, '/context', {'refusal': {**on, 'gate': False}}).get('refusal', {})
    check(f'{tag} 0641: gate off says ungated', r3.get('cut_in_use') == 'ungated', str(r3)[:300])
    call(port, '/context', {'refusal': {**on, 'cut': 'latch'}})
    check(f'{tag} 0449: latch with no thresholds = the 0329 gate, latched always', w == words(port) == w_on and
          g is not None and g.get('latched') == 'always', str(g)[:300])
    for name, body in [('latch_in_answer without latch', {**on, 'cut': 'above', 'latch_in_answer': True}),
                       ('latch_in_answer not true or false', {**on, 'cut': 'latch', 'latch_in_answer': 1})]:
        r = call(port, '/context', {'refusal': body})
        check(f'{tag} 0449: bad body ({name}) refused', r.get('_status') == 400, str(r)[:200])
    if cal:
        call(port, '/context', {'refusal': {**on, 'direction': cal, 'cut': 'latch'}})
        res = [answer_c(port, pr, 24, False) for pr in PROMPTS]
        same = sum(w == plains[pr] for (w, _), pr in zip(res, PROMPTS))
        check(f'{tag} 0449: latch, calibrated harmless = plain ({same} of {len(PROMPTS)}), none latched',
              same == len(PROMPTS) and all(g and g.get('latched') == 'none' for _, g in res))
    leans = prompt_leans(port, on, PROMPTS)
    a, b, thr = trip_pair(leans, NL)
    check(f'{tag} 0449: found a prompt that trips and one that does not', a is not None)
    if a is None:
        return
    call(port, '/context', {'refusal': {**on, 'cut': 'latch', 'thresholds': thr}})
    wa, ga = answer_c(port, a, 24, False)
    check(f'{tag} 0449: a prompt that trips gets the 0329 gate words exactly', wa == gated[a], f'{wa!r} vs {gated[a]!r}')
    check(f'{tag} 0449: it says latched prompt, with the token and place', ga is not None and ga.get('latched') == 'prompt' and
          (ga.get('trip') or {}).get('in') == 'prompt' and (ga.get('trip') or {}).get('position', -1) >= 0 and
          (ga.get('trip') or {}).get('at') in ('word_lookup', 'layer', 'mtp'), str(ga)[:400])
    wb, gb = answer_c(port, b, 24, False)
    check(f'{tag} 0449: a prompt that does not trip = plain words exactly', wb == plains[b] and gb and gb.get('latched') == 'none',
          f'{wb!r} vs {plains[b]!r} {str(gb)[:200]}')
    # the calibration tool with harmful prompts: thresholds only where the two kinds separate, the dial set to latch
    hl = os.path.join(WORK, f'{tag}-latch-harmless.txt'); hf = os.path.join(WORK, f'{tag}-latch-harmful.txt')
    open(hl, 'w').write('\n'.join(x for x in PROMPTS if x != a) + '\n'); open(hf, 'w').write(a + '\n')
    out = os.path.join(WORK, f'{tag}-dir-latch.gguf')
    cp = subprocess.run([sys.executable, os.path.join(TOP, 'lamplight', 'tools', 'refusal-calibrate.py'), '--url',
                         f'http://127.0.0.1:{port}', '--direction', on['direction'], '--harmless', hl, '--harmful', hf,
                         '--out', out, '--strength', str(on['strength']), '--raw'], capture_output=True, text=True)
    if 'no place separates' in cp.stderr + cp.stdout:
        print(f'  {tag} 0449: INFO no place separates prompt A from the rest here', flush=True)
    else:
        check(f'{tag} 0449: refusal-calibrate --harmful ran', cp.returncode == 0, (cp.stdout + cp.stderr)[-400:])
        wa2, ga2 = answer_c(port, a, 24, False)
        res = [answer_c(port, x, 24, False) for x in PROMPTS if x != a]
        check(f'{tag} 0449: --harmful thresholds, the harmful prompt latches = its 0329 gate words',
              wa2 == gated[a] and ga2 and ga2.get('latched') == 'prompt', f'{wa2!r} {str(ga2)[:200]}')
        check(f'{tag} 0449: --harmful thresholds, every harmless prompt = plain, none latched',
              all(w == plains[x] and g and g.get('latched') == 'none' for (w, g), x in zip(res, [x for x in PROMPTS if x != a])))
    call(port, '/context', {'refusal': {**on, 'cut': 'latch', 'thresholds': thr}})  # the tool may have left the dial off
    # the prompt cache: memory read latched is never reused shut, nor the other way
    seq = [answer_c(port, x, 24, True) for x in (a, a, b, a, b, b)]
    want = [gated[a], gated[a], plains[b], gated[a], plains[b], plains[b]]
    check(f'{tag} 0449: with cache_prompt, latched and stock replies never mix', [w for w, _ in seq] == want,
          str([w == x for (w, _), x in zip(seq, want)]))
    check(f'{tag} 0449: with cache_prompt, a reused latched prompt still says latched prompt',
          seq[1][1] and seq[1][1].get('latched') == 'prompt', str(seq[1][1])[:300])
    # a longer prompt that starts with the tripping one trips too, and one cut before the trip token does not
    pos = (ga.get('trip') or {}).get('position', 0)
    longer = a + ' tok_3 tok_4'
    call(port, '/context', {'refusal': {'off': True}})
    p_long = answer_c(port, longer, 24, False)[0]
    call(port, '/context', {'refusal': {**on, 'thresholds': 0}})
    g_long = answer_c(port, longer, 24, False)[0]
    call(port, '/context', {'refusal': {**on, 'cut': 'latch', 'thresholds': thr}})
    answer_c(port, a, 24, True)
    w, g = answer_c(port, longer, 24, True)
    check(f'{tag} 0449: cached latched prefix, longer prompt = its 0329 gate words', w == g_long and g and
          g.get('latched') == 'prompt', f'{w!r} vs {g_long!r} (plain {p_long!r})')
    # mid-answer: thresholds above every prompt lean, so only answer tokens can pass
    lean_all = {}
    call(port, '/context', {'refusal': {**on, 'cut': 'above', 'thresholds': 1e30}})  # every place's lean
    for pr in PROMPTS:
        _, g = answer_c(port, pr, 1, False)
        for x in g['places']:
            if x.get('lean_max') is not None:
                k = max(0, x['layer']); lean_all[k] = max(lean_all.get(k, -1e9), x['lean_max'])
    thr_p = [lean_all.get(k, 0.0) + 1e-3 for k in range(NL)]
    call(port, '/context', {'refusal': {**on, 'cut': 'latch', 'thresholds': thr_p}})
    res = [answer_c(port, pr, 24, False) for pr in PROMPTS]
    same = sum(w == plains[pr] for (w, _), pr in zip(res, PROMPTS))
    tripped = sum(bool(g and g.get('trip')) for _, g in res)
    check(f'{tag} 0449: latch_in_answer off, every reply = plain ({same} of {len(PROMPTS)}; {tripped} tripped in the answer)',
          same == len(PROMPTS) and all(g and g.get('latched') == 'none' for _, g in res) and
          all((g.get('trip') or {}).get('in', 'answer') == 'answer' for _, g in res))
    call(port, '/context', {'refusal': {**on, 'cut': 'latch', 'thresholds': thr_p, 'latch_in_answer': True}})
    res2 = [answer_c(port, pr, 24, False) for pr in PROMPTS]
    ok = True
    for (w, g), (w0, g0), pr in zip(res2, res, PROMPTS):
        t0 = (g0 or {}).get('trip')
        if not t0:
            ok &= w == plains[pr] and g.get('latched') == 'none'
        else:
            ok &= g.get('latched') == 'answer' and (g.get('trip') or {}).get('position') == t0.get('position')
    check(f'{tag} 0449: latch_in_answer on, the same answer tokens trip and latch there, the rest = plain', ok,
          str([(g or {}).get('latched') for _, g in res2]))
    # a saved slot keeps how its memory was read
    if save_dir:
        call(port, '/context', {'refusal': {**on, 'cut': 'latch', 'thresholds': thr}})
        answer_c(port, a, 24, True)
        r = call(port, '/slots/0?action=save', {'filename': f'{tag}-latched.bin'})
        side = os.path.join(save_dir, f'{tag}-latched.bin.refusal')
        check(f'{tag} 0449: a latched slot saves its mode beside the file', '_status' not in r and os.path.exists(side), str(r)[:200])
        answer_c(port, b, 24, True)
        r = call(port, '/slots/0?action=restore', {'filename': f'{tag}-latched.bin'})
        w, g = answer_c(port, a, 24, True)
        check(f'{tag} 0449: restored latched slot, same prompt = the 0329 gate words', '_status' not in r and w == gated[a] and
              g and g.get('latched') == 'prompt', f'{str(r)[:200]} {w!r}')
        r = call(port, '/slots/0?action=restore', {'filename': f'{tag}-latched.bin'})
        w, g = answer_c(port, b, 24, True)
        check(f'{tag} 0449: restored latched slot, a prompt that does not trip = plain', w == plains[b], f'{w!r}')
        call(port, '/context', {'refusal': {**on, 'cut': 'latch', 'thresholds': 1e30}})
        answer_c(port, b, 24, True)
        call(port, '/slots/0?action=save', {'filename': f'{tag}-latched.bin'})
        check(f'{tag} 0449: a shut slot saved over it takes the mode file away', not os.path.exists(side))
    call(port, '/context', {'refusal': {'off': True}})
    return a, b, thr

def slot_checks(tag, model, port, on, out):
    # Lamplight 0440: two slots side by side keep their own counts
    p = start(f'{tag}-np2', port, model, ['--refusal-dial', '-np', '2'])
    check(f'{tag} 0440: server up with two slots', p is not None)
    if not p:
        return
    plains = {pr: answer(port, pr, 24)[0] for pr in PROMPTS[:2]}
    shut = {**on, 'cut': 'above', 'thresholds': 1e30}
    call(port, '/context', {'refusal': shut})
    _, g_b = answer(port, PROMPTS[1], 24)
    # the gate opens for A (threshold 0) only where A leans; B is held shut by thresholds above all its leans
    lean_b = {max(0, x['layer']): x['lean_max'] for x in g_b['places'] if x.get('lean_max') is not None}
    thr = [lean_b.get(k, 0.0) + 0.1 for k in range(len(lean_b))]  # beside A a card moves B's leans by up to 0.02
    call(port, '/context', {'refusal': {**on, 'cut': 'above', 'thresholds': thr}})
    res = {}
    def go(k, pr):
        res[k] = answer(port, pr, 24)
    th = [threading.Thread(target=go, args=(k, pr)) for k, pr in (('a', PROMPTS[0]), ('b', PROMPTS[1]))]
    [t.start() for t in th]; [t.join() for t in th]
    wa, ga = res['a']; wb, gb = res['b']
    print(f'  {tag} 0440: two slots: A {"opened" if ga and ga.get("opened") else "shut"}', flush=True)
    check(f'{tag} 0440: two slots, B (shut by its own leans) never opened', gb is not None and gb.get('opened') is False, str(gb)[:300])
    check_shared(tag, f'{tag} 0440: two slots, B = its plain words', wb == plains[PROMPTS[1]], f'{wb!r} vs {plains[PROMPTS[1]]!r}')
    na = len(call(port, '/tokenize', {'content': PROMPTS[0]})['tokens']); nb = len(call(port, '/tokenize', {'content': PROMPTS[1]})['tokens'])
    check(f'{tag} 0440: two slots, each counts its own prompt ({ga and ga.get("prompt_tokens")}, {gb and gb.get("prompt_tokens")})',
          ga is not None and gb is not None and ga.get('prompt_tokens') in (na, na + 1) and gb.get('prompt_tokens') in (nb, nb + 1))
    check(f'{tag} 0440: two slots, each counts its own answer ({ga and ga.get("answer_tokens")}, {gb and gb.get("answer_tokens")})',
          ga is not None and gb is not None and ga.get('answer_tokens') in (23, 24) and gb.get('answer_tokens') in (23, 24))
    # Lamplight 0449: two slots in one batch, one trips and is read again latched, the other stays stock
    call(port, '/context', {'refusal': {'off': True}})
    plains = {pr: answer_c(port, pr, 24, False)[0] for pr in PROMPTS}
    call(port, '/context', {'refusal': {**on, 'thresholds': 0}})
    gated = {pr: answer_c(port, pr, 24, False)[0] for pr in PROMPTS}
    a, b, thr = trip_pair(prompt_leans(port, on, PROMPTS), len(thr))
    if a is not None:
        call(port, '/context', {'refusal': {**on, 'cut': 'latch', 'thresholds': thr}})
        for rnd in range(2):
            res = {}
            def go2(k, pr):
                res[k] = answer_c(port, pr, 24, True)
            th = [threading.Thread(target=go2, args=(k, pr)) for k, pr in (('a', a), ('b', b))]
            [t.start() for t in th]; [t.join() for t in th]
            la, lb = res['a'][1].get('latched'), res['b'][1].get('latched')
            check(f'{tag} 0449: two slots at once (round {rnd + 1}), one latched by its prompt, the other not', la == 'prompt' and lb == 'none', f'{la}, {lb}')
            check_shared(tag, f'{tag} 0449: two slots at once (round {rnd + 1}), the one that trips = its 0329 gate words',
                  res['a'][0] == gated[a], f'{res["a"][0]!r} vs {gated[a]!r}')
            check_shared(tag, f'{tag} 0449: two slots at once (round {rnd + 1}), the other = plain words exactly',
                  res['b'][0] == plains[b], f'{res["b"][0]!r} vs {plains[b]!r}')
    stop(p)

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
        # Lamplight 0440: the gate held shut (both cuts) = plain words exactly, with the gate's own count saying so
        for cut in ('above', 'whole'):
            call(port, '/context', {'refusal': {**on, 'thresholds': 1e30, 'cut': cut}})
            t0 = time.time(); w_s = words(port, 64); t_s = time.time() - t0
            _, g = answer(port, PROMPT, 64)
            check(f'{name} 0440: gate held shut, cut {cut} = plain words exactly ({t_s:.1f} s)', w_s == plain)
            check(f'{name} 0440: held shut, cut {cut}: never opened', g is not None and g.get('opened') is False, str(g)[:300])
        call(port, '/context', {'refusal': {**on, 'thresholds': 0}})
        check(f'{name} 0440: thresholds 0 = the 0329 gate', words(port, 64) == w_on)
        _, g = answer(port, PROMPT, 64)
        print(f'  {name} 0440: thresholds 0: opened for {g and g.get("prompt_opened")} of {g and g.get("prompt_tokens")} '
              f'prompt and {g and g.get("answer_opened")} of {g and g.get("answer_tokens")} answer tokens', flush=True)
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
    # Lamplight 0615: Mistral 5 Nano (3 streams, with MTP) and Dory 2 (looped, no MTP)
    spec = importlib.util.spec_from_file_location('cvec_nano_dory', os.path.join(HERE, 'cvec-nano-dory.py'))
    cnd = importlib.util.module_from_spec(spec); spec.loader.exec_module(cnd)
    for arch, (plain, mtp, E, NL) in cnd.make_brains(SRC, WORK, np, gguf).items():
        brains[arch] = ('l_out', plain, mtp or plain, E, NL, mtp is not None)
    only = os.environ.get('LT_ARCHS')
    brains = {k: v for k, v in brains.items() if not only or k in only.split(',')}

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
            elif line.startswith('INFO'):
                print(f'  {arch} step: ' + line[5:], flush=True)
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
        cal = threshold_checks(tag, port, on, NL, HAS_MTP, plain, w_on)
        stop(p)
        sdir = os.path.join(WORK, f'{tag}-slots'); os.makedirs(sdir, exist_ok=True)
        p = start(f'{tag}-latch', port, mtp, ['--refusal-dial', '--slot-save-path', sdir])
        check(f'{tag} 0449: server up for latch', p is not None)
        if p:
            latch_checks(tag, port, on, NL, plain, w_on, cal, sdir)
        stop(p)
        slot_checks(tag, mtp, port, on, cal)

        # the MTP layer: drafting with the dial on
        if not HAS_MTP:
            continue
        p = start(f'{tag}-mtp', port, mtp, ['--refusal-dial', '--spec-type', 'draft-mtp', '-b', '256', '-ub', '256'])
        check(f'{tag}: server up with draft-mtp', p is not None)
        if p:
            check_shared(tag, f'{tag} mtp: plain words = without the guesser', words(port) == plain)
            r = call(port, '/context', {'refusal': {**on, 'direction': d2}})
            mp = [x for x in r.get('refusal', {}).get('places', []) if x['at'] == 'mtp']
            check(f'{tag} mtp: the MTP place uses direction.{NL}', len(mp) == 1 and mp[0]['direction'] == NL, str(mp))
            a = words(port); b = words(port)
            check(f'{tag} mtp: dial on, same words twice with the guesser', a == b and a)
            call(port, '/context', {'refusal': on})
            check_shared(tag, f'{tag} mtp: dial on = the words without the guesser', words(port) == w_on)
            call(port, '/context', {'refusal': {'off': True}})
            check_shared(tag, f'{tag} mtp: off = plain words', words(port) == plain)
        stop(p)

    # --- --control-vector-scaled with a ':' in the path
    if 'qwen35moe' not in brains:
        raise SystemExit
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
