#!/usr/bin/env python3
# Lamplight 0527/0528 test: learn which experts matter, then stop streaming the others (LLAMA_MOE_FOCUS=1, Turbo only).
# The brain here is made up so the right answer is known: in every layer the router likes experts 0..7 far more than the
# rest, and experts 0..3 of those give almost nothing (their output is 1000x smaller), so how often an expert is picked
# and how much it matters disagree. A stand-in card runs on this machine (ggml-rpc-server; build with GGML_RPC=ON), or a
# real/software Vulkan or CUDA card with FOCUS_DEV=<device name>. It checks that:
#   - off, and on but still learning, the words are a plain run's
#   - after learning, the often picked but empty experts are the first to be stopped and the heavy ones stay
#   - the drive reads go down, more so with a higher limit, and to about what the choice said (so what it keeps is not
#     read again); the part of the answer given up stays under the limit
#   - with a limit of 0 nothing is stopped and the words are a plain run's
#   - a hard and a soft stop both work, in small and big steps
#   - what was learned is saved, and used from the first word of the next run; a broken file is refused
#   - the warm-up teaches it nothing (0540)
#   - on Vulkan (FOCUS_DEV=Vulkan0), the counting leaves every merged kernel merged (0548); CUDA can't be asked that, there
#     the words of a run that only counts (LLAMA_MOE_FOCUS_LEARN=1000000000) must be a plain run's
#   - without the drive tier, or without the cache, it says NOT USED
#   python3 lamplight/tests/moe-focus.py <checkout, built with GGML_RPC=ON> [work folder]
import json, os, re, socket, subprocess, sys, tempfile, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: moe-focus.py <checkout, built> [work folder]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='focus-')
BIN = os.environ.get('LT_BIN') or os.path.join(SRC, 'build', 'bin')
DEV = os.environ.get('FOCUS_DEV', '')
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType
E, L, D, H, HKV, HD, FF, USED = 32, 4, 256, 4, 2, 64, 512, 4
LIKED, EMPTY = 8, 4

def make(out):
    vocab = GGUFReader(os.path.join(SRC, 'models', 'ggml-vocab-qwen2.gguf'))
    w = GGUFWriter(out, 'qwen3moe')
    w.add_context_length(4096); w.add_embedding_length(D); w.add_block_count(L)
    w.add_feed_forward_length(FF); w.add_head_count(H); w.add_head_count_kv(HKV)
    w.add_key_length(HD); w.add_value_length(HD)
    w.add_rope_freq_base(10000.0); w.add_layer_norm_rms_eps(1e-6)
    w.add_expert_count(E); w.add_expert_used_count(USED); w.add_expert_feed_forward_length(FF)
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
    rng = np.random.default_rng(11)
    def r(*shape, s=0.08, dt=np.float16): return (rng.standard_normal(shape) * s).astype(dt)
    # every word shares a direction that the router reads as "the liked experts"
    v = rng.standard_normal(D); v /= np.linalg.norm(v)
    w.add_tensor('token_embd.weight', (rng.standard_normal((n_vocab, D))*0.5 + v*8.0).astype(np.float16))
    w.add_tensor('output_norm.weight', np.ones(D, np.float32))
    w.add_tensor('output.weight', r(n_vocab, D, s=0.5))
    for i in range(L):
        p = f'blk.{i}.'
        w.add_tensor(p+'attn_norm.weight', np.ones(D, np.float32))
        w.add_tensor(p+'attn_q.weight', r(H*HD, D)); w.add_tensor(p+'attn_k.weight', r(HKV*HD, D)); w.add_tensor(p+'attn_v.weight', r(HKV*HD, D, s=0.01))
        w.add_tensor(p+'attn_output.weight', r(D, H*HD, s=0.01))
        w.add_tensor(p+'attn_q_norm.weight', np.ones(HD, np.float32)); w.add_tensor(p+'attn_k_norm.weight', np.ones(HD, np.float32))
        w.add_tensor(p+'ffn_norm.weight', np.ones(D, np.float32))
        gate = rng.standard_normal((E, D))*0.1
        gate[:LIKED] += v*0.12
        w.add_tensor(p+'ffn_gate_inp.weight', gate.astype(np.float32))
        w.add_tensor(p+'ffn_gate_exps.weight', r(E, FF, D, s=0.1)); w.add_tensor(p+'ffn_up_exps.weight', r(E, FF, D, s=0.1))
        down = rng.standard_normal((E, D, FF))*0.02
        down[:EMPTY] *= 0.001
        w.add_tensor(p+'ffn_down_exps.weight', down.astype(np.float16))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

os.makedirs(WORK, exist_ok=True)
brain = os.path.join(WORK, 'moe-focus.gguf')
if not os.path.exists(brain): make(brain)
P1 = ' '.join(f'apple{i} river{i % 7}' for i in range(60))
P2 = ' '.join(f'stone{i % 13} cloud{i}' for i in range(120))
fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''), flush=True)
    fails += not ok

def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]

def serve(tag, env, ub=256, cache='24', n=(120, 400), warm=False):
    port, rport = free_port(), free_port()
    log = os.path.join(WORK, f'{tag}.log')
    rpc = None
    if DEV:
        dev = ['--device', DEV]
    else:
        rpc = subprocess.Popen([os.path.join(BIN, 'ggml-rpc-server'), '-p', str(rport), '-t', '1'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(1.0)
        dev = ['--rpc', f'127.0.0.1:{rport}']
    p = subprocess.Popen([os.path.join(BIN, 'llama-server'), '-m', brain, *dev, '-ngl', '99', '--n-cpu-moe', '4',
                          '--moe-cache-mib', cache, '--moe-cache-cpu-share', '0', '-c', '4096', '-np', '1', '-t', '1',
                          '-b', '2048', '-ub', str(ub), '--port', str(port), '-lv', '4', *([] if warm else ['--no-warmup'])],
                         stdout=subprocess.DEVNULL, stderr=open(log, 'w'),
                         env={**os.environ, 'LLAMA_GUPPI': '0', 'LLAMA_MOE_CACHE_LOG_EVERY': '40', **env})
    words = []
    try:
        for _ in range(400):
            try:
                urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=1).read(); break
            except Exception:
                if p.poll() is not None: break
                time.sleep(0.2)
        for prompt, m in zip((P1, P2), n):
            body = json.dumps({'prompt': prompt, 'n_predict': m, 'temperature': 0, 'cache_prompt': False, 'ignore_eos': True}).encode()
            req = urllib.request.Request(f'http://127.0.0.1:{port}/completion', data=body, headers={'Content-Type': 'application/json'})
            words.append(json.loads(urllib.request.urlopen(req, timeout=600).read())['content'])
    except Exception as e:
        words.append(f'ERROR {e}')
    finally:
        p.terminate()
        try: p.wait(timeout=20)
        except Exception: p.kill()
        if rpc: rpc.kill()
    return words, open(log, errors='replace').read()

CH = (r'choice (\d+) \((.*), (\d+) tokens\): (\d+) experts stay on the card and in RAM \((\d+) of (\d+) MiB\), (\d+) are still streamed, (\d+) stopped; '
      r'([\d.]+)% of the answer given up; experts a step from outside the card and RAM ([\d.]+) -> ([\d.]+) of ([\d.]+); (\d+) stopped in reading steps; ([\d.]+)% was given up of late')
def choices(err):
    return [dict(zip(('no', 'why', 'tok', 'kept', 'mib', 'room', 'streamed', 'stopped', 'loss', 'before', 'after', 'picks', 'readstop', 'late'),
                     [int(m[0]), m[1], *map(int, m[2:8]), *map(float, m[8:12]), int(m[12]), float(m[13])])) for m in re.findall(CH, err)]
def learned(path):
    rows = [l.split() for l in open(path).read().splitlines()[1:]]
    # layer, expert, steps that needed it and its part of the answers over all chats, state
    return [(int(x[0]), int(x[1]), float(x[4]), float(x[5]), int(x[8])) for x in rows]
EXPERT_MIB = 3*FF*D*2/1048576.0
def as_said(err):
    # MiB read from the drive in the stretches without a new choice, and what the choice in force said they would be
    # (a report comes every 40 uploads: 40/L steps); from the second choice on, the first mixes reading and writing
    real = said = 0.0
    last = after = None
    for line in err.splitlines():
        if (m := re.search(CH, line)):
            last, after = None, float(m[11]) if int(m[1]) > 1 else None
        elif (m := re.search(r'runs read from the drive \(([\d.]+) MiB', line)):
            if last is not None and after is not None:
                real += float(m[1]) - last; said += after*EXPERT_MIB*40/L
            last = float(m[1])
    return real, said
def drive_mib(err):
    m = re.findall(r'runs read from the drive \(([\d.]+) MiB', err)
    return float(m[-1]) if m else 0.0

DR = {'LLAMA_MOE_DRIVE': '1', 'LLAMA_MOE_DRIVE_ALL': '1', 'LLAMA_MOE_RAM_CACHE_MIB': '8', 'LLAMA_MOE_RAM_CACHE_CHUNK_MIB': '1'}
F  = {**DR, 'LLAMA_MOE_FOCUS': '1', 'LLAMA_MOE_FOCUS_LEARN': '200', 'LLAMA_MOE_FOCUS_EVERY': '64', 'LLAMA_MOE_FOCUS_RAMP': '64'}
save = os.path.join(WORK, 'learned.txt')
bad  = os.path.join(WORK, 'broken.txt')
for f in (save, bad):
    if os.path.exists(f): os.remove(f)
open(bad, 'w').write('lamplight-moe-focus 2 0000000000000001 5000 5000 5000\n0 1 2 3 4 5\n')
jobs = {
    'plain':    {},
    'drive':    DR,
    'learning': {**F, 'LLAMA_MOE_FOCUS_LEARN': '100000'},
    'focus':    {**F, 'LLAMA_MOE_FOCUS_SAVE': save},
    'none':     {**F, 'LLAMA_MOE_FOCUS_LOSS': '0'},
    'hard':     {**F, 'LLAMA_MOE_FOCUS_MARGIN': '0'},
    'more':     {**F, 'LLAMA_MOE_FOCUS_LOSS': '0.15'},
    'softread': {**F, 'LLAMA_MOE_FOCUS_READ_MARGIN': '4', 'LLAMA_MOE_FOCUS_MARGIN': '2'},
    'tight':    {**F, 'LLAMA_MOE_FOCUS_RESIDENT_MIB': '1', 'LLAMA_MOE_FOCUS_LOSS': '0.3'},
    'broken':   {**F, 'LLAMA_MOE_FOCUS_SAVE': bad},
    'nodrive':  {'LLAMA_MOE_FOCUS': '1'},
}
with ThreadPoolExecutor(int(os.environ.get('FOCUS_JOBS', '2'))) as ex:
    res = dict(zip(jobs, ex.map(lambda x: serve(*x), jobs.items())))
plain = res['plain'][0]
ok = lambda w: len(w) == 2 and not any(x.startswith('ERROR') for x in w)
check('the plain run answers', ok(plain), f'{plain}')
check('the drive tier alone: a plain run\'s words', res['drive'][0] == plain)
w, err = res['learning']
check('while learning, the words are a plain run\'s', w == plain and 'llama_moe_focus: !!! ON' in err, f'{w == plain}')
check('and no choice is made yet', not choices(err))
w, err = res['focus']
c = choices(err)
check('after learning it makes its choice, and again on time', ok(w) and len(c) >= 2 and c[0]['why'] == 'learned', f'{c}')
if c:
    print('info:', c[0], '\n      ', c[-1])
    print('info: drive reads, MiB:', drive_mib(err), 'against', drive_mib(res['drive'][1]))
    s = [x for x in c if x['stopped'] > 0]
    check('experts stopped, reads outside the card and RAM go down', s and all(x['after'] < x['before'] for x in s), f'{c}')
    # P2 is read in several steps: the first one whole, and right after it nothing is stopped for the writing yet
    fresh = [x for x in c if x['why'] == 'something new was read']
    check('after a new prompt nothing is stopped for the writing at first', fresh and all(x['stopped'] == 0 for x in fresh), f'{fresh}')
    late = [x for x in c if x['why'] == 'on time' and x['late'] > 5.0]
    check('when more is lost than allowed, less is stopped', all(x['loss'] < 5.0 for x in late), f'{late}')
    check('no more of the answer given up than allowed', all(x['loss'] <= 5.001 for x in c), f'{c}')
    check('the experts kept fit their room', all(x['mib'] <= x['room'] for x in c), f'{c}')
    # this brain's rarely picked experts all carry about the same, so 5% can't stop many of them; since 0531 the
    # limit also holds for what is really lost, so fewer are stopped than by the forecast alone
    check('fewer drive reads than without it, the learning included', drive_mib(err) < 0.9*drive_mib(res['drive'][1]))
    real, said = as_said(res['hard'][1])
    check('what the choice keeps is not read again: drive reads are what it said', 0 < real < 1.4*said, f'{real} MiB, said {said}')
    print(f"info: with a hard stop {real:.0f} MiB read, {said:.0f} said; with a limit of 15%, {drive_mib(res['more'][1])} MiB in all")
    check('a higher limit reads less', drive_mib(res['more'][1]) < 0.85*drive_mib(err))
rows = learned(save) if os.path.exists(save) else []
n = [0.0]*E; d = [0.0]*E; empty_on = heavy_off = 0
carried = {(il, e): p for il, e, a, p, st in rows}
of_layer = [sum(x for (il, e), x in carried.items() if il == i) or 1.0 for i in range(L)]
for il, e, a, p, st in rows:
    n[e] += a; d[e] += p
    empty_on  += e < EMPTY and st == 0
    heavy_off += st == 2 and carried[il, e] > 0.05*of_layer[il]
mean = lambda x: sum(x)/len(x)
check('the empty experts are picked as often as the heavy ones, and measured as carrying nothing',
      rows and mean(n[:EMPTY]) > 0.7*mean(n[EMPTY:LIKED]) and mean(n[:EMPTY]) > 3*mean(n[LIKED:]) and max(d[:EMPTY]) < 0.01*min(d[EMPTY:LIKED]), f'{n[:10]} {d[:10]}')
check('no expert that carries over 5% of its layer is stopped; the empty ones get no room', rows and heavy_off == 0 and empty_on == 0, f'{heavy_off} {empty_on}')
w, err = res['none']; c = choices(err)
check('a limit of 0: nothing is stopped, and the words are a plain run\'s', w == plain and c and all(x['stopped'] == 0 for x in c), f'{w == plain} {c[:1]}')
w, err = res['hard'];     check('a hard stop while writing works', ok(w) and choices(err) and any(x['stopped'] > 0 for x in choices(err)))
w, err = res['softread']; check('a soft stop in a reading step works', ok(w) and any(x['stopped'] > 0 for x in choices(err)))
w, err = res['tight'];    c = choices(err)
check('almost no room and a high limit: each layer still keeps enough to pick from', ok(w) and c and c[0]['loss'] <= 30.001, f'{c[:1]} {w}')
w, err = res['broken'];   check('a file from another brain is refused, and it learns anew', ok(w) and 'NOT USED: it is broken or was learned on another brain' in err and choices(err))
w, err = res['nodrive'];  check('without the drive tier: NOT USED, a plain run\'s words', w == plain and 'LLAMA_MOE_FOCUS NOT USED: without the drive tier' in err)
w, err = serve('again', {**F, 'LLAMA_MOE_FOCUS_SAVE': save}); c = choices(err)
check('the next run uses what was learned from its first word', ok(w) and c and c[0]['why'] == 'learned in an earlier run' and c[0]['readstop'] > 0, f'{c[:1]}')
# 0540: a warm-up that reads a whole step (256 tokens, more than the 200 it learns for) teaches it nothing
w, err = serve('warm', {**F, 'LLAMA_WARMUP_FULL_STEP': '1'}, warm=True); c = choices(err); c0 = choices(res['focus'][1])
check('nothing is learned from the warm-up', ok(w) and 'warm-up reads one whole step' in err and c and c0 and c[0]['tok'] == c0[0]['tok'], f'{c[:1]} {c0[:1]}')
# 0548: the counting must not read from inside a merged kernel, or the card runs its parts one by one and rounds differently
if DEV.startswith('Vulkan'):
    def merged(tag, env):
        w, err = serve(tag, {**env, 'GGML_VK_PERF_LOGGER': '1'}, n=(24, 24))
        got = {}
        for name, k in re.findall(r'\b(TOPK_MOE\w*|MUL_MAT_ID_MUL|MOE_DOWN_SUM)\b.*?: (\d+) x', err): got[name] = got.get(name, 0) + int(k)
        return w, got
    (w0, m0), (w1, m1) = merged('merged-plain', DR), merged('merged-count', jobs['learning'])
    check('while counting, the same kernels are merged and the words are the same', ok(w1) and w0 == w1 and any(k.startswith('TOPK_MOE') for k in m0) and m0 == m1, f'{m0} {m1}')
print('ALL PASS' if fails == 0 else f'{fails} FAILED')
sys.exit(1 if fails else 0)
