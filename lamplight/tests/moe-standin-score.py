#!/usr/bin/env python3
# Lamplight 0608/0609/0611 test: scored stand-ins (LLAMA_MOE_STANDIN=score, with LLAMA_MOE_FOCUS=1; Turbo only).
# The brain here is made up so the right answer is known: expert e+16 of every layer is the twin of expert e, the same
# but for an output twice as big, and the router likes twins together. So the best stand-in of e is e+16 at a factor of 0.5,
# that of e+16 is e at 2, and both replace nearly all. A stand-in card runs on this machine (ggml-rpc-server; build with
# GGML_RPC=ON), or a real/software Vulkan or CUDA card with FOCUS_DEV=<device name>. It checks that:
#   - while learning, and with a limit of 0, the words are a plain run's
#   - it finds the twins, their factors and their match from what it saw while writing and reading
#   - misses are played by experts on the card, fewer reads are waited for, and less than the limit is given up
#   - several chats at once get stand-ins too, and their answers are whole
#   - where twins alone play the misses, the words are nearly a plain run's, for one chat and for four
#   - the scores are saved, and used from the first word of the next run; broken files and other brains' are refused
#   - experts whose stand-ins cost enough are read into RAM in the background
#   - without expert focus it says NOT USED
#   - where the file says that a loss in one layer harms more, the others give up more and that one less (0611)
#   python3 lamplight/tests/moe-standin-score.py <checkout, built with GGML_RPC=ON> [work folder]
import json, os, re, socket, subprocess, sys, tempfile, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: moe-standin-score.py <checkout, built> [work folder]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='standin-')
BIN = os.environ.get('LT_BIN') or os.path.join(SRC, 'build', 'bin')
DEV = os.environ.get('FOCUS_DEV', '')
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType
E, L, D, H, HKV, HD, FF, USED = 32, 4, 256, 4, 2, 64, 512, 4
HALF = E//2

def make(out):
    vocab = GGUFReader(os.path.join(SRC, 'models', 'ggml-vocab-qwen2.gguf'))
    w = GGUFWriter(out, 'qwen3moe')
    w.add_context_length(8192); w.add_embedding_length(D); w.add_block_count(L)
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
    rng = np.random.default_rng(7)
    def r(*shape, s=0.08, dt=np.float16): return (rng.standard_normal(shape)*s).astype(dt)
    w.add_tensor('token_embd.weight', r(n_vocab, D, s=0.5))
    w.add_tensor('output_norm.weight', np.ones(D, np.float32))
    w.add_tensor('output.weight', r(n_vocab, D, s=0.5))
    for i in range(L):
        p = f'blk.{i}.'
        w.add_tensor(p+'attn_norm.weight', np.ones(D, np.float32))
        w.add_tensor(p+'attn_q.weight', r(H*HD, D)); w.add_tensor(p+'attn_k.weight', r(HKV*HD, D)); w.add_tensor(p+'attn_v.weight', r(HKV*HD, D, s=0.01))
        w.add_tensor(p+'attn_output.weight', r(D, H*HD, s=0.01))
        w.add_tensor(p+'attn_q_norm.weight', np.ones(HD, np.float32)); w.add_tensor(p+'attn_k_norm.weight', np.ones(HD, np.float32))
        w.add_tensor(p+'ffn_norm.weight', np.ones(D, np.float32))
        gate = rng.standard_normal((HALF, D))*0.1
        w.add_tensor(p+'ffn_gate_inp.weight', np.concatenate([gate, gate + rng.standard_normal((HALF, D))*0.03]).astype(np.float32))
        for name, shape, s in (('gate', (HALF, FF, D), 0.1), ('up', (HALF, FF, D), 0.1)):
            x = r(*shape, s=s)
            w.add_tensor(p+f'ffn_{name}_exps.weight', np.concatenate([x, x]))
        down = rng.standard_normal((HALF, D, FF))*0.01
        w.add_tensor(p+'ffn_down_exps.weight', np.concatenate([down, 2*down]).astype(np.float16))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

os.makedirs(WORK, exist_ok=True)
brain = os.path.join(WORK, 'moe-twins.gguf')
if not os.path.exists(brain): make(brain)
P = [' '.join(f'apple{i} river{i % 7}' for i in range(60)), ' '.join(f'stone{i % 13} cloud{i}' for i in range(120)),
     ' '.join(f'{i} plus {i*3}' for i in range(50)), ' '.join(f'red{i % 5} boat {i}' for i in range(70))]
fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''), flush=True)
    fails += not ok

def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]

def serve(tag, env, chats=1, n=(120, 400), cache='24'):
    port, rport = free_port(), free_port()
    log = os.path.join(WORK, f'{tag}.log')
    rpc = None
    if DEV:
        dev = ['--device', DEV]
    else:
        rpc = subprocess.Popen([os.path.join(BIN, 'ggml-rpc-server'), '-p', str(rport), '-t', '1'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(1.0)
        dev = ['--rpc', f'127.0.0.1:{rport}']
    p = subprocess.Popen([os.path.join(BIN, 'llama-server'), '-m', brain, *dev, '-ngl', '99', '--n-cpu-moe', str(L),
                          '--moe-cache-mib', cache, '--moe-cache-cpu-share', '0', '-c', '8192', '-np', str(chats), '-t', '1',
                          '-b', '2048', '-ub', '256', '--port', str(port), '-lv', '4', '--no-warmup'],
                         stdout=subprocess.DEVNULL, stderr=open(log, 'w'),
                         env={**os.environ, 'LLAMA_GUPPI': '0', 'LLAMA_MOE_CACHE_LOG_EVERY': '40', **env})
    def ask(x):
        body = json.dumps({'prompt': x[0], 'n_predict': x[1], 'temperature': 0, 'cache_prompt': False, 'ignore_eos': True, 'return_tokens': True}).encode()
        req = urllib.request.Request(f'http://127.0.0.1:{port}/completion', data=body, headers={'Content-Type': 'application/json'})
        return json.loads(urllib.request.urlopen(req, timeout=600).read())['tokens']
    words = []
    try:
        for _ in range(400):
            try:
                urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=1).read(); break
            except Exception:
                if p.poll() is not None: break
                time.sleep(0.2)
        if chats > 1:
            with ThreadPoolExecutor(chats) as ex:
                words = list(ex.map(ask, [(x, n[1]) for x in P[:chats]]))
        else:
            words = [ask(x) for x in zip(P, n)]
    except Exception as e:
        words.append(f'ERROR {e}')
    finally:
        p.terminate()
        try: p.wait(timeout=20)
        except Exception: p.kill()
        if rpc: rpc.kill()
    return words, open(log, errors='replace').read()

ST = (r'llama_moe_standin: (?:in all, )?(\d+) tokens written: (\d+) misses stood in \((\d+) of them only left out, (\d+) were in RAM, mean match ([\d.]+)\), '
      r'(\d+) waited for from the drive, (\d+) copied from RAM, (\d+) asked for in the background; ([\d.]+)% of the answers given up')
def stood(err):
    m = re.findall(ST, err)
    keys = ('tokens', 'stood', 'left', 'ram', 'match', 'waited', 'copied', 'behind', 'lost')
    return dict(zip(keys, map(float, m[-1]))) if m else dict.fromkeys(keys, 0.0)
def drive_mib(err):
    m = re.findall(r'runs read from the drive \(([\d.]+) MiB', err)
    return float(m[-1]) if m else 0.0
def pairs(path):
    best = {}
    for x in (l.split() for l in open(path) if l.startswith('p ')):
        best.setdefault((int(x[1]), int(x[2])), (int(x[3]), float(x[4]), float(x[5]), float(x[6]))) # the first is the best
    return best
def same(a, b):  # the part of the words that the answers share from the start
    return sum(next((i for i, (x, y) in enumerate(zip(u, v)) if x != y), len(u)) for u, v in zip(a, b))/sum(map(len, a))

DR = {'LLAMA_MOE_DRIVE': '1', 'LLAMA_MOE_DRIVE_ALL': '1', 'LLAMA_MOE_RAM_CACHE_MIB': '8', 'LLAMA_MOE_RAM_CACHE_CHUNK_MIB': '1'}
F  = {**DR, 'LLAMA_MOE_FOCUS': '1', 'LLAMA_MOE_FOCUS_LEARN': '200', 'LLAMA_MOE_FOCUS_EVERY': '64', 'LLAMA_MOE_FOCUS_LOSS': '0'}
S  = {**F, 'LLAMA_MOE_STANDIN': 'score', 'LLAMA_MOE_STANDIN_LOSS': '0.02'}
save, bad, other = (os.path.join(WORK, x) for x in ('scores.txt', 'broken.txt', 'other.txt'))
for f in (save, bad, other):
    if os.path.exists(f): os.remove(f)
open(bad, 'w').write(f'lamplight-expert-scores 1 {L} {E} 5000\ne 0 1 0.5 0.1 1\np 0 1 99 0.5 0.5 10\n')
open(other, 'w').write(f'lamplight-expert-scores 1 {L} {2*E} 5000\n')
jobs = {
    'plain':    ({}, 1),
    'learning': ({**S, 'LLAMA_MOE_FOCUS_LEARN': '100000'}, 1),
    'zero':     ({**S, 'LLAMA_MOE_STANDIN_LOSS': '0'}, 1),
    'focus':    (F, 1),
    'score':    ({**S, 'LLAMA_MOE_SCORES_SAVE': save}, 1),
    'more':     ({**S, 'LLAMA_MOE_STANDIN_LOSS': '0.1'}, 1),
    'chats':    (S, 4),
    'broken':   ({**S, 'LLAMA_MOE_SCORES': bad}, 1),
    'other':    ({**S, 'LLAMA_MOE_SCORES': other}, 1),
    'nofocus':  ({**DR, 'LLAMA_MOE_STANDIN': 'score'}, 1),
}
with ThreadPoolExecutor(int(os.environ.get('FOCUS_JOBS', '2'))) as ex:
    res = dict(zip(jobs, ex.map(lambda x: serve(x[0], *x[1]), jobs.items())))
plain = res['plain'][0]
ok = lambda w, k=2: len(w) == k and all(isinstance(x, list) and len(x) > 0 for x in w)
check('the plain run answers', ok(plain), f'{plain}')
check('while learning, the words are a plain run\'s', res['learning'][0] == plain and 'scored stand-ins ON' in res['learning'][1])
check('with a limit of 0 too', res['zero'][0] == plain and stood(res['zero'][1])['stood'] == 0)
w, err = res['score']
s, base = stood(err), drive_mib(res['focus'][1])
print('info: score', s, 'drive MiB', drive_mib(err), 'against', base)
check('misses are played by experts on the card', ok(w) and s['stood'] > 0 and s['match'] > 0.5, f'{s}')
check('no more given up than allowed', s['lost'] <= 2.5, f'{s}')
check('fewer reads from the drive', drive_mib(err) < 0.95*base, f'{drive_mib(err)} against {base}')
check('some are read into RAM in the background', s['behind'] > 0 and re.search(r'background for stand-ins: [1-9]', err) is not None)
if os.path.exists(save):
    best = {k: v for k, v in pairs(save).items() if v[3] >= 20}
    twin = {k: v for k, v in best.items() if v[0] == (k[1] + HALF) % E}
    off  = [v[1]/(0.5 if k[1] < HALF else 2.0) for k, v in twin.items()]
    print('info: twins found first', len(twin), 'of', len(best), 'factor against the right one', min(off, default=0), max(off, default=0))
    check('it finds the twins', len(best) > 20 and len(twin) >= 0.95*len(best), f'{len(twin)} of {len(best)}')
    check('their factors and match are right', off and all(abs(x - 1) < 0.05 for x in off) and all(v[2] > 0.95 for v in twin.values()))
else:
    check('the scores are saved', False)
wm, em = res['more']
sm = stood(em)
print('info: more', sm, 'drive MiB', drive_mib(em))
check('a higher limit: fewer waits', ok(wm) and sm['waited'] < s['waited'] and sm['lost'] <= 11, f'{sm}')
wc, ec = res['chats']
sc = stood(ec)
print('info: four chats', sc)
check('four chats at once get stand-ins', ok(wc, 4) and all(len(x) == 400 for x in wc) and sc['stood'] > 0 and sc['match'] > 0.3 and sc['lost'] <= 2.5, f'{sc}')
for tag, why in (('broken', 'line 3'), ('other', 'of a brain with')):
    check(f'{tag} scores are refused', ok(res[tag][0]) and re.search(r'LLAMA_MOE_SCORES NOT USED: .*' + why, res[tag][1]) is not None)
check('without expert focus it is not used', res['nofocus'][0] == plain and 'LLAMA_MOE_STANDIN=score NOT USED' in res['nofocus'][1])
# the scores of the first run, from the first word on; and the same with exact twins and hardly anything allowed to be given up
if os.path.exists(save):
    kept = os.path.join(WORK, 'again.txt')
    w2, e2 = serve('ahead', {**S, 'LLAMA_MOE_SCORES': save, 'LLAMA_MOE_SCORES_SAVE': kept})
    s2 = stood(e2)
    first = re.search(r'choice 1 \(([^,]*), ', e2)
    print('info: scores ahead', s2)
    check('scores made ahead give a choice before the first word', ok(w2) and first is not None and first[1] == 'learned in an earlier run' and s2['match'] > 0.5, f'{first and first[1]}')
    a, b = pairs(save), pairs(kept)
    check('and are still there at the end', len(b) >= 0.95*len(a) and sum(b[k][0] == a[k][0] for k in a if k in b) >= 0.9*len(a), f'{len(b)} of {len(a)}')
twins = os.path.join(WORK, 'twins.txt')
with open(twins, 'w') as f:
    f.write(f'lamplight-expert-scores 1 {L} {E} 5000\n')
    for i in range(L):
        for e in range(E):
            f.write(f'e {i} {e} {USED/E} {1/E} {1 if e < HALF else 4}\np {i} {e} {(e + HALF) % E} {0.5 if e < HALF else 2} 1 1e12\n')
X = {**S, 'LLAMA_MOE_SCORES': twins, 'LLAMA_MOE_STANDIN_LOSS': '0.000001'}
for tag, chats in (('one chat', 1), ('four chats', 4)):
    w0, _  = serve(f'plain{chats}', {}, chats, (120, 120))
    wx, ex = serve(f'twins{chats}', X, chats, (120, 120))
    x = stood(ex)
    print('info:', tag, x, 'words as plain', round(same(wx, w0), 3) if ok(wx, len(w0)) else wx)
    check(f'twins alone play, {tag}: nearly a plain run\'s words', ok(wx, len(w0)) and x['stood'] > 100 and x['match'] > 0.99 and same(wx, w0) > 0.6, f'{x}')
harm, kept = os.path.join(WORK, 'harm.txt'), os.path.join(WORK, 'harm-kept.txt')
with open(harm, 'w') as f:
    f.write(f'lamplight-expert-scores 1 {L} {E} 5000\nl 0 40\n' + ''.join(f'l {i} 1\n' for i in range(1, L)))
wh, eh = serve('harm', {**S, 'LLAMA_MOE_SCORES': harm, 'LLAMA_MOE_SCORES_SAVE': kept})
raw = re.findall(r'([\d.]+)% of the answers given up .*; losses count by layer, ([\d.]+)% with all layers alike', eh)
print('info: one layer harms more', stood(eh), 'counted by layer / all alike', raw[-1:] )
check('losses count by the harm of their layer', ok(wh) and 'losses count by the harm of their layer, from 0.09 to 3.72' in eh and raw and float(raw[-1][1]) > 1.5*float(raw[-1][0]) > 0, f'{raw[-1:]}')
hl = [x for x in open(kept) if x.startswith('l ')] if os.path.exists(kept) else []
check('and the file saved keeps it', len(hl) == L and abs(float(hl[0].split()[2])/float(hl[1].split()[2]) - 40) < 0.1, f'{hl}')
print('ALL PASS' if fails == 0 else f'{fails} FAILED')
sys.exit(fails != 0)
