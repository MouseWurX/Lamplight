#!/usr/bin/env python3
# Lamplight 0175 test: with LLAMA_LIVE_GUARD=1 the engine steps its reading step down by itself while the card is slowed
# for heat or by the power brake, and caps it when a card nears its memory edge; a POST /context that grows the step
# past the edge is undone at once. This is GUPPI's live part, moved from Bob (guppi-heat.js, conductor.js stepBack).
# The card is a strict mock: the throttle reasons and the free memory come from two files the test writes
# (LLAMA_LIVE_GUARD_TEST_THROTTLE, LLAMA_LIVE_GUARD_TEST_FREE), so it runs on the processor and nothing is guessed from
# this machine. Real NVML and real free memory need a real card (the rental canary).
#   python3 lamplight/tests/live-guard.py <llama.cpp checkout with the patches, built> [work folder]
import hashlib, json, os, subprocess, sys, tempfile, time, urllib.error, urllib.request
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: live-guard.py <llama.cpp checkout, built> [work folder]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='live-guard-')
BIN = os.path.join(SRC, 'build', 'bin')
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
import gguf

def make_dense(out, L=4, D=256, H=4, F=512):
    toks = ['<unk>', '<s>', '</s>'] + [f'<0x{i:02X}>' for i in range(256)] + [chr(ord('a') + i % 26) * (1 + i // 26) for i in range(64)]
    w = gguf.GGUFWriter(out, 'llama')
    w.add_name('live-guard-test'); w.add_context_length(4096); w.add_embedding_length(D); w.add_block_count(L)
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

os.makedirs(WORK, exist_ok=True)
brain = os.path.join(WORK, 'dense-4.gguf')
if not os.path.exists(brain): make_dense(brain)
THROTTLE, FREE = os.path.join(WORK, 'throttle.txt'), os.path.join(WORK, 'free.txt')
def card(mask='0x0', free=8000):
    open(THROTTLE, 'w').write(mask + '\n'); open(FREE, 'w').write(f'{free}\n')

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''))
    fails += not ok
def post(port, path, body):
    req = urllib.request.Request(f'http://127.0.0.1:{port}{path}', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    try:
        return json.loads(urllib.request.urlopen(req, timeout=300).read())
    except urllib.error.HTTPError as e:
        return {'http_error': e.code, 'body': e.read().decode(errors='replace')}
PROMPT = [1] + [3 + (i * 37) % 300 for i in range(1500)]
def ask(port):
    r = post(port, '/completion', {'prompt': PROMPT, 'n_predict': 24, 'temperature': 0, 'cache_prompt': False, 'n_probs': 1})
    return hashlib.md5(json.dumps(r.get('tokens') or r.get('content')).encode()).hexdigest(), r.get('timings', {}).get('live_guard'), r
def serve(port, env, ub=1024):
    log = os.path.join(WORK, f'srv-{port}.log')
    p = subprocess.Popen([os.path.join(BIN, 'llama-server'), '-m', brain, '--port', str(port), '-c', '4096', '-b', str(ub), '-ub', str(ub),
                          '-np', '1', '-t', '2', '--no-repack'], stdout=subprocess.DEVNULL, stderr=open(log, 'w'), env={**os.environ, **env})
    for _ in range(300):
        try:
            urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=1).read(); break
        except Exception: time.sleep(0.1)
    return p, log
readlog = lambda log: open(log, encoding='utf-8', errors='replace').read()
GUARD = {'LLAMA_LIVE_GUARD': '1', 'LLAMA_LIVE_GUARD_CHAT_STEP': '256', 'LLAMA_LIVE_GUARD_EVERY_MS': '0', 'LLAMA_LIVE_GUARD_CLEAR_MS': '1500',
         'LLAMA_LIVE_GUARD_TEST_THROTTLE': THROTTLE, 'LLAMA_LIVE_GUARD_TEST_FREE': FREE}

# 1. off: nothing changes, nothing is said
card()
p, log = serve(50401, {})
try:
    plain, g, _ = ask(50401)
    check('off: no live_guard in the timings', g is None, str(g))
    check('off: the guard says nothing', 'live guard' not in readlog(log))
finally:
    p.terminate(); p.wait()
p, _ = serve(50402, {}, ub=256)
try:
    plain256, _, _ = ask(50402)
finally:
    p.terminate(); p.wait()

# 2. on, a cool card with room
p, log = serve(50403, GUARD)
try:
    h, g, _ = ask(50403)
    check('on: says it is on', 'live guard (0175): on, chat step 256' in readlog(log))
    check('cool card: reads at the full step', g and g['last_step'] == 1024 and not g['hot'] and g['step_cap'] == 0, str(g))
    check('cool card: the throttle was read', g and g.get('throttle_mask') == 0, str(g))
    check('cool card: same words as without the guard', h == plain)

    # 3. the power cap under load is normal: nothing changes
    card('0x4')
    h, g, _ = ask(50403)
    check('power cap alone: still the full step', g and g['last_step'] == 1024 and not g['hot'], str(g))

    # 4. heat: the chat step until it clears
    card('0x24')
    h, g, _ = ask(50403)
    check('driver thermal slowdown: held to the chat step', g and g['hot'] and g['last_step'] == 256 and g['n_hot'] > 0, str(g))
    check('the reason is named', g and g.get('why') == 'driver thermal slowdown', str(g))
    check('the log says why', 'the card is slowed (driver thermal slowdown)' in readlog(log))
    check('slowed: the words of a server started at step 256', h == plain256)
    card('0x80')
    h, g, _ = ask(50403)
    check('power brake: still held', g and g['hot'] and g['last_step'] == 256 and 'power brake' in g.get('why', ''), str(g))
    card('0x4')
    h, g, _ = ask(50403)
    check('cleared just now: still held (it waits for a clear spell)', g and g['hot'] and g['last_step'] == 256, str(g))
    time.sleep(2.0)
    h, g, _ = ask(50403)
    check('clear for 1.5 s: back to the full step', g and not g['hot'] and g['last_step'] == 1024, str(g))
    check('the log says it carries on', 'so the steps go back to normal' in readlog(log))
    check('back to normal: the same words as before', h == plain)

    # 5. the memory edge: straight to the chat step; the cap holds
    card('0x0', 300)
    h, g, _ = ask(50403)
    check('300 MiB free: the step is capped at the chat step', g and g['step_cap'] == 256 and g['last_step'] == 256 and g['n_edge'] == 1, str(g))
    check('the free figure is in the timings', g and g.get('min_free_mib') == 300, str(g))
    check('capped: the words of a server started at step 256', h == plain256)
    h, g, _ = ask(50403)
    check('still under: the cap is not lowered again', g and g['step_cap'] == 256 and g['n_edge'] == 1, str(g))
    card('0x0', 8000)
    h, g, _ = ask(50403)
    check('room again: the cap holds until the context is made again', g and g['step_cap'] == 256 and g['last_step'] == 256, str(g))
    check('the log says why with !!!', '!!! a card has 300 MiB free (keeps 512)' in readlog(log))

    # 6. POST /context growing the step: undone when it leaves a card under the margin, kept otherwise
    card('0x0', 300)
    a = post(50403, '/context', {'n_batch': 2048, 'n_ubatch': 2048})
    check('a bigger step at the edge is undone', a.get('n_ubatch') == 1024 and a.get('live_guard', {}).get('stepped_back') is True, json.dumps(a.get('live_guard') or a)[:300])
    check('the answer names the asked step', a.get('live_guard', {}).get('asked_ubatch') == 2048, str(a.get('live_guard')))
    card('0x0', 8000)
    h, g, _ = ask(50403)
    check('after stepping back: replies go on, the new context starts with no cap', g and g['step_cap'] == 0 and g['last_step'] == 1024 and h == plain, str(g))
    a = post(50403, '/context', {'n_batch': 2048, 'n_ubatch': 2048})
    check('with room: the bigger step stays', a.get('n_ubatch') == 2048 and a.get('live_guard', {}).get('stepped_back') is False, json.dumps(a.get('live_guard') or a)[:300])
    a = post(50403, '/context', {'n_ctx': 2048})
    check('no bigger step: the guard has nothing to say', a.get('live_guard') == {}, str(a.get('live_guard')))
finally:
    p.terminate(); p.wait()

# 7b. the ramp (LLAMA_LIVE_GUARD_RAMP=1): a big step comes on in doublings and stops at the last one that keeps the margin
def free_by_step(pairs):
    open(FREE, 'w').write(' '.join(f'{u}:{f}' for u, f in pairs) + '\n')
card()
p, log = serve(50405, {**GUARD, 'LLAMA_LIVE_GUARD_RAMP': '1'}, ub=256)
try:
    ask(50405)
    open(FREE, 'w').write('line 3000 1\n')  # each step of working memory costs 1 MiB: 4096 would leave nothing
    a = post(50405, '/context', {'n_batch': 4096, 'n_ubatch': 4096})
    lg = a.get('live_guard', {})
    check('ramp: one gentle rung, then the biggest step that keeps the margin (2432, not a power of two)', a.get('n_ubatch') == 2432 and lg.get('kept_ubatch') == 2432 and lg.get('stepped_back') is True, json.dumps(lg or a)[:300])
    check('ramp: made 512 then 2432, never 4096', [r.get('n_ubatch') for r in lg.get('ramp', [])] == [512, 2432], str(lg.get('ramp')))
    check('ramp: the log says where it stopped', 'ramp: step 2432 keeps the card' in readlog(log))
    h, g, _ = ask(50405)
    check('ramp: replies go on at the kept step', g and g['last_step'] == 2432, str(g))
    post(50405, '/context', {'n_batch': 256, 'n_ubatch': 256})
    open(FREE, 'w').write('line 8000 1\n')
    a = post(50405, '/context', {'n_batch': 4096, 'n_ubatch': 4096})
    lg = a.get('live_guard', {})
    check('ramp with room: the asked step', a.get('n_ubatch') == 4096 and lg.get('stepped_back') is False and [r.get('n_ubatch') for r in lg.get('ramp', [])] == [512, 4096], json.dumps(lg or a)[:300])
    post(50405, '/context', {'n_batch': 256, 'n_ubatch': 256})
    free_by_step([(256, 3000), (512, 2800), (3328, 300), (2944, 700)])  # the card has less than the first rung showed
    a = post(50405, '/context', {'n_batch': 4096, 'n_ubatch': 4096})
    lg = a.get('live_guard', {})
    check('ramp: short at the worked-out step -> one correction down', a.get('n_ubatch') == 2944 and lg.get('kept_ubatch') == 2944 and [r.get('n_ubatch') for r in lg.get('ramp', [])] == [512, 3328, 2944], json.dumps(lg or a)[:300])
    post(50405, '/context', {'n_batch': 256, 'n_ubatch': 256})
    free_by_step([(256, 3000), (512, 100)])
    a = post(50405, '/context', {'n_batch': 4096, 'n_ubatch': 4096})
    lg = a.get('live_guard', {})
    check('ramp: no room even for the first rung -> the old step', a.get('n_ubatch') == 256 and lg.get('kept_ubatch') == 256 and lg.get('stepped_back') is True, json.dumps(lg or a)[:300])
    h, g, _ = ask(50405)
    check('ramp: after going back, the words of a server started at 256', h == plain256, str(g))
    a = post(50405, '/context', {'n_batch': 512, 'n_ubatch': 512})
    check('ramp: a step only double the old one is made at once (no rungs)', 'ramp' not in a.get('live_guard', {}), str(a.get('live_guard')))
finally:
    p.terminate(); p.wait()

# 7. no reading at all (a card NVML can't read): nothing changes
os.remove(THROTTLE)
p, log = serve(50404, GUARD)
try:
    h, g, _ = ask(50404)
    check('no throttle reading: full step, no mask', g and g['last_step'] == 1024 and 'throttle_mask' not in g and h == plain, str(g))
finally:
    p.terminate(); p.wait()

print('ALL PASS' if fails == 0 else f'{fails} FAILED')
sys.exit(1 if fails else 0)
