#!/usr/bin/env python3
# Lamplight 0287 test: GUPPI (LLAMA_GUPPI=1) with an MTP guesser. The rival bench (Dec 6, a rented 4090) crashed before
# load with GUPPI and a 27B whose MTP head came in its own file (-md): GUPPI measured that file as a whole brain
# (qwen35 build_qkvz on a tensor the MTP-only file doesn't have). A tiny qwen35moe from tests/test-llama-archs gets one
# MTP block (as ctx-change-mtp.py), then is split into a trunk-only and an MTP-only file. On a stand-in card
# (ggml-rpc-server) each way must load, count the guesser in the plan, and draft:
#   MTP head in the brain's file; MTP head in its own file (-md); a draft brain (-md the whole file, no MTP).
#   python3 lamplight/tests/guppi-mtp.py <llama.cpp checkout, built with GGML_RPC=ON and LLAMA_BUILD_TESTS=ON> [work folder]
import shutil, json, os, re, subprocess, sys, tempfile, time, urllib.request
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: guppi-mtp.py <llama.cpp checkout, built> [work folder]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='gmtp-')
BIN = os.path.join(SRC, 'build', 'bin')
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import gguf
os.makedirs(WORK, exist_ok=True)

def add_mtp(src, dst):
    r = gguf.GGUFReader(src)
    arch = 'qwen35moe'
    n_layer = int(r.fields[f'{arch}.block_count'].contents())
    n_embd = int(r.fields[f'{arch}.embedding_length'].contents())
    w = gguf.GGUFWriter(dst, arch)
    for k, f in r.fields.items():
        if k.startswith('GGUF.') or k == 'general.architecture':
            continue
        t = f.types[0]
        if k == f'{arch}.block_count':
            w.add_uint32(k, n_layer + 1); continue
        if k == f'{arch}.nextn_predict_layers':
            w.add_uint32(k, 1); continue
        sub = f.types[-1] if t == gguf.GGUFValueType.ARRAY else None
        v = f.contents()
        if sub is not None and len(v) == 0:
            continue
        if sub is not None and k.endswith('recurrent_layers') and len(v) == n_layer:
            v = v + [0]
        w.add_key_value(k, v, t, sub_type=sub)
    last = f'blk.{n_layer - 1}.'
    def put(name, t):
        w.add_tensor(name, np.array(t.data), raw_shape=list(reversed([int(x) for x in t.shape])), raw_dtype=t.tensor_type)
    for t in r.tensors:
        put(t.name, t)
    for t in r.tensors:
        if t.name.startswith(last):
            put(f'blk.{n_layer}.' + t.name[len(last):], t)
    rng = np.random.default_rng(7)
    L = f'blk.{n_layer}.nextn.'
    w.add_tensor(L + 'eh_proj.weight', (rng.standard_normal((n_embd, 2 * n_embd)) * 0.05).astype(np.float32))
    w.add_tensor(L + 'enorm.weight', np.ones(n_embd, np.float32))
    w.add_tensor(L + 'hnorm.weight', np.ones(n_embd, np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

def split(src, dst, keep, arch='qwen35moe'):
    r = gguf.GGUFReader(src)
    w = gguf.GGUFWriter(dst, arch)
    for k, f in r.fields.items():
        if k.startswith('GGUF.') or k == 'general.architecture':
            continue
        t = f.types[0]
        sub = f.types[-1] if t == gguf.GGUFValueType.ARRAY else None
        v = f.contents()
        if sub is not None and len(v) == 0:
            continue
        w.add_key_value(k, v, t, sub_type=sub)
    for t in r.tensors:
        if keep(t.name):
            w.add_tensor(t.name, np.array(t.data), raw_shape=list(reversed([int(x) for x in t.shape])), raw_dtype=t.tensor_type)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

brain = os.path.join(WORK, 'q35-mtp.gguf')
if not os.path.exists(brain):
    subprocess.check_call([os.path.join(BIN, 'test-llama-archs'), '-a', 'qwen35moe', '-s', '4', '-o', WORK],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    add_mtp(os.path.join(WORK, 'qwen35moe-moe.gguf'), brain)
n_layer = int(gguf.GGUFReader(brain).fields['qwen35moe.block_count'].contents()) - 1
mtp_only = os.path.join(WORK, 'q35-mtp-only.gguf')
if not os.path.exists(mtp_only):
    split(brain, mtp_only, lambda n: not (n.startswith('blk.') and int(n.split('.')[1]) < n_layer))

def widen(src, dst, ctx=262144, vocab=65536):
    # a long native chat and a big vocabulary: a step's rows of scores are what the 5090 sweep (Dec 7) found GUPPI
    # over-counting (a 27B with its MTP file got 4K of chat)
    r = gguf.GGUFReader(src)
    w = gguf.GGUFWriter(dst, 'qwen35moe')
    for k, f in r.fields.items():
        if k.startswith('GGUF.') or k == 'general.architecture':
            continue
        t = f.types[0]
        sub = f.types[-1] if t == gguf.GGUFValueType.ARRAY else None
        v = f.contents()
        if sub is not None and len(v) == 0:
            continue
        if k == 'qwen35moe.context_length': v = ctx
        if k.endswith('vocab_size'): v = vocab
        if k == 'tokenizer.ggml.tokens': v = list(v) + [f'<x{i}>' for i in range(len(v), vocab)]
        if k == 'tokenizer.ggml.token_type': v = list(v) + [1] * (vocab - len(v))
        if k == 'tokenizer.ggml.scores': v = list(v) + [0.0] * (vocab - len(v))
        w.add_key_value(k, v, t, sub_type=sub)
    rng = np.random.default_rng(1)
    for t in r.tensors:
        a = np.array(t.data)
        if t.name in ('token_embd.weight', 'output.weight'):
            a = np.concatenate([a, (rng.standard_normal((vocab - a.shape[0], a.shape[1])) * 0.02).astype(a.dtype)])
            w.add_tensor(t.name, a)
            continue
        w.add_tensor(t.name, a, raw_shape=list(reversed([int(x) for x in t.shape])), raw_dtype=t.tensor_type)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

wide, wide_mtp = os.path.join(WORK, 'wide-mtp.gguf'), os.path.join(WORK, 'wide-mtp-only.gguf')
if not os.path.exists(wide_mtp):
    widen(brain, wide); widen(mtp_only, wide_mtp)

def add_mtp_q4(src, dst):
    # a tiny qwen4exp with an MTP block: the last block copied, the nextn tensors from the output mixer
    A = 'qwen4exp'
    r = gguf.GGUFReader(src); n = int(r.fields[f'{A}.block_count'].contents()); E = int(r.fields[f'{A}.embedding_length'].contents())
    w = gguf.GGUFWriter(dst, A)
    for k, f in r.fields.items():
        if k.startswith('GGUF.') or k == 'general.architecture':
            continue
        t = f.types[0]; sub = f.types[-1] if t == gguf.GGUFValueType.ARRAY else None; v = f.contents()
        if sub is not None and len(v) == 0:
            continue
        if k == f'{A}.block_count': v = n + 1
        elif k == f'{A}.nextn_predict_layers': v = 1
        elif sub is not None and len(v) == n and not k.startswith('tokenizer'): v = list(v) + [v[-1]]
        w.add_key_value(k, v, t, sub_type=sub)
    if f'{A}.nextn_predict_layers' not in r.fields:
        w.add_uint32(f'{A}.nextn_predict_layers', 1)
    def put(name, t):
        w.add_tensor(name, np.array(t.data), raw_shape=list(reversed([int(x) for x in t.shape])), raw_dtype=t.tensor_type)
    g = {}
    for t in r.tensors:
        put(t.name, t); g[t.name] = t
    for t in r.tensors:
        if t.name.startswith(f'blk.{n - 1}.'):
            put(f'blk.{n}.' + t.name[len(f'blk.{n - 1}.'):], t)
    L = f'blk.{n}.nextn.'
    for nm, sn in [('hc_head_norm', 'output_hc_norm'), ('hc_head_down', 'output_hc_down'), ('hc_head_up', 'output_hc_up')]:
        put(L + nm + '.weight', g[sn + '.weight'])
    hc_dim = int(g['output_hc_down.weight'].shape[0])
    rng = np.random.default_rng(3)
    w.add_tensor(L + 'eh_proj.weight', (rng.standard_normal((E, 2 * E)) * 0.05).astype(np.float32))
    w.add_tensor(L + 'enorm.weight', np.ones(E, np.float32))
    w.add_tensor(L + 'hnorm.weight', np.ones(hc_dim, np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

q4 = os.path.join(WORK, 'q4-mtp.gguf')
if not os.path.exists(q4):
    subprocess.check_call([os.path.join(BIN, 'test-llama-archs'), '-a', 'qwen4exp', '-s', '4', '-o', WORK],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    add_mtp_q4(os.path.join(WORK, 'qwen4exp-moe.gguf'), q4)

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''), flush=True)
    fails += not ok
def post(port, path, body, timeout=120):
    req = urllib.request.Request(f'http://127.0.0.1:{port}{path}', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())

RPC = 50297
CARD_SLOTS = os.environ.get('GMTP_CARD_SLOTS', '60000')
rpc = subprocess.Popen([os.path.join(BIN, 'ggml-rpc-server'), '-H', '127.0.0.1', '-p', str(RPC)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(1)
procs = []
def run(name, port, extra, model=None, card_kib='4000000', env_more=None, want_drafts=True):
    log = os.path.join(WORK, f'{name}.log')
    env = {**os.environ, 'LLAMA_GUPPI': '1', 'LLAMA_GUPPI_MARGIN_MIB': '0', 'LLAMA_GUPPI_TEST_CARD_KIB': card_kib, 'LLAMA_RS_REPLAY': '1', **(env_more or {})}
    p = subprocess.Popen([os.path.join(BIN, 'llama-server'), '-m', model or brain, '--port', str(port), '-t', '2', '-np', '1',
                          '--rpc', f'127.0.0.1:{RPC}', *extra], stdout=subprocess.DEVNULL, stderr=open(log, 'w'), env=env)
    procs.append(p)
    up = False
    for _ in range(300):
        if p.poll() is not None:
            break
        try:
            urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=1).read(); up = True; break
        except Exception:
            time.sleep(0.2)
    plan, drafted, words = {}, 0, []
    if up:
        plan = post(port, '/context', {'guppi': True}).get('plan') or {}
        for _ in range(2):
            r = post(port, '/completion', {'prompt': 'a b c d e f g h', 'n_predict': 32, 'temperature': 0, 'ignore_eos': True, 'cache_prompt': False})
            drafted = max(drafted, (r.get('timings') or {}).get('draft_n') or 0)
            words.append(r.get('content'))
    p.terminate()
    try: p.wait(timeout=20)
    except subprocess.TimeoutExpired: p.kill(); p.wait()
    t = open(log, errors='replace').read()
    if want_drafts:
        check(f'{name}: loads (no crash)', up, f'exit {p.returncode}: ' + t[-1200:])
    if want_drafts:
        check(f'{name}: the plan counts the guesser', plan.get('guesser') is True and plan.get('guesser_mib', 0) > 0, plan)
        check(f'{name}: drafts', drafted > 0, drafted)
    return plan, t, drafted, words
try:
    run('MTP head in the file', 18797, ['--spec-type', 'draft-mtp'])
    run('MTP head in its own file (-md)', 18798, ['-md', mtp_only, '--spec-type', 'draft-mtp'])
    run('draft brain (-md)', 18799, ['-md', brain])
    # a 1 GB stand-in card, a 256K native chat and a 64K vocabulary, MTP head in its own file: the plan's measure must
    # match the loaded buffers and the chat must use the card (before the fix: 232K of 256K, the step's score rows counted)
    name = 'wide vocabulary, MTP file'
    plan, t, _, _ = run(name, 18800, ['-md', wide_mtp, '--spec-type', 'draft-mtp', '-lv', '4'], model=wide, card_kib='1000000')
    pn, ln = plan.get('plan_need_mib', -1), plan.get('load_need_mib', -1)
    check(f'{name}: the plan measured what the load holds', pn > 0 and ln > 0 and abs(pn - ln) <= 16, (pn, ln))
    # 0478: the plan counts the 1-bit draft head (in the load's sum too) and the brain's hidden rows (made after that sum)
    rows, head = re.search(r'h_nextn buffer size = +([0-9.]+) MiB', t), re.search(r'draft head copy made, ([0-9.]+) MiB', t)
    check(f'{name}: the plan holds the hidden rows and the draft head', rows and head and float(head[1]) > 1 and
          abs(pn - ln - float(rows[1])) <= 1, (pn, ln, rows and rows[0], head and head[0]))
    check(f'{name}: the whole native chat fits', plan.get('n_ctx') == 262144, plan.get('n_ctx'))
    check(f'{name}: the log says plan vs load', 'the plan measured' in t, t[-800:])
    # Qwen 4's MTP head drafts by default (the owner, Dec 8: words repeat with it on, so it goes on)
    name = 'Qwen 4 with its MTP head, nothing asked'
    plan, t, d, words = run(name, 18801, [], model=q4)
    check(f'{name}: MTP drafting turned on by GUPPI', any('MTP drafting on' in n for n in plan.get('notes', [])), plan.get('notes'))
    check(f'{name}: the same words on both passes', words[0] is not None and words[0] == words[1], words)
    # experts in RAM: n-max 1 (Lightsmith, Dec 8: n-max 3 at 0.97x plain with ~13 GB of experts in RAM, n-max 1 at 1.05x)
    name = 'Qwen 4 with its MTP head, experts in RAM'
    keep_mtp = {'LLAMA_GUPPI_MTP_RAM_SHARE': '0'}  # 0342 would turn MTP off on this small card; these rows check MTP with experts in RAM
    plan, t, d, _ = run(name, 18803, [], model=q4, card_kib='20000', env_more=keep_mtp)
    check(f'{name}: the experts went to RAM, the draft stays 3 long by default', plan.get('experts_in_ram') and
          not any('n-max (experts in RAM)' in n for n in plan.get('notes', [])), plan.get('notes'))
    check(f'{name}: the MTP head\'s own experts stay on the card', any("MTP head's experts stay on the card" in n for n in plan.get('notes', [])), plan.get('notes'))
    plan, t, d, _ = run(name + ', LLAMA_GUPPI_MTP_RAM_NMAX=1', 18804, [], model=q4, card_kib='20000', env_more={**keep_mtp, 'LLAMA_GUPPI_MTP_RAM_NMAX': '1'})
    check(f'{name}: LLAMA_GUPPI_MTP_RAM_NMAX=1 drafts 1 word a round', plan.get('experts_in_ram') and
          any('n-max (experts in RAM) 3 -> 1' in n for n in plan.get('notes', [])), plan.get('notes'))
    # 0575: the plan keeps 512 MiB of RAM for the repeat guesser (0559); where RAM can't hold the experts and that, it stays off
    name = 'Qwen 4, experts in RAM, the repeat guesser'
    rep_on  = lambda pl: any('the repeat guesser is on beside MTP' in n for n in pl.get('notes', []))
    rep_off = lambda pl: any('the repeat guesser stays off: free RAM' in n for n in pl.get('notes', []))
    ram = lambda mib, **kw: {**keep_mtp, 'LLAMA_GUPPI_RAM_FREE_MIB': '0', 'LLAMA_GUPPI_TEST_RAM_AVAIL_MIB': str(mib), **kw}
    free_of = lambda pl: [int(m[1]) for n in pl.get('notes', []) for m in [re.search(r'half of free RAM \((\d+) MiB free\)', n)] if m]
    plan, t, d, _ = run(name + ', RAM for both', 18826, [], model=q4, card_kib='20000', env_more=ram(4600))
    check(f'{name}: on, and 512 MiB less RAM for the experts', rep_on(plan) and not rep_off(plan) and free_of(plan) == [4600 - 512] and
          'repeat guesser on: up to' in t, plan.get('notes'))
    plan, t, d, _ = run(name + ', RAM short', 18827, [], model=q4, card_kib='20000', env_more=ram(400))
    check(f'{name}: RAM holds the experts but not the guesser too: off, MTP stays, the experts keep their place', rep_off(plan) and not rep_on(plan) and
          plan.get('experts_in_ram') and 'repeat guesser on: up to' not in t and not any("LLAMA_MOE_DRIVE=1" in n for n in plan.get('notes', [])), plan.get('notes'))
    plan, t, d, _ = run(name + ', LLAMA_GUPPI_REPEAT_RAM_MIB=0', 18828, [], model=q4, card_kib='20000', env_more=ram(400, LLAMA_GUPPI_REPEAT_RAM_MIB='0'))
    check(f'{name}: LLAMA_GUPPI_REPEAT_RAM_MIB=0 keeps it on, uncounted', rep_on(plan) and not rep_off(plan), plan.get('notes'))
    plan, t, d, _ = run(name + ', the whole brain on the card', 18829, [], model=q4, env_more=ram(400))
    check(f'{name}: a brain whole on the card keeps it', not plan.get('experts_in_ram') and rep_on(plan), plan.get('notes'))
    # 0425: on CUDA (rpc stands in with LLAMA_GUPPI_TEST_BACKEND=CUDA), Qwen 4 with its experts in RAM reads with its own
    # step instead of borrowing (npc, Dec 22: faster reads and writes); LLAMA_GUPPI_CUDA_BORROW=1 borrows again
    name = 'Qwen 4, experts in RAM, CUDA'
    plan, t, d, words_c = run(name, 18807, [], model=q4, card_kib='20000', env_more={**keep_mtp, 'LLAMA_GUPPI_TEST_BACKEND': 'CUDA'})
    check(f'{name}: no borrowing, the note names the key', any('no borrowing from the expert cache (0425' in n for n in plan.get('notes', [])) and
          not any('borrow from the expert cache (0048)' in n for n in plan.get('notes', [])), plan.get('notes'))
    check(f'{name}: words repeat', words_c[0] is not None and words_c[0] == words_c[1], words_c)
    plan, t, d, _ = run(name + ', LLAMA_GUPPI_CUDA_BORROW=1', 18808, [], model=q4, card_kib='20000',
                        env_more={**keep_mtp, 'LLAMA_GUPPI_TEST_BACKEND': 'CUDA', 'LLAMA_GUPPI_CUDA_BORROW': '1'})
    check(f'{name}: LLAMA_GUPPI_CUDA_BORROW=1 borrows again', not any('(0425' in n for n in plan.get('notes', [])), plan.get('notes'))
    plan, t, d, _ = run(name + ' not asked (rpc)', 18809, [], model=q4, card_kib='20000', env_more=keep_mtp)
    check(f'{name}: other backends keep their plan', not any('(0425' in n for n in plan.get('notes', [])), plan.get('notes'))
    # 0433: the fused expert kernels on Vulkan (rpc stands in with LLAMA_GUPPI_TEST_BACKEND=Vulkan), on by default
    name = 'Qwen 4 with its MTP head, Vulkan'
    vk = {'LLAMA_GUPPI_TEST_BACKEND': 'Vulkan'}
    fused = lambda pl: any('GGML_VK_MOE_FUSE=1' in n for n in pl.get('notes', []))
    plan, t, d, _ = run(name + ', LLAMA_GUPPI_VK_MOE_FUSE=0', 18814, [], model=q4, env_more={**vk, 'LLAMA_GUPPI_VK_MOE_FUSE': '0'})
    check(f'{name}: LLAMA_GUPPI_VK_MOE_FUSE=0 keeps the separate kernels', not fused(plan), plan.get('notes'))
    plan, t, d, _ = run(name + ', not asked', 18815, [], model=q4, env_more=vk)
    check(f'{name}: the expert layers are fused by default', fused(plan), plan.get('notes'))
    # 0475: the guesser works in the main brain's working memory on Vulkan with one chat, on by default, off elsewhere
    shares = lambda pl: any("runs in the main brain's working memory" in n for n in pl.get('notes', []))
    forced = os.environ.get('LLAMA_GUPPI_SHARE_WORK') # a whole run with the key set checks the rest of the plan with it
    if forced is None:
        check(f'{name}: the guesser shares the working memory by default', shares(plan), plan.get('notes'))
        plan2, t, d, w = run(name + ', LLAMA_GUPPI_SHARE_WORK=0', 18824, [], model=q4, env_more={**vk, 'LLAMA_GUPPI_SHARE_WORK': '0'})
        check(f'{name}: LLAMA_GUPPI_SHARE_WORK=0 keeps its own', not shares(plan2), plan2.get('notes'))
        plan2, t, d, w = run(name + ', two chats', 18825, ['-np', '2'], model=q4, env_more=vk)
        check(f'{name}: two chats keep its own', not shares(plan2), plan2.get('notes'))
    # 0444: attention over lists of the picked cells on CUDA where the slots share one chat memory, on by default with the guesser, off elsewhere
    name = 'Qwen 4 with its MTP head, CUDA'
    cu = {'LLAMA_GUPPI_TEST_BACKEND': 'CUDA'}
    lists = lambda pl: any('LLAMA_QSA_ROWS=1' in n for n in pl.get('notes', []))
    check('Qwen 4 with its MTP head, Vulkan: the attention keeps its mask', not lists(plan), plan.get('notes'))
    plan, t, d, w = run(name + ', one slot', 18816, [], model=q4, env_more=cu)
    if forced is None:
        check(f'{name}: the guesser keeps its own working memory', not shares(plan), plan.get('notes'))
    check(f'{name}: the attention reads lists by default, words repeat', lists(plan) and w and w[0] is not None and w[0] == w[1], (plan.get('notes'), w))
    # (the stand-in card can't run the lists' op, so the engine tries them and falls back; qsa-rows.py runs them)
    check(f'{name}: the key reaches the brain', 'attention over the picked cells' in t, t[-800:])
    plan, t, d, w = run(name + ', automatic slots', 18819, ['-np', '-1'], model=q4, env_more=cu)
    check(f'{name}: automatic slots read lists too, words repeat', lists(plan) and w and w[0] is not None and w[0] == w[1], (plan.get('notes'), w))
    plan, t, d, w = run(name + ', several chats', 18820, ['-np', '4', '-kvu'], model=q4, env_more=cu)
    check(f'{name}: several chats on one memory (-np 4 -kvu) read lists too, words repeat', lists(plan) and w and w[0] is not None and w[0] == w[1], (plan.get('notes'), w))
    plan, t, d, _ = run(name + ', a memory per chat', 18821, ['-np', '4'], model=q4, env_more={**cu, 'LLAMA_GUPPI_SLOT_UNIFIED': '0'})
    check(f'{name}: a memory per chat keeps the mask', plan.get('notes') and not lists(plan), plan.get('notes'))
    plan, t, d, _ = run(name + ', LLAMA_GUPPI_QSA_ROWS=0', 18817, [], model=q4, env_more={**cu, 'LLAMA_GUPPI_QSA_ROWS': '0'})
    check(f'{name}: LLAMA_GUPPI_QSA_ROWS=0 keeps the mask', not lists(plan), plan.get('notes'))
    plan, t, d, _ = run(name + ', most experts in RAM', 18818, [], model=q4, card_kib='20000', env_more=cu, want_drafts=False)
    check(f'{name}: no lists once GUPPI turns the guesser off', 'MTP drafting off: only' in t and not lists(plan) and
          'attention over the picked cells' not in t.split('MTP drafting off: only')[-1], (plan.get('notes'), t[-1500:]))
    # 0427: several slots share one chat floor (64K, at least 8K a slot) instead of 64K each (npc vkgap1, Dec 22: 8 slots
    # wrote 56 -> 92 tok/s on Vulkan); LLAMA_GUPPI_SLOT_CHAT_FLOOR=0 gives each slot 64K again
    q4l = os.path.join(WORK, 'q4-mtp-long.gguf')  # a long native chat, so 64K a slot is more than the card holds
    if not os.path.exists(q4l):
        shutil.copy(q4, q4l)
        subprocess.check_call([sys.executable, os.path.join(SRC, 'gguf-py', 'gguf', 'scripts', 'gguf_set_metadata.py'), '--force', q4l,
                               'qwen4exp.context_length', '262144'], env={**os.environ, 'PYTHONPATH': os.path.join(SRC, 'gguf-py')},
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    name = 'Qwen 4, experts in RAM, 4 slots'
    plan_u, t_u, d, w_u = run(name, 18813, ['-np', '4'], model=q4l, card_kib=CARD_SLOTS, env_more=keep_mtp, want_drafts=False)
    check(f'{name}: the chats share one chat memory (-kvu) with a 64K floor, the note names the key',
          plan_u.get('chat_floor') == 65536 and any('share one chat memory of' in n and '(-kvu)' in n for n in plan_u.get('notes', [])) and
          "kv_unified = 'true'" in t_u,
          (plan_u.get('notes'), t_u[-800:]))
    check(f'{name}: shared memory answers, words repeat', w_u and w_u[0] is not None and w_u[0] == w_u[1], w_u)
    plan_s, t, d, _ = run(name + ', LLAMA_GUPPI_SLOT_UNIFIED=0', 18810, ['-np', '4'], model=q4l, card_kib=CARD_SLOTS,
                          env_more={**keep_mtp, 'LLAMA_GUPPI_SLOT_UNIFIED': '0'}, want_drafts=False)
    check(f'{name}: a memory per slot shares one chat floor of 64K, the note names the key', plan_s.get('chat_floor') == 65536 and
          any('share one chat floor of 65536 tokens' in n for n in plan_s.get('notes', [])) and "kv_unified = 'false'" in t,
          (plan_s.get('chat_floor'), plan_s.get('notes'), t[-800:]))
    plan_o, t_o, d, _ = run(name + ', LLAMA_GUPPI_SLOT_CHAT_FLOOR=0', 18811, ['-np', '4'], model=q4l, card_kib=CARD_SLOTS,
                            env_more={**keep_mtp, 'LLAMA_GUPPI_SLOT_CHAT_FLOOR': '0'}, want_drafts=False)
    check(f'{name}: LLAMA_GUPPI_SLOT_CHAT_FLOOR=0 keeps 64K a slot', plan_o.get('chat_floor', 0) > 65536 and
          not any('(0427' in n for n in plan_o.get('notes', [])) and "kv_unified = 'false'" in t_o, (plan_o.get('chat_floor'), t_o[-800:]))
    plan_1, t1, d, _ = run('Qwen 4, experts in RAM, 1 slot (0427 off)', 18812, [], model=q4l, card_kib=CARD_SLOTS, env_more=keep_mtp, want_drafts=False)
    check('Qwen 4, one slot: no shared floor note', not any('(0427' in n for n in plan_1.get('notes', [])), plan_1.get('notes'))
    # 0342: most experts in RAM -> MTP off (Lightsmith, Dec 18: 39.9 tok/s with MTP, 55.4 without)
    name = 'Qwen 4 with its MTP head, most experts in RAM'
    plan, t, d, _ = run(name, 18805, [], model=q4, card_kib='20000', want_drafts=False)
    check(f'{name}: GUPPI turns MTP drafting off and says how much of the experts sit on the card',
          'MTP drafting off: only' in t and 'of the experts sit on the card' in t, t[-1500:])
    plan, t, d, _ = run(name + ', roomy card', 18806, [], model=q4, card_kib='4000000', want_drafts=False)
    check(f'{name}: the whole brain on a roomy card keeps MTP (no share rule)', 'MTP drafting off: only' not in t and 'MTP drafting on' in t, t[-800:])
    name = 'Qwen 4 with its MTP head, LLAMA_GUPPI_MTP=0'
    plan, t, d, _ = run(name, 18802, [], model=q4, env_more={'LLAMA_GUPPI_MTP': '0'}, want_drafts=False)
    # (the tiny test file's MTP block doesn't load without MTP, so only the plan's log is read here)
    check(f'{name}: GUPPI leaves MTP off', 'guppi: ' in t and 'MTP drafting on' not in t, t[-800:])
    # ---- 0629: the head in a file of its own beside the brain, and heads of other brains ----
    own = os.path.join(WORK, 'beside'); os.makedirs(own, exist_ok=True)
    q4_n = int(gguf.GGUFReader(q4).fields['qwen4exp.block_count'].contents()) - 1
    q4_t, q4_h = os.path.join(own, 'Tiny-Qwen4-IQ3.gguf'), os.path.join(own, 'mtp-Tiny-Qwen4-IQ3.gguf')
    block = lambda n: int(n.split('.')[1]) if n.startswith('blk.') else -1
    if not os.path.exists(q4_h):
        split(q4, q4_t, lambda n: block(n) < q4_n, 'qwen4exp')
        split(q4, q4_h, lambda n: block(n) in (-1, q4_n), 'qwen4exp')
        shutil.copy(mtp_only, os.path.join(own, 'mtp-Tiny-Qwen4-IQ3-other.gguf'))  # a decoy: another brain's head, a name as near
    has = lambda pl, s: any(s in n for n in pl.get('notes', []))
    name = 'Qwen 4, its head in a file beside it'
    plan, t, d, w = run(name, 18830, [], model=q4_t)
    check(f'{name}: found, not the decoy, words repeat', has(plan, 'mtp-Tiny-Qwen4-IQ3.gguf (LLAMA_GUPPI_MTP_FILE=0') and w and w[0] is not None and w[0] == w[1], plan.get('notes'))
    plan, t, d, w = run(name + ', LLAMA_GUPPI_MTP_FILE=0', 18831, [], model=q4_t, env_more={'LLAMA_GUPPI_MTP_FILE': '0'}, want_drafts=False)
    check(f'{name}: LLAMA_GUPPI_MTP_FILE=0 leaves it out', 'MTP drafting on' not in t and d == 0, t[-800:])
    name = 'Another brain with an MTP head, nothing asked'
    plan, t, d, w = run(name, 18832, [], want_drafts=False)
    # (the tiny file's MTP block doesn't load without MTP, so the plan's log is read here, and a trunk with its head beside it runs)
    check(f'{name}: no MTP, only Qwen 4 is card-tested', 'guppi: ' in t and 'MTP drafting on' not in t, t[-800:])
    apart = os.path.join(WORK, 'apart'); os.makedirs(apart, exist_ok=True)
    split(brain, os.path.join(apart, 'Tiny35.gguf'), lambda n: block(n) != n_layer); shutil.copy(mtp_only, os.path.join(apart, 'mtp-Tiny35.gguf'))
    plan, t, d, w = run(name + ', the head beside it', 18838, [], model=os.path.join(apart, 'Tiny35.gguf'), want_drafts=False)
    check(f'{name}, the head beside it: it answers, no MTP', len(w) == 2 and w[0] and w[0] == w[1] and d == 0 and 'MTP drafting on' not in t, (w, d, t[-800:]))
    plan, t, d, w = run(name + ', MTP asked for', 18837, ['--spec-type', 'draft-mtp'])
    check(f'{name}, MTP asked for: the length stays, nothing is timed', not has(plan, 'from timed rounds'), plan.get('notes'))
    every = {'LLAMA_GUPPI_MTP_ARCHS': 'all', 'LLAMA_GUPPI_GUESS': '1'}
    name = 'Another brain with an MTP head, LLAMA_GUPPI_MTP_ARCHS=all LLAMA_GUPPI_GUESS=1'
    plan, t, d, w = run(name, 18832, [], env_more=every)
    check(f'{name}: MTP on, the server finds the length, up to 3 with experts', has(plan, 'MTP drafting on') and has(plan, 'up to 3, from timed rounds') and
          has(plan, 'LLAMA_SPEC_GATE=0.3'), plan.get('notes'))
    plan, t, d, w = run(name + ', --spec-type none', 18833, ['--spec-type', 'none'], env_more={**every, 'LLAMA_GUPPI_HAND': '1'}, want_drafts=False)
    check(f'{name}: --spec-type none by hand keeps guessing off (0631)', 'MTP drafting on' not in t and d == 0, t[-800:])
    plan, t, d, w = run(name + ', --spec-draft-n-max 2', 18834, ['--spec-draft-n-max', '2'], env_more=every)
    check(f'{name}: --spec-draft-n-max by hand stays (0631)', has(plan, 'guesses a round 2') and has(plan, 'draft n-max 2') and not has(plan, 'from timed rounds'), plan.get('notes'))
    plan, t, d, w = run(name + ', LLAMA_GUPPI_MTP_ARCHS=qwen4exp', 18835, [], env_more={'LLAMA_GUPPI_MTP_ARCHS': 'qwen4exp'}, want_drafts=False)
    check(f'{name}: LLAMA_GUPPI_MTP_ARCHS keeps it to the brains named', 'MTP drafting on' not in t, t[-800:])
    # a header that names an MTP block whose weights are not in the file (Qwen3.5 4B WickTrim): loads and answers without MTP,
    # also when an app or a person asks for MTP, with GUPPI off too (the MTP graph stopped the program there)
    os.makedirs(os.path.join(WORK, 'alone'), exist_ok=True)  # a folder of its own: GUPPI would use the head file beside it
    no_head = os.path.join(WORK, 'alone', 'q35-header-only.gguf')
    if not os.path.exists(no_head):
        split(brain, no_head, lambda n: block(n) != n_layer)
    name = 'The header names MTP, the weights are missing'
    for i, (how, args, env) in enumerate([('nothing asked', [], {}), ('MTP asked', ['--spec-type', 'draft-mtp'], {}),
                                          ('MTP asked by an app', ['--spec-type', 'draft-mtp'], {'LAMPLIGHT_REFUSAL_DIAL': '1'}),
                                          ('MTP asked, GUPPI off', ['--spec-type', 'draft-mtp', '-c', '4096'], {'LLAMA_GUPPI': '0'})]):
        plan, t, d, w = run(f'{name}, {how}', 18840 + i, args, model=no_head, env_more=env, want_drafts=False)
        check(f'{name}, {how}: it answers, no MTP', len(w) == 2 and w[0] and w[0] == w[1] and d == 0 and 'MTP drafting on' not in t and
              ('draft-mtp NOT USED' in t) == ('asked' in how and how != 'nothing asked'), (w, d, t[-800:]))
    os.makedirs(os.path.join(WORK, 'beside2'), exist_ok=True)
    nb, nh = os.path.join(WORK, 'beside2', 'Tiny35.gguf'), os.path.join(WORK, 'beside2', 'mtp-Tiny35.gguf')
    shutil.copy(no_head, nb); shutil.copy(mtp_only, nh)
    plan, t, d, w = run(f'{name}, MTP asked, a head beside it', 18844, ['--spec-type', 'draft-mtp'], model=nb)
    check(f'{name}, MTP asked, a head beside it: used', 'the MTP head beside it is used' in t and d > 0, t[-800:])
    # 0632: the rounds are timed once, and the length settles; the same question then gets the same words
    name = 'The guess limit settles'
    log = os.path.join(WORK, 'guess.log')
    p = subprocess.Popen([os.path.join(BIN, 'llama-server'), '-m', brain, '--port', '18836', '-t', '2', '--rpc', f'127.0.0.1:{RPC}'], stdout=subprocess.DEVNULL, stderr=open(log, 'w'),
                         env={**os.environ, 'LLAMA_GUPPI_MARGIN_MIB': '0', 'LLAMA_GUPPI_TEST_CARD_KIB': '4000000', **every})
    procs.append(p)
    for _ in range(150):
        try: urllib.request.urlopen('http://127.0.0.1:18836/health', timeout=1).read(); break
        except Exception: time.sleep(0.2)
    say = lambda n=200: post(18836, '/completion', {'prompt': 'a b c d e f g h', 'n_predict': n, 'temperature': 0, 'ignore_eos': True, 'cache_prompt': False})
    say()
    g = post(18836, '/context', {'guppi': True})['live']['guess']
    check(f'{name}: timed in the first reply of a plain start (4 slots)', g.get('on') and g.get('settled') and g.get('timed') and len(g['cost']) == 4 and g['cost'][3] >= g['cost'][1] >= 1, g)
    a, b2 = say(), say()
    check(f'{name}: then the same words and rounds each time', a['content'] == b2['content'] and a['timings'].get('draft_n') == b2['timings'].get('draft_n'), (a['timings'], b2['timings']))
    check(f'{name}: and the costs stay', post(18836, '/context', {'guppi': True})['live']['guess'] == g)
    p.terminate(); p.wait(timeout=20)
finally:
    for p in procs:
        if p.poll() is None: p.kill()
    rpc.terminate()
    try: rpc.wait(timeout=10)
    except subprocess.TimeoutExpired: rpc.kill()
print(f'{fails} failed' if fails else 'all passed')
sys.exit(1 if fails else 0)
