#!/usr/bin/env python3
# Lamplight 0287 test: GUPPI in the engine (LLAMA_GUPPI=1). Runs on the processor with a stand-in card
# (ggml-rpc-server; build the checkout with GGML_RPC=ON) and a tiny made-up mixture-of-experts brain (native chat 32768).
# The card's size is pretended (LLAMA_GUPPI_TEST_CARD_KIB), and so are its free memory and the free RAM while the engine
# runs (LLAMA_GUPPI_TEST_CARD_FREE, LLAMA_GUPPI_TEST_RAM_FREE: files holding MiB), so nothing is guessed from this machine.
#   python3 lamplight/tests/guppi.py <llama.cpp checkout with the patches, built> [work folder]
# Checks:
#   off: no guppi lines, nothing set;
#   plan: a roomy card gets the native chat at f16 with the whole brain on it; a smaller one keeps the experts in RAM
#     with the expert cache filling the rest; a tight one steps the chat memory down to q8_0 and makes the chat smaller;
#     Turbo (one chat) goes to Progressive Memory with rings; a block that doesn't divide the heads is never picked;
#     YaRN (asked) stretches the chat past native with room; what the plan says is what the server runs
#     (n_ctx_slot, cache type, reading step);
#   pins: trim_ram {"pin": N} pins ranked experts, {"unpin": N} gives the coldest back, pin again resumes;
#   RAM watch (LLAMA_GUPPI_RAM=1): free RAM under the line unpins everything, plenty pins again;
#   (0386) the drive tier's RAM cache gives RAM back under the free line and takes it again after a while, same words;
#   (0393) and by itself mid-step (the engine), under the same line;
#   (0421) no 0109 when the driver refuses to register the map: pinned RAM instead;
#   (0387) any brain read through the map drops its mapped expert pages under the free line, mid-reply too, same words;
#   weights first: the whole brain stays on the card while it holds LLAMA_GUPPI_CHAT_FLOOR (64K) of chat;
#   the guesser (a draft brain) is measured and counted; over the card: warned, refused with GUPPI (MTP: guppi-mtp.py);
#   Vulkan (0335): the warm-up reads one whole step (LLAMA_GUPPI_VK_WARM=0 off), LLAMA_GUPPI_VK_MARGIN_MIB raises the
#     margin; a card short of the free memory it keeps while idle gives the expert cache back (LLAMA_GUPPI_FREE_FIX=0 off),
#     settled at load after the warm-up; shared use with a roomy card is no spill; with the experts in RAM the pinned
#     ring on Vulkan too (0339, LLAMA_GUPPI_VK_PINNED=0 off);
#   (0476) with the whole brain on the card, Vulkan keeps LLAMA_GUPPI_VK_WHOLE_SPARE_MIB (512) more free (0 off);
#   Vulkan driver share (0392): once in, the spare held for it goes back to the expert cache (LLAMA_GUPPI_VK_DRIVER_GIVE=0 off);
#   picture reader (0353): its card memory comes off the room the plan sizes in (LLAMA_GUPPI_MMPROJ=0 off);
#   (0555) a dense brain with a guesser on CUDA gets the exact, once-read rounds (LLAMA_GUPPI_ROUNDS=0 off);
#   (0631) what the user sets by hand stays; LLAMA_GUPPI_HAND=0, or an app from before it, and GUPPI picks over it;
#   (0633) prompt reuse is on by itself (LLAMA_GUPPI_REUSE=0 off);
#   (0587) Vulkan multiplies IQ2, IQ3 and IQ4_NL weights with 8-bit activations (LLAMA_GUPPI_VK_Q8=0 off);
#   (0361) a dense brain that doesn't fit beside it sends the reader to RAM (LLAMA_GUPPI_MMPROJ_RAM=0 off);
#   heat: a hot reading or throttled writing rests between steps (half speed, then a fifth), same words; cools back;
#   (0614) with Turbo and LLAMA_GUPPI_GROW_TURBO=1, by itself on CUDA and Vulkan (0656), the chat starts at its floor too and grows about as far as before;
#   (0635, 0638) LLAMA_GUPPI_GROW=1, by itself on CUDA and (0640) Vulkan: the chat starts at its floor and grows into the expert cache, else the same plan;
#   game (LLAMA_GUPPI_GAME=1): the card's free memory falling mid-reply moves the brain off the card while the reply
#     goes on; the reply has every word and the same words as a reply that never moved; the card coming back moves it
#     back; asked by POST /context {"guppi_game": true/false} too.
import json, os, re, subprocess, sys, tempfile, threading, time, urllib.error, urllib.request
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: guppi.py <llama.cpp checkout, built> [work folder]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='guppi-')
BIN = os.path.join(SRC, 'build', 'bin')
sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
import numpy as np
import gguf

def make_moe(out, ctx=262144, E=16, L=8, D=64, H=4, HKV=2, HD=32, FF=128, pad=None):
    toks = ['<unk>', '<s>', '</s>'] + [f'<0x{i:02X}>' for i in range(256)] + [chr(ord('a') + i % 26) * (1 + i // 26) for i in range(64)]
    w = gguf.GGUFWriter(out, 'qwen3moe')
    w.add_context_length(ctx); w.add_embedding_length(D); w.add_block_count(L)
    w.add_feed_forward_length(FF); w.add_head_count(H); w.add_head_count_kv(HKV)
    w.add_key_length(HD); w.add_value_length(HD); w.add_rope_freq_base(10000.0); w.add_layer_norm_rms_eps(1e-6)
    w.add_expert_count(E); w.add_expert_used_count(2); w.add_expert_feed_forward_length(FF); w.add_file_type(0)
    w.add_tokenizer_model('llama'); w.add_token_list(toks); w.add_token_scores([0.0] * len(toks))
    w.add_token_types([2, 3, 3] + [6] * 256 + [1] * 64); w.add_bos_token_id(1); w.add_eos_token_id(2); w.add_unk_token_id(0)
    if pad is not None: w.add_string('lamplight.test.pad', 'x' * pad) # shifts the data section (0423: tables 32 but not 64 aligned)
    rng = np.random.default_rng(1)
    def r(*shape, s=0.08): return (rng.standard_normal(shape) * s).astype(np.float32)
    w.add_tensor('token_embd.weight', r(len(toks), D, s=0.5)); w.add_tensor('output_norm.weight', np.ones(D, np.float32))
    w.add_tensor('output.weight', r(len(toks), D, s=0.5))
    for i in range(L):
        p = f'blk.{i}.'
        w.add_tensor(p+'attn_norm.weight', np.ones(D, np.float32))
        w.add_tensor(p+'attn_q.weight', r(H*HD, D)); w.add_tensor(p+'attn_k.weight', r(HKV*HD, D)); w.add_tensor(p+'attn_v.weight', r(HKV*HD, D))
        w.add_tensor(p+'attn_output.weight', r(D, H*HD))
        w.add_tensor(p+'attn_q_norm.weight', np.ones(HD, np.float32)); w.add_tensor(p+'attn_k_norm.weight', np.ones(HD, np.float32))
        w.add_tensor(p+'ffn_norm.weight', np.ones(D, np.float32)); w.add_tensor(p+'ffn_gate_inp.weight', r(E, D, s=0.6))
        w.add_tensor(p+'ffn_gate_exps.weight', r(E, FF, D, s=0.3)); w.add_tensor(p+'ffn_up_exps.weight', r(E, FF, D, s=0.3))
        w.add_tensor(p+'ffn_down_exps.weight', r(E, D, FF, s=0.3))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

def make_dense(out, ctx=32768, L=4, D=64, H=4, HKV=2, HD=16, FF=128):
    toks = ['<unk>', '<s>', '</s>'] + [f'<0x{i:02X}>' for i in range(256)] + [chr(ord('a') + i % 26) * (1 + i // 26) for i in range(64)]
    w = gguf.GGUFWriter(out, 'llama')
    w.add_context_length(ctx); w.add_embedding_length(D); w.add_block_count(L)
    w.add_feed_forward_length(FF); w.add_head_count(H); w.add_head_count_kv(HKV)
    w.add_rope_dimension_count(HD); w.add_rope_freq_base(10000.0); w.add_layer_norm_rms_eps(1e-6); w.add_file_type(0)
    w.add_tokenizer_model('llama'); w.add_token_list(toks); w.add_token_scores([0.0] * len(toks))
    w.add_token_types([2, 3, 3] + [6] * 256 + [1] * 64); w.add_bos_token_id(1); w.add_eos_token_id(2); w.add_unk_token_id(0)
    rng = np.random.default_rng(2)
    def r(*shape, s=0.08): return (rng.standard_normal(shape) * s).astype(np.float32)
    w.add_tensor('token_embd.weight', r(len(toks), D, s=0.5)); w.add_tensor('output_norm.weight', np.ones(D, np.float32))
    w.add_tensor('output.weight', r(len(toks), D, s=0.5))
    for i in range(L):
        p = f'blk.{i}.'
        w.add_tensor(p+'attn_norm.weight', np.ones(D, np.float32))
        w.add_tensor(p+'attn_q.weight', r(H*HD, D)); w.add_tensor(p+'attn_k.weight', r(HKV*HD, D)); w.add_tensor(p+'attn_v.weight', r(HKV*HD, D))
        w.add_tensor(p+'attn_output.weight', r(D, H*HD)); w.add_tensor(p+'ffn_norm.weight', np.ones(D, np.float32))
        w.add_tensor(p+'ffn_gate.weight', r(FF, D)); w.add_tensor(p+'ffn_up.weight', r(FF, D)); w.add_tensor(p+'ffn_down.weight', r(D, FF))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

def make_dflash(out, target, L=1, D=64, H=4, HKV=2, HD=16, FF=128): # 0592: a guesser for the dense brain
    tr = gguf.GGUFReader(target); V = len(tr.fields['tokenizer.ggml.tokens'].data)
    w = gguf.GGUFWriter(out, 'dflash'); P = 'dflash.'
    for k, v in (('context_length', 4096), ('embedding_length', D), ('block_count', L), ('feed_forward_length', FF), ('attention.head_count', H),
                 ('attention.head_count_kv', HKV), ('attention.key_length', HD), ('attention.value_length', HD), ('rope.dimension_count', HD), ('block_size', 8)):
        w.add_uint32(P + k, v)
    w.add_float32(P + 'attention.layer_norm_rms_epsilon', 1e-6); w.add_float32(P + 'rope.freq_base', 10000.0)
    w.add_array(P + 'target_layers', [1, 3])
    for t in tr.fields.values():
        if t.name.startswith('tokenizer.'):
            k = t.types[0]
            w.add_array(t.name, t.contents()) if k == gguf.GGUFValueType.ARRAY else w.add_key_value(t.name, t.contents(), k)
    w.add_uint32('tokenizer.ggml.mask_token_id', V - 1)
    g = np.random.default_rng(7)
    def T(name, *shape, one=False): w.add_tensor(name, ((1.0 if one else 0.0) + g.standard_normal(shape) * 0.08).astype(np.float32))
    T('fc.weight', D, 2*D); T('enc.output_norm.weight', D, one=True); T('output_norm.weight', D, one=True)
    for i in range(L):
        p = f'blk.{i}.'
        T(p+'attn_norm.weight', D, one=True); T(p+'attn_q.weight', H*HD, D); T(p+'attn_k.weight', HKV*HD, D); T(p+'attn_v.weight', HKV*HD, D)
        T(p+'attn_output.weight', D, H*HD); T(p+'attn_q_norm.weight', HD, one=True); T(p+'attn_k_norm.weight', HD, one=True)
        T(p+'ffn_norm.weight', D, one=True); T(p+'ffn_gate.weight', FF, D); T(p+'ffn_up.weight', FF, D); T(p+'ffn_down.weight', D, FF)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

os.makedirs(WORK, exist_ok=True)
dense = os.path.join(WORK, 'dense4.gguf')
if not os.path.exists(dense): make_dense(dense)
dflash = os.path.join(WORK, 'dflash1.gguf')
if not os.path.exists(dflash): make_dflash(dflash, dense)
dense32 = os.path.join(WORK, 'dense4-hd32.gguf') # 0654: heads 32 wide, so a q8_0 chat fits them
if not os.path.exists(dense32): make_dense(dense32, D=128, HD=32)
brain = os.path.join(WORK, 'moe8.gguf')
if not os.path.exists(brain): make_moe(brain)
E, L = 16, 8
NATIVE = 262144

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''), flush=True)
    fails += not ok
def post(port, path, body, timeout=300):
    req = urllib.request.Request(f'http://127.0.0.1:{port}{path}', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    try:
        return json.loads(urllib.request.urlopen(req, timeout=timeout).read())
    except urllib.error.HTTPError as e:
        return {'http_error': e.code, 'body': e.read().decode(errors='replace')}
def get(port, path):
    return json.loads(urllib.request.urlopen(f'http://127.0.0.1:{port}{path}', timeout=30).read())

RPC = 50171
rpc_log = open(os.path.join(WORK, 'rpc.log'), 'w')
rpc = subprocess.Popen([os.path.join(BIN, 'ggml-rpc-server'), '-H', '127.0.0.1', '-p', str(RPC)], stdout=rpc_log, stderr=subprocess.STDOUT)
procs = []
def serve(port, env, extra=(), card=True, wait=True, model=None):
    log = os.path.join(WORK, f'srv-{port}.log')
    args = [os.path.join(BIN, 'llama-server'), '-m', model or brain, '--port', str(port), '-t', '2', '--no-repack', '-lv', '4', *extra]
    if card:
        args += ['--rpc', f'127.0.0.1:{RPC}']
    p = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=open(log, 'w'), env={**os.environ, **env})
    procs.append(p)
    for _ in range(300):
        if p.poll() is not None:
            return p, log
        try:
            urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=1).read()
            return p, log
        except Exception:
            time.sleep(0.2)
    return p, log
def stop(p):
    if p.poll() is None:
        p.terminate()
        try: p.wait(timeout=20)
        except subprocess.TimeoutExpired: p.kill(); p.wait()
def text(log): return open(log, encoding='utf-8', errors='replace').read()
def plan_of(port): return post(port, '/context', {'guppi': True})
G = {'LLAMA_GUPPI': '1', 'LLAMA_GUPPI_MARGIN_MIB': '0'}
PROMPT = [1] + [3 + (i * 37) % 300 for i in range(300)]
def ask(port, n=64):
    r = post(port, '/completion', {'prompt': PROMPT, 'n_predict': n, 'temperature': 0, 'cache_prompt': False, 'ignore_eos': True,
                                   'return_tokens': True})
    return (r.get('tokens_predicted', 0), r.get('tokens'), r.get('content')), r
def plan_at(kib, env=(), extra=('-np', '1'), model=None):
    p, log = serve(18330, {**G, 'LLAMA_GUPPI_TEST_CARD_KIB': str(int(kib)), **dict(env)}, list(extra), model=model)
    pl = plan_of(18330).get('plan') or {}
    stop(p)
    return pl, text(log)

try:
    # ---- off ----
    p, log = serve(18301, {'LLAMA_GUPPI': '0'}, ['-c', '4096'])
    stop(p)
    t = text(log)
    check('off (LLAMA_GUPPI=0): no guppi lines', 'guppi' not in t.replace(WORK, ''))
    # 0324: on by default (the owner, Dec 13)
    p, log = serve(18302, {'LLAMA_GUPPI_MARGIN_MIB': '0', 'LLAMA_GUPPI_TEST_CARD_KIB': '4000000'}, [])
    stop(p)
    check('on by default: no key set, GUPPI plans', 'guppi: ' in text(log) and 'chat size 0 ->' in text(log), text(log)[-1500:])

    # ---- plans ----
    pl, t = plan_at(4_000_000)
    check('roomy card: native chat at f16, whole brain on the card', pl.get('n_ctx') == NATIVE and pl.get('cache_type') == 'f16' and not pl.get('experts_in_ram'), pl)
    f16_mib = pl.get('chat_mib', 0)
    p, log = serve(18302, {**G, 'LLAMA_GUPPI_TEST_CARD_KIB': '4000000'}, ['-np', '1'])
    props = get(18302, '/props')
    stop(p)
    check('roomy card: the server runs that chat size', props.get('default_generation_settings', {}).get('n_ctx') == NATIVE, props.get('default_generation_settings', {}).get('n_ctx'))

    # walk the card down: the plan never gets sharper as the card shrinks, and each step down is the next one along
    seen, rings_at, home_at, small_at = [], None, None, None
    kib = (f16_mib + 64) * 1024 * 1.2
    order = ['f16', 'q8_0']
    while kib > 8000 and len(seen) < 40:
        pl, t = plan_at(kib)
        plt, tt = plan_at(kib, {'LLAMA_GUPPI_TURBO': '1'})
        seen.append((int(kib), pl.get('cache_type'), pl.get('n_ctx'), plt.get('chat_memory'), plt.get('n_ctx')))
        if pl.get('experts_in_ram') and home_at is None: home_at = (kib, pl, t)
        if plt.get('kv_tiers') and rings_at is None: rings_at = (kib, plt, tt, pl)
        if pl.get('n_ctx', NATIVE) < NATIVE and small_at is None: small_at = (kib, pl)
        kib *= 0.85
    print('  card KiB, plain type, chat, Turbo memory, chat:')
    for row in seen: print('   ', row)
    ranks = [order.index(r[1]) if r[1] in order else 9 for r in seen]
    check('plain: the memory never gets sharper as the card shrinks', ranks == sorted(ranks), ranks)
    check('plain: the chat never grows as the card shrinks', [r[2] for r in seen] == sorted([r[2] for r in seen], reverse=True))
    check('a card too small for the whole brain: experts stay in RAM, the expert cache fills the rest',
          home_at is not None and home_at[1].get('moe_cache_fill') is True and 'MoE cache fills the card' in home_at[2], home_at and home_at[1])
    check('a tighter card: q8_0, then a smaller chat', small_at is not None and small_at[1].get('cache_type') == 'q8_0', small_at and small_at[1])
    check('Turbo: Progressive Memory (8-bit newest words over a deeper body) where plain q8_0 no longer holds the native chat',
          rings_at is not None and 'q8_0:' in rings_at[1].get('kv_tiers', '') and rings_at[1].get('n_ctx') == NATIVE and rings_at[3].get('n_ctx', NATIVE) <= NATIVE, rings_at and (rings_at[1], rings_at[3]))
    check('Turbo: the engine runs those rings', rings_at is not None and 'Progressive Memory' in rings_at[2])
    # 0476: a roomy card holds the whole brain: on Vulkan 512 MiB more of it stays free for the driver's share
    plW, _ = plan_at(4_000_000, {'LLAMA_GUPPI_TEST_BACKEND': 'Vulkan', 'LLAMA_GUPPI_MARGIN_MIB': ''})
    plX, _ = plan_at(4_000_000, {'LLAMA_GUPPI_TEST_BACKEND': 'Vulkan', 'LLAMA_GUPPI_MARGIN_MIB': '', 'LLAMA_GUPPI_VK_WHOLE_SPARE_MIB': '0'})
    plC, _ = plan_at(4_000_000, {'LLAMA_GUPPI_MARGIN_MIB': ''})
    wk0 = lambda pl: any("driver's share (LLAMA_GUPPI_VK_WHOLE_SPARE_MIB" in n for n in pl.get('notes', []))
    check('Vulkan, roomy card, whole brain on it: margin 1024 + 512 and the note (0476)',
          not plW.get('experts_in_ram') and plW.get('margin_mib') == 1536 and wk0(plW), (plW.get('experts_in_ram'), plW.get('margin_mib'), plW.get('notes')))
    check('Vulkan, roomy card: LLAMA_GUPPI_VK_WHOLE_SPARE_MIB=0 keeps 1024 (0476)', plX.get('margin_mib') == 1024 and not wk0(plX), (plX.get('margin_mib'), plX.get('notes')))
    check('not Vulkan, roomy card: margin 1024, no note (0476)', plC.get('margin_mib') == 1024 and not wk0(plC), (plC.get('margin_mib'), plC.get('notes')))
    # 0335: Vulkan warms with a whole step; its margin is the usual one unless LLAMA_GUPPI_VK_MARGIN_MIB raises it
    if small_at:
        # G sets the margin to 0, so these leave it unset (an empty value is unset)
        plv, tv = plan_at(small_at[0], {'LLAMA_GUPPI_TEST_BACKEND': 'Vulkan', 'LLAMA_GUPPI_MARGIN_MIB': ''})
        plw, _  = plan_at(small_at[0], {'LLAMA_GUPPI_TEST_BACKEND': 'Vulkan', 'LLAMA_GUPPI_MARGIN_MIB': '', 'LLAMA_GUPPI_VK_MARGIN_MIB': '2048'})
        plo, _  = plan_at(small_at[0], {'LLAMA_GUPPI_TEST_BACKEND': 'Vulkan', 'LLAMA_GUPPI_VK_WARM': '0'})
        plm, _  = plan_at(small_at[0], {'LLAMA_GUPPI_TEST_BACKEND': 'Vulkan', 'LLAMA_GUPPI_MARGIN_MIB': '1024', 'LLAMA_GUPPI_VK_MARGIN_MIB': '2048'})
        # 0476: with the whole brain on the card, 512 MiB more for the driver's share
        whole = not plv.get('experts_in_ram')
        vk_want = 1024 + (512 if whole else 0)
        plz, _  = plan_at(small_at[0], {'LLAMA_GUPPI_TEST_BACKEND': 'Vulkan', 'LLAMA_GUPPI_MARGIN_MIB': '', 'LLAMA_GUPPI_VK_WHOLE_SPARE_MIB': '0'})
        wk = lambda pl: any('driver\'s share (LLAMA_GUPPI_VK_WHOLE_SPARE_MIB' in n for n in pl.get('notes', []))
        check('Vulkan, whole brain on the card: 512 MiB more kept free for the driver, a chat no bigger (0476)',
              (not whole) or (plv.get('margin_mib') == 1536 and wk(plv) and plv.get('n_ctx', 0) <= plz.get('n_ctx', 0)),
              (whole, plv.get('margin_mib'), plv.get('n_ctx'), plz.get('n_ctx'), plv.get('notes')))
        check('Vulkan: LLAMA_GUPPI_VK_WHOLE_SPARE_MIB=0 keeps the old 1024 (0476)', plz.get('margin_mib') == 1024 and not wk(plz), (plz.get('margin_mib'), plz.get('notes')))
        check('not Vulkan: no driver spare (0476)', not wk(small_at[1]), small_at[1].get('notes'))
        check('Vulkan: the usual 1024 MiB margin (+0476), a whole-step warm-up (0335)',
              plv.get('margin_mib') == vk_want and any('whole step' in n for n in plv.get('notes', [])) and
              'warm-up reads one whole step' in tv, (plv.get('margin_mib'), plv.get('notes')))
        check('Vulkan: LLAMA_GUPPI_VK_MARGIN_MIB=2048 keeps 2048, a plan no bigger (0335)',
              plw.get('margin_mib') == 2048 + (512 if whole else 0) and plw.get('n_ctx', 0) <= plv.get('n_ctx', 0), (plw.get('margin_mib'), plw.get('n_ctx'), plv.get('n_ctx')))
        check('Vulkan: LLAMA_GUPPI_VK_WARM=0, no whole-step warm-up (0335)', not any('whole step' in n for n in plo.get('notes', [])), plo.get('notes'))
        check('Vulkan: LLAMA_GUPPI_MARGIN_MIB set by hand wins (0335)', plm.get('margin_mib') == 1024, plm.get('margin_mib'))
    # 0339: with the experts in RAM, Vulkan's long reads take the pinned ring too (LLAMA_GUPPI_VK_PINNED=0 off)
    if home_at:
        pk = lambda pl: any('LLAMA_MOE_PINNED_UPLOAD_VK=1' in n for n in pl.get('notes', []))
        plp, _ = plan_at(home_at[0], {'LLAMA_GUPPI_TEST_BACKEND': 'Vulkan'})
        plq, _ = plan_at(home_at[0], {'LLAMA_GUPPI_TEST_BACKEND': 'Vulkan', 'LLAMA_GUPPI_VK_PINNED': '0'})
        check('Vulkan, experts in RAM: the pinned ring on Vulkan (0339)', pk(plp), plp.get('notes'))
        check('Vulkan: LLAMA_GUPPI_VK_PINNED=0 keeps it off (0339)', not pk(plq), plq.get('notes'))
        check('Vulkan, experts in RAM: no whole-card driver spare (the fill spare holds it) (0476)',
              not any('LLAMA_GUPPI_VK_WHOLE_SPARE_MIB' in n for n in plp.get('notes', [])), plp.get('notes'))
        check('not Vulkan: no Vulkan pinned ring (0339)', not pk(home_at[1]), home_at[1].get('notes'))
        # 0373: Vulkan with the experts in RAM: the host upload ring and the threaded read-ahead (LLAMA_GUPPI_VK_RING=0 off)
        rk = lambda pl: any('GGML_VK_UPLOAD_RING_MIB=256' in n for n in pl.get('notes', []))
        plr, _ = plan_at(home_at[0], {'LLAMA_GUPPI_TEST_BACKEND': 'Vulkan', 'LLAMA_GUPPI_VK_RING': '0'})
        check('Vulkan, experts in RAM: host ring + threaded read-ahead (0373)', rk(plp), plp.get('notes'))
        check('Vulkan: LLAMA_GUPPI_VK_RING=0 keeps it off (0373)', not rk(plr), plr.get('notes'))
        check('not Vulkan: no Vulkan host ring (0373)', not rk(home_at[1]), home_at[1].get('notes'))
        # 0422: on CUDA (rpc stands in with LLAMA_GUPPI_TEST_BACKEND=CUDA) the card-tested brains (qwen4exp, nemochonk)
        # read with their own step; LLAMA_GUPPI_CUDA_OWN_STEP_ARCHS widens the list; LLAMA_GUPPI_CUDA_BORROW=1 borrows again
        nb = lambda pl: any('no borrowing from the expert cache (0425, 0422' in n for n in pl.get('notes', []))
        bw = lambda pl: any('borrow from the expert cache (0048)' in n for n in pl.get('notes', []))
        cu = {'LLAMA_GUPPI_TEST_BACKEND': 'CUDA'}
        pld, _ = plan_at(home_at[0], cu)
        plc, _ = plan_at(home_at[0], {**cu, 'LLAMA_GUPPI_CUDA_OWN_STEP_ARCHS': 'qwen3moe'})
        pla, _ = plan_at(home_at[0], {**cu, 'LLAMA_GUPPI_CUDA_OWN_STEP_ARCHS': 'all'})
        plb, _ = plan_at(home_at[0], {**cu, 'LLAMA_GUPPI_CUDA_OWN_STEP_ARCHS': 'all', 'LLAMA_GUPPI_CUDA_BORROW': '1'})
        check('CUDA, experts in RAM, a brain not card-tested (qwen3moe): keeps borrowing (0422)', not nb(pld), pld.get('notes'))
        check('CUDA: LLAMA_GUPPI_CUDA_OWN_STEP_ARCHS=qwen3moe: no borrowed reading steps (0422)', nb(plc) and not bw(plc), plc.get('notes'))
        check('CUDA: LLAMA_GUPPI_CUDA_OWN_STEP_ARCHS=all: no borrowed reading steps (0422)', nb(pla) and not bw(pla), pla.get('notes'))
        check('CUDA: LLAMA_GUPPI_CUDA_BORROW=1 borrows again (0422)', not nb(plb), plb.get('notes'))
        check('not CUDA: the plan keeps borrowing (0422)', not nb(home_at[1]), home_at[1].get('notes'))
        # 0503: on CUDA with the experts in RAM the step may halve at load; LLAMA_GUPPI_STEP_SQUEEZE=0 keeps it
        sq = lambda pl: any('the reading step halves at load' in n for n in pl.get('notes', []))
        plq, _ = plan_at(home_at[0], {**cu, 'LLAMA_GUPPI_STEP_SQUEEZE': '0'})
        check('CUDA, experts in RAM: the step may halve when the cache is squeezed (0503)', sq(pld) and sq(pla), pld.get('notes'))
        check('CUDA: LLAMA_GUPPI_STEP_SQUEEZE=0 keeps the step; not CUDA: no halving (0503)', not sq(plq) and not sq(home_at[1]), plq.get('notes'))
        # 0513: on CUDA the reading memory holds experts while writing (0511) for the card-tested brain (nemochonk);
        # LLAMA_GUPPI_SCRATCH_LEND_ARCHS widens it, LLAMA_GUPPI_SCRATCH_LEND=0 is off; never with borrowed reading
        ln = lambda pl: any('the reading memory holds experts while writing (0513' in n for n in pl.get('notes', []))
        le = {**cu, 'LLAMA_GUPPI_CUDA_OWN_STEP_ARCHS': 'all', 'LLAMA_GUPPI_SCRATCH_LEND_ARCHS': 'all'}
        pll, _ = plan_at(home_at[0], le)
        pln, _ = plan_at(home_at[0], {**le, 'LLAMA_GUPPI_SCRATCH_LEND': '0'})
        plb, _ = plan_at(home_at[0], {**le, 'LLAMA_GUPPI_CUDA_BORROW': '1'})
        check('CUDA, own reading step, LLAMA_GUPPI_SCRATCH_LEND_ARCHS=all: the reading memory is lent (0513)', ln(pll), pll.get('notes'))
        check('CUDA, a brain not card-tested, or LLAMA_GUPPI_SCRATCH_LEND=0, or borrowed reading: not lent (0513)', not ln(pla) and not ln(pln) and not ln(plb), plb.get('notes'))
        check('not CUDA: not lent (0513)', not ln(home_at[1]), home_at[1].get('notes'))
        # 0606: the look-ahead on CUDA for the card-tested brain (nemochonk); LLAMA_GUPPI_LOOKAHEAD_ARCHS widens it, =0 is off
        la = lambda pl: [n for n in pl.get('notes', []) if n.startswith('LLAMA_MOE_LOOKAHEAD=')]
        lk = {**cu, 'LLAMA_GUPPI_LOOKAHEAD_ARCHS': 'all', 'LLAMA_GUPPI_IN_GRAPH': '0'}
        pls, _ = plan_at(home_at[0], lk)
        plt, _ = plan_at(home_at[0], {**lk, 'LLAMA_GUPPI_LOOKAHEAD': '0'})
        plu, _ = plan_at(home_at[0], {**lk, 'LLAMA_GUPPI_TEST_BACKEND': 'Vulkan'})
        plx, _ = plan_at(home_at[0], {**lk, 'LLAMA_GUPPI_LOOKAHEAD': '3'})
        check('CUDA, LLAMA_GUPPI_LOOKAHEAD_ARCHS=all: the look-ahead is on, =3 sends up to 3 (0606)', la(pls) and la(plx) and la(plx)[0].startswith('LLAMA_MOE_LOOKAHEAD=3:'), (pls.get('notes'), la(plx)))
        check('a brain not card-tested, LLAMA_GUPPI_LOOKAHEAD=0, or Vulkan: no look-ahead (0606)', not la(pld) and not la(plt) and not la(plu), (la(pld), la(plt), la(plu)))
        # the server's own four slots (no -np) keep it; several chats asked for don't
        pla, _ = plan_at(home_at[0], lk, extra=())
        plm, _ = plan_at(home_at[0], lk, extra=('-np', '4'))
        check('the look-ahead is on without -np, off with -np 4 (0606)', la(pla) and plm.get('notes') and not la(plm), (pla.get('notes'), plm.get('notes')))
        # 0514: Vulkan too, for its own card-tested brain (hy_v4_flash)
        lv = {'LLAMA_GUPPI_TEST_BACKEND': 'Vulkan', 'LLAMA_MOE_CACHE_BORROW': '0'}  # the rpc stand-in can borrow, Vulkan can't by default
        plv, _ = plan_at(home_at[0], {**lv, 'LLAMA_GUPPI_SCRATCH_LEND_ARCHS': 'qwen3moe'})
        plw, _ = plan_at(home_at[0], {**lv, 'LLAMA_GUPPI_SCRATCH_LEND_ARCHS': 'nemochonk'})
        check('Vulkan: a listed brain lends the reading memory, others not (0514)', ln(plv) and not ln(plw), plv.get('notes'))
    # ---- 0635: the chat starts at its floor and may grow into the expert cache (LLAMA_GUPPI_GROW=1) ----
    big = os.path.join(WORK, 'moe8-ff1024.gguf')  # 96 MiB of experts
    if not os.path.exists(big): make_moe(big, FF=1024)
    ge = {**G, 'LLAMA_GUPPI_TEST_CARD_KIB': str(80 * 1024), 'LLAMA_GUPPI_CHAT_FLOOR': '4096', 'LLAMA_MOE_CACHE_BORROW': '0', 'LLAMA_GUPPI_UBATCH': '256'}
    LONG = [1] + [3 + (i * 37 + i * i) % 300 for i in range(6000)]
    def grow_run(port, env, long=True):
        p, log = serve(port, {**ge, **env}, ['-np', '1'], model=big)
        pl = plan_of(port).get('plan') or {}
        size = get(port, '/props').get('default_generation_settings', {}).get('n_ctx')
        out = [ask(port, 16)[0][1]]
        if long:
            out.append(post(port, '/completion', {'prompt': LONG, 'n_predict': 16, 'temperature': 0, 'cache_prompt': False, 'ignore_eos': True, 'return_tokens': True}).get('tokens'))
        stop(p)
        return pl, size, out, text(log)
    pl0, sz0, out0, t0 = grow_run(18331, {}, long=False)
    pl1, sz1, out1, t1 = grow_run(18332, {'LLAMA_GUPPI_GROW': '1'})
    pl2, sz2, out2, t2 = grow_run(18333, {'LLAMA_GUPPI_GROW': '1', 'LLAMA_KV_GROW': '0'})  # the same plan, set by hand to stay fixed
    pl3, sz3, out3, t3 = grow_run(18334, {'LLAMA_GUPPI_GROW': '1', 'LLAMA_MOE_CACHE_BORROW': '1'}, long=False)
    pl4, sz4, out4, t4 = grow_run(18335, {'LLAMA_GUPPI_TEST_BACKEND': 'CUDA'}, long=False)
    pl5, sz5, out5, t5 = grow_run(18336, {'LLAMA_GUPPI_TEST_BACKEND': 'CUDA', 'LLAMA_GUPPI_GROW': '0'}, long=False)
    pl6, sz6, out6, t6 = grow_run(18337, {'LLAMA_GUPPI_TEST_BACKEND': 'Vulkan'}, long=False)
    n0 = pl0.get('n_ctx', 0)
    gnote = lambda pl: [n for n in pl.get('notes', []) if 'LLAMA_KV_GROW=1' in n or 'LLAMA_GUPPI_GROW' in n]
    print('  0635: chat', n0, '->', pl1.get('chat_start'), 'to', pl1.get('n_ctx'), gnote(pl1), gnote(pl3))
    check('0635: off by default but on CUDA and Vulkan, the plan is the same fixed one', pl0.get('experts_in_ram') and not gnote(pl0) and pl0.get('chat_start') == n0 == sz0 and 'the chat memory starts' not in t0, pl0)
    check('0635: the chat starts as big as the fixed plan and may get bigger', pl1.get('chat_start') == n0 and pl1.get('n_ctx', 0) >= n0 + 8192 and sz1 == pl1.get('n_ctx') and gnote(pl1), pl1)
    check('0635: all else in the plan is the same', all(pl0.get(k) == pl1.get(k) for k in ('cache_type', 'n_ubatch', 'fill_spare_mib', 'moe_cache_fill', 'experts_in_ram')), (pl0, pl1))
    check('0635: the engine starts at that size and grows for a longer chat', f'starts with room for {n0} tokens' in t1 and f'grew from {n0} to' in t1 and len(out1[1] or []) == 16, (out1, t1[-1500:]))
    check('0635: the same first words as the fixed plan', out0[0] == out1[0] and len(out0[0] or []) == 16, (out0, out1))
    check('0635: LLAMA_KV_GROW=0 by hand keeps the fixed plan', pl2.get('n_ctx') == n0 and not gnote(pl2), pl2)
    check('0635: with borrowed reading the plan stays fixed and says why', pl3.get('n_ctx') == pl3.get('chat_start') and any('borrowed reading' in n for n in gnote(pl3)), pl3)
    check('0638: on CUDA it is on by itself', pl4.get('n_ctx', 0) >= pl4.get('chat_start', 0) + 8192 and any('LLAMA_KV_GROW=1' in n for n in gnote(pl4)) and 'starts with room for' in t4, pl4)
    check('0640: and on Vulkan', pl6.get('n_ctx', 0) >= pl6.get('chat_start', 0) + 8192 and any('LLAMA_KV_GROW=1' in n for n in gnote(pl6)) and 'starts with room for' in t6, pl6)
    check('0638: LLAMA_GUPPI_GROW=0 keeps the fixed plan there', pl5.get('n_ctx') == pl5.get('chat_start') == pl4.get('chat_start') and not gnote(pl5), pl5)
    # ---- 0614: with Turbo too, by itself on CUDA and Vulkan (0656), elsewhere with LLAMA_GUPPI_GROW_TURBO=1: the chat starts at the floor and grows about as far as Turbo's own plan ----
    TU = {'LLAMA_GUPPI_TURBO': '1', 'LLAMA_GUPPI_GROW': '1'}
    GT = {**TU, 'LLAMA_GUPPI_GROW_TURBO': '1'}
    DT = {'LLAMA_GUPPI_STATIC_EXPS': '0', 'LLAMA_GUPPI_TEST_RAM_AVAIL_MIB': '60', 'LLAMA_MOE_DRIVE_ALL': '1', 'LLAMA_GUPPI_RAM_FREE_MIB': '0'}
    pt0, st0, ot0, tt0 = grow_run(18341, TU, long=False)
    pt1, st1, ot1, tt1 = grow_run(18342, GT)
    pt2, st2, ot2, tt2 = grow_run(18343, {**GT, **DT})
    pt3, st3, ot3, tt3 = grow_run(18344, {**GT, 'LLAMA_MOE_CACHE_BORROW': '1'}, long=False)
    pt4, st4, ot4, tt4 = grow_run(18345, {**TU, 'LLAMA_MOE_CACHE_BORROW': '1'}, long=False)
    pt5, st5, ot5, tt5 = grow_run(18346, {**GT, **DT, 'LLAMA_GUPPI_TURBO': '0'}, long=False)
    pt6, st6, ot6, tt6 = grow_run(18347, {'LLAMA_GUPPI_TURBO': '1', 'LLAMA_GUPPI_TEST_BACKEND': 'CUDA'}, long=False)
    pt7, st7, ot7, tt7 = grow_run(18348, {'LLAMA_GUPPI_TURBO': '1', 'LLAMA_GUPPI_TEST_BACKEND': 'CUDA', 'LLAMA_GUPPI_GROW_TURBO': '0'}, long=False)
    pt8, st8, ot8, tt8 = grow_run(18349, {'LLAMA_GUPPI_TURBO': '1', 'LLAMA_GUPPI_TEST_BACKEND': 'Vulkan'}, long=False)
    tnote = lambda pl: [n for n in pl.get('notes', []) if 'GROW' in n]
    for name, pl in (('Turbo', pt0), ('grows', pt1), ('grows, drive tier', pt2)): print('  0614:', name, pl.get('chat_start'), 'to', pl.get('n_ctx'), pl.get('chat_memory'), tnote(pl))
    check('0614: off by default but on CUDA and Vulkan, Turbo plans its whole chat', pt0.get('chat_start') == pt0.get('n_ctx') > 4096 and any('already' in n for n in tnote(pt0)) and 'the chat memory starts' not in tt0, pt0)
    check('0614: with the key it starts at the floor, without tiers, and reaches about as far', pt1.get('chat_start') == 4096 and not pt1.get('kv_tiers') and pt1.get('n_ctx', 0)*10 >= pt0.get('n_ctx', 1)*9, (pt0, pt1))
    check('0614: the engine starts there and grows for a longer chat', 'starts with room for 4096 tokens' in tt1 and 'grew from 4096 to' in tt1 and len(ot1[1] or []) == 16, (ot1, tt1[-1500:]))
    check('0614: and with the drive tier, which goes on', 'LLAMA_KV_GROW NOT USED' not in tt2 and 'drive tier on' in tt2 and 'grew from 4096 to' in tt2 and len(ot2[1] or []) == 16, (pt2, ot2, tt2[-1500:]))
    check('0614: with borrowed reading the plan is as without the key', pt3.get('n_ctx') == pt4.get('n_ctx') == pt3.get('chat_start') and pt3.get('chat_memory') == pt4.get('chat_memory'), (pt3, pt4))
    check('0614, 0656: on CUDA and Vulkan it is on by itself, LLAMA_GUPPI_GROW_TURBO=0 keeps the whole plan', pt6.get('chat_start') == 4096 < pt6.get('n_ctx', 0) and pt7.get('chat_start') == pt7.get('n_ctx') > 4096 and pt8.get('chat_start') == 4096 < pt8.get('n_ctx', 0), (pt6, pt7, pt8))
    check('0614: without Turbo the key does nothing beside the drive tier', pt5.get('n_ctx') == pt5.get('chat_start') and any("don't all sit in RAM" in n for n in tnote(pt5)), pt5)
    if small_at:
        p, log = serve(18304, {**G, 'LLAMA_GUPPI_TEST_CARD_KIB': str(int(small_at[0]))}, ['-np', '1'])
        props = get(18304, '/props')
        (n_tok, _, _), _ = ask(18304, 16)
        stop(p)
        check('tight card: the server runs that size and answers', props.get('default_generation_settings', {}).get('n_ctx') == small_at[1].get('n_ctx') and n_tok == 16)
    if rings_at:
        p, log = serve(18305, {**G, 'LLAMA_GUPPI_TEST_CARD_KIB': str(int(rings_at[0])), 'LLAMA_GUPPI_TURBO': '1'}, ['-np', '1'])
        (n_tok, _, _), _ = ask(18305, 16)
        stop(p)
        check('Turbo with rings: answers', n_tok == 16)
    mid_rows = [r for r in seen if 16384 <= r[2] < NATIVE // 2]
    check('Turbo, tight card: a deeper body holds more chat than plain q8_0', mid_rows and all(r[4] > r[2] for r in mid_rows), mid_rows)

    pl, _ = plan_at(rings_at[0] if rings_at else 100000, {'LLAMA_GUPPI_TURBO': '1'}, ('-np', '2'))
    check('Turbo with two chats: no rings (Progressive Memory needs one chat)', not pl.get('kv_tiers'), pl)

    p, log = serve(18308, {**G, 'LLAMA_GUPPI_TEST_CARD_KIB': '16000000', 'LLAMA_GUPPI_YARN': '1'}, ['-np', '1'])
    pl = plan_of(18308).get('plan') or {}
    props = get(18308, '/props')
    stop(p)
    check('YaRN asked, plenty of room: 4x native', pl.get('n_ctx') == 4*NATIVE and pl.get('yarn') == 4, pl)
    check('YaRN: slots get the stretched size', props.get('default_generation_settings', {}).get('n_ctx') == 4*NATIVE, props.get('default_generation_settings', {}).get('n_ctx'))
    pl, _ = plan_at((f16_mib + 64) * 1024 * 1.2, {'LLAMA_GUPPI_YARN': '1'})
    check('YaRN asked, room only for native: no stretch', pl.get('yarn') == 1 and pl.get('n_ctx') == NATIVE, pl)

    p, log = serve(18309, {**G}, ['-np', '1'], card=False)
    pl = plan_of(18309).get('plan') or {}
    stop(p)
    check('no card: plans in RAM, reading step 512', pl.get('n_ubatch') == 512 and pl.get('n_ctx', 0) >= 4096, pl)

    # ---- warm pins live (0286) ----
    rank = os.path.join(WORK, 'rank.txt')
    with open(rank, 'w', newline='\n') as f: f.write('bob-moe-ranking 2 0 test\n0 0 1\n')
    p, log = serve(18310, {'LLAMA_EXPERT_WARM_MIB': '1', 'LLAMA_EXPERT_WARM_RANKING': rank}, ['-np', '1', '-ot', 'exps=CPU', '-c', '4096'])
    stop(p)
    m = re.search(r'this brain ([0-9a-f]{16})', text(log))
    fp = m.group(1) if m else '0'
    rng = np.random.default_rng(7)
    with open(rank, 'w', newline='\n') as f:
        f.write(f'bob-moe-ranking 2 {fp} test\n' + ''.join(f'{l} {e} {int(c)}\n' for l in range(L) for e, c in enumerate(rng.integers(1, 1000, E))))
    expert_mib = 3 * 128 * 64 * 4 / 1048576.0
    p, log = serve(18311, {'LLAMA_EXPERT_WARM_RANKING': rank, 'LLAMA_EXPERT_WARM_HEADROOM_MIB': '0'}, ['-np', '1', '-ot', 'exps=CPU', '-c', '4096'])
    a = post(18311, '/context', {'trim_ram': {'pin': 1}}).get('trim_ram', {})
    b = post(18311, '/context', {'trim_ram': {'unpin': 1}}).get('trim_ram', {})
    c = post(18311, '/context', {'trim_ram': {'pin': 1}}).get('trim_ram', {})
    bad = post(18311, '/context', {'trim_ram': {'pin': -3}})
    stop(p)
    n1 = int(1 / expert_mib)
    check('pin 1 MiB: the busiest experts that fit 1 MiB (%d)' % n1, a.get('experts') == n1 and a.get('pinned') == n1, a)
    check('unpin 1 MiB: every one given back', b.get('pinned') == 0 and b.get('changed_mib', 0) <= 0, b)
    check('pin again: the same count comes back', c.get('pinned') == n1, c)
    check('a bad pin size is refused', 'http_error' in bad, bad)

    # ---- RAM watch (LLAMA_GUPPI_RAM=1) ----
    ramf = os.path.join(WORK, 'ram.txt'); open(ramf, 'w').write('100000\n')
    env = {**G, 'LLAMA_GUPPI_TEST_CARD_KIB': str(int(home_at[0])) if home_at else '40000', 'LLAMA_GUPPI_RAM': '1', 'LLAMA_GUPPI_TICK_MS': '200',
           'LLAMA_GUPPI_TEST_RAM_FREE': ramf, 'LLAMA_MOE_CACHE_RANKING': rank, 'LLAMA_EXPERT_WARM_HEADROOM_MIB': '0'}
    p, log = serve(18312, env, ['-np', '1'])
    time.sleep(1.5)
    s0 = plan_of(18312).get('live', {})
    open(ramf, 'w').write('1000\n'); time.sleep(1.5)
    s1 = plan_of(18312).get('live', {})
    open(ramf, 'w').write('100000\n'); time.sleep(2.5)
    s2 = plan_of(18312).get('live', {})
    stop(p)
    check('RAM watch: pins the busy experts at load (%s)' % s0.get('warm_pinned'), s0.get('warm_pinned', 0) > 0, s0)
    check('RAM watch: under the free line, every pin given back', s1.get('warm_pinned') == 0, s1)
    check('RAM watch: plenty free again, pins again', s2.get('warm_pinned', 0) > 0, s2)

    # ---- 0386: the drive tier's RAM cache gives RAM back under the free line and takes it again later ----
    rcf = os.path.join(WORK, 'ram-rc.txt'); open(rcf, 'w').write('100000\n')
    env = {**G, 'LLAMA_GUPPI_TEST_CARD_KIB': str(int(home_at[0])) if home_at else '40000', 'LLAMA_GUPPI_TICK_MS': '200',
           'LLAMA_GUPPI_TEST_RAM_FREE': rcf, 'LLAMA_GUPPI_PINNED': '0', 'LLAMA_MOE_DRIVE': '1', 'LLAMA_MOE_DRIVE_ALL': '1',
           'LLAMA_MOE_RAM_CACHE_MIB': '64', 'LLAMA_MOE_RAM_CACHE_CHUNK_MIB': '8', 'LLAMA_MOE_RAM_CACHE_KEEP_MIB': '0',
           'LLAMA_GUPPI_RAM_CACHE_HOLD_MS': '600', 'LLAMA_GUPPI_RAM_CACHE_STEP_MIB': '16',
           'LLAMA_MOE_RAM_CACHE_FREE_MIB': '0'}  # 0393's engine-side give-back reads real free RAM: off here, its own rows below
    p, log = serve(18396, env, ['-np', '1'])
    time.sleep(1.0)
    w0, _ = ask(18396, 24)
    r0 = plan_of(18396).get('live', {})
    open(rcf, 'w').write('1000\n'); time.sleep(1.5)
    r1 = plan_of(18396).get('live', {})
    w1, _ = ask(18396, 24)
    open(rcf, 'w').write('100000\n'); time.sleep(4.0)
    r2 = plan_of(18396).get('live', {})
    w2, _ = ask(18396, 24)
    stop(p)
    t = text(log)
    check('0386: the RAM cache follows free RAM (on by default with it)', r0.get('ram_cache_live') is True and r0.get('ram_cache_mib', 0) > 0, r0)
    check('0386: under the free line it gives RAM back (%s -> %s MiB)' % (r0.get('ram_cache_mib'), r1.get('ram_cache_mib')),
          0 <= r1.get('ram_cache_mib', -1) < r0.get('ram_cache_mib', 0) and 'gave RAM back to the system' in t, r1)
    check('0386: room again for a while: it takes RAM again, up to the size it was made with (%s MiB)' % r2.get('ram_cache_mib'),
          r2.get('ram_cache_mib', 0) > r1.get('ram_cache_mib', 0) and r2.get('ram_cache_mib', 0) <= r0.get('ram_cache_max_mib', 0) and 'took RAM again' in t, r2)
    check('0386: same words before, while small and after', w0[1] == w1[1] == w2[1] and w0[0] == 24, (w0[0], w1[0], w2[0]))
    p, log = serve(18396, {**env, 'LLAMA_GUPPI_RAM_CACHE_LIVE': '0'}, ['-np', '1'])
    time.sleep(0.5)
    open(rcf, 'w').write('1000\n'); time.sleep(1.2)
    r3 = plan_of(18396).get('live', {})
    stop(p)
    check('0386: LLAMA_GUPPI_RAM_CACHE_LIVE=0 leaves it as made', r3.get('ram_cache_live') is False and r3.get('ram_cache_mib') == r0.get('ram_cache_mib'), r3)
    # ---- 0393: GUPPI has the RAM cache give RAM back by itself mid-step too, under the same free line ----
    e93 = {k: v for k, v in env.items() if k != 'LLAMA_MOE_RAM_CACHE_FREE_MIB'}
    p, log = serve(18393, {**e93, 'LLAMA_MOE_RAM_CACHE_FREE_TEST_AVAIL_MIB': '1000', 'LLAMA_GUPPI_RAM_CACHE_HOLD_MS': '600000'}, ['-np', '1'])
    time.sleep(0.5)
    w3, _ = ask(18393, 24)
    r4 = plan_of(18393).get('live', {})
    stop(p)
    t = text(log)
    check('0393: GUPPI sets LLAMA_MOE_RAM_CACHE_FREE_MIB to its free line', 'LLAMA_MOE_RAM_CACHE_FREE_MIB=3072' in t and
          'gives RAM back mid-step when free RAM falls under 2816 MiB' in t, t[-600:])
    check('0393: under the line the engine gives RAM back mid-step, GUPPI holds off taking it again, same words (%s MiB)' % r4.get('ram_cache_mib'),
          'gave RAM back to the system mid-step' in t and r4.get('ram_cache_mib', -1) == 0 and w3[1] == w0[1], (r4, w3[0]))
    p, log = serve(18393, {**e93, 'LLAMA_GUPPI_RAM_CACHE_LIVE': '0'}, ['-np', '1'])
    time.sleep(0.3)
    stop(p)
    check('0393: LLAMA_GUPPI_RAM_CACHE_LIVE=0 leaves the engine side off too', 'LLAMA_MOE_RAM_CACHE_FREE_MIB=' not in text(log), '')

    # ---- 0387: any brain read through the map: under the free line its mapped expert pages go back, mid-reply too ----
    trf = os.path.join(WORK, 'ram-trim.txt'); open(trf, 'w').write('100000\n')
    env = {**G, 'LLAMA_GUPPI_TEST_CARD_KIB': str(int(home_at[0])) if home_at else '40000', 'LLAMA_GUPPI_TICK_MS': '200',
           'LLAMA_GUPPI_TEST_RAM_FREE': trf, 'LLAMA_GUPPI_PINNED': '0', 'LLAMA_GUPPI_RAM_TRIM_EVERY_MS': '500'}
    p, log = serve(18397, env, ['-np', '1'])
    time.sleep(0.8)
    w0, _ = ask(18397, 24)
    t0 = plan_of(18397).get('live', {})
    open(trf, 'w').write('1000\n'); time.sleep(1.5)
    w1, _ = ask(18397, 24)
    t1 = plan_of(18397).get('live', {})
    stop(p)
    t = text(log)
    check('0387: on by default; under the free line the mapped expert pages go back, same words',
          t0.get('ram_trim_live') is True and 'dropped' in t and 'mapped expert tables' in t and w0[1] == w1[1] and w1[0] == 24, (t0.get('ram_trim_live'), t1.get('last')))
    open(trf, 'w').write('100000\n')
    p, log = serve(18397, {**env, 'LLAMA_GUPPI_RAM_TRIM': '0'}, ['-np', '1'])
    time.sleep(0.5)
    open(trf, 'w').write('1000\n'); time.sleep(1.2)
    t2 = plan_of(18397).get('live', {})
    stop(p)
    check('0387: LLAMA_GUPPI_RAM_TRIM=0 drops nothing', t2.get('ram_trim_live') is False and 'mapped expert tables from the working set' not in text(log), t2)

    # ---- 0423: pinned expert tables (-lm none, in pieces) move onto the file's map under the free line and come home ----
    open(trf, 'w').write('100000\n')
    penv = {**env, 'LLAMA_PINNED_PIECES': '1', 'LLAMA_GUPPI_RAM_CACHE_HOLD_MS': '600', 'LLAMA_GUPPI_RAM_CACHE_GROW_GAP_MIB': '1000'}
    p, log = serve(18398, penv, ['-np', '1', '-lm', 'none'])
    time.sleep(0.8)
    w0, _ = ask(18398, 24)
    l0 = plan_of(18398).get('live', {})
    open(trf, 'w').write('1000\n'); time.sleep(1.0)
    w1, _ = ask(18398, 24)
    t_moved = text(log)
    open(trf, 'w').write('100000\n')
    for _ in range(60):
        time.sleep(0.5)
        if '"pin_mapped_tables":0' in text(log): break
    w2, _ = ask(18398, 24)
    stop(p)
    t = text(log)
    check('0423: pin_live on with LLAMA_PINNED_PIECES=1', l0.get('pin_live') is True, l0)
    check('0423: under the free line the pinned tables move onto the file map, same words',
          'moved onto the brain\'s file map' in t_moved and w0[1] == w1[1] and w1[0] == 24, (w0, w1, t_moved[-1500:]))
    check('0423/0497: with room again they come home, all in one copy when the room allows, same words',
          t.count('home again in their own RAM') == 1 and '"pin_mapped_tables":0' in t and w2[1] == w0[1] and '(0 tables through the map)' in t, (t.count('home again in their own RAM'), w2[1] == w0[1]))
    # 0501: the read-back's buffers take the room the come-home rule waited for (pin3c on npc): they still go in place
    open(trf, 'w').write('100000\n')
    p, log = serve(18398, {**penv, 'LLAMA_PIN_TEST_READ_MS': '1500'}, ['-np', '1', '-lm', 'none'])
    time.sleep(0.8)
    w0, _ = ask(18398, 24)
    open(trf, 'w').write('1000\n'); time.sleep(1.0)
    open(trf, 'w').write('100000\n')
    for _ in range(100):
        time.sleep(0.05)
        if 'are read back from the brain' in text(log): break
    open(trf, 'w').write('3572\n') # over the free line (3072), under it + the gap (1000): no come-home by room
    for _ in range(40):
        time.sleep(0.25)
        if 'home again in their own RAM' in text(log): break
    w2, _ = ask(18398, 24)
    stop(p)
    t = text(log)
    check('0501: tables read back go in place without more room, same words',
          'are read back from the brain' in t and 'home again in their own RAM' in t and 'read back: they go in place' in t and w2[1] == w0[1], (t.count('home again'), t[-1500:]))
    # a file whose expert tables sit 32 but not 64 bytes aligned, as real GGUF files can (npc pin1, Dec 24)
    odd = os.path.join(WORK, 'moe8-odd.gguf')
    if not os.path.exists(odd):
        for pad in range(0, 64, 4):
            make_moe(odd, pad=pad)
            if {t.data_offset % 64 for t in gguf.GGUFReader(odd).tensors if '_exps' in t.name} == {32}: break
    open(trf, 'w').write('100000\n')
    p, log = serve(18398, penv, ['-np', '1', '-lm', 'none'], model=odd)
    time.sleep(0.8)
    o0, _ = ask(18398, 24)
    open(trf, 'w').write('1000\n'); time.sleep(1.0)
    o1, _ = ask(18398, 24)
    open(trf, 'w').write('100000\n')
    for _ in range(60):
        time.sleep(0.5)
        if '"pin_mapped_tables":0' in text(log): break
    stop(p)
    t = text(log)
    check('0423: tables 32-byte aligned in the file (not 64) move too and come home, same words',
          {x.data_offset % 64 for x in gguf.GGUFReader(odd).tensors if '_exps' in x.name} == {32}
          and 'moved onto the brain\'s file map' in t and '"pin_mapped_tables":0' in t and o0[1] == o1[1],
          (t.count('moved onto'), [l for l in t.splitlines() if 'pin_why' in l][-1:]))
    open(trf, 'w').write('100000\n')
    p, log = serve(18398, {**penv, 'LLAMA_GUPPI_PIN_LIVE': '0'}, ['-np', '1', '-lm', 'none'])
    time.sleep(0.5)
    open(trf, 'w').write('1000\n'); time.sleep(1.0)
    l3 = plan_of(18398).get('live', {})
    stop(p)
    check('0423: LLAMA_GUPPI_PIN_LIVE=0 moves nothing', l3.get('pin_live') is False and 'moved onto the brain\'s file map' not in text(log), l3)
    open(trf, 'w').write('100000\n')
    # 0622/0623: tight RAM at plan time: the word table reads from the file's map (npc nmem1: Nano ran at ~1 GB free)
    eenv = {k: v for k, v in penv.items() if k != 'LLAMA_PINNED_PIECES'}
    mapped = lambda lg: "the word table (" in text(lg) and "reads from the file's map" in text(lg)
    p, log = serve(18398, eenv, ['-np', '1', '-lm', 'none'])
    time.sleep(0.5)
    e0, _ = ask(18398, 24)
    stop(p)
    check('0623: plenty of RAM: the word table stays in RAM', not mapped(log), text(log)[-800:])
    p, log = serve(18398, {**eenv, 'LLAMA_GUPPI_TEST_RAM_AVAIL_MIB': '3500', 'LLAMA_GUPPI_EMBD_MAP': '1'}, ['-np', '1', '-lm', 'none'])
    time.sleep(0.5)
    e1, _ = ask(18398, 24)
    stop(p)
    check('0622/0623: RAM tight: the word table reads from the file map, same words',
          'RAM is tight' in text(log) and mapped(log) and e1[1] == e0[1] and e1[0] == 24, (e0, e1, text(log)[-1500:]))
    p, log = serve(18398, {**eenv, 'LLAMA_GUPPI_TEST_RAM_AVAIL_MIB': '3500', 'LLAMA_GUPPI_EMBD_MAP': '1', 'LLAMA_PINNED_PIECES': '1'}, ['-np', '1', '-lm', 'none'])
    time.sleep(0.5)
    e2, _ = ask(18398, 24)
    open(trf, 'w').write('1000\n'); time.sleep(1.0)
    e3, _ = ask(18398, 24)
    open(trf, 'w').write('100000\n')
    stop(p)
    check('0622 with 0423 pieces: the word table on the map, the expert tables still move, same words',
          mapped(log) and 'moved onto the brain\'s file map' in text(log) and e2[1] == e0[1] and e3[1] == e0[1], (e2, e3))
    p, log = serve(18398, {**eenv, 'LLAMA_GUPPI_TEST_RAM_AVAIL_MIB': '3500'}, ['-np', '1', '-lm', 'none'])
    time.sleep(0.5)
    stop(p)
    check('0623: off by default: RAM tight, the word table stays in RAM', not mapped(log) and 'RAM is tight' not in text(log), '')

    # ---- spill into shared RAM: the expert cache leaves more room and the context is made again ----
    spillf = os.path.join(WORK, 'spill.txt'); open(spillf, 'w').write('0\n')
    # 0335: a real spill comes with a full card (800 MiB free: over the 512 kept, under the 1024 that rules a spill out)
    fullf = os.path.join(WORK, 'full.txt'); open(fullf, 'w').write('800\n')
    p, log = serve(18316, {**G, 'LLAMA_GUPPI_TEST_CARD_KIB': str(int(home_at[0])) if home_at else '40000', 'LLAMA_GUPPI_TICK_MS': '150',
                           'LLAMA_GUPPI_TEST_SPILL': spillf, 'LLAMA_GUPPI_TEST_FREE': fullf}, ['-np', '1'])
    time.sleep(0.6)
    open(spillf, 'w').write('600\n'); time.sleep(1.5)
    st = plan_of(18316).get('live', {}).get('last') or {}
    (n_tok, _, _), _ = ask(18316, 16)
    stop(p)
    check('spill 600 MiB: the cache leaves that much more free, context made again, still answers',
          st.get('spill_mib') == 600 and st.get('remade') is True and st.get('spare_mib', 0) >= 600 and n_tok == 16, st)
    check('spill: fixed at most twice', len(re.findall('spilled 600 MiB', text(log))) == 2, len(re.findall('spilled 600 MiB', text(log))))

    # ---- 0335: the card short of the free memory it keeps (no spill yet): the same fix ----
    freef = os.path.join(WORK, 'free.txt'); open(freef, 'w').write('4000\n')
    p, log = serve(18317, {**G, 'LLAMA_GUPPI_TEST_CARD_KIB': str(int(home_at[0])) if home_at else '40000', 'LLAMA_GUPPI_TICK_MS': '150',
                           'LLAMA_GUPPI_TEST_FREE': freef}, ['-np', '1'])
    time.sleep(0.6)
    st0 = plan_of(18317).get('live', {}).get('last') or {}
    open(freef, 'w').write('112\n'); time.sleep(1.5)
    st = plan_of(18317).get('live', {}).get('last') or {}
    (n_tok, _, _), _ = ask(18317, 16)
    stop(p)
    check('free 4000 MiB: nothing done (0335)', not st0.get('short_mib'), st0)
    check('free 112 MiB of 512 kept: the cache leaves 400 MiB more, context made again, still answers (0335)',
          st.get('short_mib') == 400 and st.get('remade') is True and st.get('spare_mib', 0) >= 400 + 512 and n_tok == 16, st)
    check('short of free: fixed at most twice (0335)', len(re.findall('400 MiB short', text(log))) == 2, len(re.findall('400 MiB short', text(log))))
    p, log = serve(18318, {**G, 'LLAMA_GUPPI_TEST_CARD_KIB': str(int(home_at[0])) if home_at else '40000', 'LLAMA_GUPPI_TICK_MS': '150',
                           'LLAMA_GUPPI_TEST_FREE': freef, 'LLAMA_GUPPI_FREE_FIX': '0'}, ['-np', '1'])
    time.sleep(2.0)
    stop(p)
    check('LLAMA_GUPPI_FREE_FIX=0: short of free does nothing (0335)', 'MiB short' not in text(log), '')

    # ---- 0335: Vulkan settles at load, after its whole-step warm-up; a card with room didn't spill ----
    open(freef, 'w').write('200\n')
    p, log = serve(18319, {**G, 'LLAMA_GUPPI_TEST_CARD_KIB': str(int(home_at[0])) if home_at else '40000', 'LLAMA_GUPPI_TICK_MS': '100000',
                           'LLAMA_GUPPI_TEST_FREE': freef, 'LLAMA_GUPPI_TEST_BACKEND': 'Vulkan', 'LLAMA_GUPPI_MARGIN_MIB': ''}, ['-np', '1'])
    (n_tok, _, _), _ = ask(18319, 16)
    stop(p)
    t = text(log)
    check('Vulkan: free 200 MiB after the whole-step warm-up, settled at load (twice at most), still answers (0335)',
          len(re.findall('after the whole-step warm-up the card has 200 MiB free \\(wants 1024\\)', t)) == 2 and n_tok == 16,
          re.findall('after the whole-step warm-up[^\n]*', t))
    open(freef, 'w').write('4000\n'); open(spillf, 'w').write('600\n')
    p, log = serve(18320, {**G, 'LLAMA_GUPPI_TEST_CARD_KIB': str(int(home_at[0])) if home_at else '40000', 'LLAMA_GUPPI_TICK_MS': '150',
                           'LLAMA_GUPPI_TEST_FREE': freef, 'LLAMA_GUPPI_TEST_SPILL': spillf}, ['-np', '1'])
    time.sleep(1.5)
    stop(p)
    check('shared use of 600 MiB with 4000 MiB of the card free is not a spill (0335)', 'spilled 600' not in text(log), '')

    # ---- 0572: working memory that landed in RAM though the card has room: the context is made again, the cache keeps its size ----
    awayf = os.path.join(WORK, 'away.txt'); open(awayf, 'w').write('0\n')
    open(spillf, 'w').write('0\n')
    p, log = serve(18390, {**G, 'LLAMA_GUPPI_TEST_CARD_KIB': str(int(home_at[0])) if home_at else '40000', 'LLAMA_GUPPI_TICK_MS': '150',
                           'LLAMA_GUPPI_TEST_FREE': freef, 'LLAMA_GUPPI_TEST_SPILL': spillf, 'LLAMA_GUPPI_TEST_AWAY': awayf}, ['-np', '1'])
    time.sleep(0.8)
    st0 = plan_of(18390).get('live', {}).get('last') or {}
    open(awayf, 'w').write('835\n'); time.sleep(1.5)
    st = plan_of(18390).get('live', {}).get('last') or {}
    (n_tok, _, _), _ = ask(18390, 16)
    stop(p)
    check('0572: nothing away, nothing done', not st0.get('away_mib'), st0)
    check('0572: 835 MiB away with 4000 MiB of the card free: context made again (twice at most), no more kept free, still answers',
          st.get('away_mib') == 835 and st.get('remade') is True and 'spare_mib' not in st and n_tok == 16 and
          len(re.findall("835 MiB meant for the card sat in the PC's RAM", text(log))) == 2, st)

    # ---- 0392: once the Vulkan driver's share of the card is in, the spare held for it goes back to the expert cache ----
    drvf = os.path.join(WORK, 'driver.txt'); open(drvf, 'w').write('0\n')
    open(freef, 'w').write('6000\n')
    denv = {**G, 'LLAMA_GUPPI_TEST_CARD_KIB': str(int(home_at[0])) if home_at else '40000', 'LLAMA_GUPPI_TICK_MS': '150',
            'LLAMA_GUPPI_MARGIN_MIB': '3000', 'LLAMA_GUPPI_TEST_FREE': freef, 'LLAMA_GUPPI_TEST_DRIVER': drvf}
    p, log = serve(18321, denv, ['-np', '1'])
    time.sleep(0.8)
    st0 = plan_of(18321).get('live', {}).get('last') or {}
    open(drvf, 'w').write('2400\n'); time.sleep(1.5)
    st = plan_of(18321).get('live', {}).get('last') or {}
    (n_tok, _, _), _ = ask(18321, 16)
    stop(p)
    t = text(log)
    check('0392: no driver share yet, nothing given back', not st0.get('driver_mib'), st0)
    check('0392: driver share 2400 MiB in, the card roomy: the spare goes back to the expert cache, context made again, still answers',
          st.get('driver_mib') == 2400 and st.get('driver_give_mib', 0) >= 512 and st.get('remade') is True and n_tok == 16 and
          len(re.findall('the driver holds 2400 MiB of the card', t)) == 1, st)
    open(drvf, 'w').write('2400\n')
    p, log = serve(18322, {**denv, 'LLAMA_GUPPI_VK_DRIVER_GIVE': '0'}, ['-np', '1'])
    time.sleep(1.5)
    stop(p)
    check('0392: LLAMA_GUPPI_VK_DRIVER_GIVE=0 gives nothing back', 'the driver holds' not in text(log), '')
    open(freef, 'w').write('2000\n')
    p, log = serve(18323, denv, ['-np', '1'])
    time.sleep(1.5)
    stop(p)
    check('0392: a card without room past what it keeps gives nothing back', 'the driver holds' not in text(log), '')

    # ---- game (LLAMA_GUPPI_GAME=1) ----
    cardf = os.path.join(WORK, 'card.txt'); open(cardf, 'w').write('8000\n')
    env = {**G, 'LLAMA_GUPPI_TEST_CARD_KIB': '4000000', 'LLAMA_GUPPI_GAME': '1', 'LLAMA_GUPPI_TICK_MS': '150',
           'LLAMA_GUPPI_TEST_CARD_FREE': cardf, 'LLAMA_GUPPI_GAME_MIB': '1024', 'LLAMA_GUPPI_GAME_CLEAR_MS': '600'}
    N = 2500
    # reference: the same plan, never moved
    p, log = serve(18313, {**env, 'LLAMA_GUPPI_GAME': '0'}, ['-np', '1'])
    ref_long, _ = ask(18313, N)
    stop(p)
    def game_run(port, mode):
        open(cardf, 'w').write('8000\n')
        p, log = serve(port, {**env, 'LLAMA_GUPPI_GAME': mode}, ['-np', '1'])
        time.sleep(0.6)
        out = {}
        th = threading.Thread(target=lambda: out.update(r=ask(port, N)))
        th.start()
        time.sleep(0.5)
        open(cardf, 'w').write('5000\n')  # a game takes 3000 MiB
        for _ in range(100):
            if plan_of(port).get('live', {}).get('in_game'): break
            time.sleep(0.1)
        in_game = plan_of(port).get('live', {})
        time.sleep(1.5)
        waiting = th.is_alive()
        if mode == '1':
            late = {}
            tl = threading.Thread(target=lambda: late.update(r=ask(port, 16)))
            tl.start(); time.sleep(0.8)
            late_waiting = tl.is_alive()
        open(cardf, 'w').write('8000\n')  # the game ends
        th.join(timeout=600)
        if mode == '1':
            tl.join(timeout=120)
        got, res = out.get('r', ((0, None, None), {}))
        t = text(log)
        name = 'pause' if mode == '1' else 'cpu'
        check(f'game ({name}): the card falling 3000 MiB moves the brain off it', in_game.get('in_game') is True and 'off the card for a game' in t, in_game)
        if mode == '1':
            m = re.search(r'off the card for a game .*? (\d+) paused', t)
            check('game (pause): the reply mid-way is paused (%s) and waits while the game runs' % (m.group(1) if m else '?'), m is not None and m.group(1) == '1' and waiting)
            check('game (pause): a new request waits too, and is answered after', late_waiting and late.get('r', ((0,),))[0][0] == 16)
        else:
            m = re.search(r'off the card for a game .*?(\d+) working repl', t)
            check('game (cpu): moved mid-reply, the reply kept going (%s)' % (m.group(1) if m else '?'), m is not None and m.group(1) == '1')
        check(f'game ({name}): the reply has all {N} words', got[0] == N, got[0])
        check(f'game ({name}): the same words as a reply that never moved', got[1:] == ref_long[1:], res.get('error'))
        for _ in range(100):
            if not plan_of(port).get('live', {}).get('in_game'): break
            time.sleep(0.1)
        back = plan_of(port).get('live', {})
        check(f'game ({name}) over: back on the card after the clear spell', back.get('in_game') is False and 'back on the card' in text(log), back)
        return p
    p = game_run(18317, 'cpu')
    stop(p)
    p = game_run(18314, '1')
    tok_after, _ = ask(18314, N)
    check('back on the card: the same words again', tok_after[1:] == ref_long[1:])
    r1 = post(18314, '/context', {'guppi_game': True}).get('live', {})
    r2 = post(18314, '/context', {'guppi_game': False}).get('live', {})
    r3 = post(18314, '/context', {'guppi_game': 'auto'}).get('live', {})
    bad = post(18314, '/context', {'guppi_game': 3})
    stop(p)
    check('asked: game true moves off, false moves back, auto hands back to GUPPI', r1.get('in_game') is True and r2.get('in_game') is False and r3.get('manual_game') == -1, (r1, r2, r3))
    check('asked: a bad value is refused', 'http_error' in bad, bad)
    p, log = serve(18315, {**G, 'LLAMA_GUPPI_TEST_CARD_KIB': '4000000'}, ['-np', '1'])
    bad = post(18315, '/context', {'guppi_game': True})
    stop(p)
    check('guppi_game without LLAMA_GUPPI_GAME=1 is refused', 'http_error' in bad, bad)

    # ---- the guesser counts (Dec 6: a 27B with its guesser at 256K was sized without it and spilled to 2.2 tok/s) ----
    K = (f16_mib + 64) * 1024 * 1.2
    pl0, _ = plan_at(K)
    pl1, t1 = plan_at(K, extra=('-np', '1', '-md', brain, '--spec-draft-n-max', '4'))
    deeper = pl1.get('n_ctx', NATIVE) < pl0.get('n_ctx', 0) or pl1.get('cache_type') != pl0.get('cache_type') or \
             (pl1.get('experts_in_ram') and not pl0.get('experts_in_ram'))
    check('guesser: a draft brain is measured and counted', pl1.get('guesser') is True and pl1.get('guesser_mib', 0) > 0, pl1)
    check('guesser: the plan makes room for it (smaller or deeper than without it)', deeper, (pl0, pl1))
    check('guesser: what loads fits the card (no over-the-card warning)', 'buffers but has only' not in t1, t1[-1500:])
    check('guesser: its chat memory follows the pick', 'guesser chat memory' in t1 or pl1.get('cache_type') == 'f16', pl1.get('notes'))

    # ---- 0340: hand-set overrides that place no expert leave the experts to GUPPI (Lightsmith, Dec 18: -ot per_layer_token_embd=CPU
    # squeezed a 35B to 4,096 x 2 chat on 16 GB and ran at 3.5 tok/s) ----
    if home_at:
        plo, _ = plan_at(home_at[0], {}, ('-np', '1', '-ot', 'token_embd=CPU'))
        check('a hand-set -ot that places no expert: GUPPI still sends the experts home, behind it',
              plo.get('experts_in_ram') and any('place no expert' in n for n in plo.get('notes', []))
              and not any('moves layers off' in n for n in plo.get('notes', [])) and plo.get('n_ctx', 0) >= home_at[1].get('n_ctx', 0), plo)
        plk, _ = plan_at(home_at[0], {'LLAMA_GUPPI_OT_EXPERTS': '0'}, ('-np', '1', '-ot', 'token_embd=CPU'))
        check('LLAMA_GUPPI_OT_EXPERTS=0: hand-set overrides are kept alone, the old way',
              not plk.get('experts_in_ram') and any('GUPPI kept them' in n for n in plk.get('notes', [])), plk.get('notes'))
        ple, _ = plan_at(home_at[0], {}, ('-np', '1', '-ot', r'blk\.[0-3]\.ffn_(up|down|gate)_exps=CPU'))
        check('a hand-set -ot that places experts (like --n-cpu-moe): GUPPI keeps hands off',
              not ple.get('experts_in_ram') and any('GUPPI kept them' in n for n in ple.get('notes', [])), ple.get('notes'))
        p, log = serve(18346, {**G, 'LLAMA_GUPPI_TEST_CARD_KIB': str(int(home_at[0]))}, ['-np', '1', '-ot', 'token_embd=CPU'])
        wo, _ = ask(18346)
        stop(p)
        check('the -ot plan loads and writes every word', wo[0] == 64, text(log)[-1500:])
    # ---- 0341: experts that free RAM can't hold stay on the card, whole layers from the last down (Lightsmith, Dec 18) ----
    if home_at:
        ram_env = {'LLAMA_GUPPI_TEST_RAM_AVAIL_MIB': '6', 'LLAMA_GUPPI_RAM_FREE_MIB': '0'}
        plr, _ = plan_at(home_at[0], ram_env)
        kept = [n for n in plr.get('notes', []) if 'layer(s)' in n and 'stay on the card' in n]
        check('RAM short of the experts: whole layers of experts stay on the card until the rest fits RAM',
              plr.get('experts_in_ram') and kept and not any("don't fit free RAM" in n for n in plr.get('notes', [])), plr.get('notes'))
        # 0381: short by more than half the card: no layers kept (the drive tier reads the rest), the old way with LLAMA_GUPPI_STATIC_EXPS_DRIVE=1
        far = {**ram_env, 'LLAMA_GUPPI_RAM_FREE_MIB': '100000'}
        plf, _ = plan_at(home_at[0], far)
        plf1, _ = plan_at(home_at[0], {**far, 'LLAMA_GUPPI_STATIC_EXPS_DRIVE': '1'})
        kept_any = lambda pl: any('layer(s)' in n and 'stay on the card' in n for n in pl.get('notes', []))
        check('0381: RAM short by more than half the card: no expert layers kept, the drive tier on; kept with LLAMA_GUPPI_STATIC_EXPS_DRIVE=1',
              not kept_any(plf) and any('no expert layers kept on the card' in n for n in plf.get('notes', [])) and
              any('LLAMA_MOE_DRIVE=1' in n for n in plf.get('notes', [])) and kept_any(plf1), (plf.get('notes'), plf1.get('notes')))
        plr0, t0 = plan_at(home_at[0], {**ram_env, 'LLAMA_GUPPI_STATIC_EXPS': '0'})
        check('LLAMA_GUPPI_STATIC_EXPS=0: every expert in RAM, the old way',
              not any('layer(s)' in n for n in plr0.get('notes', [])) and "don't fit free RAM" in t0, plr0.get('notes'))
        # 0350: a brain bigger than RAM plus card turns the drive tier on, only with LLAMA_GUPPI_DRIVE=1
        # 0363: on by default since npc run 1 (the memory map filled a 32 GB desktop's RAM); LLAMA_GUPPI_DRIVE=0 turns it off
        pld0, _ = plan_at(home_at[0], {**ram_env, 'LLAMA_GUPPI_STATIC_EXPS': '0', 'LLAMA_GUPPI_DRIVE': '0'})
        pld1, _ = plan_at(home_at[0], {**ram_env, 'LLAMA_GUPPI_STATIC_EXPS': '0'})
        check('0350/0363: experts short of RAM: drive tier on by default, off with LLAMA_GUPPI_DRIVE=0',
              not any('LLAMA_MOE_DRIVE=1' in n for n in pld0.get('notes', [])) and
              any('LLAMA_MOE_DRIVE=1' in n for n in pld1.get('notes', [])), (pld0.get('notes'), pld1.get('notes')))
        # 0547: beside the drive tier a hand-set processor share of the misses goes to 0, and the log says so
        sh = {**ram_env, 'LLAMA_GUPPI_STATIC_EXPS': '0'}
        share_off = lambda pl: any(n.startswith('--moe-cache-cpu-share 1.00 -> 0') for n in pl.get('notes', []))
        arg = ('-np', '1', '--moe-cache-cpu-share', '1')
        pls1, tls1 = plan_at(home_at[0], sh, extra=arg)
        pls2, _ = plan_at(home_at[0], {**sh, 'LLAMA_GUPPI_DRIVE': '0'}, extra=arg)
        pls3, _ = plan_at(home_at[0], {**sh, 'LLAMA_GUPPI_DRIVE_CPU_SHARE': '1'}, extra=arg)
        check('0547: the drive tier turns a hand-set --moe-cache-cpu-share off; not without the tier, nor with LLAMA_GUPPI_DRIVE_CPU_SHARE=1',
              share_off(pls1) and not share_off(pls2) and not share_off(pls3), (pls1.get('notes'), pls2.get('notes'), pls3.get('notes')))
        # 0530: the plan's check goes on until the chat fits, not three times at most
        over = lambda pl: sum('the check measure was over' in n for n in pl.get('notes', []))
        plc1, _ = plan_at(home_at[0], {'LLAMA_GUPPI_TEST_CHECK_OVER': '5'})
        plc0, _ = plan_at(home_at[0], {'LLAMA_GUPPI_TEST_CHECK_OVER': '5', 'LLAMA_GUPPI_CHECK_ALL': '0'})
        check('0530: a plan that is over five times is made smaller five times (three with LLAMA_GUPPI_CHECK_ALL=0)',
              over(plc1) == 5 and over(plc0) == 3, (plc1.get('notes'), plc0.get('notes')))
        # 0528: Turbo and LLAMA_GUPPI_FOCUS=1 with the drive tier on: learn which experts matter, stop streaming the rest (0527)
        foc = {**ram_env, 'LLAMA_GUPPI_STATIC_EXPS': '0', 'LLAMA_GUPPI_FOCUS': '1'}
        has = lambda pl: any('LLAMA_MOE_FOCUS=1' in n for n in pl.get('notes', []))
        plo1, _ = plan_at(home_at[0], {**foc, 'LLAMA_GUPPI_TURBO': '1'})
        plo2, _ = plan_at(home_at[0], foc)
        plo3, _ = plan_at(home_at[0], {**foc, 'LLAMA_GUPPI_TURBO': '1', 'LLAMA_GUPPI_DRIVE': '0'})
        plo4, _ = plan_at(home_at[0], {**foc, 'LLAMA_GUPPI_TURBO': '1', 'LLAMA_GUPPI_FOCUS': '0'})
        check('0528: the drive tier with Turbo and LLAMA_GUPPI_FOCUS=1 stops streaming the least important experts; not without any of the three',
              has(plo1) and not has(plo2) and any('nothing without Turbo' in n for n in plo2.get('notes', [])) and not has(plo3) and not has(plo4),
              [x.get('notes') for x in (plo1, plo2, plo3, plo4)])
        # 0532, 0541: on a CUDA or Vulkan card Turbo alone turns it on; elsewhere the key is needed; LLAMA_GUPPI_FOCUS=0 keeps it off
        fod = {k: v for k, v in foc.items() if k != 'LLAMA_GUPPI_FOCUS'}
        cud = {'LLAMA_GUPPI_TEST_BACKEND': 'CUDA'}
        pld5, _ = plan_at(home_at[0], {**fod, **cud, 'LLAMA_GUPPI_TURBO': '1'})
        pld6, _ = plan_at(home_at[0], {**fod, **cud})
        pld7, _ = plan_at(home_at[0], {**fod, 'LLAMA_GUPPI_TURBO': '1'})
        pld8, _ = plan_at(home_at[0], {**foc, **cud, 'LLAMA_GUPPI_TURBO': '1', 'LLAMA_GUPPI_FOCUS': '0'})
        pld9, _ = plan_at(home_at[0], {**fod, 'LLAMA_GUPPI_TEST_BACKEND': 'Vulkan', 'LLAMA_GUPPI_TURBO': '1'})
        check('0532, 0541: Turbo with the drive tier turns it on by itself on CUDA and Vulkan only; never without Turbo, nor with LLAMA_GUPPI_FOCUS=0',
              has(pld5) and has(pld9) and not has(pld6) and not has(pld7) and not has(pld8), [x.get('notes') for x in (pld5, pld6, pld7, pld8, pld9)])
        # 0610, 0667: scored stand-ins (0608) by themselves with Turbo on CUDA and Vulkan, elsewhere with their key, and only where expert focus is on
        sta = lambda pl: any('LLAMA_MOE_STANDIN=score' in n for n in pl.get('notes', []))
        pls = [plan_at(home_at[0], {**fod, **e})[0] for e in ({**cud, 'LLAMA_GUPPI_TURBO': '1'}, {'LLAMA_GUPPI_TEST_BACKEND': 'Vulkan', 'LLAMA_GUPPI_TURBO': '1'},
              {'LLAMA_GUPPI_TURBO': '1', 'LLAMA_GUPPI_FOCUS': '1', 'LLAMA_GUPPI_STANDIN': '1'},
              {'LLAMA_GUPPI_TURBO': '1', 'LLAMA_GUPPI_FOCUS': '1'}, {**cud, 'LLAMA_GUPPI_TURBO': '1', 'LLAMA_GUPPI_STANDIN': '0'},
              {**cud, 'LLAMA_GUPPI_TURBO': '1', 'LLAMA_MOE_FOCUS_LOSS': '0.05'}, {**cud, 'LLAMA_GUPPI_STANDIN': '1'},
              {**cud, 'LLAMA_GUPPI_TURBO': '1', 'LLAMA_GUPPI_STANDIN': '1', 'LLAMA_GUPPI_FOCUS': '0'}, cud)]
        want = [True]*3 + [False]*6
        check('0667: Turbo with the drive tier turns scored stand-ins on by itself on CUDA and Vulkan, elsewhere with the key; not with the key at 0, a hand-set focus limit, without Turbo or without focus',
              [sta(x) for x in pls] == want, [x.get('notes') for x in pls])
        # 0612: and then in place of expert focus's stops, which stay without them
        nos = lambda pl: any('LLAMA_MOE_FOCUS_LOSS=0' in n for n in pl.get('notes', []))
        check('0612: with stand-ins, expert focus stops nothing itself', [nos(x) for x in pls] == want, [x.get('notes') for x in pls])
        # 0372: with the drive tier the card's weights are read past the mapped view (0200), LLAMA_GUPPI_LOAD_STREAM=0 off
        plds, _ = plan_at(home_at[0], {**ram_env, 'LLAMA_GUPPI_STATIC_EXPS': '0', 'LLAMA_GUPPI_LOAD_STREAM': '0'})
        lst = lambda pl: any('LLAMA_LOAD_STREAM=1' in n for n in pl.get('notes', []))
        # 0594: with the drive tier, 0574 and the uncut small pieces (0578) come on by themselves on CUDA; elsewhere with the key
        pldt = [plan_at(home_at[0], {**ram_env, 'LLAMA_GUPPI_STATIC_EXPS': '0', **e})[0] for e in (
            {'LLAMA_GUPPI_TEST_BACKEND': 'CUDA'}, {'LLAMA_GUPPI_TEST_BACKEND': 'CUDA', 'LLAMA_GUPPI_DRIVE_TRIM': '0'}, {'LLAMA_GUPPI_DRIVE_TRIM': '1'},
            {'LLAMA_GUPPI_TEST_BACKEND': 'CUDA', 'LLAMA_GUPPI_DRIVE': '0'})]
        trim = lambda pl: any('LLAMA_MOE_DRIVE_TRIM=1' in n for n in pl.get('notes', []))
        check('0594: drive trim on by itself with the drive tier on CUDA, elsewhere with the key; LLAMA_GUPPI_DRIVE_TRIM=0 off',
              [trim(pl) for pl in pldt] == [True, False, True, False] and not trim(plds), [pl.get('notes') for pl in (*pldt, plds)])
        check('0372: drive tier on: load stream on too; off with LLAMA_GUPPI_LOAD_STREAM=0 or without the drive tier',
              lst(pld1) and not lst(plds) and not lst(pld0), (pld1.get('notes'), plds.get('notes'), pld0.get('notes')))
        p, log = serve(18353, {**G, 'LLAMA_GUPPI_TEST_CARD_KIB': str(int(home_at[0])), **ram_env, 'LLAMA_GUPPI_STATIC_EXPS': '0'}, ['-np', '1'])
        wl, _ = ask(18353)
        stop(p)
        p, log2 = serve(18354, {**G, 'LLAMA_GUPPI_TEST_CARD_KIB': str(int(home_at[0])), **ram_env, 'LLAMA_GUPPI_STATIC_EXPS': '0',
                                'LLAMA_GUPPI_LOAD_STREAM': '0'}, ['-np', '1'])
        wl0, _ = ask(18354)
        stop(p)
        check('0372: drive tier + load stream: every word, the same words as without the stream',
              wl[0] == 64 and wl[1] == wl0[1] and 'LLAMA_LOAD_STREAM=1' in text(log), (wl, wl0, text(log)[-800:]))
        # 0362: experts on the card, none computed on the processor: GUPPI caps the default thread count (LLAMA_GUPPI_THREADS)
        # (serve() passes -t 2; a -t equal to the default count stands for "not set by hand")
        import multiprocessing
        dflt = str(max(2, multiprocessing.cpu_count()))   # common_cpu_get_num_math(): physical cores x SMT (at most 2)
        plt1, _ = plan_at(home_at[0], {'LLAMA_GUPPI_THREADS': '1'}, ('-np', '1', '-t', dflt))
        plt0, _ = plan_at(home_at[0], {'LLAMA_GUPPI_THREADS': '0'}, ('-np', '1', '-t', dflt))
        plth, _ = plan_at(home_at[0], {'LLAMA_GUPPI_THREADS': '1'}, ('-np', '1', '-t', '1000'))
        thr = lambda pl: any('processor threads' in n for n in pl.get('notes', []))
        check('0362: default threads capped with experts on the card; off with LLAMA_GUPPI_THREADS=0; hand-set -t kept',
              (os.cpu_count() or 1) <= 1 or (thr(plt1) and not thr(plt0) and not thr(plth)), (plt1.get('notes'), plt0.get('notes'), plth.get('notes')))
        # 0603: live LoRAs allowed: a LoRA's part on experts in RAM stays on the card; not with a processor share, the key at 0, or no LoRA in sight
        lc = lambda pl: any('LLAMA_LORA_EXPERTS_CARD=1' in n for n in pl.get('notes', []))
        plc = [plan_at(home_at[0], e, ('-np', '1', *x))[0] for e, x in (({}, ('--live-lora',)), ({}, ()), ({'LLAMA_GUPPI_LORA_CARD': '0'}, ('--live-lora',)),
                                                                       ({}, ('--live-lora', '--moe-cache-cpu-share', '0.5')))]
        check('0603: LoRA parts on experts stay on the card with --live-lora; not without LoRAs, with LLAMA_GUPPI_LORA_CARD=0 or a processor share',
              [lc(pl) for pl in plc] == [True, False, False, False], [pl.get('notes') for pl in plc])
        # 0371: experts that fit free RAM go to pinned RAM (load mode none) unless 0109 registers them, and then the
        # expert cache plans inside the graph (0366)
        big = {'LLAMA_GUPPI_TEST_RAM_AVAIL_MIB': '100000', 'LLAMA_GUPPI_RAM_FREE_MIB': '0', 'LLAMA_MOE_REGISTER_RAM': '0'}
        pin = lambda pl: any('pinned RAM' in n for n in pl.get('notes', []))
        igr = lambda pl: any('LLAMA_MOE_CACHE_IN_GRAPH=1' in n for n in pl.get('notes', []))
        # 0374/0378: pinned by default except on Vulkan (LLAMA_GUPPI_PINNED=1 turns it on there, =0 off everywhere)
        plp1, _ = plan_at(home_at[0], {**big, 'LLAMA_GUPPI_PINNED': '1'})
        plp0, _ = plan_at(home_at[0], {**big, 'LLAMA_GUPPI_PINNED': '0'})
        plpd, _ = plan_at(home_at[0], big)
        plpv, _ = plan_at(home_at[0], {**big, 'LLAMA_GUPPI_TEST_BACKEND': 'Vulkan', 'LLAMA_GUPPI_MARGIN_MIB': ''})
        plpv1, _ = plan_at(home_at[0], {**big, 'LLAMA_GUPPI_TEST_BACKEND': 'Vulkan', 'LLAMA_GUPPI_PINNED': '1'})
        plpv0, _ = plan_at(home_at[0], {**big, 'LLAMA_GUPPI_TEST_BACKEND': 'Vulkan', 'LLAMA_GUPPI_VK_PINNED_DEFAULT': '0', 'LLAMA_GUPPI_MARGIN_MIB': ''})
        spare = lambda pl: any('MiB more of the card free for the pinned reads' in n for n in pl.get('notes', []))
        plpvm, _ = plan_at(home_at[0], {**big, 'LLAMA_GUPPI_TEST_BACKEND': 'Vulkan'})   # margin set by hand (0 here): no extra spare
        check('0378/0383: pinned by default on CUDA and on Vulkan (Vulkan leaves more of the card free, not with a hand-set margin); '
              'LLAMA_GUPPI_VK_PINNED_DEFAULT=0 keeps Vulkan mapped unless LLAMA_GUPPI_PINNED=1',
              pin(plpd) and igr(plpd) and not spare(plpd) and pin(plpv) and spare(plpv) and pin(plpvm) and not spare(plpvm) and not pin(plpv0) and pin(plpv1),
              (plpd.get('notes'), plpv.get('notes'), plpv0.get('notes'), plpv1.get('notes')))
        # 0496: past the driver's pinning cap (Windows: half of the RAM) the in-graph lookup stays off; the pinned load stays
        plcap, _ = plan_at(home_at[0], {**big, 'LLAMA_GUPPI_TEST_PIN_CAP_MIB': '100'})
        plcap2, _ = plan_at(home_at[0], {**big, 'LLAMA_GUPPI_TEST_PIN_CAP_MIB': '1000000'})
        check('0496: experts past the pinning cap: pinned, no in-graph lookup, a note says why; under the cap the lookup is on',
              pin(plcap) and not igr(plcap) and any('in-graph lookup stays off' in n for n in plcap.get('notes', [])) and pin(plcap2) and igr(plcap2),
              (plcap.get('notes'), plcap2.get('notes')))
        # 0518: the same cap on Vulkan (its driver also stops pinning at about half of the RAM; 0517 sends the rest to plain RAM)
        plvc, _ = plan_at(home_at[0], {**big, 'LLAMA_GUPPI_TEST_BACKEND': 'Vulkan', 'LLAMA_GUPPI_MARGIN_MIB': '', 'LLAMA_GUPPI_TEST_PIN_CAP_MIB': '100'})
        plvc2, _ = plan_at(home_at[0], {**big, 'LLAMA_GUPPI_TEST_BACKEND': 'Vulkan', 'LLAMA_GUPPI_MARGIN_MIB': '', 'LLAMA_GUPPI_TEST_PIN_CAP_MIB': '1000000'})
        check('0518: on Vulkan too, experts past the pinning cap: pinned, no in-graph lookup, a note says why; under the cap the lookup is on',
              pin(plvc) and not igr(plvc) and any('in-graph lookup stays off' in n for n in plvc.get('notes', [])) and pin(plvc2) and igr(plvc2),
              (plvc.get('notes'), plvc2.get('notes')))
        # 0535: with the in-graph lookup on Vulkan the misses are copied next to the kernels (0534); not on CUDA
        fas = lambda pl: any('GGML_VK_MOE_FILL_ASYNC=1' in n for n in pl.get('notes', []))
        plfa, _ = plan_at(home_at[0], {**big, 'LLAMA_GUPPI_TEST_BACKEND': 'Vulkan', 'LLAMA_GUPPI_VK_FILL_ASYNC': '0'})
        check('0535: Vulkan with the in-graph lookup copies misses next to the kernels; not with LLAMA_GUPPI_VK_FILL_ASYNC=0, not without the lookup, not on CUDA',
              fas(plpvm) and igr(plfa) and not fas(plfa) and not fas(plpv0) and not fas(plpd),
              (plpvm.get('notes'), plfa.get('notes'), plpv0.get('notes'), plpd.get('notes')))
        # 0571: card memory that lands in RAM is asked for again, on Vulkan only
        hom = lambda pl: any('GGML_VK_HOME_CHECK=1' in n for n in pl.get('notes', []))
        plho, _ = plan_at(home_at[0], {**big, 'LLAMA_GUPPI_TEST_BACKEND': 'Vulkan', 'LLAMA_GUPPI_VK_HOME': '0'})
        plhh, _ = plan_at(home_at[0], {**big, 'LLAMA_GUPPI_TEST_BACKEND': 'Vulkan', 'GGML_VK_HOME_CHECK': '2'})
        check('0571: Vulkan checks where its card memory sits; not with LLAMA_GUPPI_VK_HOME=0, not over a hand-set key, not on CUDA',
              hom(plfa) and not hom(plho) and not hom(plhh) and not hom(plpd),
              (plfa.get('notes'), plho.get('notes'), plhh.get('notes'), plpd.get('notes')))
        # 0591: a dense brain on Vulkan goes without that check, unless asked for by hand
        plhd, _ = plan_at(4_000_000, {'LLAMA_GUPPI_TEST_BACKEND': 'Vulkan'}, model=dense)
        plhf, _ = plan_at(4_000_000, {'LLAMA_GUPPI_TEST_BACKEND': 'Vulkan', 'LLAMA_GUPPI_VK_HOME': '1'}, model=dense)
        check('0591: no check of where card memory sits for a dense brain; LLAMA_GUPPI_VK_HOME=1 sets it', plhd.get('n_ctx') and not hom(plhd) and hom(plhf),
              (plhd.get('notes'), plhf.get('notes')))
        # 0592: with a DFlash guesser a dense brain gets the check and 1024 MiB for the driver; 0593: LLAMA_GUPPI_VK_GUESSER=0 leaves the guesser out
        gs = ('-np', '1', '-md', dflash, '--spec-type', 'draft-dflash')
        vkd = {'LLAMA_GUPPI_TEST_BACKEND': 'Vulkan', 'LLAMA_GUPPI_MARGIN_MIB': ''}
        spare = lambda pl, n: any(f'{n} MiB more of the card free for the driver' in x for x in pl.get('notes', []))
        lean = lambda pl: any('the guesser reads in steps of' in x for x in pl.get('notes', []))
        pg1, _ = plan_at(8_000_000, vkd, gs, model=dense)
        pg0, _ = plan_at(8_000_000, {**vkd, 'LLAMA_GUPPI_VK_GUESSER_ROOM': '0'}, gs, model=dense)
        pgs, _ = plan_at(8_000_000, {**vkd, 'LLAMA_GUPPI_VK_HOME': '0', 'LLAMA_GUPPI_VK_WHOLE_SPARE_MIB': '768'}, gs, model=dense)
        pgc, _ = plan_at(8_000_000, {'LLAMA_GUPPI_TEST_BACKEND': 'CUDA', 'LLAMA_GUPPI_MARGIN_MIB': ''}, gs, model=dense)
        pgn, _ = plan_at(8_000_000, vkd, model=dense)
        pgx, _ = plan_at(8_000_000, {**vkd, 'LLAMA_GUPPI_VK_GUESSER': '0'}, gs, model=dense)
        check('0592: a dense brain with a DFlash guesser on Vulkan: the check and 1024 MiB spare; LLAMA_GUPPI_VK_GUESSER_ROOM=0 as before; hand-set keys win; not on CUDA, not without a guesser',
              lean(pg1) and hom(pg1) and spare(pg1, 1024) and lean(pg0) and not hom(pg0) and spare(pg0, 512) and not hom(pgs) and spare(pgs, 768) and
              lean(pgc) and not hom(pgc) and not spare(pgc, 1024) and not hom(pgn) and spare(pgn, 512),
              [x.get('notes') for x in (pg1, pg0, pgs, pgc, pgn)])
        check('0593: LLAMA_GUPPI_VK_GUESSER=0 leaves the guesser out and plans as without one',
              pgx.get('n_ctx') == pgn.get('n_ctx') and not lean(pgx) and not hom(pgx) and spare(pgx, 512) and any('0593' in x for x in pgx.get('notes', [])),
              (pgx.get('n_ctx'), pgn.get('n_ctx'), pgx.get('notes')))
        # 0650, 0651: that brain's plan counts what other programs hold; too little chat beside the guesser: planned again without it
        tru = lambda pl: any('GGML_CARD_TRUE_FREE=1' in x for x in pl.get('notes', []))
        out = lambda pl: any('the guesser is left out' in x for x in pl.get('notes', []))
        check('0650, 0652: free memory without what other programs hold, for a dense brain on Vulkan, with a DFlash guesser or without; not with LLAMA_GUPPI_TRUE_FREE=0',
              tru(pg1) and not tru(pg0) and not tru(pgc) and tru(pgn) and tru(pgx) and
              not tru(plan_at(8_000_000, {**vkd, 'LLAMA_GUPPI_TRUE_FREE': '0'}, gs, model=dense)[0]), [x.get('notes') for x in (pg1, pg0, pgc, pgn, pgx)])
        # 0652: without a guesser, 1024 MiB spare once others hold a good part of the card; as before when they don't
        otf = os.path.join(WORK, 'others.txt')
        with open(otf, 'w') as f: f.write('900')
        oth = {**vkd, 'GGML_CARD_TRUE_FREE_TEST': otf}
        pn1, _ = plan_at(8_000_000, oth, model=dense)
        pn0, _ = plan_at(8_000_000, {**oth, 'LLAMA_GUPPI_TRUE_FREE': '0'}, model=dense)
        pnx, _ = plan_at(8_000_000, {**oth, 'LLAMA_GUPPI_VK_GUESSER': '0'}, gs, model=dense)
        pnh, _ = plan_at(8_000_000, {**oth, 'LLAMA_GUPPI_VK_WHOLE_SPARE_MIB': '768'}, model=dense)
        pnc, _ = plan_at(8_000_000, {**oth, 'LLAMA_GUPPI_TEST_BACKEND': 'CUDA'}, model=dense)
        check('0652: a dense brain on Vulkan beside programs that hold card memory keeps 1024 MiB spare; 512 on a free card or with LLAMA_GUPPI_TRUE_FREE=0; a hand-set spare wins; not on CUDA',
              spare(pn1, 1024) and spare(pnx, 1024) and spare(pgn, 512) and spare(pn0, 512) and spare(pnh, 768) and not spare(pnc, 1024) and not tru(pnc),
              [x.get('notes') for x in (pn1, pnx, pgn, pn0, pnh, pnc)])
        # 0654: with LLAMA_GUPPI_VK_Q8_CHAT=1 a brain of the listed kinds (Dory 2 by default) whole on one Vulkan card takes the q8_0 chat first
        q8on = {**vkd, 'LLAMA_GUPPI_VK_Q8_CHAT': '1', 'LLAMA_GUPPI_VK_Q8_CHAT_ARCHS': 'llama'}
        pq1, _ = plan_at(8_000_000, q8on, model=dense32)
        pq0, _ = plan_at(8_000_000, {**q8on, 'LLAMA_GUPPI_VK_Q8_CHAT': '0'}, model=dense32)
        pqd, _ = plan_at(8_000_000, {**q8on, 'LLAMA_GUPPI_VK_Q8_CHAT': ''}, model=dense32)
        pqa, _ = plan_at(8_000_000, {**q8on, 'LLAMA_GUPPI_VK_Q8_CHAT_ARCHS': ''}, model=dense32)
        pqc, _ = plan_at(8_000_000, {**q8on, 'LLAMA_GUPPI_TEST_BACKEND': 'CUDA'}, model=dense32)
        pqh, _ = plan_at(8_000_000, q8on, ('-np', '1', '-ctk', 'f16', '-ctv', 'f16'), model=dense32)
        q8n = lambda pl: any('(0654' in x for x in pl.get('notes', []))
        check('0654/0655: the listed brain on Vulkan gets the q8_0 chat with a note, on by default (0655), LLAMA_GUPPI_VK_Q8_CHAT=0 off, only listed brains (dory2), not on CUDA, a hand-set type wins',
              pq1.get('cache_type') == 'q8_0' and q8n(pq1) and pqd.get('cache_type') == 'q8_0' and q8n(pqd) and pq0.get('cache_type') == 'f16' and not q8n(pq0) and pqa.get('cache_type') == 'f16' and
              pqc.get('cache_type') == 'f16' and not q8n(pqc) and pqh.get('cache_type') == 'f16' and not q8n(pqh),
              [(x.get('cache_type'), x.get('n_ctx'), x.get('notes')) for x in (pq1, pqd, pq0, pqa, pqc, pqh)])
        tight_at = None
        for kib in range(2_200_000, 2_100_000, -2_000):
            pt, _ = plan_at(kib, vkd, gs, model=dense)
            if out(pt): tight_at = kib; break
        ptk, ltk = plan_at(tight_at or 2_100_000, {**vkd, 'LLAMA_GUPPI_VK_GUESSER': '1'}, gs, model=dense)
        ptm, _ = plan_at(tight_at or 2_100_000, {**vkd, 'LLAMA_GUPPI_VK_GUESSER_CHAT_MIN': '0'}, gs, model=dense)
        check('0651: too little chat beside the guesser: left out, more chat, the same room for the driver; LLAMA_GUPPI_VK_GUESSER=1 or CHAT_MIN=0 keeps it',
              tight_at and not lean(pt) and hom(pt) and tru(pt) and spare(pt, 1024) and not out(pg1) and
              lean(ptk) and not out(ptk) and lean(ptm) and not out(ptm) and pt.get('n_ctx', 0) > ptk.get('n_ctx', 0),
              (tight_at, pt.get('n_ctx'), ptk.get('n_ctx'), pt.get('notes'), ptk.get('notes')))
        # 0520: Vulkan with RAM short of the experts: matrix shaders off coopmat2 and a 1024 MiB pinned spare, decided
        # before the card is made; not on CUDA, not with RAM to spare, not with LLAMA_GUPPI_VK_TIGHT=0, not once the card is made
        vkt = {**ram_env, 'LLAMA_GUPPI_TEST_BACKEND': 'Vulkan', 'LLAMA_GUPPI_MARGIN_MIB': ''}
        tight = lambda pl: any('go off coopmat2' in n for n in pl.get('notes', []))
        sp1k = lambda pl: any('pinned spare is 1024' in n for n in pl.get('notes', []))
        made = lambda pl: any('card was made before the plan' in n for n in pl.get('notes', []))
        plt, _ = plan_at(home_at[0], vkt)
        plt0, _ = plan_at(home_at[0], {**vkt, 'LLAMA_GUPPI_VK_TIGHT': '0'})
        pltm, _ = plan_at(home_at[0], {**vkt, 'LLAMA_GUPPI_TEST_VK_MADE': '1'})
        plth, _ = plan_at(home_at[0], {**vkt, 'LLAMA_GUPPI_VK_PINNED_SPARE_MIB': '2048'})
        pltb, _ = plan_at(home_at[0], {**big, 'LLAMA_GUPPI_TEST_BACKEND': 'Vulkan', 'LLAMA_GUPPI_MARGIN_MIB': ''})
        pltc, _ = plan_at(home_at[0], {**ram_env, 'LLAMA_GUPPI_MARGIN_MIB': ''})
        check('0520: Vulkan, RAM short: coopmat2 off + 1024 spare; off with LLAMA_GUPPI_VK_TIGHT=0; card made: both stay; '
              'hand-set spare kept; not with RAM to spare; not on CUDA',
              tight(plt) and sp1k(plt) and not tight(plt0) and not sp1k(plt0) and made(pltm) and not tight(pltm) and not sp1k(pltm) and
              tight(plth) and not sp1k(plth) and not tight(pltb) and not tight(pltc) and not made(pltc),
              (plt.get('notes'), plt0.get('notes'), pltm.get('notes'), plth.get('notes'), pltb.get('notes'), pltc.get('notes')))
        plpm, _ = plan_at(home_at[0], {**big, 'LLAMA_GUPPI_PINNED': '1'}, ('-np', '1', '-lm', 'mmap'))
        plpg, _ = plan_at(home_at[0], {**big, 'LLAMA_GUPPI_PINNED': '1', 'LLAMA_GUPPI_IN_GRAPH': '0'})
        plps, _ = plan_at(home_at[0], {**ram_env, 'LLAMA_GUPPI_STATIC_EXPS': '0', 'LLAMA_GUPPI_PINNED': '1'})
        check('0371/0374: with LLAMA_GUPPI_PINNED=1 experts that fit RAM go pinned with the in-graph lookup; off with =0, a hand-set -lm, '
              'LLAMA_GUPPI_IN_GRAPH=0 (pinned only), or experts short of RAM',
              pin(plp1) and igr(plp1) and not pin(plp0) and not igr(plp0) and not pin(plpm) and not igr(plpm) and
              pin(plpg) and not igr(plpg) and not pin(plps),
              (plp1.get('notes'), plp0.get('notes'), plpm.get('notes'), plpg.get('notes'), plps.get('notes')))
        # 0421: GUPPI asks the driver whether it registers the map; refused (a rented container), no 0109 and pinned RAM instead
        nob = {k: v for k, v in big.items() if k != 'LLAMA_MOE_REGISTER_RAM'}
        plr1, _ = plan_at(home_at[0], {**nob, 'LLAMA_GUPPI_TEST_REGISTER_REFUSED': '1'})
        plr0, _ = plan_at(home_at[0], nob)
        plr2, _ = plan_at(home_at[0], {**nob, 'LLAMA_GUPPI_TEST_REGISTER_REFUSED': '1', 'LLAMA_GUPPI_REGISTER_PROBE': '0'})
        reg = lambda pl: any('LLAMA_MOE_REGISTER_RAM=1' in n for n in pl.get('notes', []))
        refd = lambda pl: any('refuses to register' in n for n in pl.get('notes', []))
        check('0421: the driver refuses to register the map: no 0109, experts pinned with the in-graph lookup; '
              'without a refusal 0109 as before; LLAMA_GUPPI_REGISTER_PROBE=0 skips the check',
              not reg(plr1) and refd(plr1) and pin(plr1) and igr(plr1) and reg(plr0) and not refd(plr0) and not pin(plr0) and reg(plr2),
              (plr1.get('notes'), plr0.get('notes'), plr2.get('notes')))
        # 0377: a pinned load reads past the file cache (LLAMA_LOAD_STREAM=1); LLAMA_GUPPI_PINNED_STREAM=0 off
        pst = lambda pl: any('pinned experts are read past the file cache' in n for n in pl.get('notes', []))
        plpx, _ = plan_at(home_at[0], {**big, 'LLAMA_GUPPI_PINNED': '1', 'LLAMA_GUPPI_PINNED_STREAM': '0'})
        check('0377: a pinned load streams past the file cache; not mapped, not with LLAMA_GUPPI_PINNED_STREAM=0',
              pst(plp1) and not pst(plp0) and not pst(plpm) and not pst(plpx),
              (plp1.get('notes'), plp0.get('notes'), plpx.get('notes')))
        p, log = serve(18349, {**G, 'LLAMA_GUPPI_TEST_CARD_KIB': str(int(home_at[0])), **big, 'LLAMA_GUPPI_PINNED': '1'}, ['-np', '1'])
        wp, _ = ask(18349)
        stop(p)
        p, log2 = serve(18350, {**G, 'LLAMA_GUPPI_TEST_CARD_KIB': str(int(home_at[0])), **big, 'LLAMA_GUPPI_PINNED': '0'}, ['-np', '1'])
        wp0, _ = ask(18350)
        stop(p)
        check('0371: pinned (+ in-graph, which stands down without a card here): every word, the same words as mapped',
              wp[0] == 64 and wp[1] == wp0[1], (wp[0], text(log)[-1500:]))
        pla, _ = plan_at(home_at[0], {'LLAMA_GUPPI_STATIC_EXPS_MIB': '3'})
        check('LLAMA_GUPPI_STATIC_EXPS_MIB=3: at least 3 MiB of experts stay on the card (2 of 8 layers here)',
              any('experts of 2 layer(s)' in n for n in pla.get('notes', [])), pla.get('notes'))
        plh, _ = plan_at(home_at[0], {'LLAMA_GUPPI_TEST_RAM_AVAIL_MIB': '12', 'LLAMA_GUPPI_RAM_FREE_MIB': '0'}, ('-np', '1', '-ot', 'token_embd=CPU'))
        check('a tensor sent to RAM by hand counts against RAM too',
              any('sent to RAM by hand' in n for n in plh.get('notes', [])), plh.get('notes'))
        plw, tw = plan_at(home_at[0], {'LLAMA_GUPPI_TEST_RAM_AVAIL_MIB': '12', 'LLAMA_GUPPI_RAM_FREE_MIB': '0', 'LLAMA_GUPPI_STATIC_EXPS': '0'},
                          ('-np', '1', '-ot', 'token_embd=CPU'))
        check('the experts fit RAM but not with the hand-set tensors: a note, no "read from the drive" warning (0342)',
              "don't fit free RAM" not in tw and any('read a few rows a word' in n for n in plw.get('notes', [])), plw.get('notes'))
        p, log = serve(18347, {**G, 'LLAMA_GUPPI_TEST_CARD_KIB': str(int(home_at[0])), **ram_env}, ['-np', '1'])
        wr, _ = ask(18347)
        stop(p)
        p, log2 = serve(18348, {**G, 'LLAMA_GUPPI_TEST_CARD_KIB': str(int(home_at[0])), **ram_env, 'LLAMA_GUPPI_STATIC_EXPS': '0'}, ['-np', '1'])
        wr0, _ = ask(18348)
        stop(p)
        check('layers of experts kept on the card: every word, the same words as all in RAM', wr[0] == 64 and wr[1] == wr0[1],
              (wr[0], text(log)[-1500:]))
    # ---- 0353: the picture reader's card memory is kept out of the plan (Muse Glimmer 1.5's 1.8B tower, Dec 20) ----
    if small_at:
        mm = max(2, int((small_at[1].get('card_room_mib') or 64) // 4))
        pl0, _ = plan_at(small_at[0])
        plm, tm = plan_at(small_at[0], {'LLAMA_GUPPI_TEST_MMPROJ_MIB': str(mm)})
        check('0353: the picture reader\'s room comes off the card room the plan sizes in',
              plm.get('mmproj_mib') == mm and abs((pl0.get('card_room_mib', 0) - plm.get('card_room_mib', 0)) - mm) <= 1
              and any('picture reader keeps' in n for n in plm.get('notes', [])), (mm, pl0.get('card_room_mib'), plm.get('card_room_mib'), plm.get('notes')))
        check('0353: so the chat (or its memory) gets no bigger than without it',
              plm.get('n_ctx', 0) <= pl0.get('n_ctx', 0) and (plm.get('chat_mib', 0) <= pl0.get('chat_mib', 0) or plm.get('experts_in_ram')), (pl0, plm))
        plo, _ = plan_at(small_at[0], {'LLAMA_GUPPI_TEST_MMPROJ_MIB': str(mm), 'LLAMA_GUPPI_MMPROJ': '0'})
        check('0353: LLAMA_GUPPI_MMPROJ=0 gives the old plan', plo.get('mmproj_mib') == 0 and plo.get('n_ctx') == pl0.get('n_ctx')
              and plo.get('card_room_mib') == pl0.get('card_room_mib'), (pl0, plo))
    # ---- 0361: a dense brain that doesn't fit beside the picture reader sends the reader to RAM (Glimmer 1.5 30B, Dec 20) ----
    pd0, _ = plan_at(4_000_000, model=dense)
    pdm, td = plan_at(4_000_000, {'LLAMA_GUPPI_TEST_MMPROJ_MIB': '5000'}, model=dense)
    check('0361: a dense brain that would not fit beside the reader: the reader reads from RAM and the card room goes back to the brain',
          pdm.get('mmproj_ram') is True and pdm.get('mmproj_mib') == 0 and pdm.get('n_ctx') == pd0.get('n_ctx')
          and any('reads on the processor' in n for n in pdm.get('notes', [])), (pd0, pdm))
    pdo, _ = plan_at(4_000_000, {'LLAMA_GUPPI_TEST_MMPROJ_MIB': '5000', 'LLAMA_GUPPI_MMPROJ_RAM': '0'}, model=dense)
    check('0361: LLAMA_GUPPI_MMPROJ_RAM=0 keeps the reader on the card', not pdo.get('mmproj_ram') and pdo.get('mmproj_mib') == 5000, pdo)
    pds, _ = plan_at(4_000_000, {'LLAMA_GUPPI_TEST_MMPROJ_MIB': '8'}, model=dense)
    check('0361: a reader that fits beside the brain stays on the card', not pds.get('mmproj_ram') and pds.get('mmproj_mib') == 8, pds)
    # ---- 0555: a dense brain with a guesser on CUDA or Vulkan checks its guesses with exact, once-read rounds ----
    def rounds(pl): return any('one weight read a round' in n for n in pl.get('notes', []))
    cu5, gs = {'LLAMA_GUPPI_TEST_BACKEND': 'CUDA', 'LLAMA_GUPPI_ROUNDS': '1'}, ['-np', '1', '-md', dense, '--spec-type', 'draft-simple']
    pr1, _ = plan_at(4_000_000, cu5, gs, model=dense)
    check('0555: a dense brain with a guesser on CUDA gets the three round keys', rounds(pr1), pr1)
    pr2, _ = plan_at(4_000_000, {**cu5, 'LLAMA_GUPPI_TEST_BACKEND': 'Vulkan'}, gs, model=dense)
    check('0555: and on Vulkan with 3 guesses, with 8-bit activations', rounds(pr2) and any('8-bit activations' in n for n in pr2.get('notes', [])), pr2)
    for why, env5, ex5, br5 in (('no guesser', cu5, ['-np', '1'], dense), ('a brain with experts', cu5, gs, None),
                                ('a guesser not measured yet', {'LLAMA_GUPPI_TEST_BACKEND': 'CUDA'}, gs, dense),
                                ('Vulkan and 7 guesses', {**cu5, 'LLAMA_GUPPI_TEST_BACKEND': 'Vulkan'}, [*gs, '--spec-draft-n-max', '7'], dense),
                                ('a hand-set key', {**cu5, 'GGML_CUDA_FLYX_ROUNDS': '0'}, gs, dense)):
        prn, _ = plan_at(4_000_000, env5, ex5, model=br5)
        check('0555: not with ' + why, bool(prn) and not rounds(prn), prn)
    # ---- 0587: IQ2, IQ3 and IQ4_NL weights with 8-bit activations on Vulkan, for experts and for dense brains without a guesser ----
    def q8(pl): return any('GGML_VK_ROUNDS_Q8=1' in n for n in pl.get('notes', []))
    vk7 = {'LLAMA_GUPPI_TEST_BACKEND': 'Vulkan'}
    for why, env7, ex7, br7, want in (('a brain with experts on Vulkan', vk7, ['-np', '1'], None, True),
                                      ('a dense brain on Vulkan', vk7, ['-np', '1'], dense, True),
                                      ('not on CUDA', {'LLAMA_GUPPI_TEST_BACKEND': 'CUDA'}, ['-np', '1'], None, False),
                                      ('not with LLAMA_GUPPI_VK_Q8=0', {**vk7, 'LLAMA_GUPPI_VK_Q8': '0'}, ['-np', '1'], None, False),
                                      ('not with a hand-set key', {**vk7, 'GGML_VK_ROUNDS_Q8': '0'}, ['-np', '1'], None, False),
                                      ('not for a dense brain with a guesser (0555 decides)', vk7, gs, dense, False)):
        p7, _ = plan_at(4_000_000, env7, ex7, model=br7)
        check('0587: ' + why, bool(p7) and q8(p7) == want, p7)
    p8, _ = plan_at(4_000_000, vk7, gs, model=dense)
    check('0588: the prompt skip is for DFlash guessers only', bool(p8) and not any('LLAMA_SPEC_PROMPT_SKIP' in n for n in p8.get('notes', [])), p8)
    # ---- weights first (rival bench, Dec 6: gpt-oss-20b kept its native chat at f16 with the experts in RAM on 16 GB) ----
    if home_at:
        plf, _ = plan_at(home_at[0], {'LLAMA_GUPPI_CHAT_FLOOR': '8192', 'LLAMA_GUPPI_SHELF': '0'})
        check('weights first (shelf off): where the whole brain fits beside the chat floor, it stays on the card with a shorter chat',
              not plf.get('experts_in_ram') and 8192 <= plf.get('n_ctx', 0) < NATIVE, plf)
        # 0328: the shelf (the owner, Dec 13: load with the most room to move, lend the chat's unused part to speed)
        pld, _ = plan_at(home_at[0], {'LLAMA_GUPPI_CHAT_FLOOR': '8192'})
        check('shelf: off by default (lost on the desktop, Dec 15)', not pld.get('shelf'), pld)
        pls, _ = plan_at(home_at[0], {'LLAMA_GUPPI_CHAT_FLOOR': '8192', 'LLAMA_GUPPI_SHELF': '1', 'LLAMA_GUPPI_SHELF_KEEP': '4096'})
        check('shelf (LLAMA_GUPPI_SHELF=1): the experts go to RAM and the chat is the biggest the card holds, the part past the kept cells lent to the cache',
              pls.get('experts_in_ram') and pls.get('shelf') and pls.get('shelf_keep') == 4096 and pls.get('n_ctx', 0) >= pld.get('n_ctx', 0)
              and not pls.get('kv_tiers') and any('the shelf: the chat past 4096' in n for n in pls.get('notes', [])), pls)
        pln, _ = plan_at(home_at[0], {'LLAMA_GUPPI_CHAT_FLOOR': '8192', 'LLAMA_GUPPI_SHELF': '1'}, ('-np', '2'))
        check('shelf: off with two chats at once, and says why', not pln.get('shelf') and
              any('needs one chat at a time' in n for n in pln.get('notes', [])), pln.get('notes'))
        plt, _ = plan_at(home_at[0], {'LLAMA_GUPPI_CHAT_FLOOR': '8192', 'LLAMA_GUPPI_TURBO': '1', 'LLAMA_GUPPI_SHELF': '1'})
        check('shelf: off under Turbo (Turbo is for more chat)', not plt.get('shelf'), plt)
        env_s = {**G, 'LLAMA_GUPPI_TEST_CARD_KIB': str(int(home_at[0])), 'LLAMA_GUPPI_CHAT_FLOOR': '8192', 'LLAMA_GUPPI_SHELF_KEEP': '4096', 'LLAMA_GUPPI_SHELF': '1'}
        p, log = serve(18344, env_s, ['-np', '1'])
        w_shelf, _ = ask(18344)
        stop(p)
        ts = text(log)
        check('shelf: the load lends the chat past the kept cells to the cache', 'llama_moe_cache: the shelf:' in ts and
              'past cell 4096' in ts, ts[-2000:])
        p, log = serve(18345, {**env_s, 'LLAMA_GUPPI_SHELF': '0', 'LLAMA_GUPPI_HOME_CHAT': 'native'}, ['-np', '1'])
        w_plain, _ = ask(18345)
        stop(p)
        check('shelf: same words as the same chat without it', w_shelf[1] == w_plain[1] and w_shelf[0] == 64, (w_shelf[2], w_plain[2]))
        check('weights first: the default floor is 64K, and the experts went home only below it', home_at[1].get('chat_floor') == 65536, home_at[1])
        plg, _ = plan_at(home_at[0] * 0.5, {'LLAMA_GUPPI_CHAT_FLOOR': str(NATIVE)})
        check('chat before the cache floor: when the floor squeezes the chat, the cache only gets what the chat leaves',
              plg.get('experts_in_ram') and (plg.get('n_ctx') == NATIVE or (plg.get('moe_cache_floor_mib') == 0 and
              any('only gets what the chat leaves' in n for n in plg.get('notes', [])))), plg)
        # ... but only up to the floor: the cache keeps the rest (Avalon A/B, Dec 7: a bigger step dropped the floor and
        # the chat grew to 314K with no cache, 114 -> 50 tok/s)
        plh, _ = plan_at(home_at[0] * 0.5, {'LLAMA_GUPPI_CHAT_FLOOR': '16384', 'LLAMA_GUPPI_UBATCH': '4096'})
        dropped = any('only gets what the chat leaves' in n for n in plh.get('notes', []))
        check('chat before the cache floor: a dropped floor gives the chat its floor, no more',
              not dropped or plh.get('n_ctx', 0) <= 16384, plh)
        # the guesser is made after the fill, so the fill leaves its room (Avalon A/B, Dec 7: a 35B's MTP file died on cudaMalloc)
        pli, _ = plan_at(home_at[0] * 0.5, extra=('-np', '1', '-md', brain, '--spec-draft-n-max', '4'))
        check('experts in RAM with a guesser: the cache fill leaves the guesser its room',
              not pli.get('experts_in_ram') or pli.get('fill_spare_mib', 0) >= pli.get('margin_mib', 0) + pli.get('guesser_mib', 1), pli)

    # ---- heat guard (Legion Go, Dec 7: hot and throttled, then a hard reset): rests between steps, same words ----
    tf, sf = os.path.join(WORK, 'temp.txt'), os.path.join(WORK, 'slow.txt')
    open(tf, 'w').write('60'); open(sf, 'w').write('1')
    henv = {**G, 'LLAMA_GUPPI_TEST_CARD_KIB': '4000000', 'LLAMA_GUPPI_TICK_MS': '200', 'LLAMA_GUPPI_HEAT_COOL_MS': '1500',
            'LLAMA_GUPPI_TEST_TEMP': tf, 'LLAMA_GUPPI_TEST_SLOW': sf}
    p, log = serve(18350, henv, ['-np', '1'])
    def lvl(): return (plan_of(18350).get('live') or {}).get('heat_level')
    def speed(n=200):
        (k, toks, _), r = ask(18350, n)
        return toks, (r.get('timings') or {}).get('predicted_per_second', 0)
    ref, v0 = speed()
    l0 = lvl()
    open(tf, 'w').write('90'); time.sleep(1)
    l1 = lvl()
    t1, v1 = speed()
    open(tf, 'w').write('97'); time.sleep(1)
    l2 = lvl()
    t2, v2 = speed()
    open(tf, 'w').write('50'); time.sleep(0.8)
    l3 = lvl(); time.sleep(2)
    l4 = lvl()
    check('heat: cool runs at full speed (level 0)', l0 == 0, l0)
    check('heat: 90 C rests at half speed (level 1)', l1 == 1 and v1 < v0 * 0.75, (l1, v0, v1))
    check('heat: 97 C rests 4x (level 2)', l2 == 2 and v2 < v1 * 0.75, (l2, v1, v2))
    check('heat: the words never change', ref == t1 == t2 and ref is not None)
    check('heat: cool again steps down one level at a time', l3 == 1 and l4 == 0, (l3, l4))
    # 0335: slow writing on a cool chip is not heat (desktop, Dec 15: Vulkan at 43 C slowed for a memory reason)
    open(tf, 'w').write('43'); open(sf, 'w').write('1')
    speed(300)
    open(sf, 'w').write('3')
    th = threading.Thread(target=lambda: speed(1500)); th.start()
    cool_seen = 0
    for _ in range(40):
        time.sleep(0.25); cool_seen = max(cool_seen, lvl() or 0)
    th.join()
    check('heat: slow writing at 43 C adds no rests (0335)', cool_seen == 0, cool_seen)
    open(sf, 'w').write('1')
    # throttling with no temperature: writing that falls to under 60% of its best speed
    open(tf, 'w').write('-1')
    speed(300)
    open(sf, 'w').write('3')
    th = threading.Thread(target=lambda: speed(1500)); th.start()
    seen = 0
    for _ in range(40):
        time.sleep(0.25); seen = max(seen, lvl() or 0)
        if seen: break
    th.join()
    stop(p)
    check('heat: throttled writing (no sensor) rests too', seen >= 1, (seen, [l for l in text(log).splitlines() if 'heat' in l][-4:]))
    check('heat: the log says why', 'heat level 0 -> 1' in text(log) and 'heat guard on' in text(log))
    p, log = serve(18351, {**henv, 'LLAMA_GUPPI_HEAT': '0'}, ['-np', '1'])
    open(tf, 'w').write('99'); time.sleep(1)
    l5 = lvl.__call__() if False else (post(18351, '/context', {'guppi': True}).get('live') or {}).get('heat_level')
    stop(p)
    check('heat: LLAMA_GUPPI_HEAT=0 turns it off', l5 == 0 and 'heat guard on' not in text(log), l5)

    # ---- the step dance (the owner, Dec 7): the biggest step memory allows, prompts ramp from 256 and settle ----
    # (at 256K of chat a step's mask alone is step x 256K x 2 bytes: 2 GiB at 4096, so the stand-in card is 16 GB here)
    pl, t = plan_at(16_000_000, extra=('-np', '1', '-fa', 'on'))
    pl0, _ = plan_at(16_000_000, {'LLAMA_GUPPI_STEP_TUNE': '0'}, ('-np', '1', '-fa', 'on'))
    check('steps: LLAMA_GUPPI_STEP_TUNE=0 keeps the base step only', pl0.get('step_max', 0) <= 2048, pl0)
    check('steps: a roomy card makes the context at a bigger step than the base step', pl.get('step_max', 0) > 2048 and pl.get('n_ubatch') == pl.get('step_max'), pl)
    tf2 = os.path.join(WORK, 'temp2.txt'); open(tf2, 'w').write('40')
    senv = {**G, 'LLAMA_GUPPI_TEST_CARD_KIB': '16000000', 'LLAMA_GUPPI_STEP_MAX': '4096', 'LLAMA_GUPPI_TICK_MS': '200', 'LLAMA_GUPPI_TEST_TEMP': tf2}
    p, log = serve(18360, senv, ['-np', '1', '-fa', 'on'])
    LONG = [1] + [3 + (i * 53) % 300 for i in range(4200)]
    def read_long():
        return post(18360, '/completion', {'prompt': LONG, 'n_predict': 8, 'temperature': 0, 'cache_prompt': False, 'return_tokens': True})
    outs = [read_long() for _ in range(12)]
    st = (plan_of(18360).get('live') or {}).get('steps') or {}
    after = [read_long().get('tokens') for _ in range(2)]
    # the plan's step first (5090, Dec 8: starting at 256 read a fresh server's first 32K prompt at 299 tok/s, 1,637 at 2048)
    check('steps: the ramp starts at the plan\'s step, tries a bigger step, and settles on the faster', st.get('settled') is True and
          str(st.get('start')) in st.get('read_tok_s', {}) and '256' not in st.get('read_tok_s', {}) and
          len(st.get('read_tok_s', {})) >= 2 and st.get('start', 0) <= st.get('step', 0) <= 4096, st)
    check('steps: once settled, the same words every time', after[0] == after[1] and after[0] is not None)
    check('steps: the log shows the ramp', "(the plan's)" in text(log) and 'settled on step' in text(log))
    open(tf2, 'w').write('90'); time.sleep(1)
    st2 = (plan_of(18360).get('live') or {}).get('steps') or {}
    stop(p)
    check('steps: strain (heat) drops back to the tiny step and ramps again', st2.get('settled') is False and st2.get('step') == 256 and 'strain (heat)' in text(log), st2)

    # ---- 0325: no room for even 4096 tokens of chat beside the whole brain: a smaller step before layers leave the card ----
    down = None
    kib = 400 * 1024
    rows = []
    while kib > 2000 and down is None:
        pl, t = plan_at(kib, {'LLAMA_GUPPI_TEST_STEP': '2048'}, ('-np', '1', '-ot', 'exps=CPU'))
        notes = pl.get('notes', [])
        rows.append((int(kib), pl.get('n_ctx'), pl.get('n_ubatch')))
        if any(n.startswith('reading step 2048 -> 1024') for n in notes) and not any('moves layers off' in n for n in notes):
            down = (kib, pl)
        kib *= 0.85
    print('  step-down scan (card KiB, chat, step):', rows)
    check('no room beside the whole brain at step 2048: the step goes down and the chat keeps 4096+ without moving layers',
          down is not None and down[1].get('n_ctx', 0) >= 4096 and down[1].get('n_ubatch', 9999) < 2048, down and down[1])
    if down:
        pl, t = plan_at(down[0], {'LLAMA_GUPPI_UBATCH': '2048'}, ('-np', '1', '-ot', 'exps=CPU'))
        check('the same card with the step held at 2048 (LLAMA_GUPPI_UBATCH) would have moved layers off',
              any('moves layers off' in n for n in pl.get('notes', [])), pl.get('notes'))

    # ---- 0328: a load over the card is planned again with a bigger margin, not refused ----
    p, log = serve(18343, {**G, 'LLAMA_GUPPI_TEST_CARD_KIB': '4000000', 'LLAMA_GUPPI_TEST_OVER_MIB': '700'}, ['-np', '1'])
    up = p.poll() is None
    pl = plan_of(18343).get('plan') or {}
    stop(p)
    check('over the card with GUPPI: planned again with the overage added to the margin, and it runs',
          up and 'planning again with a 1212 MiB margin (was 0)' in text(log) and pl.get('margin_mib') == 1212, (pl.get('margin_mib'), text(log)[-1200:]))

    # ---- 0579: what other programs hold on the card comes off its free memory (a file stands in for NVIDIA's library) ----
    tf = os.path.join(WORK, 'true-free.txt')
    T = {'LLAMA_GUPPI': '1', 'LLAMA_GUPPI_MARGIN_MIB': '256', 'LLAMA_GUPPI_TRUE_FREE': '1', 'GGML_CARD_TRUE_FREE_TEST': tf}
    said = 'card-true-free (0579)'
    def true_free(mib):
        with open(tf + '.new', 'w') as f: f.write(str(mib))
        os.replace(tf + '.new', tf)
    true_free(900)
    p, log = serve(18345, {**T, 'LLAMA_GUPPI_TRUE_FREE': '0'}, ['-np', '1'])
    pl0 = plan_of(18345).get('plan') or {}
    stop(p)
    check('0579 off: the backend\'s own figure', pl0.get('card_room_mib', 0) > 1000 and said not in text(log), pl0.get('card_room_mib'))
    p, log = serve(18346, T, ['-np', '1'])
    a = plan_of(18346); pl1 = a.get('plan') or {}
    w1 = ask(18346)[0]
    check('0579 on: the plan has what the card really has left, less the margin', pl1.get('card_room_mib') == 900 - 256 and said in text(log), pl1.get('card_room_mib'))
    check('0579 on: a smaller plan than without', pl1.get('n_ctx', 0) < pl0.get('n_ctx', 0) or pl1.get('cache_type') != pl0.get('cache_type') or pl1.get('experts_in_ram'), (pl1, pl0))
    check('0579: the live reading is the same figure', (a.get('live') or {}).get('card_free_mib') == 900, a.get('live'))
    true_free(120)  # a program opens after loading, then closes
    b = plan_of(18346); w2 = ask(18346)[0]
    true_free(900)
    c = plan_of(18346); w3 = ask(18346)[0]
    check('0579: a program that opens and closes later shows in the live reading',
          (b.get('live') or {}).get('card_free_mib') == 120 and (c.get('live') or {}).get('card_free_mib') == 900, (b.get('live'), c.get('live')))
    check('0579: and the server goes on with the same words', w1 == w2 == w3 and w1[0] > 0, (w1, w2, w3))
    stop(p)
    true_free(900)  # by itself only for experts on CUDA
    note = 'leaves out what other programs hold'
    on = {}
    for k, be, mdl in (('experts on CUDA', 'CUDA', None), ('experts on Vulkan', 'Vulkan', None), ('dense on CUDA', 'CUDA', dense)):
        p, log = serve(18348, {'LLAMA_GUPPI': '1', 'LLAMA_GUPPI_MARGIN_MIB': '256', 'LLAMA_GUPPI_TEST_BACKEND': be, 'GGML_CARD_TRUE_FREE_TEST': tf}, ['-np', '1'], model=mdl)
        on[k] = note in text(log)
        stop(p)
    check('0579: GUPPI turns it on for experts on CUDA, not on Vulkan, not for a dense brain', list(on.values()) == [True, False, False], on)
    true_free(100_000_000)  # the backend already counts the others: its lower figure stands, nothing comes off twice
    p, log = serve(18347, T, ['-np', '1'])
    pl2 = plan_of(18347).get('plan') or {}
    stop(p)
    check('0579: never raises the figure, never counts twice', abs(pl2.get('card_room_mib', 0) - pl0.get('card_room_mib', 0)) < 1024 and said not in text(log),
          (pl2.get('card_room_mib'), pl0.get('card_room_mib')))

    # ---- over the card: always warned; refused with LLAMA_CARD_OVER=refuse (GUPPI off, --fit off, every layer on) ----
    over = ['-np', '1', '-c', str(NATIVE), '--fit', 'off', '-ngl', '99']
    p, log = serve(18340, {'LLAMA_GUPPI': '0', 'LLAMA_GUPPI_TEST_CARD_KIB': '2000'}, over)
    up = p.poll() is None
    stop(p)
    check('over the card: a loud warning, still runs (old behaviour)', up and 'buffers but has only' in text(log), text(log)[-1500:])
    p, log = serve(18341, {'LLAMA_GUPPI': '0', 'LLAMA_GUPPI_TEST_CARD_KIB': '2000', 'LLAMA_CARD_OVER': 'refuse'}, over)
    time.sleep(1)
    gone = p.poll() is not None
    stop(p)
    check('over the card: LLAMA_CARD_OVER=refuse refuses the load', gone and 'load refused' in text(log), text(log)[-1500:])
    p, log = serve(18342, {**G, 'LLAMA_GUPPI_TEST_CARD_KIB': '60000'}, ['-np', '1', '--fit', 'off', '-ngl', '99'])
    pl = plan_of(18342).get('plan') or {}
    stop(p)
    check('--fit off by hand is kept, with a warning (0631)', any('--fit off kept' in n for n in pl.get('notes', [])), pl.get('notes'))
    p, log = serve(18342, {**G, 'LLAMA_GUPPI_TEST_CARD_KIB': '60000', 'LLAMA_GUPPI_HAND': '0'}, ['-np', '1', '--fit', 'off', '-ngl', '99'])
    pl = plan_of(18342).get('plan') or {}
    stop(p)
    check('LLAMA_GUPPI_HAND=0: GUPPI turns a hand-set --fit off back on', any('--fit off overridden' in n for n in pl.get('notes', [])), pl.get('notes'))

    # ---- 0631: what the user sets by hand stays, and the rest is planned around it ----
    kept = lambda pl, s: any(n.startswith('set by hand and kept:') and s in n for n in pl.get('notes', []))
    for want in (2048, 4096, 20480):
        pl, t = plan_at(4_000_000, extra=('-np', '1', '-c', str(want)))
        check(f'-c {want} by hand: that chat, no bigger and no smaller', pl.get('n_ctx') == want and kept(pl, f'chat size {want}') and f'n_ctx_slot = {want}' in t, (pl.get('n_ctx'), pl.get('notes')))
    pl, t = plan_at(4_000_000, extra=('-np', '1', '-c', '0'))
    check('-c 0 leaves the chat size to GUPPI', pl.get('n_ctx') == NATIVE, pl.get('n_ctx'))
    p, log = serve(18345, {**G, 'LLAMA_GUPPI_TEST_CARD_KIB': '4000000'}, ['-np', '1', '-c', '32768'])
    pl = plan_of(18345)['plan']
    check('the plan names what was set by hand, and only that', sorted(pl.get('by_hand', [])) == ['--ctx-size', '--parallel'] and pl['n_ctx'] == 32768 and pl['mtp'] is False, pl.get('by_hand'))
    stop(p)
    p, log = serve(18346, {**G, 'LLAMA_GUPPI_TEST_CARD_KIB': '4000000'}, ['-np', '1', '--device', 'none'])
    stop(p)
    t = text(log)
    check('--device none: the plan has no card', 'no card' in t and 'room on the card' not in t, t[:1500])
    # (the fit reads the stand-in's real size, not the pretended one, so this load is refused in the end; the plan is what counts)
    p, log = serve(18344, {**G, 'LLAMA_GUPPI_TEST_CARD_KIB': '60000'}, ['-np', '1', '-c', str(NATIVE)])
    stop(p)
    t = text(log)
    check('-c past what the card holds: it stays, and the log says so', f'chat {NATIVE} tokens' in t and 'more than the memory holds' in t, t[:3000])
    pl, t = plan_at(4_000_000, extra=('-np', '1', '-ctk', 'q8_0', '-ctv', 'q8_0'))
    check('-ctk/-ctv q8_0 by hand on a roomy card: stays q8_0', pl.get('cache_type') == 'q8_0' and kept(pl, 'q8_0/q8_0'), (pl.get('cache_type'), pl.get('notes')))
    pl, t = plan_at(60000, extra=('-np', '1', '-ctk', 'f16'))
    check('-ctk f16 by hand on a small card: stays f16', pl.get('cache_type') == 'f16', (pl.get('cache_type'), pl.get('notes')))
    pl, t = plan_at(4_000_000, extra=('-np', '1', '-ub', '512'))
    check('-ub 512 by hand: the step stays, nothing climbs', pl.get('n_ubatch') == 512 and pl.get('step_max') == 512 and kept(pl, 'reading step 512'), (pl.get('n_ubatch'), pl.get('step_max')))
    pl, t = plan_at(60000, env={'LLAMA_ARG_CTX_SIZE': '8192'})
    check('a chat size from the environment counts as set by hand', pl.get('n_ctx') == 8192, pl.get('n_ctx'))
    app = {'LAMPLIGHT_REFUSAL_DIAL': '1'}
    pl, t = plan_at(4_000_000, env=app, extra=('-np', '1', '-c', '4096', '-ub', '512'))
    check('an app from before 0631: GUPPI picks over its defaults, and says so', pl.get('n_ctx') == NATIVE and any('passes its own defaults' in n for n in pl.get('notes', [])), (pl.get('n_ctx'), pl.get('notes')))
    pl, t = plan_at(4_000_000, env={**app, 'LLAMA_GUPPI_HAND': '1'}, extra=('-np', '1', '-c', '4096'))
    check('the app says LLAMA_GUPPI_HAND=1: what it passes stays', pl.get('n_ctx') == 4096, pl.get('n_ctx'))

    # ---- 0633: prompt reuse is on by itself where pieces can be moved, by hand it stays as set ----
    for extra, env, n in ((), {}, 256), (('--cache-reuse', '0'), {}, 0), (('--cache-reuse', '64'), {}, 64), ((), {'LLAMA_GUPPI_REUSE': '0'}, 0):
        p, log = serve(18343, {**G, 'LLAMA_GUPPI_TEST_CARD_KIB': '4000000', **env}, ['-np', '1', *extra])
        got = plan_of(18343)['live'].get('prompt_reuse')
        if n == 256:
            with urllib.request.urlopen('http://127.0.0.1:18343/props', timeout=30) as f:
                check('/props says GUPPI is on', json.load(f).get('guppi') is True)
            tail = [3 + (i * 53) % 300 for i in range(600)]
            q = lambda pr: post(18343, '/completion', {'prompt': pr, 'n_predict': 4, 'temperature': 0, 'cache_prompt': True})
            q(PROMPT[:40] + [7] * 30 + tail)
            r = q(PROMPT[:40] + tail)
            check('prompt reuse: a piece left out in the middle, the rest is not read again', (r.get('timings') or {}).get('prompt_n', 9999) < 100, r.get('timings'))
        stop(p)
        check(f'prompt reuse with {extra or env or "nothing set"}: {n}', got == n, got)
finally:
    for p in procs:
        stop(p)
    rpc.terminate()
    try: rpc.wait(timeout=10)
    except subprocess.TimeoutExpired: rpc.kill()

print(f'{fails} failed' if fails else 'all passed')
sys.exit(1 if fails else 0)
