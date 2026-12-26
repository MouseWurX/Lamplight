#!/usr/bin/env python3
# Lamplight 0482 dflash-tensor-split, 0483 draft-one-card and 0486 guppi-tensor-split test. Tiny random brains, nothing downloaded.
#   python3 lamplight/tests/dflash-split.py <build folder with bin/> [work folder]
# It needs two cards, or one that shows up twice: with a Vulkan build and no card at all, Mesa's llvmpipe does
# (GGML_VK_VISIBLE_DEVICES=0,0, set here when neither it nor CUDA_VISIBLE_DEVICES is set and only one card is found).
# For DFlash2, DSpark, a DSpark with a smaller vocabulary of its own, LiLiCorr and DSpine it checks:
#   - a block's guesses (candidates, their scores, the word scores) with everything split by tensor, and with the
#     guesser on one card beside a split target, are the ones of the same run without the split, for 1 and for 3 chats
#   - llama-server with --split-mode tensor writes one card's greedy words, without a guesser and with each guesser,
#     split, on card 0 and on the processor. One chat: exactly. 4 chats at once: batches differ from run to run, so a
#     word may differ where the same two words are the best and neither score moved by more than MOVE (checking 8 words in one pass rounds
#     differently from 1, on one card too); any other difference fails. Ties are printed.
#   - GUPPI (its settings, not hand-set ones) starts with --split-mode tensor, without a guesser and with one, measures
#     what each card then holds, and the words stay the same
#     KINDS, CHATS (1,4) and BLOCKS=0 pick a part of it. EXACT=0 gives one-chat runs that rule too: two real cards add up a split product in another order.
import json, os, re, shutil, socket, subprocess, sys, tempfile, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..', '..', 'llama.cpp')
if len(sys.argv) < 2: sys.exit('usage: dflash-split.py <build folder with bin/> [work folder]')
BIN = os.path.join(os.path.abspath(sys.argv[1]), 'bin')
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='dflash-split-')
os.makedirs(WORK, exist_ok=True)
sys.path.insert(0, os.path.join(ROOT, 'gguf-py'))
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType

os.environ.setdefault('LLAMA_GUPPI', '0')   # one hand-set flag is under test
devs = subprocess.run([os.path.join(BIN, 'llama-server'), '--list-devices'], capture_output=True, text=True).stdout
CARDS = re.findall(r'^\s+(\w+\d+):', devs, re.M)
if len(CARDS) < 2 and 'GGML_VK_VISIBLE_DEVICES' not in os.environ and 'CUDA_VISIBLE_DEVICES' not in os.environ:
    os.environ['GGML_VK_VISIBLE_DEVICES'] = '0,0'
    devs = subprocess.run([os.path.join(BIN, 'llama-server'), '--list-devices'], capture_output=True, text=True).stdout
    CARDS = re.findall(r'^\s+(\w+\d+):', devs, re.M)
print('cards:', CARDS)
if len(CARDS) < 2: sys.exit('SKIP: needs two cards')

def cause(log):
    """the lines that say why it stopped, not the stack trace under them"""
    lines = [l for l in log.splitlines() if re.search(r'GGML_ASSERT|GGML_ABORT|ggml-.*:\d+: |unsupported|error|failed', l, re.I)]
    return ' | '.join(lines[:3])[:600] or log[-500:]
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
L, FF, H, KV, HD, BLOCK, K, R = 2, 96, 4, 2, 64, 8, 6, 12
TAPS = [0, NL - 1]     # ascending, so the target's features can stay on the card

def write_draft(kind):
    path = os.path.join(WORK, kind + '.gguf')
    w = GGUFWriter(path, 'dflash'); P = 'dflash.'
    for k, v in (('context_length', 1024), ('embedding_length', E), ('block_count', L), ('feed_forward_length', FF),
                 ('attention.head_count', H), ('attention.head_count_kv', KV), ('attention.key_length', HD),
                 ('attention.value_length', HD), ('rope.dimension_count', HD), ('block_size', BLOCK)):
        w.add_uint32(P + k, v)
    w.add_float32(P + 'attention.layer_norm_rms_epsilon', 1e-6); w.add_float32(P + 'rope.freq_base', 10000.0)
    w.add_array(P + 'target_layers', TAPS)
    for f in tr.fields.values():
        if f.name.startswith('tokenizer.'):
            t = f.types[0]
            w.add_array(f.name, f.contents()) if t == GGUFValueType.ARRAY else w.add_key_value(f.name, f.contents(), t)
    w.add_uint32('tokenizer.ggml.mask_token_id', V - 1)
    g = np.random.default_rng(7)
    def T(name, *ne, s=0.1, one=False):
        a = g.standard_normal(tuple(reversed(ne)))
        w.add_tensor(name, (1.0 + a * 0.1 if one else a * s).astype(np.float32))
    T('fc.weight', len(TAPS) * E, E); T('enc.output_norm.weight', E, one=True); T('output_norm.weight', E, one=True)
    if kind == 'dflash2':
        for k, v in (('conv_kernel_size', 3), ('conv_group_size', 16), ('selector_rank', R), ('selector_top_k', K)):
            w.add_uint32(P + k, v)
        T('selector_predecessor.weight', R, V, s=0.5); T('selector_successor.weight', R, V, s=0.5)
        T('selector_hidden.weight', E, R, s=0.5)
    if kind == 'dspine':
        C = 24
        w.add_uint32(P + 'selector_top_k', K); w.add_float32(P + 'dspine.bridge_eps', 1e-6); w.add_bool(P + 'attention.causal', True)
        T('dspine_codebook.weight', C, V, s=0.4); T('dspine_gate.weight', C, R, s=0.4); T('dspine_gate.bias', R, s=0.4)
        T('dspine_pred.weight', C, R, s=0.4); T('dspine_prev.weight', C, R, s=0.4)
    if kind.startswith('dspark'):
        VD = V // 2 if kind == 'dspark-d2t' else V
        T('markov_w1.weight', R, V, s=0.5); T('markov_w2.weight', R, VD, s=0.5)
        T('conf_proj.weight', E + R, 1); T('conf_proj.bias', 1)
        if kind == 'dspark-d2t':
            w.add_tensor('d2t', np.arange(0, 2 * VD, 2, dtype=np.int64)); T('output.weight', E, VD)
    if kind == 'lilicorr':
        F, M, S = 16, 48, BLOCK - 1
        for k, v in (('hidden_size', E), ('candidate_topk', K), ('num_heads', 2), ('num_layers', 1), ('factor_dim', F), ('mlp_hidden_size', M)):
            w.add_uint32('lilicorr.' + k, v)
        w.add_float32('lilicorr.vector_eps', 1e-6); w.add_float32('lilicorr.logit_scale', 5.0)
        Q = 'lilicorr.'
        def WB(n, *ne): T(n + '.weight', *ne); T(n + '.bias', ne[-1])
        WB(Q + 'pass_hidden_proj', E, E); WB(Q + 'context_proj', E, E)
        nb = L + 1
        T(f'blk.{nb}.ffn_norm.weight', 5, one=True); T(f'blk.{nb}.ffn_norm.bias', 5)
        WB(f'blk.{nb}.ffn_up', 5, E); WB(f'blk.{nb}.ffn_down', E, E)
        T(Q + 'slot_embedding.weight', E, S); T(Q + 'rank_embedding.weight', E, K)
        T(Q + 'attention_bias.bias', S * K, S * K, 2)
        b = f'blk.{L}.'
        T(b + 'attn_norm.weight', E, one=True); T(b + 'ffn_norm.weight', E, one=True)
        WB(Q + 'layers.0.attn.in_proj', E, 3 * E); WB(b + 'attn_output', E, E); WB(b + 'ffn_up', E, M); WB(b + 'ffn_down', M, E)
        T(Q + 'output_norm.weight', E, one=True); T(Q + 'anchor_norm.weight', E, one=True)
        WB(Q + 'factor_input_proj', 3 * E, E)
        for n in ('out_head', 'in_head', 'anchor_out_head'): WB(Q + n, E, F)
    for i in range(L):
        b = f'blk.{i}.'
        T(b + 'attn_norm.weight', E, one=True); T(b + 'ffn_norm.weight', E, one=True)
        T(b + 'attn_q.weight', E, H * HD); T(b + 'attn_k.weight', E, KV * HD); T(b + 'attn_v.weight', E, KV * HD)
        T(b + 'attn_output.weight', H * HD, E)
        T(b + 'attn_q_norm.weight', HD, one=True); T(b + 'attn_k_norm.weight', HD, one=True)
        T(b + 'ffn_gate.weight', E, FF); T(b + 'ffn_up.weight', E, FF); T(b + 'ffn_down.weight', FF, E)
        if kind == 'dflash2':
            for n in ('attn', 'ffn'):
                T(b + f'{n}_conv_base', E, 3, 2, s=0.3); T(b + f'{n}_conv_proj.weight', E, 2 * 3 * (E // 16))
        if kind == 'dspine':
            T(b + 'dspine_read.weight', E, 24, s=0.3); T(b + 'dspine_write.weight', R, E, s=0.6)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    return path

EXACT = os.environ.get('EXACT', '1') == '1'   # 0: one-chat split runs get the near-tie rule too (real cards)
KINDS = os.environ.get('KINDS', 'dflash,dflash2,dspark,dspark-d2t,lilicorr,dspine').split(',')
drafts = {k: write_draft(k) for k in KINDS}

# ---- 1. blocks against one card ------------------------------------------------------------------------------------
exe = os.path.join(WORK, 'dflash-split')
if os.environ.get('BLOCKS', '1') == '1': subprocess.run(['c++', '-O2', '-std=c++17', '-I', os.path.join(ROOT, 'include'), '-I', os.path.join(ROOT, 'ggml', 'include'),
                os.path.join(HERE, 'dflash-split.cpp'), '-L', BIN, '-lllama', '-lggml', '-lggml-base',
                '-Wl,-rpath,' + BIN, '-o', exe], check=True)
def block(kind, n_seq, dt, dd):
    out = os.path.join(WORK, 'block.bin')
    r = subprocess.run([exe, target, drafts[kind], out, str(n_seq), str(BLOCK), dt, dd], capture_output=True, text=True)
    if r.returncode: return None, cause(r.stderr) or str(r.returncode)
    raw = open(out, 'rb').read(); s, rows, e, v = np.frombuffer(raw[:16], np.int32)
    a = np.frombuffer(raw[16:], np.float32).astype(np.float64)
    n = s * rows
    return (a[:n * e].reshape(n, e), a[n * e:].reshape(n, v)), ''
def off(a, b):
    """the largest difference, as a part of the largest value"""
    m = np.isfinite(a) & np.isfinite(b)
    if (np.isfinite(a) != np.isfinite(b)).any(): return np.inf
    return np.abs(a[m] - b[m]).max() / max(1.0, np.abs(a[m]).max()) if m.any() else 0.0
def off_picks(h, hr, words, tol):
    """DFlash2: K candidates per row, then their K x K scores. Rows may hold other candidates only where the K-th best word is a near-tie"""
    worst = 0.0
    for x, y, w in zip(h, hr, words):
        if set(x[:K].astype(int)) != set(y[:K].astype(int)):
            top = np.sort(w[np.isfinite(w)])[::-1]
            if top[K - 1] - top[K] > 2 * tol * max(1.0, np.abs(top).max()): return np.inf
            continue
        worst = max(worst, off(np.sort(x[K:K + K * K]), np.sort(y[K:K + K * K])))
    return worst
for kind in KINDS if os.environ.get('BLOCKS', '1') == '1' else []:
    if kind == 'lilicorr': continue     # its lattice needs the server's context rows: checked below
    for n_seq in (1, 3):
        refs = {}
        for dd in ('0', 'cpu'):         # the processor rounds differently from a card, split or not
            refs[dd], why = block(kind, n_seq, '0', dd)
            check(f'{kind}, {n_seq} chat(s): one card, guesser on {dd}', refs[dd] is not None, why)
        for dt, dd, tag in (('0,1', '0,1', 'both split'), ('0,1', '0', 'target split, guesser on card 0'), ('0,1', 'cpu', 'target split, guesser on the processor')):
            got, why = block(kind, n_seq, dt, dd); ref = refs['cpu' if dd == 'cpu' else '0']
            if kind == 'dspine':
                check(f'{kind}, {n_seq} chat(s): {tag}: refused with a reason', got is None and 'DSpine' in why, why)
                continue
            if ref is None or got is None:
                check(f'{kind}, {n_seq} chat(s): {tag}', False, why); continue
            # a real card may round more coarsely than the processor (Vulkan multiplies in 16 bit), and a split adds the
            # parts up in another order: with EXACT=0 a split may be off by twice what the card is off from the processor
            rounding = off(refs['0'][1], refs['cpu'][1]) if refs['0'] and refs['cpu'] else 0.0
            tol = 2e-3 if EXACT else max(2e-3, 2 * rounding)
            words = off(got[1], ref[1])
            picks = off_picks(got[0], ref[0], ref[1], tol) if kind == 'dflash2' else off(got[0], ref[0])
            why = f'word scores off by {words:.2g}, guesses by {picks:.2g}, card against processor {rounding:.2g}'
            check(f'{kind}, {n_seq} chat(s): {tag}: the guesses of the unsplit run', words < tol and picks < tol, why)
            if not EXACT: print('   ' + why)

# ---- 2. the server --------------------------------------------------------------------------------------------------
PROMPTS = ['hello world this is', 'one two three four five six seven eight nine ten eleven twelve', 'a b c a b c a b', 'the quick brown fox']
def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0)); return s.getsockname()[1]
MOVE = 0.02   # one card without a split, 4 chats, with against without a guesser: a word's score moves by up to 0.0155
def run(tag, np_, args, split=True, guppi=False, brain=target):
    port = free_port()
    base = f'http://127.0.0.1:{port}'
    log = os.path.join(WORK, f'{tag}.log')
    p = subprocess.Popen([os.path.join(BIN, 'llama-server'), '-m', brain, '-np', str(np_), '-t', '2',
                          *([] if guppi else ['-c', str(1024 * np_), '-fa', 'on', '-ngl', '99', '--fit', 'off']), *(['-sm', 'tensor'] if split else ['-sm', 'layer', '-dev', CARDS[0]]), '--port', str(port)] + args,
                         stdout=subprocess.DEVNULL, stderr=open(log, 'w'),
                         env={**os.environ, 'LLAMA_GUPPI': '1', 'LLAMA_GUPPI_DEBUG': '1', 'LLAMA_GUPPI_STEP_MAX': '2048'} if guppi else None)
    out = None
    try:
        for _ in range(400):
            try: urllib.request.urlopen(base + '/health', timeout=1).read(); break
            except Exception:
                if p.poll() is not None: break
                time.sleep(0.3)
        if p.poll() is None:
            def ask(pr):
                body = {'prompt': pr, 'n_predict': 48, 'temperature': 0.0, 'cache_prompt': False, 'n_probs': 2}
                d = json.loads(urllib.request.urlopen(urllib.request.Request(base + '/completion', json.dumps(body).encode(),
                               {'Content-Type': 'application/json'}), timeout=600).read())
                return [(c['id'], c['top_logprobs']) for c in d['completion_probabilities']], d.get('timings', {}).get('draft_n', 0)
            with ThreadPoolExecutor(np_) as ex: out = list(ex.map(ask, PROMPTS))
    except Exception as e:
        out = None; print('  ', tag, e)
    finally:
        p.terminate()
        try: p.wait(timeout=30)
        except subprocess.TimeoutExpired: p.kill(); p.wait()
    return out, open(log, errors='replace').read()
def same(got, want, exact):
    """'' when the words match; else what differs. ties: near-ties let through"""
    if not got or not want: return 'no answer'
    for i, ((g, _), (w, _)) in enumerate(zip(got, want)):
        if len(g) != len(w): return f'prompt {i}: {len(g)} words, not {len(w)}'
        k = next((k for k in range(len(w)) if g[k][0] != w[k][0]), None)
        if k is None: continue
        a, b = ({c['id']: c['logprob'] for c in t[1]} for t in (g[k], w[k]))
        moved = max(abs(a[t] - b[t]) for t in a) if set(a) == set(b) else 9.0
        if exact or moved > MOVE: return f'prompt {i}, word {k}: {g[k]} not {w[k]}'
        print(f'  near-tie: prompt {i}, word {k}, scores moved by {moved:.4f}, the best two {abs(w[k][1][0]["logprob"] - w[k][1][1]["logprob"]):.4f} apart')
    return ''
one = {}
one[''], log = run('one-ref', 1, [], split=False)
check('server, one card, no guesser', one[''] is not None, cause(log))
for t in ('q8_0', 'q4_0'):         # 0486: a quantized chat memory with one K/V head
    kv = ['-ctk', t, '-ctv', t]
    want, _ = run(f'one-{t}', 1, kv, split=False)
    got, log = run(f'split-{t}', 1, kv)
    why = same(got, want, EXACT)
    check(f'server, {t} chat memory, split: one card\'s words', not why, why + cause(log))
SERVER = [k for k in KINDS if k != 'dspine']
def spec(kind):
    return ['-md', drafts[kind], '--spec-type', 'draft-dspark' if kind.startswith('dspark') else 'draft-dflash',
            '--spec-draft-n-max', '7', '-ngld', '99']
for kind in SERVER:
    for dd in ('0', 'cpu'):
        one[kind + dd], log = run(f'one-{kind}-{dd}', 1, spec(kind) + (['-devd', 'none'] if dd == 'cpu' else []), split=False)
        why = same(one[kind + dd], one[''], False)
        check(f'server, one card, {kind}, guesser on {dd}: the words without a guesser', not why, why + cause(log))
for np_ in [int(c) for c in os.environ.get('CHATS', '1,4').split(',') if c]:
    o, log = run(f'ref-{np_}', np_, [])
    why = same(o, one[''], EXACT and np_ == 1)
    check(f'server, {np_} chat(s), split, no guesser: one card\'s words', not why, why + cause(log))
    for kind in SERVER:
        for tag, extra in (('split', []), ('card0', ['-devd', CARDS[0]]), ('cpu', ['-devd', 'none'])):
            o, log = run(f'{kind}-{tag}-{np_}', np_, spec(kind) + extra)
            n = sum(d for _, d in o) if o else 0
            why = same(o, one[kind + ('cpu' if tag == 'cpu' else '0')], EXACT and np_ == 1)
            check(f'server, {np_} chat(s), split, {kind}, guesser {tag}: drafts, one card\'s words', n > 0 and not why, f'{n} drafted; {why} ' + cause(log))
# ---- 3. GUPPI plans the split ----------------------------------------------------------------------------------------
# the same brain with a longer native chat (GUPPI plans no f16 chat for one under 4096)
long_ = os.path.join(WORK, 'qwen3-long.gguf')
shutil.copy(target, long_)
r = GGUFReader(long_, 'r+')
f = r.fields['qwen3.context_length']; f.parts[f.data[0]][0] = 32768
r.data.flush(); del r, f
for tag, extra, ref in [('no guesser', [], '')] + [
        (f'{k}, {w}', spec(k) + x, k + '0') for k in SERVER for w, x in (('split', []), ('guesser on card 0', ['-devd', CARDS[0]]))]:
    o, log = run('guppi-' + re.sub(r'\W+', '-', tag), 1, extra, guppi=True, brain=long_)
    why = same(o, one[ref], False)
    m = re.search(r'the plan measured (\d+) MiB for the card\(s\); the load holds (\d+) MiB', log)
    rows = {c for c in CARDS if re.search(rf'loaded brain {c}:', log)}
    check(f'GUPPI, split, {tag}: planned, counted on every card, the same words',
          not why and 'LLAMA_GUPPI NOT USED' not in log and 'measuring' not in ''.join(re.findall(r'.*failed.*', log)) and rows == set(CARDS)
          and m is not None and abs(int(m[1]) - int(m[2])) <= 40, f'{why} {m and m[0]} {sorted(rows)} ' + cause(log))
# ---- 4. 0567, 0568: GUPPI on one card: a DFlash guesser reads in small steps inside the brain's working memory --------------
os.environ.pop('LLAMA_DFLASH_ROWS_EARLY', None)   # GUPPI sets it
for kind in [k for k in SERVER if not k.startswith('dspark')]:
    for lean in ('1', '0'):
        os.environ['LLAMA_GUPPI_GUESSER_LEAN'] = lean
        o, log = run(f'guppi-one-{kind}-lean{lean}', 1, spec(kind) + ['-lv', '4'], split=False, guppi=True, brain=long_)
        why = same(o, one[kind + '0'], False)
        shared = "this context runs in the main brain's working memory" in log and "working memory NOT SHARED" not in log
        said = 'works in the main brain\'s memory' in log
        kept = 'the working memory stays as it is' in log   # 0568: not made again at the first prompt
        check(f'GUPPI, one card, {kind}, lean {lean}: ' + ('shared, ' if lean == '1' else 'not shared, ') + 'drafts, the same words',
              not why and sum(d for _, d in o or []) > 0 and shared == said == kept == (lean == '1'), f'{why} shared {shared} said {said} kept {kept} ' + cause(log))
    del os.environ['LLAMA_GUPPI_GUESSER_LEAN']
print('FAILED' if fails else 'ALL PASSED', fails)
sys.exit(fails > 0)
