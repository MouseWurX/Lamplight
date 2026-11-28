#!/usr/bin/env python3
# Lamplight 0154 test: LLAMA_SPEC_TREE=N tree guesses (other paths from ngram-suffix, checked in the same pass).
#   python3 lamplight/tests/spec-tree.py <Lamplight checkout, built with LLAMA_BUILD_TESTS=ON> [work folder]
# Tiny random brains from llama.cpp's tests/test-llama-archs, nothing downloaded: a plain-attention qwen3 (branches
# share the draft's tokens) and an 8-layer inkling2 (attention + short convolutions, so each branch is written whole
# with its own copy of the running state), and a gemma3 (plain attention with a sliding window: two caches). Their random words repeat with small changes, so the suffix store's vote
# splits now and then. Checks, for both brains:
#   - greedy words with tree guesses are the words with plain suffix guesses, and the words without guesses as far as
#     both go wherever plain suffix guesses write those too (on these tiny brains a run with guesses can stop a few
#     words sooner, and a bigger checking batch can round a near tie the other way: that is so before this patch)
#   - other paths are made and checked, and some of them win
#   - a sampled answer (temperature 0.8, fixed seed) is the same with and without tree guesses
#   - with the prompt cache, chats that pick up an earlier one write the words of plain suffix guesses (no leftovers)
#   - next to DSpark (Inkling 2's guesser, a tiny random draft): its head makes other paths, words unchanged; with
#     ngram-suffix first, other paths win and DSpark is handed the winning path's rows
#   - the key is refused, with its reason, next to a second slot and without ngram-suffix or DSpark
# How much faster a real brain writes is measured on the PC, not here.
import hashlib, json, os, subprocess, sys, tempfile, time, urllib.request
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: spec-tree.py <Lamplight checkout, built> [work folder]')
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='tree-')
BIN = os.path.join(SRC, 'build', 'bin')
os.makedirs(WORK, exist_ok=True)
env_tla = {**os.environ, 'TLA_FF': '64', 'TLA_LAYERS': '8', 'TLA_EXPERTS': '32', 'TLA_USED': '4'}
# (brain, file, seed): seeds whose random words split the suffix vote now and then; gemma3 = plain attention with a
# sliding window (two caches), checked for the same words only
BRAINS = {}
for arch, fname, seed in (('qwen3', 'qwen3-dense.gguf', 5), ('inkling2', 'inkling2-moe.gguf', 2), ('gemma3', 'gemma3-dense.gguf', 5)):
    d = os.path.join(WORK, f'{arch}-s{seed}')
    os.makedirs(d, exist_ok=True)
    if not os.path.exists(os.path.join(d, fname)):
        subprocess.run([os.path.join(BIN, 'test-llama-archs'), '-a', f'^{arch}$', '-d', '0.4', '-s', str(seed), '-o', d + os.sep],
                       env=env_tla, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    BRAINS[arch] = os.path.join(d, fname)
TREE = {'LLAMA_SPEC_TREE': '3', 'LLAMA_SPEC_TREE_MIN': '0.1'}

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''))
    fails += not ok

PROMPTS = [' '.join(f'w{(i * 7) % 13}' for i in range(40)), 'a b c d a b c e a b c d a b c e a b', ' '.join(f'w{(i * 7) % 13}' for i in range(40))]
port = [50460]
def serve(brain, env, spec, prompts=PROMPTS, temp=0.0, np_=1, cache=False):
    port[0] += 1
    log = os.path.join(WORK, f'server-{port[0]}.txt')
    p = subprocess.Popen([os.path.join(BIN, 'llama-server'), '-m', brain, '--port', str(port[0]), '-c', '4096', '-np', str(np_), '-t', '2', *spec],
                         stdout=subprocess.DEVNULL, stderr=open(log, 'w'), env={**os.environ, **env})
    res = []
    try:
        for _ in range(300):
            try:
                urllib.request.urlopen(f'http://127.0.0.1:{port[0]}/health', timeout=1); break
            except Exception:
                time.sleep(0.3)
        for pr in prompts:
            body = json.dumps({'prompt': pr, 'n_predict': 256, 'temperature': temp, 'seed': 7, 'cache_prompt': cache, 'return_tokens': True})
            req = urllib.request.Request(f'http://127.0.0.1:{port[0]}/completion', data=body.encode(), headers={'Content-Type': 'application/json'})
            r = json.load(urllib.request.urlopen(req, timeout=900))
            t = r.get('timings', {})
            res.append({'md5': hashlib.md5(r['content'].encode()).hexdigest(), 'toks': r.get('tokens') or [], 'draft': t.get('draft_n') or 0, 'kept': t.get('draft_n_accepted') or 0,
                        'alts': t.get('draft_tree_alts') or 0, 'won': t.get('draft_tree_won') or 0, 'n': t.get('predicted_n') or 0})
    finally:
        p.terminate(); p.wait()
    return res, open(log, encoding='utf-8', errors='replace').read()

def same(a, b):
    n = min(len(a['toks']), len(b['toks']))
    return n > 100 and a['toks'][:n] == b['toks'][:n]

for name, brain in BRAINS.items():
    plain, _ = serve(brain, {}, ['--spec-type', 'none'])
    suf, _ = serve(brain, {}, ['--spec-type', 'ngram-suffix'])
    tree, log = serve(brain, {**TREE, 'LLAMA_TRACE': '1'}, ['--spec-type', 'ngram-suffix'])
    check(f'{name}: tree guesses are on', 'tree guesses on (LLAMA_SPEC_TREE)' in log, log[-400:])
    for i in range(len(PROMPTS)):
        check(f'{name} chat {i + 1}: the words of plain suffix guesses', tree[i]['md5'] == suf[i]['md5'], f"{tree[i]['n']} vs {suf[i]['n']} words")
        if same(suf[i], plain[i]):
            check(f'{name} chat {i + 1}: the words without guesses as far as both go', same(tree[i], plain[i]), f"{tree[i]['n']} vs {plain[i]['n']} words")
        else:
            print(f'INFO {name} chat {i + 1}: plain suffix guesses already write other words than no guesses here (rounding of bigger batches, not this patch)')
    alts = sum(r['alts'] for r in tree); won = sum(r['won'] for r in tree)
    if name != 'gemma3':
        check(f'{name}: other paths are made and checked', alts > 0, f"{[(r['n'], r['kept'], r['alts']) for r in tree]}")
        check(f'{name}: some other paths win', won > 0, f"{[(r['n'], r['kept'], r['alts'], r['won']) for r in tree]}")
    steps_s = sum(r['n'] - r['kept'] for r in suf); steps_t = sum(r['n'] - r['kept'] for r in tree)
    print(f'INFO {name}: checks (target passes) plain suffix {steps_s}, tree {steps_t}; kept {sum(r["kept"] for r in suf)} vs {sum(r["kept"] for r in tree)}; other paths {alts}, won {won}')
    # chats that pick up the cached chat (the prompt cache), where branch leftovers would show
    follow = [PROMPTS[0], PROMPTS[0] + ' w3 w9', PROMPTS[1], PROMPTS[0] + ' w3 w9 w1']
    cs, _ = serve(brain, {}, ['--spec-type', 'ngram-suffix'], follow, 0.0, 1, True)
    ct, _ = serve(brain, TREE, ['--spec-type', 'ngram-suffix'], follow, 0.0, 1, True)
    check(f'{name}: with the prompt cache, follow-on chats write the words of plain suffix guesses', [r['md5'] for r in cs] == [r['md5'] for r in ct])
    sp, _ = serve(brain, {}, ['--spec-type', 'none'], PROMPTS[:2], 0.8)
    st, _ = serve(brain, TREE, ['--spec-type', 'ngram-suffix'], PROMPTS[:2], 0.8)
    check(f'{name}: sampled (0.8, fixed seed) the same with tree guesses', all(same(a, b) for a, b in zip(sp, st)), f"{[r['n'] for r in sp]} {[r['n'] for r in st]}")

# DSpark (Inkling 2's guesser): its head's runner-up starts other paths. The tiny Inkling DSpark draft is the one
# inkling-dspark.py writes (run here into a folder of its own when it isn't there yet); its random guesses are rarely
# kept, so ngram-suffix goes first next to it, as Bob can run them, and the winning path's rows reach DSpark
dsd = os.path.join(WORK, 'dspark')
if not os.path.exists(os.path.join(dsd, 'ink-draft.gguf')):
    subprocess.run([sys.executable, os.path.join(SRC, 'lamplight', 'tests', 'inkling-dspark.py'), SRC, dsd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
ink, dft = os.path.join(dsd, 'inkling2-moe.gguf'), os.path.join(dsd, 'ink-draft.gguf')
if os.path.exists(dft):
    DS = ['-md', dft, '--spec-draft-n-max', '7', '--no-spec-draft-backend-sampling']
    plain, _ = serve(ink, {}, ['--spec-type', 'none'])
    lone, _ = serve(ink, {}, ['--spec-type', 'draft-dspark'] + DS)
    # the random head is nearly flat, so its runner-up is rarely likely: a low bar here
    lone_t, log = serve(ink, {**TREE, 'LLAMA_SPEC_TREE_MIN': '0.03'}, ['--spec-type', 'draft-dspark'] + DS)
    check('DSpark: tree guesses are on next to it', 'tree guesses on (LLAMA_SPEC_TREE)' in log, log[-400:])
    check('DSpark alone: its head makes other paths', sum(r['alts'] for r in lone_t) > 0)
    check('DSpark alone: the words of DSpark without a tree', [r['md5'] for r in lone] == [r['md5'] for r in lone_t])
    both, _ = serve(ink, {}, ['--spec-type', 'ngram-suffix,draft-dspark'] + DS)
    both_t, _ = serve(ink, TREE, ['--spec-type', 'ngram-suffix,draft-dspark'] + DS)
    check('suffix + DSpark: the words without a tree', [r['md5'] for r in both] == [r['md5'] for r in both_t])
    check('suffix + DSpark: other paths win', sum(r['won'] for r in both_t) > 0, f"{[(r['alts'], r['won']) for r in both_t]}")
    for i in range(len(PROMPTS)):
        if same(both[i], plain[i]):
            check(f'suffix + DSpark chat {i + 1}: the words without guesses as far as both go', same(both_t[i], plain[i]))
    print(f"INFO DSpark alone: kept {sum(r['kept'] for r in lone)} vs {sum(r['kept'] for r in lone_t)} with a tree "
          f"(other paths {sum(r['alts'] for r in lone_t)}, won {sum(r['won'] for r in lone_t)}); suffix + DSpark: other paths "
          f"{sum(r['alts'] for r in both_t)}, won {sum(r['won'] for r in both_t)}")
else:
    check('DSpark: the tiny draft was written by inkling-dspark.py', False)

_, log = serve(BRAINS['qwen3'], {'LLAMA_SPEC_TREE': '2'}, ['--spec-type', 'ngram-suffix'], PROMPTS[:1], 0.0, 2)
check('refused next to a second slot, with its reason', 'NOT USED: it needs one slot' in log)
_, log = serve(BRAINS['qwen3'], {'LLAMA_SPEC_TREE': '2'}, ['--spec-type', 'ngram-mod'], PROMPTS[:1])
check('refused without ngram-suffix or DSpark, with its reason', 'NOT USED: it needs --spec-type ngram-suffix or draft-dspark' in log)
print('ALL PASS' if fails == 0 else f'{fails} FAILED')
sys.exit(1 if fails else 0)
