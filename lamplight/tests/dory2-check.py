#!/usr/bin/env python3
# Lamplight 0487/0488 test: Dory 2.0 (looped delta net, attention and MLP) with NVIDIA's own GGUF.
#   - with a reference build (ggml-org/llama.cpp PR #32766): the same next-word odds at 1 to 4 loops in both cache modes,
#     whole steps and small ones (llama-perplexity --kl-divergence against the reference's logits)
#   - llama-imatrix has an entry for every matrix but the word table and the conv kernels, summed over every loop
#   - llama-quantize takes a type of its own for every kind of matrix (--tensor-type-file), and the result still scores
#   python3 lamplight/tests/dory2-check.py <build>/bin <Dory 2.0 GGUF> [reference build/bin or ''] [work folder] [-- extra engine flags]
# The extra flags go to our side only, e.g. `-- --device Vulkan0 -ngl 99`.
#   DORY2_STEPS   what to do, default "kld1 kld2 kld3 kld4 imatrix quantize words2" (quantize reads the work folder's imatrix)
#   DORY2_CTX, DORY2_CHUNKS, DORY2_UBATCH   the scored text, default 3 pieces of 128 words in steps of 32
#   words<N>: llama-server answers three prompts at N loops, greedy, one of them long; words, odds and speeds next to the reference's
import json, os, re, socket, subprocess, sys, tempfile, time, urllib.request
args, extra = sys.argv[1:], []
if '--' in args: extra, args = args[args.index('--') + 1:], args[:args.index('--')]
if len(args) < 2: sys.exit('usage: dory2-check.py <build>/bin <gguf> [reference bin] [work folder] [-- flags]')
BIN, GGUF = args[0], args[1]
REF = args[2] if len(args) > 2 else ''
WORK = args[3] if len(args) > 3 else tempfile.mkdtemp(prefix='dory2-')
os.makedirs(WORK, exist_ok=True)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'llama.cpp', 'gguf-py'))
from gguf import GGUFReader
fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why else ''), flush=True)
    fails += not ok

STEPS = os.environ.get('DORY2_STEPS', 'kld1 kld2 kld3 kld4 imatrix quantize words2').split()
CTX, CHUNKS, UB = (os.environ.get(k, d) for k, d in (('DORY2_CTX', '128'), ('DORY2_CHUNKS', '3'), ('DORY2_UBATCH', '32')))
text = os.path.join(WORK, 'text.txt')
open(text, 'w').write(open(os.path.join(ROOT, 'lamplight', 'ENGINE-MAP.md')).read()[:200000])
SIZE = ['-c', CTX, '-b', CTX, '-ub', UB]
def run(bin_dir, tool, *a):
    p = subprocess.run([os.path.join(bin_dir, tool), *a], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
    return p.returncode, p.stdout
def loops(n, mode='per_loop'):
    return ['--override-kv', f'dory2.num_loops=int:{n},dory2.recurrent_kv_cache_mode=str:{mode}']
def base_of(n, mode):
    base = os.path.join(WORK, f'base-{n}-{mode}.bin')
    if REF and not os.path.exists(base):
        rc, out = run(REF, 'llama-perplexity', '-m', GGUF, *loops(n, mode), *SIZE, '--chunks', CHUNKS, '-f', text, '--kl-divergence-base', base)
        if rc: print(out[-2000:]); os.path.exists(base) and os.remove(base)
    return base
def kld(model, base, n, mode, *a):
    rc, out = run(BIN, 'llama-perplexity', '-m', model, *loops(n, mode), *SIZE, '--kl-divergence-base', base, '--kl-divergence', *a, *extra)
    m, t = re.search(r'Mean +KLD: +(-?[\d.]+)', out), re.search(r'Same top p: +([\d.]+)', out)
    return (float(m[1]), float(t[1])) if rc == 0 and m and t else (9.0, 0.0)

for n in (1, 2, 3, 4):
    for mode in ('per_loop', 'last_loop') if REF and f'kld{n}' in STEPS else ():
        if n == 1 and mode == 'last_loop': continue
        k = kld(GGUF, base_of(n, mode), n, mode)
        check(f'{n} loops, {mode}: the reference\'s odds', abs(k[0]) < 2e-3 and k[1] > 98, f'KLD {k[0]}, same top word {k[1]}%')

mats = [t.name for t in GGUFReader(GGUF).tensors if sum(d > 1 for d in t.shape) == 2]
want = {n for n in mats if n != 'token_embd.weight' and 'ssm_conv1d' not in n}
im = os.path.join(WORK, 'imatrix.gguf')
if 'imatrix' in STEPS:
    rc, out = run(BIN, 'llama-imatrix', '-m', GGUF, *loops(4), *SIZE, '--chunks', '2', '--process-output', '-f', text, '-o', im, *extra)
    T = {t.name: t.data.ravel() for t in GGUFReader(im).tensors} if rc == 0 else {}
    miss = [n for n in want if n + '.in_sum2' not in T]
    check(f'imatrix: an entry for each of the {len(want)} matrices', rc == 0 and not miss, f'{len(miss)} missing {miss[:3]}')
    if not miss:
        count = lambda n: int(T[n + '.counts'][0])
        check('imatrix: every loop is summed', count('state_update.weight') == 4*count('blk.0.attn_q.weight') and count('loop_cond_up.weight') == 4*2*-(-int(CTX)//int(UB)),
              f'{count("blk.0.attn_q.weight")} rows in an input layer, {count("state_update.weight")} in state_update')

types = os.path.join(WORK, 'types.txt')
plan = {'loop_cond_up': 'iq2_xxs', 'loop_cond_down': 'iq2_xs', 'loop_entry_beta': 'iq2_s', 'loop_entry_gamma': 'iq3_xxs', 'loop_exit_gate': 'iq3_s',
        'loop_input_mix': 'iq4_xs', 'state_update': 'q4_k', 'blk.14.loop_gamma': 'iq2_xxs', 'blk.14.loop_adapter_up': 'iq2_xs', 'blk.14.loop_adapter_down': 'q3_k',
        'blk.14.loop_adapter_gate': 'q6_k', 'blk.0.attn_k': 'iq2_xxs', 'blk.0.ssm_alpha': 'iq2_s', 'blk.0.ssm_beta': 'iq3_s', 'blk.0.attn_gate': 'q3_k', 'blk.0.attn_q': 'iq4_xs',
        'blk.0.ssm_out': 'q5_k', 'blk.12.attn_output': 'iq2_xs', 'output': 'q6_k'}
open(types, 'w').write(''.join('^' + re.escape(k) + '\\.weight=' + v + '\n' for k, v in plan.items()))
q = os.path.join(WORK, 'mixed.gguf')
if 'quantize' in STEPS:
    rc, out = run(BIN, 'llama-quantize', '--imatrix', im, '--tensor-type-file', types, GGUF, q, 'Q8_0')
    got = {t.name: t.tensor_type.name.lower() for t in GGUFReader(q).tensors} if rc == 0 else {}
    bad = [k for k, v in plan.items() if got.get(k + '.weight') != v]
    check('quantize: every matrix kind takes its own type', rc == 0 and not bad, str(bad))
    small = [t for t, ty in got.items() if t not in want and t != 'token_embd.weight' and ty != 'f32']
    check('quantize: norms, biases and conv kernels stay F32', rc == 0 and not small, str(small[:3]))
    if REF and rc == 0:
        k = kld(q, base_of(2, 'per_loop'), 2, 'per_loop')
        check('the mixed file scores against the full one', 0 < k[0] < 0.5, f'KLD {k[0]}, same top word {k[1]}%')

PROMPTS = [('short', 'Write a Python function that merges two sorted lists, then explain it.', 128), ('story', 'The lighthouse keeper opened the old book and', 128),
           ('long', open(text).read()[:int(os.environ.get('DORY2_LONG', '4000'))] + '\n\nIn short, the text above says that', 64)]
def serve(bin_dir, n, flags):
    with socket.socket() as so: so.bind(('127.0.0.1', 0)); port = so.getsockname()[1]
    log = open(os.path.join(WORK, f'server-{"ours" if bin_dir == BIN else "ref"}-{n}.log'), 'w')
    p = subprocess.Popen([os.path.join(bin_dir, 'llama-server'), '-m', GGUF, *loops(n), '-c', '32768', '-np', '1', '--port', str(port), *flags], stdout=log, stderr=log)
    res = {}
    try:
        for _ in range(600):
            try: urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2).read(); break
            except Exception:
                if p.poll() is not None: return res
                time.sleep(0.5)
        for name, prompt, n_out in PROMPTS:
            body = json.dumps(dict(prompt=prompt, n_predict=n_out, temperature=0, n_probs=3, ignore_eos=True, cache_prompt=False)).encode()
            d = json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/completion', body, {'Content-Type': 'application/json'}), timeout=900))
            t = d['timings']
            res[name] = ([(c['id'], [x['logprob'] for x in c['top_logprobs']]) for c in d['completion_probabilities']], t['prompt_n'], t['prompt_per_second'], t['predicted_per_second'])
    finally: p.kill(); p.wait()
    return res
for n in (1, 2, 3, 4):
    if f'words{n}' not in STEPS: continue
    ours = serve(BIN, n, extra); ref = serve(REF, n, []) if REF else {}
    check(f'{n} loops: llama-server answers', len(ours) == len(PROMPTS))
    for name, (w, n_in, rd, wr) in ours.items():
        print(f'     {name}: {n_in} words read at {rd:.0f}/s, written at {wr:.1f}/s' + (f'; reference {ref[name][2]:.0f}/s, {ref[name][3]:.1f}/s' if name in ref else ''))
        if name not in ref: continue
        r = ref[name][0]
        split = next((i for i in range(min(len(w), len(r))) if w[i][0] != r[i][0]), None)
        # two builds add in another order, so a near tie between two words may fall the other way; anything else is a fault
        tie = split is not None and r[split][1][0] - r[split][1][1] < 0.05
        check(f'{n} loops, {name}: the reference\'s words', split is None or tie, 'all the same' if split is None else f'split at {split}, gap {r[split][1][0] - r[split][1][1]:.3f}')
print('all passed' if not fails else f'{fails} failed')
sys.exit(1 if fails else 0)
