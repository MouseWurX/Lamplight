#!/usr/bin/env python3
# Lamplight 0487/0488 test: Dory 2.0 (looped delta net, attention and MLP) with NVIDIA's own GGUF.
#   - with a reference build (ggml-org/llama.cpp PR #32766): the same next-word odds at 1 to 4 loops in both cache modes,
#     whole steps and small ones (llama-perplexity --kl-divergence against the reference's logits)
#   - llama-imatrix has an entry for every matrix but the word table and the conv kernels, summed over every loop
#   - llama-quantize takes a type of its own for every kind of matrix (--tensor-type-file), and the result still scores
#   python3 lamplight/tests/dory2-check.py <build>/bin <Dory 2.0 GGUF> [reference build/bin or ''] [work folder] [-- extra engine flags]
# The extra flags go to our side only, e.g. `-- --device Vulkan0 -ngl 99`.
import os, re, subprocess, sys, tempfile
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

text = os.path.join(WORK, 'text.txt')
open(text, 'w').write(open(os.path.join(ROOT, 'lamplight', 'TRAINABLE-ARCH-MAP.md')).read()[:12000])
def run(bin_dir, tool, *a):
    p = subprocess.run([os.path.join(bin_dir, tool), *a], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
    return p.returncode, p.stdout
def loops(n, mode='per_loop'):
    return ['--override-kv', f'dory2.num_loops=int:{n},dory2.recurrent_kv_cache_mode=str:{mode}']
def kld(model, base, n, mode, *a):
    rc, out = run(BIN, 'llama-perplexity', '-m', model, *loops(n, mode), '-c', '128', '-b', '128', '--kl-divergence-base', base, '--kl-divergence', *a, *extra)
    m, t = re.search(r'Mean +KLD: +(-?[\d.]+)', out), re.search(r'Same top p: +([\d.]+)', out)
    return (float(m[1]), float(t[1])) if rc == 0 and m and t else (9.0, 0.0)

for n, mode in [(1, 'per_loop')] + [(n, m) for n in (2, 3, 4) for m in ('per_loop', 'last_loop')]:
    base = os.path.join(WORK, f'base-{n}-{mode}.bin')
    if REF:
        rc, out = run(REF, 'llama-perplexity', '-m', GGUF, *loops(n, mode), '-c', '128', '-b', '128', '-ub', '32', '--chunks', '3', '-f', text, '--kl-divergence-base', base)
        k = kld(GGUF, base, n, mode, '-ub', '32')
        check(f'{n} loops, {mode}: the reference\'s odds', rc == 0 and abs(k[0]) < 1e-3 and k[1] > 99, f'KLD {k[0]}, same top word {k[1]}%')

mats = [t.name for t in GGUFReader(GGUF).tensors if sum(d > 1 for d in t.shape) == 2]
want = {n for n in mats if n != 'token_embd.weight' and 'ssm_conv1d' not in n}
im = os.path.join(WORK, 'imatrix.gguf')
rc, out = run(BIN, 'llama-imatrix', '-m', GGUF, *loops(4), '-c', '128', '-b', '128', '--chunks', '2', '--process-output', '-f', text, '-o', im, *extra)
T = {t.name: t.data.ravel() for t in GGUFReader(im).tensors} if rc == 0 else {}
miss = [n for n in want if n + '.in_sum2' not in T]
check(f'imatrix: an entry for each of the {len(want)} matrices', rc == 0 and not miss, f'{len(miss)} missing {miss[:3]}')
if not miss:
    count = lambda n: int(T[n + '.counts'][0])
    check('imatrix: every loop is summed', count('state_update.weight') == 4*count('blk.0.attn_q.weight') and count('loop_cond_up.weight') == 4*2,
          f'{count("blk.0.attn_q.weight")} rows in an input layer, {count("state_update.weight")} in state_update')

types = os.path.join(WORK, 'types.txt')
plan = {'loop_cond_up': 'iq2_xxs', 'loop_cond_down': 'iq2_xs', 'loop_entry_beta': 'iq2_s', 'loop_entry_gamma': 'iq3_xxs', 'loop_exit_gate': 'iq3_s',
        'loop_input_mix': 'iq4_xs', 'state_update': 'q4_k', 'blk.14.loop_gamma': 'iq2_xxs', 'blk.14.loop_adapter_up': 'iq2_xs', 'blk.14.loop_adapter_down': 'q3_k',
        'blk.14.loop_adapter_gate': 'q6_k', 'blk.0.attn_k': 'iq2_xxs', 'blk.0.ssm_alpha': 'iq2_s', 'blk.0.ssm_beta': 'iq3_s', 'blk.0.attn_gate': 'q3_k', 'blk.0.attn_q': 'iq4_xs',
        'blk.0.ssm_out': 'q5_k', 'blk.12.attn_output': 'iq2_xs', 'output': 'q6_k'}
open(types, 'w').write(''.join('^' + re.escape(k) + '\\.weight=' + v + '\n' for k, v in plan.items()))
q = os.path.join(WORK, 'mixed.gguf')
rc, out = run(BIN, 'llama-quantize', '--imatrix', im, '--tensor-type-file', types, GGUF, q, 'Q8_0')
got = {t.name: t.tensor_type.name.lower() for t in GGUFReader(q).tensors} if rc == 0 else {}
bad = [k for k, v in plan.items() if got.get(k + '.weight') != v]
check('quantize: every matrix kind takes its own type', rc == 0 and not bad, str(bad))
small = [t for t, ty in got.items() if t not in want and t != 'token_embd.weight' and ty != 'f32']
check('quantize: norms, biases and conv kernels stay F32', rc == 0 and not small, str(small[:3]))
if REF and rc == 0:
    k = kld(q, os.path.join(WORK, 'base-2-per_loop.bin'), 2, 'per_loop')
    check('the mixed file scores against the full one', 0 < k[0] < 0.5, f'KLD {k[0]}, same top word {k[1]}%')
print('all passed' if not fails else f'{fails} failed')
sys.exit(1 if fails else 0)
