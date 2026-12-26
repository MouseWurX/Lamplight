#!/usr/bin/env python3
# Lamplight 0561/0562 test: Dory 2.0 on a phone build's own code, run on an arm64 Linux machine or a Mac (no phone needed).
#   python3 lamplight/tests/phone-build.py base  <x86 build>/bin   <gguf> <work folder>             the PC build's odds
#   python3 lamplight/tests/phone-build.py phone <phone build>/bin <gguf> <work folder> [-- flags]   the phone build against them, and speeds
# 2 loops, NVIDIA's own advice and what a phone would use. A different processor adds in another order, so the odds
# differ a little; a fault shows as a large KLD or a low share of the same top word.
# last_loop (all loops share one chat memory, for less memory) gives other odds than per_loop by design, and ones that
# depend on how many words are read in a step, so it is held to the PC build's last_loop at the same step.
import os, re, subprocess, sys
args, extra = sys.argv[1:], []
if '--' in args: extra, args = args[args.index('--') + 1:], args[:args.index('--')]
mode, BIN, GGUF, WORK = args
os.makedirs(WORK, exist_ok=True)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
THREADS = os.environ.get('PHONE_THREADS', '4')
CACHES = ('per_loop', 'last_loop')
fails = 0
def run(tool, *a):
    p = subprocess.run([os.path.join(BIN, tool), *a], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
    return p.returncode, p.stdout
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why else ''), flush=True)
    fails += not ok
def flags(cache):
    return ['-m', GGUF, '--override-kv', f'dory2.num_loops=int:2,dory2.recurrent_kv_cache_mode=str:{cache}', '-t', THREADS, '-c', '256', '-b', '256', '-ub', '256']
def score(cache, base):
    rc, out = run('llama-perplexity', *flags(cache), '--kl-divergence-base', os.path.join(WORK, base), '--kl-divergence', *extra)
    k, t = re.search(r'Mean +KLD: +(-?[\d.]+)', out), re.search(r'Same top p: +([\d.]+)', out)
    if rc or not k or not t: print(out[-3000:]); return None
    return float(k[1]), float(t[1])
text = os.path.join(WORK, 'text.txt')
if mode == 'base':
    open(text, 'w').write(open(os.path.join(ROOT, 'README.md'), encoding='utf-8').read())
    for c in CACHES:
        base = os.path.join(WORK, c + '.bin')
        rc, out = run('llama-perplexity', *flags(c), '--chunks', '4', '-f', text, '--kl-divergence-base', base)
        if rc: print(out[-3000:])
        check(f'{c}: the PC build writes its odds', rc == 0 and os.path.getsize(base) > 0)
    k = score('last_loop', 'per_loop.bin')
    print(f'     last_loop next to per_loop: KLD {k[0]}, same top word {k[1]}%' if k else '     last_loop next to per_loop: no answer')
else:
    for c in CACHES:
        k = score(c, c + '.bin')
        check(f"{c}: the phone build gives the PC build's odds", k is not None and abs(k[0]) < 2e-3 and k[1] > 97, f'KLD {k[0]}, same top word {k[1]}%' if k else '')
    # llama-bench has no loop setting, so the loops go into a copy of the file
    two = os.path.join(WORK, 'two-loops.gguf')
    rc, out = run('llama-quantize', '--override-kv', 'dory2.num_loops=int:2', GGUF, two, 'COPY')
    check('a copy with 2 loops', rc == 0, '' if rc == 0 else out[-500:])
    rc, out = run('llama-bench', '-m', two, '-t', '2,' + THREADS if not extra else THREADS, '-p', '256', '-n', '32', '-r', '2', *extra)
    print(out[-3000:])
    check('llama-bench', rc == 0)
print('all passed' if not fails else f'{fails} failed')
sys.exit(1 if fails else 0)
