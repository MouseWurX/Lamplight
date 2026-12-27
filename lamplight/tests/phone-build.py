#!/usr/bin/env python3
# Lamplight 0561/0562 test: Dory 2.0 on a phone build's own code, run on an arm64 Linux machine or a Mac (no phone needed).
#   python3 lamplight/tests/phone-build.py base  <x86 build>/bin   <gguf> <work folder>             the PC build's odds
#   python3 lamplight/tests/phone-build.py phone <phone build>/bin <gguf> <work folder> [-- flags]   the phone build against them, and speeds
# 2 loops, NVIDIA's own advice and what a phone would use. Another processor, or another code path on the same one, rounds
# in another order, and these squeezed files turn that into a small difference. So the PC build is also scored against
# itself on its other code path (--no-repack), and the phone build may be at most twice as far off as that.
# last_loop (all loops share one chat memory) gives the same odds as per_loop when the text is read in one step and other
# odds in smaller steps, by design, so it is held to the PC build's last_loop at the same small step.
# PHONE_BENCH="<gguf> <gguf>": more files for the speed table.
import json, os, re, subprocess, sys
args, extra = sys.argv[1:], []
if '--' in args: extra, args = args[args.index('--') + 1:], args[:args.index('--')]
mode, BIN, GGUF, WORK = args
os.makedirs(WORK, exist_ok=True)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
THREADS = os.environ.get('PHONE_THREADS', '4')
CACHES = {'per_loop': '256', 'last_loop': '32'}  # words a step
fails = 0
def run(tool, *a):
    p = subprocess.run([os.path.join(BIN, tool), *a], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
    return p.returncode, p.stdout
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why else ''), flush=True)
    fails += not ok
def flags(cache):
    return ['-m', GGUF, '--override-kv', f'dory2.num_loops=int:2,dory2.recurrent_kv_cache_mode=str:{cache}', '-t', THREADS, '-c', '256', '-b', '256', '-ub', CACHES[cache]]
def score(cache, base, *a):
    rc, out = run('llama-perplexity', *flags(cache), '--kl-divergence-base', os.path.join(WORK, base), '--kl-divergence', *a, *extra)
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
    control = {c: score(c, c + '.bin', '--no-repack') for c in CACHES}
    json.dump(control, open(os.path.join(WORK, 'control.json'), 'w'))
    check('the PC build against itself on its other code path', all(control.values()), str(control))
    k = score('last_loop', 'per_loop.bin')
    print(f'     last_loop in steps of 32 next to per_loop: KLD {k[0]}, same top word {k[1]}%' if k else '     last_loop next to per_loop: no answer')
else:
    control = json.load(open(os.path.join(WORK, 'control.json')))
    for c in CACHES:
        k, (ck, ct) = score(c, c + '.bin'), control[c]
        ok = k is not None and abs(k[0]) <= 2*max(ck, 1e-3) and 100 - k[1] <= 2*max(100 - ct, 1)
        check(f"{c}: the phone build gives the PC build's odds", ok, f'KLD {k[0]}, same top word {k[1]}%; the PC build\'s own two paths: {ck}, {ct}%' if k else '')
    # llama-bench has no loop setting, so the loops go into a copy of the file
    for i, g in enumerate([GGUF] + os.environ.get('PHONE_BENCH', '').split()):
        two = os.path.join(WORK, 'two-loops.gguf')
        rc, out = run('llama-quantize', '--override-kv', 'dory2.num_loops=int:2', g, two, 'COPY')
        check(f'{os.path.basename(g)}: a copy with 2 loops', rc == 0, '' if rc == 0 else out[-500:])
        rc, out = run('llama-bench', '-m', two, '-t', '2,' + THREADS if not extra else THREADS, '-p', '256', '-n', '32', '-r', '2', *extra)
        print(out[-3000:])
        check(f'{os.path.basename(g)}: llama-bench', rc == 0)
print('all passed' if not fails else f'{fails} failed')
sys.exit(1 if fails else 0)
