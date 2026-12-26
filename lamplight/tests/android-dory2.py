#!/usr/bin/env python3
# Lamplight 0561 test: Dory 2.0 on the phone build's own code, run on an arm64 Linux machine (no phone needed).
#   python3 lamplight/tests/android-dory2.py base  <x86 build>/bin   <gguf> <work folder>   the PC build's odds and words
#   python3 lamplight/tests/android-dory2.py phone <phone build>/bin <gguf> <work folder>   the phone build against them, and speeds
# 2 loops, NVIDIA's own advice and what a phone would use. A different processor adds in another order, so the odds
# differ a little; a fault shows as a large KLD or a low share of the same top word.
import os, re, subprocess, sys
mode, BIN, GGUF, WORK = sys.argv[1:5]
os.makedirs(WORK, exist_ok=True)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOOPS = 'dory2.num_loops=int:2'
THREADS = os.environ.get('ANDROID_THREADS', '4')
fails = 0
def run(tool, *a):
    p = subprocess.run([os.path.join(BIN, tool), *a], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
    return p.returncode, p.stdout
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why else ''), flush=True)
    fails += not ok
text, base = os.path.join(WORK, 'text.txt'), os.path.join(WORK, 'base.bin')
common = ['-m', GGUF, '--override-kv', LOOPS, '-t', THREADS, '-c', '256', '-b', '256', '-ub', '256']
if mode == 'base':
    open(text, 'w').write(open(os.path.join(ROOT, 'README.md'), encoding='utf-8').read())
    rc, out = run('llama-perplexity', *common, '--chunks', '4', '-f', text, '--kl-divergence-base', base)
    if rc: print(out[-3000:])
    check('the PC build writes its odds', rc == 0 and os.path.getsize(base) > 0)
else:
    rc, out = run('llama-perplexity', *common, '--kl-divergence-base', base, '--kl-divergence')
    k, t = re.search(r'Mean +KLD: +(-?[\d.]+)', out), re.search(r'Same top p: +([\d.]+)', out)
    ok = rc == 0 and k and t
    if not ok: print(out[-3000:])
    check("the phone build gives the PC build's odds", ok and abs(float(k[1])) < 2e-3 and float(t[1]) > 97, f'KLD {k[1]}, same top word {t[1]}%' if ok else f'exit {rc}')
    # llama-bench has no loop setting, so the loops go into a copy of the file
    two = os.path.join(WORK, 'two-loops.gguf')
    rc, out = run('llama-quantize', '--override-kv', LOOPS, GGUF, two, 'COPY')
    check('a copy with 2 loops', rc == 0, '' if rc == 0 else out[-500:])
    rc, out = run('llama-bench', '-m', two, '-t', '2,' + THREADS, '-p', '256', '-n', '32', '-r', '2')
    print(out[-3000:])
    check('llama-bench', rc == 0)
print('all passed' if not fails else f'{fails} failed')
sys.exit(1 if fails else 0)
