#!/usr/bin/env python3
# Lamplight 0573 moe-focus-reads: what expert focus learns must not depend on where it reads the experts' outputs.
#
#   python3 lamplight/tests/moe-focus-reads.py <checkout, built with Vulkan> [work folder]
#
# On CUDA and the processor the count (0527, 0548) works each expert's energy out from what a merged kernel reads: before
# the expert's scale and before the norm of the outputs. On Vulkan it reads the weighted outputs themselves. So the same
# tiny brain is run both ways, and the energies learned must agree. The brains (from test-llama-archs): Muse Spark (a
# norm), Qwen 4 and Hy4.1 flash (scales). The words must be a plain run's in both. Software Vulkan needs
# GGML_VK_VISIBLE_DEVICES=0 GGML_VK_ALLOW_CPU=1.
#
# On a CUDA card, FOCUS_DEV=CUDA0 checks the merges themselves (a CUDA build, no rpc needed): the words with the count on
# and their odds must be a plain run's. It also says whether the odds change with the merged sum off: only where they do
# could a broken merge have shown. The tiny brains are removed at the end, the logs stay.
import json, os, socket, subprocess, sys, tempfile, time, urllib.request

if len(sys.argv) < 2:
    sys.exit('usage: moe-focus-reads.py <checkout, built with Vulkan or CUDA> [work folder]')
ROOT = os.path.abspath(sys.argv[1])
CODE = os.path.join(ROOT, 'llama.cpp') if os.path.exists(os.path.join(ROOT, 'llama.cpp', 'CMakeLists.txt')) else ROOT
BIN  = os.environ.get('LAMPLIGHT_BIN', os.path.join(CODE, 'build', 'bin'))
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp()
DEV  = os.environ.get('FOCUS_DEV', 'Vulkan0')
EXE  = '.exe' if os.name == 'nt' else ''
os.makedirs(WORK, exist_ok=True)

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why else ''), flush=True)
    fails += not ok

def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]

def serve(tag, brain, card, env, odds=False):
    port, rport, rpc = free_port(), free_port(), None
    env = {**os.environ, 'LLAMA_GUPPI': '0', **env}
    if card:
        dev = ['--device', DEV]
    else:
        # the rpc server's processor stands in for a card that isn't Vulkan
        rpc = subprocess.Popen([os.path.join(BIN, 'ggml-rpc-server' + EXE), '-d', 'CPU', '-p', str(rport), '-t', '1'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
        time.sleep(1.0)
        dev = ['--rpc', f'127.0.0.1:{rport}', '--device', 'RPC0']
    p = subprocess.Popen([os.path.join(BIN, 'llama-server' + EXE), '-m', brain, *dev, '-ngl', '99', '--n-cpu-moe', '99', '--moe-cache-mib', '6',
                          '--moe-cache-cpu-share', '0', '-c', '2048', '-np', '1', '-t', '1', '-ub', '64', '--port', str(port), '-lv', '4', '--no-warmup'],
                         stdout=subprocess.DEVNULL, stderr=open(os.path.join(WORK, f'{tag}.log'), 'w'), env=env)
    try:
        for _ in range(300):
            try:
                urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=1).read(); break
            except Exception:
                if p.poll() is not None: return 'the server stopped'
                time.sleep(0.2)
        body = json.dumps({'prompt': list(range(5, 85)), 'n_predict': 60, 'temperature': 0, 'ignore_eos': True, 'return_tokens': True, **({'n_probs': 5} if odds else {})}).encode()
        req = urllib.request.Request(f'http://127.0.0.1:{port}/completion', data=body, headers={'Content-Type': 'application/json'})
        res = json.loads(urllib.request.urlopen(req, timeout=600).read())
        return [[t['id'], [x['logprob'] for x in t['top_logprobs']]] for t in res['completion_probabilities']] if odds else res['tokens']
    except Exception as e:
        return f'ERROR {e}'
    finally:
        p.terminate()
        try: p.wait(timeout=20)
        except Exception: p.kill()
        if rpc: rpc.kill()

FOCUS = {'LLAMA_MOE_DRIVE': '1', 'LLAMA_MOE_DRIVE_ALL': '1', 'LLAMA_MOE_RAM_CACHE_MIB': '8', 'LLAMA_MOE_RAM_CACHE_CHUNK_MIB': '1',
         'LLAMA_MOE_FOCUS': '1', 'LLAMA_MOE_FOCUS_LEARN': '60', 'LLAMA_MOE_FOCUS_LOSS': '0'}
subprocess.run([os.path.join(BIN, 'test-llama-archs' + EXE), '-a', '^(muse-spark|qwen4exp|hy_v4_flash)$', '-s', '7', '-d', '0.5', '-o', WORK],
               check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
NAMES  = ('muse-spark', 'qwen4exp', 'hy_v4_flash')
brains = {name: os.path.join(WORK, f'{name}-moe.gguf') for name in NAMES}
def finish():
    for f in brains.values():
        if os.path.exists(f): os.remove(f)
    sys.exit(fails > 0)
if DEV.startswith('CUDA'):
    # the drive tier is on in every run, so that only the count differs; the odds show a change of rounding long before a word does
    drive = {k: v for k, v in FOCUS.items() if 'FOCUS' not in k}
    words = lambda run: [t[0] for t in run] if isinstance(run, list) else run
    for name, brain in brains.items():
        plain = serve(f'{name}-plain', brain, True, drive, True)
        again = serve(f'{name}-again', brain, True, drive, True)
        count = serve(f'{name}-count', brain, True, FOCUS, True)
        apart = serve(f'{name}-apart', brain, True, {**drive, 'GGML_CUDA_FUSION_OFF': 'reduce'}, True)
        good  = isinstance(plain, list) and len(plain) == 60 and all(len(t[1]) == 5 for t in plain)
        check(f'{name}, {DEV}: the words are a plain run\'s', good and words(plain) == words(count), '' if good else str(plain)[:80])
        if good and plain == again:
            check(f'{name}, {DEV}: the odds are a plain run\'s', plain == count)
        else:
            print(f'SKIP {name}: two plain runs don\'t give the same odds')
        print(f'info: {name}: with the merged sum off the odds ' + ('are the same, so this brain could not show a broken merge' if plain == apart else 'change, so a broken merge would show'), flush=True)
    finish()
for name, brain in brains.items():
    rows = {}
    for side in ('raw', 'weighted'):
        save = os.path.join(WORK, f'{name}-{side}.txt')
        if os.path.exists(save): os.remove(save)
        plain = serve(f'{name}-{side}-plain', brain, side == 'weighted', {})
        count = serve(f'{name}-{side}', brain, side == 'weighted', {**FOCUS, 'LLAMA_MOE_FOCUS_SAVE': save})
        check(f'{name}, {side}: the words are a plain run\'s', isinstance(plain, list) and len(plain) == 60 and plain == count,
              '' if plain == count else f'{str(plain)[:60]} {str(count)[:60]}')
        rows[side] = [[float(x) for x in l.split()] for l in open(save).read().splitlines()[1:]] if os.path.exists(save) else []
        rows[side + ' words'] = count
    a, b = rows['raw'], rows['weighted']
    if rows['raw words'] != rows['weighted words']:
        print(f'SKIP {name}: the two devices write other words, so what they learn can\'t be compared')
        continue
    far = max((abs(x - y)/max(abs(x), abs(y), 1e-9) for p, q in zip(a, b) for x, y in zip(p, q)), default=1.0)
    check(f'{name}: both ways learn the same', len(a) > 0 and len(a) == len(b) and far < 0.005, f'largest difference {100*far:.3f}%')
finish()
