#!/usr/bin/env python3
# Lamplight 0366 test: the MoE cache's lookup inside the graph (LLAMA_MOE_CACHE_IN_GRAPH=1) on a tiny made-up Mistral
# Nano 5 brain (the one moe-route-ahead.py writes). The card plans the cache with the host's own plan and copies the
# misses itself, so the words AND the cache's totals (hits, misses, MiB uploaded) must be the same as the host's plan.
# Needs a card: a Vulkan build on any Vulkan device (llvmpipe works). The experts go to pinned RAM with -lm none.
#   python3 lamplight/tests/moe-in-graph.py <llama.cpp checkout with the patches> [work folder]
# LAMPLIGHT_BIN=<folder with llama-completion> picks the build (default <checkout>/build/bin).
import os, re, subprocess, sys, tempfile
if len(sys.argv) < 2:
    sys.exit('usage: moe-in-graph.py <llama.cpp checkout, built with Vulkan> [work folder]')
SRC = os.path.abspath(sys.argv[1])
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='in-graph-')
BIN = os.environ.get('LAMPLIGHT_BIN') or os.path.join(SRC, 'build', 'bin')

# the brain writer of moe-route-ahead.py (its code up to where that test starts)
ra_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'moe-route-ahead.py')
ra_src = open(ra_path).read()
ra_src = ra_src[:ra_src.index('os.makedirs(WORK')]
ns = {'__file__': ra_path}
saved = sys.argv
sys.argv = [ra_path, SRC, WORK]
exec(compile(ra_src, ra_path, 'exec'), ns)
sys.argv = saved

os.makedirs(WORK, exist_ok=True)
brain = os.path.join(WORK, 'nemochonk-tiny.gguf')
if not os.path.exists(brain):
    ns['make_nemochonk'](brain)
prompt = os.path.join(WORK, 'prompt.txt')
with open(prompt, 'w') as f: f.write(' '.join(f'word{i}' for i in range(120)))
longp = os.path.join(WORK, 'long.txt')
with open(longp, 'w') as f: f.write(' '.join(f'word {i}' for i in range(400)))

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''))
    fails += not ok

DL = {'GGML_VK_HOST_DEVICE_LOCAL': '1'}  # llvmpipe has one kind of memory, 0517 would refuse to pin it
def run(env, extra=(), p=prompt, mib='2', share='0', lm='none', n='48'):
    args = [os.path.join(BIN, 'llama-completion'), '-m', brain, '-f', p, '-n', n, '-c', '2048', '-no-cnv', '--temp', '0', '-t', '2',
            '-ngl', '99', '--n-cpu-moe', '4', '--moe-cache-mib', mib, '--moe-cache-cpu-share', share, '-lm', lm, '-lv', '4', *extra]
    r = subprocess.run(args, capture_output=True, text=True, errors='replace', timeout=900,
                       env={**os.environ, 'LLAMA_GUPPI': '0', 'GGML_VK_VISIBLE_DEVICES': os.environ.get('GGML_VK_VISIBLE_DEVICES', '0'), **DL, **env})
    tot = re.findall(r'ubatch <= 8: hits = (\d+), misses = (\d+) \(\d+ on the CPU\), hit rate = [\d.]+%, uploaded = ([\d.]+) MiB', r.stderr)
    ig = re.findall(r'planned inside the graph: (\d+) hits, (\d+) misses', r.stderr)
    return r.returncode, r.stdout, r.stderr, (tot[-1] if tot else None), ((int(ig[-1][0]), int(ig[-1][1])) if ig else None)

ON = {'LLAMA_MOE_CACHE_IN_GRAPH': '1'}
code, base, err, tot0, _ = run({})
if code != 0 or 'Vulkan' not in err:
    print('SKIP no Vulkan card in this build (the lookup inside the graph needs one):', err[-300:])
    sys.exit(0)
check('the cache answers with the host plan', code == 0 and tot0 is not None, err[-600:])

code, out, err, tot, ig = run(ON)
check('it says it is on', 'plan the MoE cache and copy its misses inside the graph' in err, err[-600:])
check('the card planned every small batch', ig is not None and tot is not None and ig[0] == int(tot[0]) and ig[1] == int(tot[1]) and ig[0] + ig[1] > 0, (ig, tot))
check('the same words', code == 0 and out == base, (out[-200:], base[-200:]))
check('the same cache totals (hits, misses, MiB uploaded)', tot == tot0, (tot, tot0))

# batches of 4 tokens: several picks a layer, one plan
code, base4, err, tot0, _ = run({}, ('-b', '4', '-ub', '4'))
code, out, err, tot, ig = run(ON, ('-b', '4', '-ub', '4'))
check('batches of 4: the same words and totals', code == 0 and out == base4 and tot == tot0 and ig is not None and ig[0] > 0, (tot, tot0, ig))

# a long read (in place, 0071) and then writing on the card: the zone goes back before the first plan on the card
code, basel, err, tot0, _ = run({}, ('-b', '256', '-ub', '256'), p=longp, mib='8', n='32')
code, out, err, tot, ig = run(ON, ('-b', '256', '-ub', '256'), p=longp, mib='8', n='32')
check('a long read, then writing: the same words and totals', code == 0 and out == basel and tot == tot0 and ig is not None and ig[0] + ig[1] > 0, (tot, tot0, ig, err[-400:]))

# a bank bigger than one binding is written in parts (a 4.8 GB bank on an L40S, 0366 run 4): parts of 3 slots here
code, out, err, tot, ig = run({**ON, 'GGML_VK_MOE_FILL_PART_SLOTS': '3'})
code1, _, _, tot1, _ = run({})
check('the bank written in parts of 3 slots: the same words and totals', code == 0 and out == base and tot == tot1 and ig is not None, (tot, tot1, err[-400:]))

# borrowed reading (0048, GUPPI turns it on): big reading steps lend slots and take the host path, writing plans on the card
BW = {'LLAMA_MOE_CACHE_BORROW': '1'}
code, baseb, err, tot0, _ = run(BW, ('-b', '256', '-ub', '64'), p=longp, mib='8', n='32')
code, out, err, tot, ig = run({**BW, **ON}, ('-b', '256', '-ub', '64'), p=longp, mib='8', n='32')
check('borrowed reading, then writing: on, the same words', code == 0 and out == baseb and ig is not None and ig[0] + ig[1] > 0 and 'borrowed reading on' in err, (tot, tot0, ig, err[-600:]))

# Lamplight 0375: several requests to one server with borrowed reading. Lending lays the banks out slot by slot (0051),
# so a slot lies further apart than a host expert: the fill must copy by both strides (the desktop's Qwen 4 wrote only
# "!!!" on CUDA). And a long read after writing on the card must lend from the card's newer state, not a stale host copy.
def serve(env, port):
    import json, time, urllib.request
    logf = open(os.path.join(WORK, f'srv-{port}.log'), 'w')
    p = subprocess.Popen([os.path.join(BIN, 'llama-server'), '-m', brain, '-c', '2048', '-t', '2', '-ngl', '99', '--n-cpu-moe', '4',
        '--moe-cache-mib', '8', '--moe-cache-cpu-share', '0', '-lm', 'none', '-lv', '4', '-b', '256', '-ub', '64', '--port', str(port), '-np', '1'],
        env={**os.environ, 'LLAMA_GUPPI': '0', 'GGML_VK_VISIBLE_DEVICES': os.environ.get('GGML_VK_VISIBLE_DEVICES', '0'), **DL, **env},
        stdout=logf, stderr=subprocess.STDOUT)
    def post(prompt, n):
        req = urllib.request.Request(f'http://127.0.0.1:{port}/completion', headers={'Content-Type': 'application/json'},
            data=json.dumps({'prompt': prompt, 'n_predict': n, 'temperature': 0, 'cache_prompt': False}).encode())
        return json.load(urllib.request.urlopen(req, timeout=600))['content']
    outs = None
    try:
        for _ in range(300):
            try:
                urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2)
                break
            except Exception:
                time.sleep(1)
        outs = [post(' '.join(f'word{i}' for i in range(20)), 16), post(' '.join(f'word {i}' for i in range(400)), 32),
                post(' '.join(f'thing {i}' for i in range(300)), 32)]
    except Exception as e:
        outs = [repr(e)]
    finally:
        p.terminate()
        p.wait()
    return outs, open(os.path.join(WORK, f'srv-{port}.log')).read()
if os.path.exists(os.path.join(BIN, 'llama-server')):
    sb, _ = serve(BW, 18375)
    so, slog = serve({**BW, **ON}, 18376)
    check('one server, write, long read, write, long read (borrowed reading): the same words for every request',
          len(sb) == 3 and so == sb and 'planned inside the graph' in slog and 'lent' in slog, (so, sb, slog[-600:]))
else:
    print('SKIP the server check: no llama-server in', BIN)

# Lamplight 0534: the copies run next to each other and next to what does not read their banks
AS = {**ON, 'GGML_VK_MOE_FILL_ASYNC': '1'}
code, out, err, tot, ig = run(AS)
check('copies next to other work (0534): the same words and totals', code == 0 and out == base and tot == tot1 and ig is not None, (tot, tot1, err[-400:]))
code, out, err, tot, ig = run(AS, ('-b', '4', '-ub', '4'))
check('0534, batches of 4: the same words', code == 0 and out == base4 and ig is not None and ig[0] > 0, (ig, err[-400:]))
code, out, err, tot, ig = run({**AS, 'GGML_VK_MOE_FILL_PART_SLOTS': '3'})
check('0534, the bank in parts of 3 slots: the same words and totals', code == 0 and out == base and tot == tot1, (tot, tot1, err[-400:]))
if os.path.exists(os.path.join(BIN, 'llama-server')):
    so, slog = serve({**BW, **AS}, 18377)
    check('0534, one server with borrowed reading (striped banks): the same words for every request', len(sb) == 3 and so == sb, (so, sb, slog[-600:]))

code, out, err, _, ig = run(ON, share='0.5')
check('with a processor share it says NOT USED and answers', code == 0 and 'LLAMA_MOE_CACHE_IN_GRAPH NOT USED' in err and ig is None, err[-400:])
code, out, err, _, ig = run(ON, lm='mmap')
check('with the experts in mapped (not pinned) RAM it says NOT USED and answers the same', code == 0 and 'LLAMA_MOE_CACHE_IN_GRAPH NOT USED' in err and out == base and ig is None, err[-400:])

print('ALL PASS' if fails == 0 else f'{fails} FAILED')
sys.exit(1 if fails else 0)
