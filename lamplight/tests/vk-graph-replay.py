#!/usr/bin/env python3
# Lamplight 0432 test: Vulkan replays the recorded commands of a graph it has seen (GGML_VK_GRAPH_REPLAY=1). Two parts, each
# with the key off and on; the engine must say that it replayed.
#   1. tiny made-up brains (Llama, Qwen 3.5 dense and MoE, Qwen 4) run gdn-fuse-step.cpp with ready graphs (0416), which is
#      what guess-ahead uses: rounds of 1 to 5 tokens with rollbacks, one and three sequences. The odds must be the same bytes.
#   2. the tiny Mistral Nano 5 brain of moe-in-graph.py with an expert cache far smaller than its experts: the host's plan, the
#      plan inside the graph (0366), a long read and then writing, borrowed reading (0048), and several requests to one
#      server. The words and the cache's totals must be the same.
# In the cloud it runs on software Vulkan (Mesa lavapipe).
#   python3 lamplight/tests/vk-graph-replay.py <build>/bin [work folder]
import concurrent.futures, filecmp, os, subprocess, sys, tempfile
BIN = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: vk-graph-replay.py <build>/bin [work folder]')
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='replay-')
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(os.path.dirname(HERE))
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
SAYS = 'vk-graph-replay: replays'
os.makedirs(WORK, exist_ok=True)
os.environ.setdefault('GGML_VK_VISIBLE_DEVICES', '0')
os.environ.pop('GGML_VK_GRAPH_REPLAY', None)

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''), flush=True)
    fails += not ok

# 1. GDN_FUSE_STEP: a driver built by hand (Windows)
exe = os.environ.get('GDN_FUSE_STEP') or os.path.join(WORK, 'gdn-fuse-step')
if 'GDN_FUSE_STEP' not in os.environ:
    subprocess.run(['c++', '-O2', '-std=c++17', '-I', os.path.join(SRC, 'include'), '-I', os.path.join(SRC, 'ggml', 'include'),
                    os.path.join(HERE, 'gdn-fuse-step.cpp'), '-L', BIN, '-lllama', '-lggml', '-lggml-base', '-Wl,-rpath,' + BIN,
                    '-o', exe], check=True)
steps = os.path.join(WORK, 'steps')
os.makedirs(steps, exist_ok=True)
for arch in ('llama', 'qwen35', 'qwen35moe', 'qwen4exp'):
    subprocess.run([os.path.join(BIN, 'test-llama-archs'), '-a', f'^{arch}$', '-d', '0.5', '-o', steps + os.sep],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
brains = sorted(f[:-5] for f in os.listdir(steps) if f.endswith('.gguf'))
check('test-llama-archs made the brains', all(any(a in b for b in brains) for a in ('llama', 'qwen35', 'qwen4exp')), brains)

def step(brain, slots, seqs, key):
    out = os.path.join(steps, f'{brain}-{slots}-{seqs}-{key}.bin')
    r = subprocess.run([exe, os.path.join(steps, brain + '.gguf'), 'Vulkan0', slots, seqs, out], capture_output=True, text=True,
                       env={**os.environ, 'LLAMA_GRAPH_SLOTS': '8', 'GGML_VK_GRAPH_REPLAY': key})
    return r.returncode, out, SAYS in r.stderr, r.stderr[-600:]
cases = [(b, k, s) for b in brains for k in '04' for s in '13']
with concurrent.futures.ThreadPoolExecutor(2) as pool:
    jobs = {(c, k): pool.submit(step, *c, k) for c in cases for k in '01'}
    for c in cases:
        off, on = jobs[(c, '0')].result(), jobs[(c, '1')].result()
        why = ''
        if off[0] or on[0]:
            why = f'did not run: {off[3] if off[0] else on[3]}'
        elif off[2] or not on[2]:
            why = f'replayed with the key off: {off[2]}, on: {on[2]}'
        elif os.path.getsize(off[1]) == 0 or not filecmp.cmp(off[1], on[1], shallow=False):
            why = 'the odds differ'
        check(f'{c[0]}, {c[1]} rollback slots, {c[2]} sequence(s): replayed, same odds', not why, why)
        for r in (off, on):
            if os.path.exists(r[1]):
                os.remove(r[1])

# 2. the setup and the helpers of moe-in-graph.py, without its checks
ig_path = os.path.join(HERE, 'moe-in-graph.py')
src = open(ig_path).read()
setup = src[:src.index('code, base, err, tot0, _ = run({})')]
serve_src = src[src.index('def serve(env, port):'):src.index("if os.path.exists(os.path.join(BIN, 'llama-server')):")]
ns = {'__file__': ig_path}
saved = sys.argv
sys.argv = [ig_path, SRC, os.path.join(WORK, 'moe')]
os.environ['LAMPLIGHT_BIN'] = BIN
exec(compile(setup + serve_src, ig_path, 'exec'), ns)
sys.argv = saved
run, serve, longp = ns['run'], ns['serve'], ns['longp']

ON, BW = {'LLAMA_MOE_CACHE_IN_GRAPH': '1'}, {'LLAMA_MOE_CACHE_BORROW': '1'}
big = dict(extra=('-b', '256', '-ub', '256'), p=longp, mib='8', n='32')
rows = [('the host plans the cache', {}, {}), ('planned inside the graph', ON, {}),
        ('batches of 4, planned inside the graph', ON, dict(extra=('-b', '4', '-ub', '4'))),
        ('a long read, then writing, the host plans', {}, big), ('a long read, then writing, planned inside the graph', ON, big),
        ('borrowed reading, then writing', {**BW, **ON}, dict(big, extra=('-b', '256', '-ub', '64')))]
for name, env, kw in rows:
    a, b = run(env, **kw), run({**env, 'GGML_VK_GRAPH_REPLAY': '1'}, **kw)
    check(f'expert cache, {name}: replayed, the same words and totals',
          a[0] == b[0] == 0 and a[1] == b[1] and a[3] == b[3] and SAYS in b[2] and SAYS not in a[2],
          (a[0], b[0], a[1] == b[1], a[3], b[3], SAYS in b[2], b[2][-400:]))
sa, _ = serve({**BW, **ON}, 18385)
sb, slog = serve({**BW, **ON, 'GGML_VK_GRAPH_REPLAY': '1'}, 18386)
check('one server, write, long read, write, long read (borrowed reading): replayed, the same words',
      len(sa) == 3 and sa == sb and SAYS in slog, (sa, sb, slog[-400:]))

print('all passed' if fails == 0 else f'{fails} failed')
sys.exit(1 if fails else 0)
