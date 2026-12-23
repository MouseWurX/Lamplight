#!/usr/bin/env python3
# Lamplight 0197 test: GGML_ALLOC_PLAN=1, the compute buffer's blocks placed again offline once the walk is done.
# Tiny made-up brains from test-llama-archs (dense, MoE, Qwen 3.5/3.6 delta-net, qwen4exp, Inkling 2, DeepSeek 2,
# Gemma 3 sliding window), on the processor and on the stand-in card (ggml-rpc-server, GGML_RPC_TEST_OFFLOAD=1),
# at a step of 512 and 2048, with one and two slots. It checks that:
#   - the same words and odds with the switch off and on (only where tensors sit changes)
#   - each compute buffer is never larger with the switch on, and reports how much smaller
#   - the log says it is on, and nothing is printed with the switch off
#   - a short and a long prompt one after the other (graphs of other shapes: the kept plans and their orders)
#   python3 lamplight/tests/alloc-plan.py <llama.cpp checkout with the patches, built with GGML_RPC=ON> [work folder]
import json, os, re, subprocess, sys, tempfile, time, urllib.request
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: alloc-plan.py <llama.cpp checkout, built> [work folder]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='alloc-plan-')
os.makedirs(WORK, exist_ok=True)
BIN = os.path.join(SRC, 'build', 'bin')

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''))
    fails += not ok

BRAINS = {}
for arch in ['llama', 'qwen35moe', 'qwen4exp', 'inkling2', 'deepseek2', 'gemma3']:
    subprocess.run([os.path.join(BIN, 'test-llama-archs'), '-a', f'^{arch}$', '-o', WORK + os.sep], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env={**os.environ, 'TLA_LAYERS': '4'})
for f in sorted(os.listdir(WORK)):
    if f.endswith('.gguf'):
        BRAINS[f[:-5]] = os.path.join(WORK, f)

RPORT = 50351
rpc_bin = os.path.join(BIN, 'ggml-rpc-server') if os.path.exists(os.path.join(BIN, 'ggml-rpc-server')) else os.path.join(BIN, 'rpc-server')
rpc = subprocess.Popen([rpc_bin, '-p', str(RPORT)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       env={**os.environ, 'GGML_RPC_TEST_OFFLOAD': '1'})
time.sleep(1.5)

LONG = ' '.join(f'word{i} and then some more text number {i}' for i in range(300))  # ~2.5K tokens
PROMPTS = ['hello world, this is a test', LONG, 'a short one again after the long one']

def serve(brain, args, env, tag, port=50352):
    log = os.path.join(WORK, f'{tag}.log')
    arch = os.path.basename(brain).rsplit('-', 1)[0]  # the made-up brains train at 256 tokens: let them read more
    cmd = [os.path.join(BIN, 'llama-server'), '-m', brain, '--override-kv', f'{arch}.context_length=int:8192', '-c', '8192', '-t', '4', '--port', str(port), '-fit', 'off', '-lv', '4'] + args
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=open(log, 'w'), env={**os.environ, 'GGML_RPC_TEST_OFFLOAD': '1', **env})
    for _ in range(400):
        try:
            urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=1).read(); break
        except Exception:
            if p.poll() is not None: break
            time.sleep(0.3)
    return p, log, port

def ask(port, prompt):
    req = urllib.request.Request(f'http://127.0.0.1:{port}/completion', data=json.dumps(
        {'prompt': prompt, 'n_predict': 12, 'temperature': 0, 'cache_prompt': False, 'n_probs': 1}).encode(),
        headers={'Content-Type': 'application/json'})
    d = json.loads(urllib.request.urlopen(req, timeout=600).read())
    return d['content'], [(p.get('id'), round(p.get('logprob', 0.0), 5)) for p in d.get('completion_probabilities', [])]

def run(brain, args, env, tag):
    p, log, port = serve(brain, args, env, tag)
    try:
        if p.poll() is not None:
            return None, open(log).read()
        out = [ask(port, pr) for pr in PROMPTS]
    finally:
        p.terminate()
        try:
            p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            p.kill(); p.wait()
    return out, open(log).read()

def buffers(log):
    # the last size each compute buffer was given at load
    out = {}
    for m in re.finditer(r'(\S+) compute buffer size\s*=\s*([\d.]+) MiB', log):
        out[m.group(1)] = float(m.group(2))
    return out

ON = {'GGML_ALLOC_PLAN': '1', 'GGML_ALLOC_PLAN_LOG': '1'}
SETUPS = [
    ('processor, step 512', ['-ub', '512', '-b', '2048']),
    ('processor, step 2048', ['-ub', '2048', '-b', '2048']),
    ('processor, 2 slots', ['-ub', '512', '-np', '2']),
    ('stand-in card', ['--rpc', f'127.0.0.1:{RPORT}', '-ngl', '99', '-ub', '2048', '-b', '2048']),
    ('stand-in card, experts in RAM', ['--rpc', f'127.0.0.1:{RPORT}', '-ngl', '99', '--n-cpu-moe', '99', '-ub', '512']),
]
summary = []
for bname, brain in BRAINS.items():
    for sname, args in SETUPS:
        if 'experts' in sname and '-moe' not in bname:
            continue
        tag = re.sub(r'\W+', '-', f'{bname}-{sname}')
        off, log_off = run(brain, args, {}, tag + '-off')
        on, log_on = run(brain, args, ON, tag + '-on')
        check(f'{bname}, {sname}: loads and writes', off is not None and on is not None,
              (log_off if off is None else log_on)[-300:] if off is None or on is None else '')
        if off is None or on is None:
            continue
        check(f'{bname}, {sname}: same words and odds', off == on)
        check(f'{bname}, {sname}: says it is on', 'planned offline (GGML_ALLOC_PLAN=1)' in log_on and 'alloc plan:' in log_on)
        check(f'{bname}, {sname}: silent when off', 'alloc plan:' not in log_off and 'planned offline' not in log_off)
        a, b = buffers(log_off), buffers(log_on)
        check(f'{bname}, {sname}: no buffer larger', set(a) == set(b) and all(b[k] <= a[k] + 0.01 for k in a), f'{a} -> {b}')
        for k in a:
            if k in b:
                summary.append(f'{bname:20s} {sname:30s} {k:10s} {a[k]:9.2f} -> {b[k]:9.2f} MiB ({100*(b[k]-a[k])/max(a[k],1e-9):+.1f}%)')

rpc.kill()
print('\ncompute buffers, off -> on')
print('\n'.join(summary))
print('all passed' if fails == 0 else f'{fails} failed')
sys.exit(1 if fails else 0)
