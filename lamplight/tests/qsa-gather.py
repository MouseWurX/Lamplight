#!/usr/bin/env python3
# Lamplight 0316 test: with LLAMA_QSA_GATHER=1, Qwen 4's QSA layers let few queries (writing) attend only their
# selected cells, gathered per query, instead of scanning the whole chat behind a mask. Same words as without it.
#   python3 lamplight/tests/qsa-gather.py <llama.cpp checkout, built with LLAMA_BUILD_TESTS=ON> [work folder]
# The tiny brain is the Qwen3.8-Flash-Next shaped one from tests/test-llama-archs (as in spec-gate.py), top_k 64
# (67 selected cells a query: 16 pools of 4 plus the tail), so the gather starts once the chat passes 4 x 67 cells.
import hashlib, os, subprocess, sys, tempfile
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: qsa-gather.py <llama.cpp checkout, built> [work folder]')
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='qsa-gather-')
BIN = os.path.join(SRC, 'build', 'bin')
os.makedirs(WORK, exist_ok=True)
brain = os.path.join(WORK, 'qwen4exp-moe.gguf')
if not os.path.exists(brain):
    subprocess.check_call([os.path.join(BIN, 'test-llama-archs'), '-a', 'qwen4exp', '-s', '4', '-o', WORK], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    setmeta = os.path.join(SRC, 'gguf-py', 'gguf', 'scripts', 'gguf_set_metadata.py')
    env = {**os.environ, 'PYTHONPATH': os.path.join(SRC, 'gguf-py')}
    for k, v in (('qwen4exp.attention.indexer.top_k', '64'), ('qwen4exp.context_length', '8192')):
        subprocess.check_call([sys.executable, setmeta, '--force', brain, k, v], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''))
    fails += not ok

def run(gather, n_words, extra=()):
    prompt = ' '.join(f'word{(i * 7) % 53}' for i in range(n_words))
    env = {**os.environ, 'LLAMA_QSA_GATHER': '1' if gather else '0'}
    p = subprocess.run([os.path.join(BIN, 'llama-completion'), '-m', brain, '-p', prompt, '-n', '128', '--temp', '0',
                        '-c', '4096', '-t', '4', '-no-cnv', '--no-warmup', '-v', *extra],
                       capture_output=True, text=True, env=env)
    if p.returncode != 0:
        return None, p.stderr[-2000:]
    return hashlib.md5(p.stdout.encode()).hexdigest(), p.stderr

for words, extra, name in ((700, ('-fa', 'on'), 'f16 chat memory'),
                           (700, ('-fa', 'on', '-ctk', 'q8_0', '-ctv', 'q8_0'), 'q8_0 chat memory'),
                           (1500, ('-fa', 'on', '-ub', '64'), 'a longer chat read by small steps'),
                           (40, ('-fa', 'on'), 'a short chat')):
    plain, _ = run(False, words, extra)
    gath, log = run(True, words, extra)
    used = 'QSA gather on' in log
    check(f'{name}: runs', plain is not None and gath is not None, log if gath is None else '')
    if words > 100:  # the log line can also come from the worst-case graph made at load, so only checked here
        check(f'{name}: the gather is used', used)
    check(f'{name}: same words as without the gather', plain == gath, f'{plain} vs {gath}')

_, log = run(True, 700, ('-fa', 'off'))
check('flash attention off: no gather (it needs flash attention)', 'QSA gather on' not in log)
print(f'{fails} failed' if fails else 'all passed')
sys.exit(1 if fails else 0)
