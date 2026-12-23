#!/usr/bin/env python3
# Lamplight 0411 test: LLAMA_IDX_MULTI_SEQ_MAX=N (qwen4exp's indexer memory, one KV stream for every slot): a ubatch of
# more than N tokens holds one slot. Tiny qwen4exp brain from test-llama-archs, llama-server on the CPU, GUPPI off,
# 4 slots, -ub 512, one KV stream (-kvu; the server's default is one stream per slot). Four ~600-token prompts sent at once (so their reads share steps), 24 greedy words each. Checks:
#   - off by default: no 0411 line without the key
#   - with the key the line says so, every slot answers, and each slot's words are the same as without the key
#   - each slot's words are also the same as the same prompt alone in a 1-slot server (the plain reference)
#   python3 lamplight/tests/idx-one-slot-steps.py <llama.cpp checkout with the patches, built with LLAMA_BUILD_TESTS=ON> [work]
import json, os, subprocess, sys, tempfile, threading, time, urllib.request
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: idx-one-slot-steps.py <llama.cpp checkout, built> [work folder]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='ims-')
BIN = os.path.join(SRC, 'build', 'bin')
os.makedirs(WORK, exist_ok=True)

brain = os.path.join(WORK, 'qwen4exp-moe.gguf')
if not os.path.exists(brain):
    subprocess.check_call([os.path.join(BIN, 'test-llama-archs'), '-a', 'qwen4exp', '-o', WORK], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    setmeta = os.path.join(SRC, 'gguf-py', 'gguf', 'scripts', 'gguf_set_metadata.py')
    env = {**os.environ, 'PYTHONPATH': os.path.join(SRC, 'gguf-py')}
    for k, v in (('qwen4exp.attention.indexer.top_k', '64'), ('qwen4exp.context_length', '8192')):
        subprocess.check_call([sys.executable, setmeta, '--force', brain, k, v], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''))
    fails += not ok

PORT = 18411
PROMPTS = [' '.join(f'{w}{i % (37 + 7*k)}' for i in range(600)) for k, w in enumerate(('alpha', 'beta', 'gamma', 'delta'))]

def serve(extra_env, n_slots, tag, args=()):
    e = {k: v for k, v in os.environ.items() if not k.startswith(('LLAMA_IDX_', 'LLAMA_GUPPI'))}
    e.update({'LLAMA_GUPPI': '0', **extra_env})
    log = open(os.path.join(WORK, f'{tag}.log'), 'w')
    p = subprocess.Popen([os.path.join(BIN, 'llama-server'), '-m', brain, '--port', str(PORT), '-c', str(2048 * n_slots), '-np', str(n_slots),
                          '-ub', '512', '-b', '2048', '-t', '4', '--no-warmup', '--no-webui', '-lv', '4', *args], env=e, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(300):
        try:
            urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health', timeout=2)
            return p
        except Exception:
            if p.poll() is not None:
                break
            time.sleep(0.5)
    p.kill()
    sys.exit(f'server {tag} did not start, see {log.name}')

def ask(prompt):
    body = json.dumps({'prompt': prompt, 'n_predict': 24, 'temperature': 0, 'cache_prompt': False}).encode()
    r = urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{PORT}/completion', body, {'Content-Type': 'application/json'}), timeout=600)
    return json.load(r)['content']

def run_all(extra_env, tag, args=('-kvu',)):
    p = serve(extra_env, 4, tag, args)
    out = [None] * len(PROMPTS)
    def one(i):
        try:
            out[i] = ask(PROMPTS[i])
        except Exception as ex:
            out[i] = f'ERROR {ex}'
    th = [threading.Thread(target=one, args=(i,)) for i in range(len(PROMPTS))]
    for t in th: t.start()
    for t in th: t.join()
    p.terminate(); p.wait(30)
    return out, open(os.path.join(WORK, f'{tag}.log'), errors='replace').read()

ref = []
p = serve({}, 1, 'ref')
for q in PROMPTS:
    ref.append(ask(q))
p.terminate(); p.wait(30)

split, log_split = run_all({}, 'split', ())   # one KV stream per slot (the server's default)
off, log_off = run_all({}, 'off')
on, log_on = run_all({'LLAMA_IDX_MULTI_SEQ_MAX': '64'}, 'on')
sp_split, log_sp1 = run_all({'LLAMA_IDX_SLOT_POOLS': '1'}, 'sp-split', ())
sp_kvu, log_sp2 = run_all({'LLAMA_IDX_SLOT_POOLS': '1'}, 'sp-kvu')

check('off by default: no 0411 line', 'LLAMA_IDX_MULTI_SEQ_MAX' not in log_off)
check('the runs use one KV stream (-kvu)', "kv_unified = 'true'" in log_off and "kv_unified = 'true'" in log_on)
check('the key says it is on', 'ubatches over 64 tokens hold one slot' in log_on)
check('every slot answered with the key', all(o and not o.startswith('ERROR') for o in on), str(on))
for i in range(len(PROMPTS)):
    check(f'slot {i}: words with the key = without it', on[i] == off[i], f'{on[i]!r} vs {off[i]!r}')
    check(f'slot {i}: words with one stream per slot = the prompt alone', split[i] == ref[i], f'{split[i]!r} vs {ref[i]!r}')
    check(f'slot {i}: words with the key = the prompt alone', on[i] == ref[i], f'{on[i]!r} vs {ref[i]!r}')
check('0420 says it is on', 'LLAMA_IDX_SLOT_POOLS' in log_sp1 and 'LLAMA_IDX_SLOT_POOLS' not in log_off)
for i in range(len(PROMPTS)):
    check(f'0420 slot {i}: words (a stream per slot) = the prompt alone', sp_split[i] == ref[i], f'{sp_split[i]!r} vs {ref[i]!r}')
    check(f'0420 slot {i}: words (-kvu) = the prompt alone', sp_kvu[i] == ref[i], f'{sp_kvu[i]!r} vs {ref[i]!r}')
# Lamplight 0424: GUPPI turns 0420 on for qwen4exp with several slots, LLAMA_GUPPI_IDX_SLOT_POOLS=0 keeps it off
g_on, log_g1 = run_all({'LLAMA_GUPPI': '1'}, 'guppi-on', ())
g_off, log_g0 = run_all({'LLAMA_GUPPI': '1', 'LLAMA_GUPPI_IDX_SLOT_POOLS': '0'}, 'guppi-off', ())
check('0424: GUPPI turns 0420 on with several slots', 'LLAMA_IDX_SLOT_POOLS=1, card-tested' in log_g1 and 'scores each slot against its own pools' in log_g1)
check('0424: LLAMA_GUPPI_IDX_SLOT_POOLS=0 keeps it off', 'scores each slot against its own pools' not in log_g0)
check('0424: every slot answered under GUPPI', all(o and not o.startswith('ERROR') for o in g_on + g_off), str(g_on))
for i in range(len(PROMPTS)):
    check(f'0424 slot {i}: GUPPI words with 0420 = without', g_on[i] == g_off[i], f'{g_on[i]!r} vs {g_off[i]!r}')
print('ALL PASS' if not fails else f'{fails} FAILED')
sys.exit(1 if fails else 0)
