#!/usr/bin/env python3
# Lamplight 0345 test: the fused ops are settled before the MoE cache measures the working memory. On Vulkan the fused
# top-k mask falls back, which makes the real step bigger than one measured with it (the desktop's lent 4096 step
# needed 1830 MiB where 1284 MiB had been measured and lent: device lost at the warm-up). Tiny qwen4exp brain from
# test-llama-archs on a Vulkan card (llvmpipe works: VK_ICD_FILENAMES=.../lvp_icd.json), experts in RAM, borrowed
# reading on, GUPPI off. Checks:
#   - the fused top-k mask is settled before the first measure (default) and after it with LLAMA_FUSED_EARLY=0
#   - the own step's measured working memory covers the card's compute buffer (default); with =0 it fell short
#   - same words both ways
#   python3 lamplight/tests/vk-lend-measure.py <llama.cpp checkout built with GGML_VULKAN=ON, LLAMA_BUILD_TESTS=ON> [work]
import json, os, re, subprocess, sys, tempfile, time, urllib.request
SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: vk-lend-measure.py <llama.cpp checkout, built> [work folder]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='vklm-')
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

PORT = 18345
PROMPT = ' '.join(f'w{i}' for i in range(700))
def run(early):
    e = {k: v for k, v in os.environ.items() if not k.startswith(('LLAMA_', 'GGML_RPC'))}
    e.update({'LLAMA_GUPPI': '0', 'LLAMA_FUSED_EARLY': early, 'LLAMA_MOE_CACHE_BORROW': '1', 'LLAMA_MOE_CACHE_BORROW_UB': '1024',
              'LLAMA_WARMUP_FULL_STEP': '1'})
    e.setdefault('GGML_VK_VISIBLE_DEVICES', '0')
    logp = os.path.join(WORK, f'early{early}.log')
    with open(logp, 'w') as log:
        p = subprocess.Popen([os.path.join(BIN, 'llama-server'), '-m', brain, '--port', str(PORT), '-t', '4', '-ngl', '99', '--n-cpu-moe', '99',
                              '--moe-cache-mib', '64', '-lv', '4', '-c', '4096', '-b', '1024', '-ub', '256', '-fa', 'on'],
                             stdout=log, stderr=subprocess.STDOUT, env=e)
        words = None
        for _ in range(300):
            try:
                urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health', timeout=2); break
            except Exception:
                if p.poll() is not None: break
                time.sleep(0.5)
        try:
            body = json.dumps({'prompt': PROMPT, 'n_predict': 16, 'temperature': 0}).encode()
            r = urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{PORT}/completion', body, {'Content-Type': 'application/json'}), timeout=300)
            words = json.loads(r.read())['content']
        except Exception as ex:
            words = f'error {ex}'
        p.terminate(); p.wait(60)
    return words, open(logp).read()

out = {}
for early in ('1', '0'):
    words, log = run(early)
    if 'Vulkan0' not in log:
        sys.exit('no Vulkan card (set VK_ICD_FILENAMES for llvmpipe)')
    lines = log.split('\n')
    i_fused = next((i for i, l in enumerate(lines) if 'fused top-k mask' in l and 'resolving' not in l), None)
    i_meas  = next((i for i, l in enumerate(lines) if 'borrowed reading: step' in l and 'needs' in l), None)
    own = [float(x) for x in re.findall(r'borrowed reading: step +\d+ needs +([0-9.]+) MiB of working memory \(owned\)', log)]
    buf = [float(x) for x in re.findall(r'Vulkan0 compute buffer size = +([0-9.]+) MiB', log)]
    out[early] = (words, own, buf)
    print(f'LLAMA_FUSED_EARLY={early}: own step measured {own}, compute buffers {buf}')
    if i_fused is None or i_meas is None:
        check(f'early={early}: log has the fused top-k mask and the measure', False, f'{i_fused} {i_meas}')
        continue
    if early == '1':
        check('default: the fused ops are settled before the measure', i_fused < i_meas)
        check('default: the measure covers the compute buffer', own and buf and own[0] + 0.01 >= buf[-1], f'{own} vs {buf}')
    else:
        check('LLAMA_FUSED_EARLY=0: settled after the measure (old order)', i_fused > i_meas)
        check('LLAMA_FUSED_EARLY=0: the old measure fell short (the bug this fixes)', own and buf and own[0] < buf[-1], f'{own} vs {buf}')
check('same words both ways', out['1'][0] == out['0'][0] and not out['1'][0].startswith('error'), f"{out['1'][0]!r} vs {out['0'][0]!r}")
print('ALL PASS' if fails == 0 else f'{fails} FAILED')
sys.exit(1 if fails else 0)
