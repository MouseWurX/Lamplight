#!/usr/bin/env python3
# Lamplight 0338 fit-overrides: --fit works next to tensor overrides set by hand (-ot), keeping them first.
# Before, the fit refused to run beside any -ot and the load went ahead unfitted (handoffs #77: Qwen 4 35B UD-Q4_K_XL
# with -ot per_layer_token_embd=CPU planned ~24 GB for a 16 GB card).
# Usage: fit-overrides.py <llama.cpp checkout, built with GGML_RPC=ON> <brain.gguf with per_layer_token_embd> [work]
# Checks (card = a local ggml-rpc-server; the fit target is set so the fit must move layers off it):
#   with -ot per_layer_token_embd=CPU the fit runs ("fitting around 1 tensor override"), no "already set by user";
#   it keeps no fewer layers on the card than without the -ot; both answer.
import json, os, re, subprocess, sys, tempfile, time, urllib.request
SRC = sys.argv[1]; BRAIN = sys.argv[2]
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
WORK = sys.argv[3] if len(sys.argv) > 3 else tempfile.mkdtemp(prefix='fitot-')
BIN = os.path.join(SRC, 'build', 'bin'); RPC = 50181
fails = 0
def check(name, ok, info=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + ('' if ok else f'  [{info}]')); fails += 0 if ok else 1
rpc = subprocess.Popen([os.path.join(BIN, 'ggml-rpc-server'), '-H', '127.0.0.1', '-p', str(RPC)], stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
time.sleep(1.0)
def serve(tag, port, extra):
    log = os.path.join(WORK, f'{tag}.log')
    env = {**os.environ, 'LLAMA_GUPPI': '0'}
    p = subprocess.Popen([os.path.join(BIN, 'llama-server'), '-m', BRAIN, '--rpc', f'127.0.0.1:{RPC}', '--port', str(port), '-np', '1',
                          '-c', '4096', '-t', '2', '-lv', '4', '--fit', 'on', *extra], stdout=subprocess.DEVNULL, stderr=open(log, 'w'), env=env)
    n = 0
    for _ in range(300):
        if p.poll() is not None: break
        try:
            urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=1).read()
            r = json.loads(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/completion',
                json.dumps({'prompt': 'hello', 'n_predict': 4}).encode(), {'Content-Type': 'application/json'}), timeout=120).read())
            n = r.get('tokens_predicted', 0); break
        except Exception:
            time.sleep(0.2)
    if p.poll() is None:
        p.terminate(); p.wait(timeout=30)
    return open(log).read(), n
try:
    t0, _ = serve('probe', 18341, [])
    m = re.search(r'vs\. (\d+) MiB of free device memory', t0)
    free = int(m.group(1)) if m else -1
    check('probe: the fit reports the card\'s free memory', free > 0, t0[-800:])
    target = str(max(0, free - 12))
    t_plain, n_plain = serve('plain', 18342, ['--fit-target', target])
    t_ot, n_ot = serve('ot', 18343, ['--fit-target', target, '-ot', 'per_layer_token_embd=CPU'])
    lay = lambda t: int(re.search(r'fit kept for later contexts: (-?\d+) layers', t).group(1)) if re.search(r'fit kept for later contexts: (-?\d+) layers', t) else None
    check('with -ot the fit runs around it (0338)', 'fitting around 1 tensor override' in t_ot and 'already set by user' not in t_ot,
          re.findall(r'common_(?:params_)?fit[^\n]*', t_ot)[-4:])
    check('with -ot no fewer layers on the card than without (%s vs %s)' % (lay(t_ot), lay(t_plain)),
          lay(t_ot) is not None and lay(t_plain) is not None and lay(t_ot) >= lay(t_plain), (lay(t_ot), lay(t_plain)))
    check('both answer', n_plain == 4 and n_ot == 4, (n_plain, n_ot))
finally:
    rpc.terminate(); rpc.wait(timeout=10)
print('all passed' if not fails else f'{fails} failed')
sys.exit(1 if fails else 0)
