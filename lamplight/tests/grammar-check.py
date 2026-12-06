#!/usr/bin/env python3
# Lamplight 0271 test (LLAMA_GRAMMAR_CHECK=1, after FLYX's post-round grammar check, enwove/flyx, Apache-2.0), on the
# real llama-server with a tiny made-up brain (test-llama-archs -a '^llama$' -o DIR makes one).
# With --backend-sampling and a grammar, llama-server used to turn backend sampling off for the request. With the key,
# the backend keeps sampling and the host only checks each token against the grammar, choosing again from the raw
# logits when the grammar rejects it. Checked:
#   - greedy: the words are the very same as host sampling with the grammar (the same choice, made another way);
#   - every reply matches the grammar (several grammars, greedy and with temperature);
#   - the log no longer says "backend sampling is not compatible with grammar";
#   - without the key, nothing changes (the warning is there, the words are the same).
#   python3 lamplight/tests/grammar-check.py <folder with llama-server> <tiny brain .gguf> [work folder]
import atexit, json, os, re, subprocess, sys, tempfile, time, urllib.request, urllib.error
if len(sys.argv) < 3:
    sys.exit('usage: grammar-check.py <folder with llama-server> <tiny brain .gguf> [work folder]')
BIN = os.path.join(os.path.abspath(sys.argv[1]), 'llama-server.exe' if os.name == 'nt' else 'llama-server')
MODEL = os.path.abspath(sys.argv[2])
WORK = os.path.abspath(sys.argv[3]) if len(sys.argv) > 3 else tempfile.mkdtemp(prefix='gcheck-')
os.makedirs(WORK, exist_ok=True)

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({str(why)[:1500]})' if why and not ok else ''), flush=True)
    fails += not ok

PORT = 50371
procs = []
atexit.register(lambda: [q.kill() for q in procs])
def start(env, extra, log):
    path = os.path.join(WORK, f'{log}.log')
    lf = open(path, 'w')
    p = subprocess.Popen([BIN, '-m', MODEL, '--port', str(PORT), '-c', '4096', '-np', '1', '-t', '2', '-lv', '4', *extra],
                         stdout=subprocess.DEVNULL, stderr=lf, env={**os.environ, **env})
    procs.append(p)
    for _ in range(300):
        try:
            urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health', timeout=1).read(); return p, path
        except Exception: time.sleep(0.2)
    raise SystemExit('server did not start: ' + open(path).read()[-2000:])
def stop(p):
    p.kill(); p.wait()
def gen(prompt, grammar, temp=0.0, seed=7, n=40):
    r = urllib.request.Request(f'http://127.0.0.1:{PORT}/completion', headers={'Content-Type': 'application/json'},
        data=json.dumps({'prompt': prompt, 'n_predict': n, 'temperature': temp, 'seed': seed, 'grammar': grammar,
                         'cache_prompt': False}).encode())
    return json.loads(urllib.request.urlopen(r, timeout=300).read())['content']

# The tiny brain's words print as hex digits; these grammars allow only some of them, so the brain's own top choice
# is often rejected and the host has to choose again.
GRAMMARS = [
    (r'root ::= [0-7]+', r'[0-7]*'),
    (r'root ::= ("a" | "b" | "1")+ "." ', r'[ab1]*\.?'),
    (r'root ::= [2-9] [0-3]* ', r'([2-9][0-3]*)?'),
]
PROMPTS = [[1, 10, 11, 12], [1, 40, 41], [1, 90, 91, 92, 93]]

def run_all():
    out = []
    for g, _ in GRAMMARS:
        for pr in PROMPTS:
            out.append(gen(pr, g))
            out.append(gen(pr, g, temp=0.8, seed=11))
    return out

p, log_host = start({}, [], 'host')
host = run_all()
stop(p)
p, log_off = start({'LLAMA_GRAMMAR_CHECK': '0'}, ['--backend-sampling'], 'off')  # 0284: on by default
off = run_all()
stop(p)
p, log_on = start({}, ['--backend-sampling'], 'on')  # 0284: on by default
on = run_all()
free = [gen(pr, '') for _ in GRAMMARS for pr in PROMPTS]
stop(p)

def fits(outs):
    bad = []
    k = 0
    for g, rx in GRAMMARS:
        for _ in PROMPTS:
            for _ in range(2):
                if not re.fullmatch(rx, outs[k]):
                    bad.append((g, outs[k]))
                k += 1
    return bad

greedy = lambda outs: outs[0::2]
check('0271 on: every reply matches its grammar', not fits(on), fits(on))
check('0271 on: greedy words are the very same as host sampling', greedy(on) == greedy(host), [(a, b) for a, b in zip(greedy(on), greedy(host)) if a != b])
warn = 'backend sampling is not compatible with grammar'
check('0271 on: backend sampling stays on (no warning)', warn not in open(log_on, errors='replace').read())
check('0271 off: the warning is there (backend sampling turned off as before)', warn in open(log_off, errors='replace').read())
check('0271 off: same words as host sampling', off == host, (off, host))
check("0271 the grammars reject the brain's own choice (the test means something)", greedy(on) != free, free)

print('ALL PASS' if fails == 0 else f'{fails} FAILED')
sys.exit(1 if fails else 0)
