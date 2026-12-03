#!/usr/bin/env python3
# Lamplight 0268 + 0269 + 0270 test, on the real llama-server with a tiny made-up brain (the server's choices, not the
# words, are checked, so any brain does; test-llama-archs -a '^llama$' -o DIR makes one).
# Ideas from FLYX (enwove/flyx, Apache-2.0, Copyright 2026 The flyx Authors): tests/apps/flyx-server/session_affinity.py.
# 0268 LLAMA_SESSION_KEY=1: two sessions with the same prompt get a slot each; each follow-up continues its own slot; a
#   sub-agent (x-claude-code-agent-id) is a session of its own; prompt_cache_key names a session too; the header's
#   value never shows in the log; without a key, the slot is chosen as before.
# 0270 LLAMA_SUPERSEDE=1: a retry of a running request in the same session ends the running one (400 "superseded");
#   another session's request with the same prompt does not.
# 0269 LLAMA_QUEUE_LIMIT / LLAMA_QUEUE_TIMEOUT_MS: past the limit a request gets 503 at once; a waiting one gets 503
#   after the timeout.
#   python3 lamplight/tests/session-keys.py <folder with llama-server> <tiny brain .gguf> [work folder]
import json, os, subprocess, sys, tempfile, threading, time, urllib.request, urllib.error
if len(sys.argv) < 3:
    sys.exit('usage: session-keys.py <folder with llama-server> <tiny brain .gguf> [work folder]')
BIN = os.path.join(os.path.abspath(sys.argv[1]), 'llama-server.exe' if os.name == 'nt' else 'llama-server')
MODEL = os.path.abspath(sys.argv[2])
WORK = os.path.abspath(sys.argv[3]) if len(sys.argv) > 3 else tempfile.mkdtemp(prefix='sesskeys-')
os.makedirs(WORK, exist_ok=True)

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({str(why)[:300]})' if why and not ok else ''), flush=True)
    fails += not ok

PORT = 50368
def start(env, np_=2, log='srv'):
    path = os.path.join(WORK, f'{log}.log')
    lf = open(path, 'w')
    p = subprocess.Popen([BIN, '-m', MODEL, '--port', str(PORT), '-c', str(8192 * np_), '-np', str(np_), '-t', '2',
                          '-b', '256', '-ub', '256', '--cache-ram', '0', '-lv', '4'],
                         stdout=subprocess.DEVNULL, stderr=lf, env={**os.environ, **env})
    procs.append(p)
    for _ in range(300):
        try:
            urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health', timeout=1).read(); return p, path
        except Exception: time.sleep(0.2)
    raise SystemExit('server did not start: ' + open(path).read()[-2000:])
import atexit
procs = []
atexit.register(lambda: [q.kill() for q in procs])
def stop(p):
    p.kill(); p.wait()
def logtext(path):
    return open(path, errors='replace').read().replace('\r\n', '\n')
def post(body, headers=None, timeout=300):
    r = urllib.request.Request(f'http://127.0.0.1:{PORT}/completion', data=json.dumps(body).encode(),
                               headers={'Content-Type': 'application/json', **(headers or {})})
    try:
        return 200, json.loads(urllib.request.urlopen(r, timeout=timeout).read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b'{}')
def gen(prompt, headers=None, n=4, extra=None):
    return post({'prompt': prompt, 'n_predict': n, 'temperature': 0, 'cache_prompt': True, **(extra or {})}, headers)

SYSTEM = [1] + [(i * 7) % 100 + 10 for i in range(300)]  # a shared "system prompt", 301 tokens
OPEN = SYSTEM + [120, 121, 122, 123]                      # and the same first question

# ---- 0268: session keys
p, log = start({'LLAMA_SESSION_KEY': '1'}, np_=3)
secret = 'private-session-value-1234'
s1, a = gen(OPEN, {'X-Claude-Code-Session-Id': secret})
s2, b = gen(OPEN, {'x-session-id': 'other-session'})
check('0268 two sessions, same prompt: a slot each', s1 == s2 == 200 and a['id_slot'] != b['id_slot'], (a.get('id_slot'), b.get('id_slot')))
_, a2 = gen(OPEN + [124, 125], {'x-claude-code-session-id': secret})
_, b2 = gen(OPEN + [124, 125], {'x-session-id': 'other-session'})
check('0268 each follow-up continues its own slot', a2['id_slot'] == a['id_slot'] and b2['id_slot'] == b['id_slot'], (a2['id_slot'], b2['id_slot']))
check('0268 the follow-up reads only its new part', a2['timings']['prompt_n'] < 32, a2['timings']['prompt_n'])
_, sub = gen(OPEN + [124, 125], {'x-claude-code-session-id': secret, 'x-claude-code-agent-id': 'worker'})
check('0268 a sub-agent is a session of its own (the free slot)', sub['id_slot'] not in (a['id_slot'], b['id_slot']), (sub['id_slot'], a['id_slot'], b['id_slot']))
_, k = gen(OPEN + [124, 125, 126], None, extra={'prompt_cache_key': 'other-session'})
check('0268 prompt_cache_key names a session', k['id_slot'] == b['id_slot'], (k['id_slot'], b['id_slot']))
text = logtext(log)
check('0268 the header value never reaches the log', secret not in text and 'other-session' not in text)
check('0268 the log says how the slot was chosen', 'selected slot by session key' in text)
stop(p)

# without the key nothing changes: the same prompt goes to the slot that holds it
p, log = start({})
_, a = gen(OPEN, {'x-session-id': 'one'})
_, b = gen(OPEN, {'x-session-id': 'two'})
check('0268 off: headers are ignored (same prompt, same slot)', a['id_slot'] == b['id_slot'], (a['id_slot'], b['id_slot']))
check('0268 off: no session-key lines', 'session key' not in logtext(log))
stop(p)

# ---- 0270: supersede
LONG = 7500
def long_request(headers, out, prompt=OPEN):
    out['r'] = gen(prompt, headers, n=LONG, extra={'ignore_eos': True})
p, log = start({'LLAMA_SESSION_KEY': '1', 'LLAMA_SUPERSEDE': '1'})
first = {}
t = threading.Thread(target=long_request, args=({'x-session-id': 'retry-me'}, first)); t.start()
time.sleep(1.0)
other = {}
t2 = threading.Thread(target=long_request, args=({'x-session-id': 'someone-else'}, other)); t2.start()
time.sleep(0.5)
status, again = gen(OPEN, {'x-session-id': 'retry-me'})
t.join(120)
code, body = first['r']
check('0270 a retry ends the running request (400 superseded)', code == 400 and 'superseded' in json.dumps(body), (code, body))
check('0270 the retry is answered', status == 200, status)
t2.join(300)
check("0270 another session's request with the same prompt runs to its end", other['r'][0] == 200 and other['r'][1]['tokens_predicted'] == LONG,
      (other['r'][0], other['r'][1].get('tokens_predicted')))
stop(p)

# ---- 0269: queue limit and timeout (one slot)
p, log = start({'LLAMA_QUEUE_LIMIT': '1', 'LLAMA_QUEUE_TIMEOUT_MS': '1500'}, np_=1)
busy = {}
t = threading.Thread(target=long_request, args=({}, busy, [1, 5, 6, 7])); t.start()
time.sleep(1.0)
waiting = {}
t2 = threading.Thread(target=lambda: waiting.__setitem__('r', gen([1, 8, 9]))); t2.start()
time.sleep(0.3)
code, body = gen([1, 10, 11])
check('0269 past the queue limit: 503 at once', code == 503 and 'busy' in json.dumps(body), (code, body))
t2.join(30)
check('0269 a request that waits past the timeout: 503', waiting['r'][0] == 503 and 'waited' in json.dumps(waiting['r'][1]), waiting['r'])
t.join(300)
check('0269 the running request is untouched', busy['r'][0] == 200, busy['r'][0])
stop(p)

print('ALL PASS' if fails == 0 else f'{fails} FAILED')
sys.exit(1 if fails else 0)
