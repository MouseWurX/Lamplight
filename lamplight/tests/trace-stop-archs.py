#!/usr/bin/env python3
# Lamplight 0647 test: with LLAMA_EXPERT_TRACE=stop (what the server falls back to when the card has no room for the trace)
# every brain with experts still gives a trace with mass, and its picks are those of the kept trace, on the tiny random
# brains of test-llama-archs. Found on Ergo, whose norm per expert uses the picks a second time.
#   python3 lamplight/tests/trace-stop-archs.py <build>/bin <work folder> [name filter]
import glob, json, os, subprocess, sys, time, urllib.request
BIN, WORK = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
ONLY = sys.argv[3] if len(sys.argv) > 3 else 'moe'
PORT = int(os.environ.get('PORT', '18993'))
os.makedirs(WORK, exist_ok=True)
if not glob.glob(WORK + '/*.gguf'):
    subprocess.run([os.path.join(BIN, 'test-llama-archs'), '-o', WORK + os.sep], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
web = urllib.request.build_opener(urllib.request.ProxyHandler({}))
def ask(f, stop):
    env = dict(os.environ, LLAMA_GUPPI='0'); env.pop('LLAMA_EXPERT_TRACE', None)
    if stop: env['LLAMA_EXPERT_TRACE'] = 'stop'
    p = subprocess.Popen([os.path.join(BIN, 'llama-server'), '-m', f, '--port', str(PORT), '-t', '2', '-c', '512', '-np', '1'],
                         env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(200):
            if p.poll() is not None: return None
            try: web.open(f'http://127.0.0.1:{PORT}/health', timeout=2); break
            except OSError: time.sleep(0.1)
        body = {'prompt': [3, 5, 7, 11, 13, 17], 'n_predict': 6, 'temperature': 0, 'expert_trace': True, 'expert_trace_mass': True}
        r = urllib.request.Request(f'http://127.0.0.1:{PORT}/completion', json.dumps(body).encode(), {'Content-Type': 'application/json'})
        return json.load(web.open(r, timeout=60))
    except OSError: return None
    finally: p.kill(); p.wait()
ok = bad = skip = 0
for f in sorted(glob.glob(WORK + '/*.gguf')):
    name = os.path.basename(f)
    if ONLY not in name: continue
    kept = ask(f, False); t = (kept or {}).get('expert_trace')
    if not t or t.get('kind') != 'experts': skip += 1; print('SKIP', name, (kept or {}).get('expert_trace_why', 'does not serve or has no experts')); continue
    stop = ask(f, True) or {}; s = stop.get('expert_trace')
    same = bool(s) and [[sorted(l) for l in r['e']] for r in s['rows']] == [[sorted(l) for l in r['e']] for r in t['rows']]
    sized = bool(s) and (s.get('mass') is not None or bool(s.get('mass_why')))
    good = (same and sized) or (not s and 'more than once' in stop.get('expert_trace_why', '')) # GroveMoE, Metis 16: the reply says so
    ok += good; bad += not good
    print('PASS' if good else 'FAIL', name, '' if good else (stop.get('expert_trace_why') or f'same picks {same}, sizes or a reason {sized}'), (s or {}).get('mass_why') or ('' if s else stop.get('expert_trace_why')), flush=True)
print(f'{ok} passed, {skip} skipped, {bad} failed'); sys.exit(bad != 0 or ok == 0)
