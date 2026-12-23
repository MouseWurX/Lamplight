#!/usr/bin/env python3
"""Lamplight batching bench: N clients at once against llama-server, report total and per-slot decode speed. Stdlib only."""
import argparse, json, random, threading, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument('--port', type=int, default=8090)
ap.add_argument('--clients', type=int, default=8)
ap.add_argument('--tokens', type=int, default=256)
ap.add_argument('--prompt-tokens', type=int, default=2000)
ap.add_argument('--temp', type=float, default=0.8)
a = ap.parse_args()

words = 'river lamp stone garden window paper music silver orange quiet market winter bridge candle forest letter'.split()
def prompt(i):
    r = random.Random(i)
    return f'Story {i}: ' + ' '.join(r.choice(words) for _ in range(a.prompt_tokens)) + '\nContinue the story:'

res = [None] * a.clients
def run(i):
    body = json.dumps({'prompt': prompt(i), 'n_predict': a.tokens, 'ignore_eos': True, 'temperature': a.temp,
                       'cache_prompt': False}).encode()
    req = urllib.request.Request(f'http://localhost:{a.port}/completion', body, {'Content-Type': 'application/json'})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=1200) as f:
            j = json.load(f)
        t = j.get('timings', {})
        res[i] = {'wall': time.time() - t0, 'predicted_n': t.get('predicted_n'), 'predicted_ms': t.get('predicted_ms'),
                  'prompt_ms': t.get('prompt_ms'), 'per_slot_tps': t.get('predicted_per_second')}
    except Exception as e:
        res[i] = {'error': str(e)}

t0 = time.time()
th = [threading.Thread(target=run, args=(i,)) for i in range(a.clients)]
[x.start() for x in th]; [x.join() for x in th]
wall = time.time() - t0
ok = [r for r in res if r and 'error' not in r]
gen = sum(r['predicted_n'] or 0 for r in ok)
# decode-only total: tokens over the longest decode phase (all slots decode together after their prompts)
dec_s = max((r['predicted_ms'] or 0) for r in ok) / 1000 if ok else 0
print(json.dumps({'clients': a.clients, 'ok': len(ok), 'wall_s': round(wall, 2), 'gen_tokens': gen,
                  'total_decode_tps': round(gen / dec_s, 1) if dec_s else None,
                  'mean_per_slot_tps': round(sum(r['per_slot_tps'] or 0 for r in ok) / len(ok), 1) if ok else None,
                  'step_ms': round(dec_s * 1000 / a.tokens, 2) if dec_s else None,
                  'errors': [r['error'] for r in res if r and 'error' in r][:3]}))
