#!/usr/bin/env python3
# Lamplight 0299 grow-load bench, runs ON a rented card (see README.md). Compares, on one real MoE brain from Hugging
# Face (default: Qwen4-35B-A3B UD-Q4_K_XL, every part):
#   plain:  download the whole file (curl, one stream per part, as a plain fetch does), then load with every weight on
#           the card (on a card too small for the brain: the grow layout with a cache that fits), then answer.
#           Time to ready = download + load.
#   grow:   llama-grow-get into a fresh folder while llama-server (LLAMA_LOAD_GROW=1, experts through the MoE cache at
#           share 0, room for all of them) loads as it arrives. Time to ready, time to the first answer, download end.
#   grow-ref: the same layout as grow on the finished file (no growing), the words grow must match.
# Words: each prompt's text (greedy) must be the same in all three. Writes OUT/summary.txt (first line PASS or CHECK)
# and summary.json, and a line in OUT/STATUS at each step (the laptop dispatcher pushes them live).
#   python3 run.py <bin dir> <work dir> <out dir>
import json, os, shutil, subprocess, sys, time, urllib.request
BIN, W, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
# The card's memory (MiB): a brain bigger than the card cannot load "all on the card", so on a small card (the
# dispatcher rents the cheapest free one, often a 16 GB RTX 5080) plain loads with the grow layout and a cache that fits.
def card_mib():
    try: return int(subprocess.run(['nvidia-smi', '--query-gpu=memory.total', '--format=csv,noheader,nounits'],
                                   capture_output=True, text=True).stdout.split()[0])
    except Exception: return 0
CARD_MIB = int(os.environ.get('GROW_CARD_MIB', '0')) or card_mib()
REPO = os.environ.get('MODEL_REPO', '')
QUANT = os.environ.get('MODEL_QUANT', 'UD-Q4_K_XL')
CTX = os.environ.get('GROW_CTX', '8192')
PORT = 18299
PROMPTS = [
    ('code', 'Write a Python function that returns the n-th Fibonacci number using memoization, then explain it briefly.'),
    ('fact', 'List five facts about the Moon, one line each.'),
]
N_PREDICT = 96
res = {'model': None, 'rows': {}, 'checks': []}
procs = []

def status(s):
    with open(os.path.join(OUT, 'STATUS'), 'a') as f: f.write(f'{s} {time.strftime("%H:%M:%S", time.gmtime())}\n')
    print('==', s, flush=True)
def check(name, ok, why=''):
    res['checks'].append({'name': name, 'ok': bool(ok), 'why': why})
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''), flush=True)
def write_summary(final=False):
    fails = [c for c in res['checks'] if not c['ok']]
    head = ('PASS' if not fails else 'CHECK - ' + '; '.join(c['name'] for c in fails[:3])) if final else 'RUNNING (so far)'
    lines = [head, f"model: {res['model']}", '']
    for k, r in res['rows'].items():
        lines.append(f"{k}: " + ', '.join(f'{a} {b}' for a, b in r.items() if a != 'texts'))
    lines.append('')
    lines += [('PASS ' if c['ok'] else 'FAIL ') + c['name'] + (f" ({c['why']})" if c['why'] and not c['ok'] else '') for c in res['checks']]
    open(os.path.join(OUT, 'summary.part'), 'w').write('\n'.join(lines) + '\n')
    os.replace(os.path.join(OUT, 'summary.part'), os.path.join(OUT, 'summary.txt'))
    json.dump(res, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1)
def get(u): return json.load(urllib.request.urlopen(u, timeout=60))

# the brain's parts (MODEL_URLS, space separated, skips the search: tests)
if os.environ.get('MODEL_URLS'):
    urls = os.environ['MODEL_URLS'].split()
    parts = [u.rsplit('/', 1)[1] for u in urls]; r = 'MODEL_URLS'
else:
    cands = [REPO] if REPO else [m['id'] for m in get('https://huggingface.co/api/models?search=Qwen4-35B-A3B-GGUF&limit=50')]
    cands.sort(key=lambda r: (not r.lower().startswith('unsloth/'), r))
    for r in cands:
        files = [s['rfilename'] for s in get(f'https://huggingface.co/api/models/{r}').get('siblings', [])]
        parts = sorted(f for f in files if f.endswith('.gguf') and QUANT.lower() in f.lower() and 'mmproj' not in f.lower() and 'mtp' not in f.lower())
        if parts: break
    else:
        sys.exit(f'no {QUANT} files in {cands}')
    urls = [f'https://huggingface.co/{r}/resolve/main/{f}' for f in parts]
res['model'] = f'{r} {parts}'
print('model', res['model'], flush=True)

def env(extra):
    return {**{k: v for k, v in os.environ.items() if not k.startswith('LLAMA_')}, **extra}
def server(model, args, extra_env, log):
    p = subprocess.Popen([os.path.join(BIN, 'llama-server'), '-m', model, '--port', str(PORT), '-c', CTX, '-np', '1',
                          '-fa', 'on', '--fit', 'off', '-lv', '4', *os.environ.get('GROW_EXTRA_ARGS', '').split(), *args], stdout=subprocess.DEVNULL,
                         stderr=open(os.path.join(OUT, log), 'w'), env=env(extra_env))
    procs.append(p)
    return p
def ready(p, timeout=3600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if p.poll() is not None: return False
        try:
            urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health', timeout=2).read(); return True
        except Exception: time.sleep(0.1)
    return False
def ask(prompt):
    body = json.dumps({'prompt': prompt, 'n_predict': N_PREDICT, 'temperature': 0, 'cache_prompt': False}).encode()
    t0 = time.time()
    r = json.loads(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{PORT}/completion', data=body,
                   headers={'Content-Type': 'application/json'}), timeout=3600).read())
    return r['content'], time.time() - t0, r.get('timings', {}).get('predicted_per_second', 0)
def stop(p):
    p.terminate()
    try: p.wait(60)
    except subprocess.TimeoutExpired: p.kill(); p.wait()
def answer_all(row):
    texts = {}
    for name, pr in PROMPTS:
        txt, s, tps = ask(pr)
        texts[name] = txt
        res['rows'][row][f'{name}_s'] = round(s, 1)
        res['rows'][row][f'{name}_tps'] = round(tps, 1)
    res['rows'][row]['texts'] = texts
    return texts
try:
    # --- plain: download whole, then load all on the card
    status('plain-download')
    pd = os.path.join(W, 'plain'); os.makedirs(pd, exist_ok=True)
    t0 = time.time()
    dls = [subprocess.Popen(['curl', '-fL', '--retry', '4', '-s', '-o', os.path.join(pd, os.path.basename(u)), u]) for u in urls]
    rc = [d.wait() for d in dls]
    t_dl = time.time() - t0
    check('plain download', all(c == 0 for c in rc), str(rc))
    res['rows']['plain'] = {'download_s': round(t_dl, 1),
                            'GiB': round(sum(os.path.getsize(os.path.join(pd, os.path.basename(u))) for u in urls) / 2**30, 2)}
    write_summary()
    status('plain-load')
    t1 = time.time()
    brain_mib = int(res['rows']['plain']['GiB'] * 1024)
    # whole cache when the card has room, else what fits after ~5 GiB for the shared core, chat memory and buffers
    mib = str(min(brain_mib + 512, max(1024, CARD_MIB - 5120))) if CARD_MIB else str(brain_mib + 512)
    cache_args = ['-ngl', '99', '-ot', 'exps=CPU', '--moe-cache-mib', mib, '--moe-cache-cpu-share', '0']
    fits = not CARD_MIB or brain_mib + 3072 < CARD_MIB
    plain_args = ['-ngl', '99'] if fits else cache_args
    res['card_mib'] = CARD_MIB; res['rows']['plain']['layout'] = 'all on the card' if fits else f'experts via a {mib} MiB cache'
    p = server(os.path.join(pd, os.path.basename(urls[0])), plain_args, {}, 'plain.log')
    ok = ready(p)
    t_load = time.time() - t1
    check('plain server ready', ok, open(os.path.join(OUT, 'plain.log'), errors='replace').read()[-400:])
    res['rows']['plain'].update(load_s=round(t_load, 1), ready_s=round(t_dl + t_load, 1))
    plain = answer_all('plain') if ok else {}
    res['rows']['plain']['first_answer_s'] = round(t_dl + t_load + res['rows']['plain'].get('code_s', 0), 1)
    stop(p)
    write_summary()

    # --- grow: download and load at once
    status('grow')
    gd = os.path.join(W, 'grow'); os.makedirs(gd, exist_ok=True)
    t0 = time.time()
    gets = [subprocess.Popen([os.path.join(BIN, 'llama-grow-get'), u, os.path.join(gd, os.path.basename(u)), '--jobs', '8'],
                             stdout=open(os.path.join(OUT, f'grow-get-{i}.log'), 'w'), stderr=subprocess.STDOUT) for i, u in enumerate(urls)]
    procs.extend(gets)
    for u in urls:
        h = os.path.join(gd, os.path.basename(u)) + '.lamplight-have'
        while not os.path.exists(h) and time.time() - t0 < 300: time.sleep(0.05)
    t_haves = time.time() - t0
    args = cache_args
    p = server(os.path.join(gd, os.path.basename(urls[0])), args, {'LLAMA_LOAD_GROW': '1'}, 'grow.log')
    ok = ready(p)
    t_ready = time.time() - t0
    check('grow server ready', ok, open(os.path.join(OUT, 'grow.log'), errors='replace').read()[-400:])
    res['rows']['grow'] = {'ready_s': round(t_ready, 1), 'files_made_s': round(t_haves, 1)}
    write_summary()
    status('grow-answers')
    grow = {}
    if ok:
        txt, s, tps = ask(PROMPTS[0][1])
        res['rows']['grow'].update(first_answer_s=round(time.time() - t0, 1), code_s=round(s, 1), code_tps=round(tps, 1))
        grow[PROMPTS[0][0]] = txt
        write_summary()
        for name, pr in PROMPTS[1:]:
            txt, s, tps = ask(pr); grow[name] = txt
            res['rows']['grow'].update({f'{name}_s': round(s, 1), f'{name}_tps': round(tps, 1)})
    rcs = [g.wait() for g in gets]
    t_done = time.time() - t0
    check('grow download', all(c == 0 for c in rcs), str(rcs))
    res['rows']['grow']['download_s'] = round(t_done, 1)
    # once everything is in: the same prompts again (the steady speed, all experts on the card)
    if ok:
        again = {}
        for name, pr in PROMPTS:
            txt, s, tps = ask(pr); again[name] = txt
            res['rows']['grow'][f'{name}_after_tps'] = round(tps, 1)
        check('grow: same words after the download as during it', again == grow)
    res['rows']['grow']['texts'] = grow
    stop(p)
    L = open(os.path.join(OUT, 'grow.log'), errors='replace').read()
    check('grow: answered before the download ended (log)', 'answering before the download ends' in L)
    check('grow: the server was ready before the download ended', ok and t_ready < t_done)
    same_bytes = all(subprocess.run(['cmp', '-s', os.path.join(pd, os.path.basename(u)), os.path.join(gd, os.path.basename(u))]).returncode == 0 for u in urls)
    check('grow: the downloaded file is byte for byte the plain one', same_bytes)
    write_summary()

    # --- grow-ref: the grow layout on the finished file
    status('grow-ref')
    p = server(os.path.join(gd, os.path.basename(urls[0])), args, {}, 'grow-ref.log')
    ok2 = ready(p)
    res['rows']['grow-ref'] = {}
    ref = answer_all('grow-ref') if ok2 else {}
    stop(p)
    check('words: grow == grow-ref (same layout, finished file)', grow and grow == ref)
    check(f"words: grow == plain ({res['rows']['plain'].get('layout', '')})", grow and grow == plain)
    if grow and plain and grow != plain:
        res['rows']['grow-ref']['note'] = 'grow-ref == plain: %s' % (ref == plain)
    if ok:
        pr = res['rows']['plain'].get('first_answer_s'); gr = res['rows']['grow'].get('first_answer_s')
        # fair: the same parallel download (grow's own download time) and then a full load
        fair = round(res['rows']['grow'].get('download_s', 0) + res['rows']['plain'].get('load_s', 0) + res['rows']['plain'].get('code_s', 0), 1)
        res['rows']['speedup'] = {'first_answer_plain_s': pr, 'first_answer_parallel_dl_then_load_s': fair, 'first_answer_grow_s': gr,
                                  'x_vs_plain': round(pr / gr, 2) if pr and gr else None, 'x_vs_parallel': round(fair / gr, 2) if gr else None}
finally:
    for p in procs:
        if p.poll() is None: p.kill()
    write_summary(final=True)
    status('grow-bench done')
