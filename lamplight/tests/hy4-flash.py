#!/usr/bin/env python3
# Lamplight 0490 test: Hy4 flash / Hy4.1 flash (hy_v4_flash) with any of its GGUF files, tiny or real.
#   - with a reference build (ggml-org/llama.cpp from c9433313 on): the same next-word odds over texts longer than the
#     indexer's 2048 cells (llama-perplexity --kl-divergence against the reference's logits)
#   - llama-server writes the same words as the reference, one chat and three chats at once, GUPPI off and on
#   - 0344 LLAMA_PROMPT_PREFETCH=1 reads exactly the word-table rows the reading steps look up, and the words stay
#   - LLAMA_KQ_MASK_POS=1 (GUPPI's default) is turned down, not a crash
#   - 0494: a server with four chat slots keeps its graph from word to word, and the words stay
#   python3 lamplight/tests/hy4-flash.py <build>/bin <gguf> [reference build/bin or ''] [work folder] [-- extra engine flags]
# The extra flags go to our side only, e.g. `-- --device Vulkan0 -ngl 99`.
# A tiny random brain's odds are nearly flat: with a KLD under 0.0001 its top word may still move.
#   HY4_STEPS    what to do, default "kld words reuse prefetch maskpos guppi"
#                (and "picture" with HY4_MMPROJ=<mmproj gguf>: the same words about a picture)
#   HY4_CTX, HY4_CHUNKS, HY4_UBATCH   the scored text, default 1 piece of 3072 words in steps of 512
#   HY4_CONTROL=<step>  kld only: how far the first build is from the reference's odds when only its reading step changes.
#                Give the reference as both builds: that is the rounding of this brain on this card. It is kept in the work
#                folder, and a later kld there passes within 1.5 times of it
#   HY4_REF_ARGS  flags for the reference side, e.g. "-ngl 99"; HY4_WORDS how many words each reply has (default 24)
import json, os, re, shlex, signal, socket, subprocess, sys, tempfile, threading, time, urllib.request
args, extra = sys.argv[1:], []
if '--' in args: extra, args = args[args.index('--') + 1:], args[:args.index('--')]
if len(args) < 2: sys.exit('usage: hy4-flash.py <build>/bin <gguf> [reference bin] [work folder] [-- flags]')
BIN, GGUF = os.path.abspath(args[0]), args[1]
REF  = args[2] if len(args) > 2 else ''
WORK = args[3] if len(args) > 3 else tempfile.mkdtemp(prefix='hy4-')
os.makedirs(WORK, exist_ok=True)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STEPS = os.environ.get('HY4_STEPS', 'kld words reuse prefetch maskpos guppi').split()
CTX, CHUNKS, UB, NW = (os.environ.get(k, d) for k, d in (('HY4_CTX', '3072'), ('HY4_CHUNKS', '1'), ('HY4_UBATCH', '512'), ('HY4_WORDS', '24')))
REF_ARGS = shlex.split(os.environ.get('HY4_REF_ARGS', ''))
DEV = '--device' in extra or '-ngl' in extra   # on a card the last digits differ from the reference's
fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why else ''), flush=True)
    fails += not ok

book = open(os.path.join(ROOT, 'lamplight', 'ENGINE-MAP.md')).read()
CLEAN = {k: v for k, v in os.environ.items() if not k.startswith(('LLAMA_TABLE_', 'LLAMA_PROMPT_PREFETCH', 'LLAMA_GUPPI', 'LLAMA_KQ_MASK'))}

if REF and 'kld' in STEPS:
    text, base = os.path.join(WORK, 'text.txt'), os.path.join(WORK, 'base.bin')
    open(text, 'w').write(book[:400000])
    size = ['-c', CTX, '-b', CTX, '-ub', UB]
    def run(d, *a):
        p = subprocess.run([os.path.join(d, 'llama-perplexity'), '-m', GGUF, *a], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace', env=CLEAN)
        return p.returncode, p.stdout
    rc, out = (0, '') if os.path.exists(base) else run(REF, *size, *REF_ARGS, '--chunks', CHUNKS, '-f', text, '--kl-divergence-base', base)
    if rc: print(out[-3000:])
    control, kept = os.environ.get('HY4_CONTROL', ''), os.path.join(WORK, 'control.json')
    if control: size[-1] = control
    rc, out = run(BIN, *size, *extra, '--kl-divergence-base', base, '--kl-divergence') if rc == 0 else (1, '')
    m, t = re.search(r'Mean +KLD: +(-?[\d.]+)', out), re.search(r'Same top p: +([\d.]+)', out)
    if not (m and t): print(out[-3000:])
    got = f'KLD {m[1]}, same top word {t[1]}%' if m and t else 'no result'
    ok  = bool(rc == 0 and m and t)
    if control:
        if ok: json.dump({'kld': abs(float(m[1])), 'top': float(t[1])}, open(kept, 'w'))
        check(f'control: step {control} next to {UB} ran', ok, got)
    else:
        kld, top = 2e-3, 98.0
        if os.path.exists(kept):
            c = json.load(open(kept)); kld, top = max(kld, 1.5*c['kld']), min(top, 100 - 1.5*(100 - c['top']))
        check(f'the reference\'s odds over {CTX} words', ok and abs(float(m[1])) < kld and (float(t[1]) > top or abs(float(m[1])) < 1e-4),
              f'{got}; passes under {kld:.4f} and over {top:.1f}%')

class Server:
    def __init__(self, bin_dir, tag, flags, env={}, np=1):
        with socket.socket() as s: s.bind(('127.0.0.1', 0)); self.port = s.getsockname()[1]
        self.log = os.path.join(WORK, f'{tag}.log')
        self.p = subprocess.Popen([os.path.join(bin_dir, 'llama-server'), '-m', GGUF, '--port', str(self.port), '-np', str(np), *flags],
                                  stdout=open(self.log, 'w'), stderr=subprocess.STDOUT, env={**CLEAN, **env})
        for _ in range(9000):
            try:
                if urllib.request.urlopen(f'http://127.0.0.1:{self.port}/health', timeout=2).status == 200: return
            except Exception: pass
            if self.p.poll() is not None: break
            time.sleep(0.2)
        print(open(self.log, errors='replace').read()[-3000:]); raise SystemExit(f'FAIL the server for {tag} did not start')
    def ask(self, prompt, n=int(NW)):
        body = json.dumps({'prompt': prompt, 'n_predict': n, 'temperature': 0, 'top_k': 1, 'cache_prompt': True, 'ignore_eos': True, 'return_tokens': True}).encode()
        r = urllib.request.Request(f'http://127.0.0.1:{self.port}/completion', body, {'Content-Type': 'application/json'})
        j = json.loads(urllib.request.urlopen(r, timeout=3600).read()); return j['tokens'], j['timings']
    def together(self, prompts):
        res = [None]*len(prompts)
        def one(i): res[i] = self.ask(prompts[i])
        ts = [threading.Thread(target=one, args=(i,)) for i in range(len(prompts))]
        [t.start() for t in ts]; [t.join() for t in ts]; return res
    def stop(self):
        self.p.send_signal(signal.SIGINT)
        try: self.p.wait(120)
        except subprocess.TimeoutExpired: self.p.kill()
        return open(self.log, errors='replace').read()

LONG   = book[20000:32000]                       # about 3500 tokens: past the indexer's 2048 cells
PROMPT = ['The lantern on the hill', LONG, book[60000:63000]]
FLAGS  = ['-c', '16384', '-b', '2048', '-ub', '512', '--no-warmup']
def words(bin_dir, tag, flags, env={}, together=False):
    s = Server(bin_dir, tag, flags, env, np=len(PROMPT) if together else 1)
    try: res = s.together(PROMPT) if together else [s.ask(p) for p in PROMPT]
    finally: log = s.stop()
    for (_, t) in res: print(f"     {tag}: read {t['prompt_n']} at {t['prompt_per_second']:.0f}/s, wrote {t['predicted_n']} at {t['predicted_per_second']:.1f}/s")
    return [r[0] for r in res], log
same = lambda a, b: ', '.join(str(next((i for i, (x, y) in enumerate(zip(p, q)) if x != y), 'all')) for p, q in zip(a, b)) + ' words the same'

OFF = {'LLAMA_GUPPI': '0'}
plain = None
if {'words', 'reuse', 'prefetch', 'maskpos', 'guppi'} & set(STEPS):
    plain, _ = words(BIN, 'plain', FLAGS + extra, OFF)
if 'words' in STEPS:
    if REF:
        r, _ = words(REF, 'reference', FLAGS + REF_ARGS)
        # the last digits differ, and a tiny random brain's words are near ties: kld decides
        if DEV: print('     llama-server on a card next to the reference:', same(r, plain))
        else: check('llama-server: the reference\'s words', r == plain, same(r, plain))
    t, _ = words(BIN, 'three-chats', FLAGS + extra, OFF, together=True)
    if REF:
        r, _ = words(REF, 'reference-three-chats', FLAGS + REF_ARGS, together=True)
        print('     three chats at once next to the reference (steps are cut differently, so a word can move):', same(r, t))
    check('three chats at once: every reply is whole', all(len(x) == int(NW) for x in t), same(plain, t) + ' as alone')
if 'reuse' in STEPS:
    got = {}
    for tag, env in (('slots', OFF), ('slots-no-reuse', {**OFF, 'LLAMA_GRAPH_REUSE_DISABLE': '1'})):
        s = Server(BIN, tag, FLAGS + extra + ['-lv', '4'], env, np=4)
        try: w = [s.ask(p)[0] for p in PROMPT]
        finally: log = s.stop()
        got[tag] = (w, max([int(x) for x in re.findall(r'graphs reused = +(\d+)', log)] or [0]))
    check('0494: four slots keep the graph from word to word', got['slots'][1] >= int(NW) and got['slots-no-reuse'][1] == 0, f"{got['slots'][1]} reused")
    check('0494: the same words as with every graph made again', got['slots'][0] == got['slots-no-reuse'][0], same(got['slots'][0], got['slots-no-reuse'][0]))
if 'maskpos' in STEPS:
    w, log = words(BIN, 'maskpos', FLAGS + extra + ['-lv', '4'], {**OFF, 'LLAMA_KQ_MASK_POS': '1'})
    check('LLAMA_KQ_MASK_POS=1 is turned down, same words', w == plain and 'LLAMA_KQ_MASK_POS not used' in log, same(plain, w))
if 'prefetch' in STEPS:
    dump, cnt = os.path.join(WORK, 'rows.txt'), os.path.join(WORK, 'count.u32')
    for f in (dump, cnt): os.path.exists(f) and os.remove(f)
    s = Server(BIN, 'prefetch', FLAGS + extra + ['--lazy-mode', 'on'], {**OFF, 'LLAMA_PROMPT_PREFETCH': '1', 'LLAMA_PROMPT_PREFETCH_DUMP': dump, 'LLAMA_TABLE_COUNT': cnt})
    try: w = [s.ask(PROMPT[0], 1), s.ask(PROMPT[2], 1)]; time.sleep(1)
    finally: s.stop()
    import array
    a = array.array('I'); a.frombytes(open(cnt, 'rb').read() if os.path.exists(cnt) else b'')
    counted = {i for i, v in enumerate(a) if v}
    lists = [[int(x) for x in l.split()] for l in open(dump)] if os.path.exists(dump) else []
    read = {r for l in lists for r in l}
    # the engine's own dummy step at start looks up a few rows that no prompt has
    check('0344: the rows read ahead are the rows looked up', len(lists) == 2 and read <= counted and len(counted - read) <= 256,
          f'{len(read)} read ahead, {len(counted)} looked up, {len(read - counted)} never used')
    check('0344: the same words', [x[0] for x in w] == [plain[0][:1], plain[2][:1]])
if 'guppi' in STEPS:
    w, log = words(BIN, 'guppi', extra + ['--no-warmup', '-lv', '4'], {'LLAMA_GUPPI': '1', **{k: v for k, v in os.environ.items() if k.startswith('LLAMA_GUPPI_')}})   # e.g. LLAMA_GUPPI_MARGIN_MIB plays a small card
    print('\n'.join('     ' + l[:260] for l in log.splitlines() if 'guppi' in l.lower())[:6000])
    check('GUPPI on: whole replies', all(len(x) == int(NW) for x in w), same(plain, w) + ' as with it off')
if 'picture' in STEPS:
    # a 640 x 512 picture of soft colour bands (no picture library needed), asked through /v1/chat/completions
    import base64, struct, zlib
    w, h = 640, 512
    rows = b''.join(b'\0' + bytes(v for x in range(w) for v in ((x*255)//w, (y*255)//h, ((x + y) % 256))) for y in range(h))
    chunk = lambda t, d: struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d))
    png = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(rows)) + chunk(b'IEND', b'')
    msg = [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(png).decode()}},
                                        {'type': 'text', 'text': 'What do you see?'}]}]
    def look(bin_dir, tag, flags, env={}):
        s = Server(bin_dir, tag, flags + ['--mmproj', os.environ['HY4_MMPROJ']], env)
        try:
            body = json.dumps({'messages': msg, 'max_tokens': int(NW), 'temperature': 0, 'top_k': 1, 'ignore_eos': True, 'logprobs': True}).encode()
            r = urllib.request.Request(f'http://127.0.0.1:{s.port}/v1/chat/completions', body, {'Content-Type': 'application/json'})
            j = json.loads(urllib.request.urlopen(r, timeout=3600).read())
        finally: s.stop()
        print(f"     {tag}: {j['usage']['prompt_tokens']} words read with the picture:", repr((j['choices'][0]['message'].get('content') or '')[:80]))
        return [(t['id'], t['logprob']) for t in j['choices'][0]['logprobs']['content']]
    a = look(BIN, 'picture', FLAGS + extra, OFF)
    if REF:
        b = look(REF, 'reference-picture', FLAGS + REF_ARGS)
        n = next((i for i, (x, y) in enumerate(zip(a, b)) if x[0] != y[0]), len(b))
        check('a picture: the reference\'s words', n == len(b) or (DEV and n > 0), f'{n} of {len(b)}, first word\'s log odds {a[0][1]:.4f} / {b[0][1]:.4f}')
    else: check('a picture is read', len(a) == int(NW))
print('ALL PASS' if not fails else f'{fails} FAILED'); sys.exit(bool(fails))
