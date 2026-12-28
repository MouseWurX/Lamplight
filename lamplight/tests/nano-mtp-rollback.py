#!/usr/bin/env python3
# Lamplight 0618 test: Mistral 5 Nano's MTP guesses give the same words as plain decoding.
# Nano's delta product runs 3 updates per word; the rollback after a refused guess has to restore the state at the end
# of a word. A tiny random Nano (moe-route-ahead.py's maker) gets its last layer again as an MTP layer, and the server
# writes 12 words plain, with MTP (n-max 3 and 1), and with MTP + LLAMA_RS_REPLAY=1. Every run must pick the same words
# with the same odds (1e-3).
#   python3 nano-mtp-rollback.py <checkout, built> [work folder]
# LT_BIN names the folder with llama-server (default <checkout>/llama.cpp/build/bin); LT_DEV adds "-dev <name>" (Vulkan0).
import json, os, subprocess, sys, tempfile, time, urllib.request

def add_nano_mtp(src, dst, np, gguf):
    # the same brain with its last layer (attention + experts) again as the MTP layer (as in PR 293's cvec-nano-dory.py)
    r = gguf.GGUFReader(src); a = 'nemochonk'
    n = int(r.fields[f'{a}.block_count'].contents()); E = int(r.fields[f'{a}.embedding_length'].contents())
    w = gguf.GGUFWriter(dst, a)
    for k, f in r.fields.items():
        if k.startswith('GGUF.') or k == 'general.architecture': continue
        t = f.types[0]; sub = f.types[-1] if t == gguf.GGUFValueType.ARRAY else None; v = f.contents()
        if k == f'{a}.block_count': v = n + 1
        elif sub is not None and len(v) == n and not k.startswith('tokenizer'): v = v + [v[-1]]
        w.add_key_value(k, v, t, sub_type=sub)
    w.add_uint32(f'{a}.nextn_predict_layers', 1)
    for t in r.tensors:
        d = np.array(t.data)
        w.add_tensor(t.name, d)
        if t.name.startswith(f'blk.{n - 1}.') and '.hc_' not in t.name:
            w.add_tensor(t.name.replace(f'blk.{n - 1}.', f'blk.{n}.', 1), d)
    rng = np.random.default_rng(7); L = f'blk.{n}.nextn.'
    w.add_tensor(L + 'eh_proj.weight', (rng.standard_normal((E, 2 * E)) * 0.05).astype(np.float32))
    for k in ('enorm', 'hnorm', 'shared_head_norm'): w.add_tensor(L + k + '.weight', np.ones(E, np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

def main():
    if len(sys.argv) < 2: sys.exit('usage: nano-mtp-rollback.py <checkout, built> [work folder]')
    src = os.path.abspath(sys.argv[1])
    if os.path.isfile(os.path.join(src, 'llama.cpp', 'CMakeLists.txt')): src = os.path.join(src, 'llama.cpp')
    work = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='nmtp-')
    os.makedirs(work, exist_ok=True)
    bins = os.environ.get('LT_BIN') or os.path.join(src, 'build', 'bin')
    dev = ['-dev', os.environ['LT_DEV']] if os.environ.get('LT_DEV') else []
    sys.path.insert(0, os.path.join(src, 'gguf-py'))
    import numpy as np, gguf
    here = os.path.dirname(os.path.abspath(__file__))
    lines = open(os.path.join(here, 'moe-route-ahead.py'), encoding='utf-8').read()
    lines = lines[lines.index('def make_nemochonk'):].split('\n')
    end = next(i for i, x in enumerate(lines[1:], 1) if x and not x.startswith(' '))
    ns = {'os': os, 'np': np, 'SRC': src, **{k: getattr(gguf, k) for k in ('GGUFReader', 'GGUFWriter', 'GGUFValueType')}}
    exec('\n'.join(lines[:end]), ns)
    nano = os.path.join(work, 'nano-tiny.gguf'); brain = os.path.join(work, 'nano-tiny-mtp.gguf')
    ns['make_nemochonk'](nano)
    add_nano_mtp(nano, brain, np, gguf)

    port = 18419
    def go(args, env={}):
        log = open(os.path.join(work, 'server.log'), 'w')
        p = subprocess.Popen([os.path.join(bins, 'llama-server'), '-m', brain, '--port', str(port), '-c', '1024', '-np', '1', '-t', '2',
                              *dev, *args], stdout=log, stderr=subprocess.STDOUT, env={**os.environ, 'LLAMA_GUPPI': '0', **env})
        try:
            t0 = time.time()
            while True:
                if p.poll() is not None or time.time() - t0 > 120: return None
                try:
                    urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=1); break
                except Exception: time.sleep(0.1)
            body = {'prompt': 'tok_5 tok_9 tok_17 tok_3 tok_40 tok_22 tok_8 tok_61', 'n_predict': 12, 'temperature': 0,
                    'ignore_eos': True, 'cache_prompt': False, 'n_probs': 2}
            r = json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/completion', json.dumps(body).encode(),
                                                                       {'Content-Type': 'application/json'}), timeout=300))
            return [(x['id'], x['logprob']) for x in r['completion_probabilities']], r.get('timings', {})
        finally:
            p.terminate(); p.wait()

    fails = 0
    plain = go([])
    if not plain: sys.exit('FAIL plain: the server stopped (see server.log)')
    print('plain', [i for i, _ in plain[0]])
    M = ['--spec-type', 'draft-mtp']
    for name, args, env in (('mtp n-max 3', M, {}), ('mtp n-max 1', M + ['--spec-draft-n-max', '1'], {}),
                            ('mtp + replay', M, {'LLAMA_RS_REPLAY': '1'})):
        r = go(args, env)
        if not r:
            print(f'FAIL {name}: the server stopped'); fails += 1; continue
        same = len(r[0]) == len(plain[0]) and all(a[0] == b[0] and abs(a[1] - b[1]) < 1e-3 for a, b in zip(r[0], plain[0]))
        acc = {k: v for k, v in r[1].items() if 'draft' in k}
        print(('PASS ' if same else 'FAIL ') + f'{name}: same words and odds as plain {acc}' +
              ('' if same else f' got {[i for i, _ in r[0]]}'))
        fails += not same
    print('ALL PASS' if not fails else f'{fails} FAILED')
    sys.exit(1 if fails else 0)

main()
