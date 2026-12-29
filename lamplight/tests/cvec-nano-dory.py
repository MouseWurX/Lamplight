#!/usr/bin/env python3
# Lamplight 0615 cvec-nano-dory, 0616 cvec-refuse, 0617 cvector-pairs: control vectors and the refusal dial on Mistral 5 Nano
# (nemochonk) and Dory 2 (dory2), a clear error on model types that can't use them, and the direction tool's list check.
#   python3 lamplight/tests/cvec-nano-dory.py <llama.cpp checkout, built with LLAMA_BUILD_TESTS=ON> [work folder] [extra args for every program, e.g. -dev CUDA0 -ngl 99]
# LT_BIN: another folder with the programs. Tiny made-up brains, nothing is downloaded. The dial's own checks on these two
# (the formula inside the engine at every kind of place, off = plain words, latch, two slots, MTP) are in refusal-dial.py,
# which makes its Nano and Dory 2 with make_brains below. Here:
#   vector:  a live control vector on one layer moves that layer's stream (its mean over Nano's 3 streams) by the vector and
#            nothing before it; words change, and {} gives the plain words back exactly
#   tool:    llama-cvector-generator --method mean writes what the same mean worked out from llama-act-dump's stream gives
#   refuse:  on a model type with no place (PLaMo 2) the dial, the live vector and --control-vector answer a clear error,
#            words stay plain, off and clear are fine, /props says refusal_dial false; on one with layers but no place
#            after the word lookup (Llama) the dial lists the layers only, and refuses weights for the word lookup alone
#   lists:   lists of different lengths, or empty, stop the tool with an error and no file
import json, os, subprocess, sys, tempfile, time, urllib.error, urllib.request

def make_dory2(path, np, gguf):
    E, FF, NH, NK, HD, V, C, A = 64, 96, 4, 2, 16, 128, 16, 8
    SK, HK, HV, INNER, M, K = 64, 2, 4, 128, 3, 4  # delta-net: key size, key heads, value heads, inner, updates a word, conv
    pattern, n_in, n_rec, n_out = 'MM*-*-', 1, 4, 1
    w = gguf.GGUFWriter(path, 'dory2'); a = 'dory2'
    w.add_context_length(4096); w.add_embedding_length(E); w.add_block_count(len(pattern)); w.add_feed_forward_length(FF)
    w.add_head_count(NH); w.add_head_count_kv(NK); w.add_key_length(HD); w.add_value_length(HD); w.add_layer_norm_rms_eps(1e-6)
    for k, v in [('input_layer_count', n_in), ('recurrent_layer_count', n_rec), ('output_layer_count', n_out), ('num_loops', 2),
                 ('loop_conditioning.hidden_size', C), ('loop_conditioning.max_loops', 4), ('loop_adapter_rank', A),
                 ('ssm.conv_kernel', K), ('ssm.inner_size', INNER), ('ssm.state_size', SK), ('ssm.time_step_rank', HV),
                 ('ssm.group_count', HK), ('ssm.householder_count', M)]:
        w.add_uint32(f'{a}.{k}', v)
    w.add_bool(f'{a}.loop_input_mixing', True)
    w.add_layer_pattern(pattern); w.add_recurrent_kv_cache_mode('per_loop')
    w.add_string('tokenizer.ggml.model', 'test')
    w.add_array('tokenizer.ggml.tokens', [f'tok_{i}' for i in range(V)])
    w.add_array('tokenizer.ggml.token_type', [1] * V); w.add_array('tokenizer.ggml.scores', [0.0] * V)
    for k in ('add_bos_token', 'add_eos_token', 'add_sep_token', 'add_space_prefix', 'remove_extra_whitespaces', 'clean_spaces'):
        w.add_bool('tokenizer.ggml.' + k, False)
    rng = np.random.default_rng(3)
    def r(name, *shape, s=0.1): w.add_tensor(name, (rng.standard_normal(shape) * s).astype(np.float32))
    def lin(name, i, o, bias=True):
        r(name + '.weight', o, i)
        if bias: r(name + '.bias', o, s=0.02)
    ones = lambda n: np.ones(n, np.float32)
    r('token_embd.weight', V, E, s=1.0); r('output.weight', V, E); w.add_tensor('output_norm.weight', ones(E))
    lin('loop_cond_up', 2 * C, C); lin('loop_cond_down', C, C); lin('loop_entry_gamma', C, E); lin('loop_entry_beta', C, E)
    lin('loop_exit_gate', C, E); lin('loop_input_mix', C, E); lin('state_update', E, E)
    w.add_tensor('loop_entry_norm.weight', ones(E)); r('state_alpha.weight', E)
    kd, conv = SK * HK, M * INNER + (M + 1) * SK * HK
    for i, kind in enumerate(pattern):
        p = f'blk.{i}.'
        w.add_tensor(p + 'attn_norm.weight', ones(E))
        if i >= n_in:
            lin(p + 'loop_gamma', C, E); lin(p + 'loop_beta', C, E); lin(p + 'loop_gate', C, E)
            lin(p + 'loop_adapter_gate', C, A); lin(p + 'loop_adapter_up', A, E, False); lin(p + 'loop_adapter_down', E, A, False)
        if kind == '-':
            r(p + 'ffn_up.weight', FF, E); r(p + 'ffn_down.weight', E, FF)
        elif kind == '*':
            r(p + 'attn_q.weight', NH * HD, E); r(p + 'attn_k.weight', NK * HD, E); r(p + 'attn_v.weight', NK * HD, E)
            r(p + 'attn_output.weight', E, NH * HD)
        else:
            r(p + 'attn_q.weight', kd, E); r(p + 'attn_k.weight', M * kd, E); r(p + 'attn_v.weight', M * INNER, E)
            r(p + 'attn_gate.weight', INNER, E); r(p + 'ssm_alpha.weight', HV, E); r(p + 'ssm_beta.weight', M * HV, E)
            w.add_tensor(p + 'ssm_a', -np.abs(rng.standard_normal(HV) * 0.5).astype(np.float32)); r(p + 'ssm_dt.bias', HV, s=0.5)
            r(p + 'ssm_conv1d.weight', conv, K, s=0.3); w.add_tensor(p + 'ssm_norm.weight', ones(INNER)); r(p + 'ssm_out.weight', E, INNER)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    return E, n_in + 2 * n_rec + n_out  # the engine counts each loop's layers

def add_nano_mtp(src, dst, np, gguf):
    # the same brain with its last layer (attention + experts) again as the MTP layer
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
    return E, n

def make_brains(src, work, np, gguf):
    # {arch: (plain file, file with MTP or None, n_embd, engine layers)}; Nano's maker is moe-route-ahead.py's
    lines = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'moe-route-ahead.py'), encoding='utf-8').read()
    lines = lines[lines.index('def make_nemochonk'):].split('\n')
    end = next(i for i, x in enumerate(lines[1:], 1) if x and not x.startswith(' '))
    ns = {'os': os, 'np': np, 'SRC': src, **{k: getattr(gguf, k) for k in ('GGUFReader', 'GGUFWriter', 'GGUFValueType')}}
    exec('\n'.join(lines[:end]), ns)
    nano = os.path.join(work, 'nano-tiny.gguf'); mtp = os.path.join(work, 'nano-tiny-mtp.gguf'); dory = os.path.join(work, 'dory2-tiny.gguf')
    ns['make_nemochonk'](nano)
    return {'nemochonk': (nano, mtp, *add_nano_mtp(nano, mtp, np, gguf)), 'dory2': (dory, None, *make_dory2(dory, np, gguf))}

def main():
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')  # a Windows log is cp1252
    if len(sys.argv) < 2: sys.exit('usage: cvec-nano-dory.py <checkout, built> [work folder] [extra args]')
    src = os.path.abspath(sys.argv[1])
    if os.path.isfile(os.path.join(src, 'llama.cpp', 'CMakeLists.txt')): src = os.path.join(src, 'llama.cpp')
    work = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='cvnd-')
    extra = sys.argv[3:]
    bins = os.environ.get('LT_BIN') or os.path.join(src, 'build', 'bin')
    os.makedirs(work, exist_ok=True)
    sys.path.insert(0, os.path.join(src, 'gguf-py'))
    import numpy as np, gguf
    fails = 0
    def check(name, ok, why=''):
        nonlocal fails
        print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''), flush=True)
        fails += not ok
    def run(prog, *args):
        return subprocess.run([os.path.join(bins, prog), *args, *extra], capture_output=True, text=True, errors='replace', timeout=600)
    def call(port, path, body=None):
        req = urllib.request.Request(f'http://127.0.0.1:{port}{path}', None if body is None else json.dumps(body).encode(),
                                     {'Content-Type': 'application/json'})
        try: return json.loads(urllib.request.urlopen(req, timeout=300).read())
        except urllib.error.HTTPError as e: return {'_status': e.code, **json.loads(e.read())}
    servers = []
    def serve(brain, *args):
        log = os.path.join(work, 'server.log')
        p = subprocess.Popen([os.path.join(bins, 'llama-server'), '-m', brain, '--port', '18347', '-c', '512', '-np', '1', '-t', '2', *args, *extra],
                             stdout=open(log, 'w'), stderr=subprocess.STDOUT, env={**os.environ, 'LLAMA_GUPPI': '0'})
        servers.append(p)
        for _ in range(600):
            if p.poll() is not None: return None
            try:
                if urllib.request.urlopen('http://127.0.0.1:18347/health', timeout=1).status == 200: return p
            except Exception: pass
            time.sleep(0.1)
        return None
    def stop(p):
        if p and p.poll() is None:
            p.terminate()
            try: p.wait(20)
            except subprocess.TimeoutExpired: p.kill(); p.wait()
    def words():
        return call(18347, '/completion', {'prompt': 'tok_5 tok_9 tok_17 tok_3', 'n_predict': 24, 'temperature': 0, 'ignore_eos': True,
                                           'cache_prompt': False}).get('content')
    def vector(path, arch, layers):
        w = gguf.GGUFWriter(path, 'controlvector'); w.add_string('controlvector.model_hint', arch); w.add_int32('controlvector.layer_count', len(layers))
        for l, v in layers.items(): w.add_tensor(f'direction.{l}', v.astype(np.float32))
        w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
        return path
    def dump(brain, prompts, n, E, *args):
        d = tempfile.mkdtemp(dir=work)
        r = run('llama-act-dump', '-m', brain, '--act-prompts', prompts, '--act-out', d, '--act-layers', 'all', '--act-dtype', 'f32', '-t', '2', *args)
        if r.returncode != 0: check('llama-act-dump ran', False, r.stderr[-400:]); return None
        return [np.fromfile(os.path.join(d, f'layer-{il}.f32'), np.float32).reshape(-1, E) for il in range(n)]
    def lines(name, xs):
        f = os.path.join(work, name); open(f, 'w').write(''.join(x + '\n' for x in xs)); return f
    # each pair has as many tokens on both sides in either vocabulary (the tool pads the shorter one, act-dump does not)
    pos = {'dory2': lines('pos.txt', ['tok_5 tok_9 tok_17', 'tok_3 tok_40 tok_22', 'tok_8 tok_61 tok_2']),
           'nemochonk': lines('pos-nano.txt', ['the red cat', 'one big house', 'my old car'])}
    neg = {'dory2': lines('neg.txt', ['tok_50 tok_19 tok_7', 'tok_33 tok_4 tok_12', 'tok_80 tok_6 tok_21']),
           'nemochonk': lines('neg-nano.txt', ['the new dog', 'two small trees', 'her first book'])}

    try:
        for arch, (brain, _, E, n) in make_brains(src, work, np, gguf).items():
            base = dump(brain, pos[arch], n, E); other = dump(brain, neg[arch], n, E)
            if base is None or other is None: continue
            # --- vector
            for il in (1, n // 2, n - 1):
                v = np.random.default_rng(il).normal(size=E) * float(np.abs(base[il]).mean()) * 3
                f = vector(os.path.join(work, f'{arch}-{il}.gguf'), arch, {il: v})
                got = dump(brain, pos[arch], n, E, '--control-vector', f)
                if got is None: continue
                gap = float(np.abs(got[il] - base[il] - v).max() / np.abs(v).max())
                check(f'{arch}: a vector on layer {il} moves its stream by the vector (gap {gap:.1e})', gap < 1e-4)
                check(f'{arch}: and nothing before layer {il}', all(np.array_equal(got[k], base[k]) for k in range(il)))
            p = serve(brain, '--live-control-vector')
            check(f'{arch}: server up', p is not None)
            if p:
                plain = words()
                r = call(18347, '/control-vector', {'file': f}); check(f'{arch}: live vector taken', '_status' not in r, str(r)[:200])
                f1 = os.path.join(work, f'{arch}-1.gguf'); call(18347, '/control-vector', {'file': f1})
                check(f'{arch}: the live vector changes the words', words() != plain)
                call(18347, '/control-vector', {}); check(f'{arch}: cleared = plain words exactly', words() == plain and bool(plain))
            stop(p)
            # --- tool
            out = os.path.join(work, f'{arch}-gen.gguf')
            r = run('llama-cvector-generator', '-m', brain, '--positive-file', pos[arch], '--negative-file', neg[arch], '--method', 'mean', '-o', out, '-t', '2')
            check(f'{arch}: llama-cvector-generator ran', r.returncode == 0 and os.path.exists(out), r.stderr[-300:])
            if os.path.exists(out):
                dirs = {t.name: np.array(t.data) for t in gguf.GGUFReader(out).tensors}
                check(f'{arch}: direction.1 .. direction.{n - 1}', sorted(dirs) == sorted(f'direction.{k}' for k in range(1, n)), str(sorted(dirs)))
                worst = 1.0
                for k in range(1, n):
                    m = (base[k - 1] - other[k - 1]).astype(np.float64).mean(0)
                    worst = min(worst, float(m @ dirs[f'direction.{k}'] / np.linalg.norm(m)))
                check(f'{arch}: each direction = the mean from llama-act-dump (worst cosine {worst:.7f})', worst > 0.99999)

        # --- refuse
        for a in ('plamo2', 'llama'):
            subprocess.run([os.path.join(bins, 'test-llama-archs'), '-a', f'^{a}$', '-s', '4', '-o', work], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        def made(a):
            f = os.path.join(work, f'{a}-dense.gguf'); rd = gguf.GGUFReader(f)
            return f, int(rd.fields[f'{a}.embedding_length'].contents())
        rnd = lambda E: np.random.default_rng(5).normal(size=E)
        brain, E = made('plamo2')
        f = vector(os.path.join(work, 'plamo2-dir.gguf'), 'plamo2', {1: rnd(E), 2: rnd(E)})
        p = serve(brain, '--refusal-dial', '--live-control-vector')
        check('no place: server up', p is not None)
        if p:
            plain = words()
            check('no place: /props refusal_dial false', call(18347, '/props').get('refusal_dial') is False)
            for what, path, body in [('the dial', '/context', {'refusal': {'direction': f}}), ('a live vector', '/control-vector', {'file': f}),
                                     ('live entries', '/control-vector', {'entries': [{'layer': 1, 'index': 0, 'value': 1.0}]})]:
                r = call(18347, path, body)
                check(f'no place: {what} refused, naming the model type', r.get('_status') == 501 and "(plamo2) can't use" in json.dumps(r), str(r)[:300])
            check('no place: off is fine', call(18347, '/context', {'refusal': {'off': True}}).get('refusal') == {'off': True})
            check('no place: clear and GET are fine', '_status' not in call(18347, '/control-vector', {}) and '_status' not in call(18347, '/control-vector'))
            check('no place: words still plain', words() == plain and bool(plain))
        stop(p)
        p = serve(brain, '--control-vector', f)
        check('no place: --control-vector stops the server, saying why', p is None and "can't use a control vector" in open(os.path.join(work, 'server.log')).read())
        stop(p)
        brain, E = made('llama')
        f = vector(os.path.join(work, 'llama-dir.gguf'), 'llama', {1: rnd(E)})
        p = serve(brain, '--refusal-dial')
        check('layers only: server up', p is not None)
        if p:
            check('layers only: /props refusal_dial true', call(18347, '/props').get('refusal_dial') is True)
            at = [x['at'] for x in call(18347, '/context', {'refusal': {'direction': f}}).get('refusal', {}).get('places', [])]
            check('layers only: the dial lists the layers and no word lookup', at and set(at) == {'layer'}, str(at))
            r = call(18347, '/context', {'refusal': {'direction': f, 'weights': [1]}})
            check('layers only: weights for the word lookup alone refused', r.get('_status') == 400 and 'none of the places' in json.dumps(r), str(r)[:300])
        stop(p)

        # --- lists
        for name, a, b in [('5 against 4 lines', ['tok_1'] * 5, ['tok_2'] * 4), ('empty', [], [])]:
            out = os.path.join(work, 'bad.gguf')
            if os.path.exists(out): os.remove(out)
            r = run('llama-cvector-generator', '-m', brain, '--positive-file', lines('a.txt', a), '--negative-file', lines('b.txt', b), '--method', 'mean', '-o', out)
            check(f'lists {name}: stops with an error, no file', r.returncode == 1 and not os.path.exists(out) and 'error: ' in r.stderr, f'{r.returncode} {r.stderr[-200:]}')
    finally:
        for p in servers: stop(p)
    print('ALL PASS' if fails == 0 else f'FAILS {fails}', flush=True)
    sys.exit(1 if fails else 0)

if __name__ == '__main__':
    main()
