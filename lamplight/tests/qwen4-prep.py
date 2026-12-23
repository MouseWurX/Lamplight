#!/usr/bin/env python3
"""Lamplight 0190-0192 (Qwen 4 prep) checks on tiny made-up qwen4exp brains, processor only.

usage: qwen4-prep.py <new build/bin> [<old build/bin>]

- 0190 PLE conv: the same odds (KLD) with an F32 and an F16 conv kernel, at a 512 and a 64 reading step,
  with LLAMA_PLE_CONV_F32=0 (upstream's way) too; graph nodes go down. With an old tree: the same odds as it.
- 0191 LLAMA_PLE_GATE_FIRST=1: the same odds; the compute buffer is printed.
- 0192: a dense qwen4exp (no experts) loads and runs; LLAMA_QWEN4_NORM_TOPK=0 logs its line;
  llama-server with 2 and 3 slots and q8_0 / q4_0 KV answers both requests.
- 0223: a file whose QSA compress ratio is set only off the trunk attention layers (what the converter wrote with a
  transformers that renames "full_attention") logs the repair and gives the same odds as the original.
"""
import json, os, re, subprocess, sys, tempfile, time, urllib.request
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _g in (os.path.join(HERE, '..', '..', 'gguf-py'), os.path.join(HERE, '..', '..', 'llama.cpp', 'gguf-py')):  # Lamplight 0452: llama.cpp/
    if os.path.isdir(_g): sys.path.insert(0, _g)
import gguf  # noqa: E402

NEW = sys.argv[1]
OLD = sys.argv[2] if len(sys.argv) > 2 else None
fails = []


def check(ok, what):
    print(('PASS ' if ok else 'FAIL ') + what)
    if not ok:
        fails.append(what)


def copy_gguf(src, dst, edit_kv=None, edit_tensors=None):
    r = gguf.GGUFReader(src)
    arch = r.fields['general.architecture'].contents()
    w = gguf.GGUFWriter(dst, arch)
    for k, f in r.fields.items():
        if k.startswith('GGUF.') or k == 'general.architecture':
            continue
        if f.types[0] == gguf.GGUFValueType.ARRAY and len(f.data) == 0:
            continue  # gguf-py can't write an empty array; the tiny brains don't need these
        v = edit_kv(arch, k, f.contents()) if edit_kv else f.contents()
        if f.types[0] == gguf.GGUFValueType.ARRAY:
            w.add_key_value(k, v, f.types[0], sub_type=f.types[-1])
        else:
            w.add_key_value(k, v, f.types[0])
    tensors = [(t.name, np.array(t.data).reshape([int(x) for x in reversed(t.shape)])) for t in r.tensors]
    # the converter squeezes the conv kernel to 2D ([hc_dim, kern] in numpy order), as real files have it; the new
    # test-llama-archs writes it 3D, which an old tree can't load
    tensors = [(n, d.reshape(d.shape[0], -1) if n.endswith('ple_conv1d.weight') else d) for n, d in tensors]
    if edit_tensors:
        tensors = edit_tensors(arch, r, tensors)
    for name, data in tensors:
        w.add_tensor(name, data)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


def run(binary, args, env=None):
    e = dict(os.environ, **(env or {}))
    p = subprocess.run([binary] + args, capture_output=True, text=True, env=e)
    return p.returncode, p.stdout + p.stderr


def ppl(bindir, model, text, ub, base, make_base=False, env=None):
    args = ['-m', model, '-f', text, '-c', '512', '-b', '512', '-ub', str(ub), '--chunks', '4', '-t', '2', '-lv', '4',
            '--kl-divergence-base', base]
    if not make_base:
        args.append('--kl-divergence')
    for _ in range(3):
        rc, out = run(os.path.join(bindir, 'llama-perplexity'), args, env)
        # on a busy machine the log thread can lose the last lines at exit (exit 0, no summary): read it again
        if rc != 0 or make_base or 'Maximum KLD' in out:
            break
    kld = re.search(r'Maximum KLD:\s+([-0-9.e]+)', out)
    top = re.search(r'Same top p:\s+([0-9.]+)', out)
    nodes = re.search(r'graph: nodes = (\d+)', out)
    buf = re.search(r'CPU compute buffer size =\s+([0-9.]+) MiB', out)
    return rc, out, (float(kld.group(1)) if kld else None), (float(top.group(1)) if top else None), \
        (int(nodes.group(1)) if nodes else None), (float(buf.group(1)) if buf else None)


def same(res, what):
    rc, out, kld, top, _, _ = res
    if kld is None:
        print(out[-1500:])
    # the tiny brain is random: with every word's KLD this small, a different top word is a near tie (one in ~1000)
    check(rc == 0 and kld is not None and kld < 1e-4 and top >= 99.8, f'{what}: max KLD {kld}, same top {top}%')


def server_check(bindir, model, extra, port):
    p = subprocess.Popen([os.path.join(bindir, 'llama-server'), '-m', model, '-c', '2048', '--port', str(port),
                          '-t', '2'] + extra, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=1)
                break
            except Exception:
                time.sleep(0.5)
        import concurrent.futures as cf

        def ask(prompt):
            req = urllib.request.Request(f'http://127.0.0.1:{port}/completion',
                                         data=json.dumps({'prompt': prompt, 'n_predict': 16}).encode(),
                                         headers={'Content-Type': 'application/json'})
            return json.load(urllib.request.urlopen(req, timeout=60)).get('tokens_predicted')
        with cf.ThreadPoolExecutor(2) as ex:
            got = list(ex.map(ask, ['the of and to', 'one all we their']))
        check(got == [16, 16], f'server {" ".join(extra)} on {os.path.basename(model)}: {got}')
    finally:
        p.kill(); p.wait()


with tempfile.TemporaryDirectory() as tmp:
    rc, out = run(os.path.join(NEW, 'test-llama-archs'), ['-a', 'qwen4exp'])
    check(rc == 0 and 'all 1 test(s) passed' in out, 'test-llama-archs -a qwen4exp')
    rc, out = run(os.path.join(NEW, 'test-llama-archs'), ['-a', 'qwen4exp', '-o', tmp])
    made = os.path.join(tmp, 'qwen4exp-moe.gguf')
    check(rc == 0 and os.path.exists(made), 'tiny qwen4exp brain made')
    moe = os.path.join(tmp, 'moe.gguf')
    copy_gguf(made, moe)

    f16 = os.path.join(tmp, 'f16conv.gguf')
    copy_gguf(made, f16, edit_tensors=lambda a, r, ts: [(n, d.astype(np.float16) if n.endswith('ple_conv1d.weight') else d)
                                                       for n, d in ts])

    def to_dense(arch, r, ts):
        n_embd = r.fields[f'{arch}.embedding_length'].contents()
        n_ff = r.fields[f'{arch}.feed_forward_length'].contents()
        n_ff = n_ff[0] if isinstance(n_ff, list) else n_ff
        rng = np.random.default_rng(7)
        blocks = sorted({n.split('.')[1] for n, _ in ts if '_exps' in n}, key=int)
        out = [(n, d) for n, d in ts if not any(x in n for x in ('_exps', 'ffn_gate_inp', '_shexp'))]
        for b in blocks:
            out.append((f'blk.{b}.ffn_gate.weight', (rng.standard_normal((n_ff, n_embd)) * 0.1).astype(np.float32)))
            out.append((f'blk.{b}.ffn_up.weight', (rng.standard_normal((n_ff, n_embd)) * 0.1).astype(np.float32)))
            out.append((f'blk.{b}.ffn_down.weight', (rng.standard_normal((n_embd, n_ff)) * 0.1).astype(np.float32)))
        return out
    zero = ('expert_count', 'expert_used_count', 'expert_shared_feed_forward_length', 'expert_feed_forward_length')
    dense = os.path.join(tmp, 'dense.gguf')
    copy_gguf(made, dense, edit_kv=lambda a, k, v: 0 if k in [f'{a}.{z}' for z in zero] else v, edit_tensors=to_dense)

    # the tiny brain: layer 0 linear, layer 1 attention, ratios [4, 4]; [4, 0] leaves the attention layer without one
    noratio = os.path.join(tmp, 'noratio.gguf')
    copy_gguf(made, noratio, edit_kv=lambda a, k, v: [4, 0] if k == f'{a}.attention.compress_ratios' else v)

    words = 'the of and to in a is that for it as was with be by on not he I this are or his from at which but'.split()
    rng = np.random.default_rng(1)
    text = os.path.join(tmp, 'text.txt')
    open(text, 'w').write(' '.join(rng.choice(words) for _ in range(6000)))

    for name, model in (('F32 kernel', moe), ('F16 kernel', f16)):
        base = os.path.join(tmp, f'{os.path.basename(model)}.kld')
        r0 = ppl(NEW, model, text, 512, base, make_base=True)
        check(r0[0] == 0, f'{name}: perplexity runs ({r0[4]} nodes, {r0[5]} MiB buffer)')
        same(ppl(NEW, model, text, 64, base), f'0190 {name}: step 64 vs 512')
        same(ppl(NEW, model, text, 512, base, env={'LLAMA_PLE_CONV_F32': '0'}), f'0190 {name}: LLAMA_PLE_CONV_F32=0')
        g = ppl(NEW, model, text, 512, base, env={'LLAMA_PLE_GATE_FIRST': '1'})
        same(g, f'0191 {name}: LLAMA_PLE_GATE_FIRST=1 (buffer {g[5]} MiB vs {r0[5]} MiB)')
        n = ppl(NEW, model, text, 512, base, env={'LLAMA_QWEN4_NORM_TOPK': '0'})
        check('not renormalised' in n[1], f'0192 {name}: LLAMA_QWEN4_NORM_TOPK=0 logs its line')
        if OLD:
            o = ppl(OLD, model, text, 512, base)
            same(o, f'0190 {name}: old tree vs new')
            print(f'     graph nodes: old {o[4]}, new {r0[4]}')

    r = ppl(NEW, noratio, text, 512, os.path.join(tmp, 'moe.gguf.kld'))
    check('sets no QSA compress ratio' in r[1], '0223: the missing trunk ratio is repaired (warning logged)')
    same(r, '0223: repaired file vs original')

    rc, out, *_ = ppl(NEW, dense, text, 64, os.path.join(tmp, 'dense.kld'), make_base=True)
    m = re.search(r'Final estimate: PPL = ([0-9.]+)', out)
    check(rc == 0 and m and np.isfinite(float(m.group(1))), f'0192 dense qwen4exp runs (PPL {m.group(1) if m else None})')

    port = 18300
    for model in (moe, dense):
        for extra in (['-np', '2', '-fa', 'on', '-ctk', 'q8_0', '-ctv', 'q8_0'], ['-np', '3', '-fa', 'off'],
                      ['-np', '2', '-fa', 'on', '-ctk', 'q4_0', '-ctv', 'q4_0']):
            port += 1
            server_check(NEW, model, extra, port)

print(f'\n{"all pass" if not fails else str(len(fails)) + " failed"}')
sys.exit(1 if fails else 0)
