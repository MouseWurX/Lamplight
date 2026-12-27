#!/usr/bin/env python3
# Lamplight 0551 test: the server's expert trace with mass, and of neuron groups and attention heads, worked out in the graph
# instead of by stopping at every layer.
#   python3 lamplight/tests/trace-whole.py <llama.cpp checkout, built> [work folder] [-dev Vulkan0] [-m model.gguf]
# For each trace: the words and the odds (every digit) are those of an answer nobody traced; the picks, the mass and the
# layers' activity are those of the old way (LLAMA_EXPERT_TRACE=stop), the numbers to rounding. Where the stops change the
# words, which is what this patch is for, only what was read before the first changed word is compared.
# Brains: a tiny made-up mixture of experts and a tiny dense one whose neurons don't divide evenly, or -m. On a card also:
# experts in RAM, an expert cache, and the merged down projections (GGML_VK_MOE_FUSE, GGML_CUDA_MOE_DOWN_SUM).
# Software Vulkan (llvmpipe) needs GGML_VK_VISIBLE_DEVICES=0 GGML_VK_HOST_DEVICE_LOCAL=1. LT_BIN = the build's bin folder.
import json, os, subprocess, sys, tempfile, time, urllib.request
ARGS = sys.argv[1:]
def opt(name, default=None):
    if name not in ARGS: return default
    i = ARGS.index(name); v = ARGS[i + 1]; del ARGS[i:i + 2]; return v
DEV, GIVEN, PORT = opt('-dev', 'none'), opt('-m'), int(opt('-port', '18510'))
SRC = os.path.abspath(ARGS[0]) if ARGS else sys.exit('usage: trace-whole.py <llama.cpp checkout, built> [work folder] [-dev Vulkan0] [-m model]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')
WORK = os.path.abspath(ARGS[1]) if len(ARGS) > 1 else tempfile.mkdtemp(prefix='tracewhole-')
HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(os.environ.get('LT_BIN') or os.path.join(SRC, 'build', 'bin'), 'llama-server' + ('.exe' if os.name == 'nt' else ''))
os.makedirs(WORK, exist_ok=True)
LONG = ' '.join(f'word{i % 7} the mill kept {i} lanterns by the river, and every night it counted {i * 3} stars.' for i in range(34))
SHORT = 'The quick brown fox jumps over the lazy dog because'
N = 24

def make_brains():
    sys.path.insert(0, os.path.join(SRC, 'gguf-py'))
    import numpy as np
    from gguf import GGUFReader, GGUFWriter, GGUFValueType
    space = dict(globals(), np=np, GGUFReader=GGUFReader, GGUFWriter=GGUFWriter, GGUFValueType=GGUFValueType)
    src = open(os.path.join(HERE, 'experts-per-word.py'), encoding='utf-8').read().replace('\r\n', '\n')
    src = src[src.index('def make_moe'):src.index("MODEL = ")].replace('add_context_length(512)', 'add_context_length(2048)')
    exec(src, space)
    # the same brain without experts, 6001 neurons in 251 groups of 24 (the last one of 1)
    dense = src.replace('def make_moe', 'def make_dense').replace("'qwen3moe'", "'qwen3'").replace('16, 32\n', '16, 6001\n')
    dense = '\n'.join(l for l in dense.split('\n') if 'add_expert' not in l and 'gate_inp' not in l)
    for part in ('gate', 'up', 'down'): dense = dense.replace(f'ffn_{part}_exps', f'ffn_{part}')
    dense = dense.replace('r(E, FF, D, s=0.3)', 'r(FF, D, s=0.3)').replace('r(E, D, FF, s=0.3)', 'r(D, FF, s=0.02)')
    exec(dense, space)
    moe, den = os.path.join(WORK, 'whole-moe.gguf'), os.path.join(WORK, 'whole-dense.gguf')
    if not os.path.exists(moe): space['make_moe'](moe, used=4)
    if not os.path.exists(den): space['make_dense'](den)
    return moe, den

def serve(model, args, env, stop):
    log = os.path.join(WORK, f'server-{"stop" if stop else "whole"}.log')
    full = {**os.environ, 'LLAMA_GUPPI': '0', **env}
    full.pop('LLAMA_EXPERT_TRACE', None)
    if stop: full['LLAMA_EXPERT_TRACE'] = 'stop'
    p = subprocess.Popen([BIN, '-m', model, '--port', str(PORT), '-c', '2048', '-np', '1', '-dev', DEV, '-ngl', '99', '-lv', '4', *args],
                         stdout=subprocess.DEVNULL, stderr=open(log, 'w'), env=full)
    for _ in range(1200):
        try: urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health', timeout=1).read(); return p, log
        except Exception:
            if p.poll() is not None: break
            time.sleep(0.25)
    p.kill(); sys.exit('the server did not start, see ' + log)
def ask(prompt, **extra):
    body = {'prompt': prompt, 'n_predict': N, 'temperature': 0, 'n_probs': 5, 'cache_prompt': False, 'ignore_eos': True, **extra}
    r = urllib.request.Request(f'http://127.0.0.1:{PORT}/completion', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    r = json.loads(urllib.request.urlopen(r, timeout=1200).read())
    odds = [(x['id'], [(t['id'], t['logprob']) for t in x['top_logprobs']]) for x in r['completion_probabilities']]
    return odds, r.get('expert_trace')
fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''), flush=True)
    fails += not ok
def gap(a, b): # the biggest difference, as a part of the bigger number
    return max([abs(x - y)/max(abs(x), abs(y), 1e-9) for x, y in zip(a, b)] or [0.0])

MODES = {'mass': {'expert_trace_mass': True}, 'heads': {'expert_trace_heads': True}, 'plain': {}}
def run(label, model, args=(), env={}, modes=('mass', 'heads'), must=None, stop_args=None):
    # stop_args: where the old way gives no mass at all (an expert cache), it runs without the cache
    got = {}
    for stop in (False, True):
        p, log = serve(model, args if stop_args is None or not stop else stop_args, env, stop)
        try:
            for pname, prompt in (('short', SHORT), ('long', LONG)):
                off, _ = ask(prompt)
                for m in modes:
                    got[stop, pname, m] = (off, *ask(prompt, expert_trace=True, **MODES[m]))
                got[stop, pname, 'after'] = (off, ask(prompt)[0], None)
        finally:
            p.terminate(); p.wait()
        if must and not stop:
            text = open(log, encoding='utf-8', errors='replace').read()
            if os.name == 'nt' and 'planned inside' in must: # said when the server ends, which Windows doesn't let it do here
                check(f'{label}: the plan in the graph was not refused', 'IN_GRAPH NOT USED' not in text)
            else: check(f'{label}: the kernel this row is about ran', must in text, must)
    for pname in ('short', 'long'):
        off, after, _ = got[False, pname, 'after']
        check(f'{label}, {pname}: an answer after the traced ones is still the same', off == after)
        for m in modes:
            off, on, tr = got[False, pname, m]
            off2, on2, tr2 = got[True, pname, m]
            name = f'{label}, {pname}, {m if m != "plain" else tr and tr["kind"]}'
            check(f'{name}: the same words and odds as an answer nobody traced', on == off)
            if tr and not tr2 and m == 'heads' and GIVEN:
                print(f'NOTE {name}: the old way gives none (it needs every layer to be as wide), nothing to compare'); continue
            if not tr or not tr2:
                check(f'{name}: both ways give a trace', False, f'whole {bool(tr)}, stop {bool(tr2)}'); continue
            shape = ('kind', 'n_layer', 'n_expert', 'n_expert_used', 'n_ff', 'n_prompt')
            check(f'{name}: the same shape', all(tr[k] == tr2[k] for k in shape) and len(tr['rows']) == len(tr2['rows']), str([(tr[k], tr2[k]) for k in shape]))
            same = next((i for i, (a, b) in enumerate(zip(on, on2)) if a[0] != b[0]), len(on))
            rows = tr['n_prompt'] + same
            a, b = tr['rows'][:rows], tr2['rows'][:rows]
            if m == 'heads': a, b = a[1:], b[1:] # the first token has only itself to read: heads that share their keys tie
            cells = [(set(x), set(y)) for r, s in zip(a, b) for x, y in zip(r['e'], s['e'])]
            hit = sum(len(x & y) for x, y in cells)/max(1, sum(len(x) for x, _ in cells))
            exact = off2 == on2 and off2 == off # the stops changed nothing here: the same picks in the same order
            pure = sum(x['e'] == y['e'] for x, y in zip(a, b))/max(1, len(a))
            check(f'{name}: the picks of the old way ({hit:.4%} of them, {pure:.2%} of the tokens in the same order, stops {"changed nothing" if exact else "changed the odds"})', hit > ((0.99 if GIVEN and m == 'heads' else 0.999) if exact else 0.95 if not GIVEN else 0.5)) # a real brain has heads that tie to rounding
            if m == 'mass' and 'plain' in modes: # the picks don't change with what else is kept
                check(f'{name}: the picks of the plain trace', [r['e'] for r in tr['rows']] == [r['e'] for r in got[False, pname, 'plain'][2]['rows']])
            if m == 'mass':
                if 'mass' not in tr or 'mass' not in tr2:
                    check(f'{name}: both ways give a mass', False, str((tr.get('mass_why'), tr2.get('mass_why')))); continue
                la, lb = ([l for l in t['mass'] if l] for t in (tr, tr2)) # a layer without experts has none
                sa, sb = [sum(l) for l in la], [sum(l) for l in lb]
                g = gap(sa, sb); each = gap(sum(la, []), sum(lb, [])) if exact else 0
                check(f'{name}: the masses of the old way (gap {g:.1e} a layer, {each:.1e} an expert)', len(sa) == len(sb) and min(sa) > 0 and (g < 2e-3 and each < 2e-2 if exact else g < 5e-2 or same < N))
            elif m != 'plain' or tr['kind'] == 'neurons':
                n = len(a) if exact else tr['n_prompt'] - 1
                g = gap(sum((r['a'] for r in a[:n]), []), sum((r['a'] for r in b[:n]), []))
                check(f'{name}: the activity of the old way (gap {g:.1e})', max(a[0]['a']) > 0 and g < (2e-3 if exact else 0.5))

def early(model):
    # CUDA: a kernel that starts before the one it reads from has ended gives other numbers when nothing may start early
    got = []
    for env in ({}, {'GGML_CUDA_PDL': '0', 'GGML_CUDA_DISABLE_GRAPHS': '1'}):
        p, _ = serve(model, ('-b', '1024', '-ub', '1024'), env, False)
        try: got.append([ask(q, expert_trace=True, **MODES[m]) for q in (SHORT, LONG) for m in (('mass', 'heads') if EXPERTS else ('plain', 'heads'))])
        finally: p.terminate(); p.wait()
    check('model: the same numbers, every digit, when no kernel may start early', got[0] == got[1])

if GIVEN:
    EXPERTS = 'mass' in os.environ.get('TRACE_MODES', 'mass')
    run('model', GIVEN, args=('-b', '1024', '-ub', '1024'), modes=os.environ.get('TRACE_MODES', 'mass,heads').split(','))
    if EXPERTS and DEV.startswith('Vulkan'):
        run('model, merged down projections', GIVEN, args=('-b', '1024', '-ub', '1024'), env={'GGML_VK_MOE_FUSE': '1'}, modes=('mass',))
    if DEV.startswith('CUDA'): early(GIVEN)
    if EXPERTS and DEV.startswith('CUDA'):
        run('model, merged down projections', GIVEN, args=('-b', '1024', '-ub', '1024'), env={'GGML_CUDA_MOE_DOWN_SUM': '1'}, modes=('mass',))
else:
    moe, dense = make_brains()
    run('experts', moe, args=('-b', '2048', '-ub', '2048'))
    run('experts, micro-batches of 16', moe, args=('-b', '512', '-ub', '16'))
    run('dense', dense, args=('-b', '2048', '-ub', '2048'), modes=('plain', 'heads'))
    run('dense, micro-batches of 16', dense, args=('-b', '512', '-ub', '16'), modes=('plain', 'heads'))
    if DEV != 'none':
        run('experts in RAM', moe, args=('--n-cpu-moe', '2'), modes=('mass',))
        cache = ('--n-cpu-moe', '4', '--moe-cache-mib', '2', '-lm', 'none', '-b', '256', '-ub', '64')
        flat = dict(stop_args=('-b', '256', '-ub', '64'))
        run('an expert cache', moe, args=(*cache, '--moe-cache-cpu-share', '0'), modes=('mass', 'plain'), **flat)
        run('an expert cache looked up in the graph', moe, args=(*cache, '--moe-cache-cpu-share', '0'), env={'LLAMA_MOE_CACHE_IN_GRAPH': '1'}, modes=('mass', 'plain'), must='planned inside the graph', **flat)
        run('an expert cache with a processor share', moe, args=(*cache, '--moe-cache-cpu-share', '1'), modes=('mass', 'plain'), **flat)
    if DEV.startswith('Vulkan'):
        run('merged down projections', moe, env={'GGML_VK_MOE_FUSE': '1'}, modes=('mass',), must='vk-moe-fuse: MOE_DOWN_SUM')
    if DEV.startswith('CUDA'):
        run('merged down projections', moe, env={'GGML_CUDA_MOE_DOWN_SUM': '1'}, modes=('mass',))
print('ALL PASS' if fails == 0 else f'{fails} FAILED'); sys.exit(fails != 0)
