#!/usr/bin/env python3
# Lamplight 0406-0408 check: the expert routing backward pass (MUL_MAT_ID_BACK, batched GET_ROWS_BACK, broadcast DIV)
# against PyTorch on a tiny MoE layer, on each backend asked for.
#
#   python3 moe-backward.py <built Lamplight checkout> [backend ...]     (default backend: CPU)
#   LT_BIN=<dir with libggml*> picks a build folder other than <checkout>/build/bin
#   e.g.  python3 lamplight/tests/moe-backward.py . CPU Vulkan0 CUDA0
#
# moe-backward-step.cpp builds the layer the way build_moe_ffn does (router, gating, top-k picks, picked weights, norm,
# scale, experts up -> relu^2 -> down, weighted sum) and asks ggml for the input's gradient; PyTorch (float64) does the
# same with the experts as the layer holds them (quantized, turned back to floats) and the same picks.
# The picks themselves carry no gradient (argsort/top-k give I32), as in PyTorch's topk indices.
# Bars: F32 experts 1e-4 on the processor (float32 against float64), 1e-2 on a card (its forward rounds the experts'
# input to f16; the output is off by as much as the gradient); F16/BF16 experts 5e-3 and quantized experts 3e-2, because the
# forward rounds the expert input to the experts' dot type (q8 or f16) while PyTorch does not.
# Ops the backend lacks run on the processor behind it (the scheduler); the routing backward (MUL_MAT_ID_BACK,
# GET_ROWS_BACK) must run on the backend asked for, and the line from the step says how many other ops did not.
# Needs: pip install torch numpy. Prints PASS/FAIL lines, then ALL PASS or N FAILED.
import glob, os, struct, subprocess, sys, tempfile

import numpy as np
import torch

SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: moe-backward.py <checkout> [backend ...]')
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
BACKENDS = sys.argv[2:] or ['CPU']
BIN = os.environ.get('LT_BIN', os.path.join(SRC, 'build', 'bin'))
HERE = os.path.dirname(os.path.abspath(__file__))
WORK = tempfile.mkdtemp(prefix='moe-backward-')

# ggml type ids (ggml.h enum ggml_type)
TYPES = {'f32': 0, 'f16': 1, 'q4_0': 2, 'q8_0': 8, 'q4_k': 12, 'q6_k': 14, 'bf16': 30, 'mxfp4': 39}
BAR = {'f32': 1e-4, 'f16': 5e-3, 'bf16': 5e-3}

fails = 0
def check(name, ok, detail=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + ('' if ok or not detail else f'  ({detail})'), flush=True)
    fails += not ok

def ggml_link_args(bindir):
    # a shared build (BUILD_SHARED_LIBS=ON) keeps libggml*.so next to the programs; a static one (the stand-in pod's)
    # keeps libggml*.a under <build>/ggml/src, and then every backend's own libraries must be linked too
    if glob.glob(os.path.join(bindir, 'libggml.so*')) or glob.glob(os.path.join(bindir, 'ggml.dll')):
        return ['-L', bindir, '-lggml', '-lggml-base', '-lggml-cpu', f'-Wl,-rpath,{bindir}']
    libs = {}
    build = os.path.dirname(os.path.realpath(bindir))  # the pod's bin folder is a link into the build folder
    for a in glob.glob(os.path.join(build, 'ggml', 'src', '**', 'libggml*.a'), recursive=True):
        libs.setdefault(os.path.basename(a)[3:-2], a)
    if 'ggml' not in libs:
        sys.exit(f'no libggml.so in {bindir} and no libggml.a under {bindir}/../ggml/src')
    order = ['ggml'] + sorted(k for k in libs if k not in ('ggml', 'ggml-cpu', 'ggml-base')) + ['ggml-cpu', 'ggml-base']
    args = ['-Wl,--start-group'] + [libs[k] for k in order if k in libs] + ['-Wl,--end-group']
    if 'ggml-cuda' in libs:
        cuda = os.environ.get('CUDA_PATH') or '/usr/local/cuda'
        args += ['-L', os.path.join(cuda, 'lib64'), '-L', os.path.join(cuda, 'lib64', 'stubs'),
                 '-lcudart', '-lcublas', '-lcublasLt', '-lcuda', '-lrt', f'-Wl,-rpath,{os.path.join(cuda, "lib64")}']
        # GGML_CUDA_NCCL (on by default) links NCCL when cmake found it: take the same library from the build's cache
        try:
            cache = open(os.path.join(build, 'CMakeCache.txt')).read()
        except OSError:
            cache = ''
        nccl = [l.split('=', 1)[1] for l in cache.splitlines() if 'nccl' in l.lower() and ':FILEPATH=' in l
                and os.path.isfile(l.split('=', 1)[1])]
        if nccl:
            args += nccl + [f'-Wl,-rpath,{os.path.dirname(nccl[0])}']
        elif 'NCCL_FOUND' in cache or 'GGML_USE_NCCL' in cache or glob.glob('/usr/lib/*/libnccl.so*'):
            args += ['-lnccl']
    if 'ggml-vulkan' in libs:
        args += ['-lvulkan']
    return args + ['-fopenmp', '-lpthread', '-ldl', '-lm']

exe = os.path.join(WORK, 'moe-backward-step')
subprocess.check_call(['c++', '-std=c++17', '-O2', os.path.join(HERE, 'moe-backward-step.cpp'), '-o', exe,
                       '-I', os.path.join(SRC, 'ggml', 'include')] + ggml_link_args(BIN))

def case(backend, name, *, n_embd=256, n_ff=256, E=16, n_used=4, T=9, gating=0, norm_w=0, wtype='f32', bias=0,
         w_scale=1.0, norm_eps=1e-20, seed=0):
    rng = np.random.default_rng(seed)
    f = lambda *s, sc=1.0: (rng.standard_normal(s) * sc).astype(np.float32)
    x = f(T, n_embd)
    router = f(E, n_embd, sc=0.3)
    b = f(E, sc=0.5)
    up = f(E, n_ff, n_embd, sc=1 / np.sqrt(n_embd))
    down = f(E, n_embd, n_ff, sc=1 / np.sqrt(n_ff))
    r = f(T, n_embd)
    inp = os.path.join(WORK, 'in.bin'); out = os.path.join(WORK, 'out.bin')
    with open(inp, 'wb') as fh:
        fh.write(struct.pack('10i', n_embd, n_ff, E, n_used, T, gating, norm_w, TYPES[wtype], bias, 0))
        fh.write(struct.pack('2f', w_scale, norm_eps))
        for a in (x, router, b, up, down, r):
            fh.write(a.tobytes())
    p = subprocess.run([exe, backend, inp, out], capture_output=True, text=True, errors='replace', timeout=600)
    label = f'{backend} {name}'
    if p.returncode != 0:
        if 'unsupported unary op for backward pass: SIGMOID' in p.stderr or 'unsupported unary op for backward pass: sigmoid' in p.stderr:
            print(f'SKIP {label}: SIGMOID has no backward yet (the main backward thread adds it)', flush=True)
            return
        if p.returncode == 5:
            check(label + ': every op runs on the backend', False, p.stderr.strip()[-300:])
            return
        check(label + ': runs', False, (p.stdout + p.stderr)[-600:])
        return
    raw = open(out, 'rb').read()
    n = n_embd * T
    vals = np.frombuffer(raw[:4 * (2 * n + up.size + down.size)], dtype=np.float32)
    o_g, dx_g = vals[:n].reshape(T, n_embd), vals[n:2 * n].reshape(T, n_embd)
    up_h = vals[2 * n:2 * n + up.size].reshape(up.shape)
    down_h = vals[2 * n + up.size:].reshape(down.shape)
    ids = np.frombuffer(raw[4 * (2 * n + up.size + down.size):], dtype=np.int32).reshape(T, n_used)

    # PyTorch, float64, the experts as the layer holds them, the same picks
    D = torch.float64
    xt = torch.tensor(x, dtype=D, requires_grad=True)
    logits = xt @ torch.tensor(router, dtype=D).T
    probs = torch.sigmoid(logits) if gating == 1 else logits if gating == 2 else torch.softmax(logits, -1)
    sel = probs + torch.tensor(b, dtype=D) if bias else probs
    picks = torch.tensor(ids, dtype=torch.long)
    top = torch.topk(sel.detach(), n_used, dim=-1).indices
    same = all(set(top[t].tolist()) == set(ids[t].tolist()) for t in range(T))
    w = probs.gather(1, picks)
    if gating == 2:
        w = torch.softmax(w, -1)
    if norm_w:
        w = w / (w.sum(-1, keepdim=True) + norm_eps)
    w = w * w_scale
    U, Dn = torch.tensor(up_h, dtype=D), torch.tensor(down_h, dtype=D)
    hid = torch.relu(torch.einsum('tifk,tk->tif', U[picks], xt)) ** 2  # [T, n_used, n_ff]
    y = torch.einsum('tief,tif->tie', Dn[picks], hid)                                         # [T, n_used, n_embd]
    o = (y * w.unsqueeze(-1)).sum(1)
    (o * torch.tensor(r, dtype=D)).sum().backward()
    o_ref, dx_ref = o.detach().numpy(), xt.grad.numpy()

    bar = BAR.get(wtype, 3e-2)
    if backend != 'CPU' and wtype == 'f32':
        bar = 1e-2  # card forwards round F32 experts' input to f16 (RTX 5090 Vulkan, 33 tokens: output 2.4e-3, dx 5.4e-3)
    rel = lambda a, b: float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))
    check(f'{label}: ggml picks the same experts as torch.topk', same)
    check(f'{label}: layer output matches PyTorch (rel {rel(o_g, o_ref):.2e} <= {bar:g})', rel(o_g, o_ref) <= bar)
    check(f'{label}: input gradient matches PyTorch (rel {rel(dx_g, dx_ref):.2e} <= {bar:g})', rel(dx_g, dx_ref) <= bar)
    check(f'{label}: the backward pass used MUL_MAT_ID_BACK, on {backend}',
          'mul_mat_id_back nodes: 2, routing backward off the backend: 0' in p.stdout, p.stdout.strip() + ' ' + p.stderr.strip()[-300:])

for be in BACKENDS:
    for wt in ('f32', 'f16', 'bf16', 'q8_0', 'q4_0', 'q4_k', 'q6_k', 'mxfp4'):
        # Qwen-style: softmax over all experts, picked weights normalized
        case(be, f'softmax+norm {wt}', gating=0, norm_w=1, wtype=wt, seed=1)
    case(be, 'softmax no norm, one token', gating=0, T=1, seed=2)
    case(be, 'softmax over the picks, 33 tokens', gating=2, T=33, n_used=2, seed=3)
    case(be, 'one pick per token', gating=0, n_used=1, seed=4)
    # Nemotron / NemoChonk: sigmoid router, selection bias, normalized and scaled weights, relu^2 experts
    for wt in ('f32', 'mxfp4', 'q4_k'):
        case(be, f'nemotron-style sigmoid+bias+norm+scale {wt}', gating=1, bias=1, norm_w=1, w_scale=2.5,
             norm_eps=1e-20, wtype=wt, E=32, n_used=6, seed=5)

print('ALL PASS' if fails == 0 else f'{fails} FAILED')
sys.exit(1 if fails else 0)
