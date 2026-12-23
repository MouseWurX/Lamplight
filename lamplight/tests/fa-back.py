#!/usr/bin/env python3
# Lamplight 0403-0405 check: the flash attention backward pass (ggml_flash_attn_ext_back) on every backend this build
# has (CPU, Vulkan, CUDA), against PyTorch autograd in double, and against ggml's own non-flash path
# (mul_mat + soft_max_ext + mul_mat, on the processor). Cases: NemoChonk-like top-k sparse masks (MQA, one K/V head),
# dense causal GQA, keys before the queries, ALiBi with softcap, sinks with top-k, and f16 K/V.
# Needs a C++ compiler, numpy, a built Lamplight (LT_BUILD, default <checkout>/build) and torch (pip install torch;
# without it only the non-flash comparison runs).
# Vulkan on a machine without a card: the llvmpipe driver with GGML_VK_VISIBLE_DEVICES=0.
# fa-back.py --bins <folder>: only the PyTorch half, on .bin files fa-back-check wrote elsewhere.
# Prints one line per case and backend, then ALL PASS or N FAILED.
import os, struct, subprocess, sys, tempfile
import numpy as np
try:
    import torch
except ImportError:  # the non-flash comparison still runs
    torch = None

HERE  = os.path.dirname(os.path.abspath(__file__))
SRC   = os.path.abspath(os.path.join(HERE, '..', '..'))
if os.path.isfile(os.path.join(SRC, 'llama.cpp', 'CMakeLists.txt')): SRC = os.path.join(SRC, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
BUILD = os.environ.get('LT_BUILD', os.path.join(SRC, 'build'))
BIN   = os.path.join(BUILD, 'bin')


def load(path):
    b = open(path, 'rb').read()
    hdr = struct.unpack('8q', b[:64])
    scale, max_bias, softcap = struct.unpack('3f', b[64:76])
    off, arrs = 76, []
    while off < len(b):
        n = struct.unpack('q', b[off:off + 8])[0]
        off += 8
        arrs.append(np.frombuffer(b[off:off + 4 * n], dtype=np.float32).astype(np.float64))
        off += 4 * n
    return hdr, (scale, max_bias, softcap), arrs


def reference(hdr, fl, arrs):
    D, DV, NQ, NKV, H, HK, S, has_sinks = hdr
    scale, max_bias, softcap = fl
    qd, kd, vd, md, gd, sd = arrs[:6]
    # ggml layouts, fastest first: q [D, NQ, H, S], k [D, NKV, HK, S], v [DV, NKV, HK, S], mask [NKV, NQ, 1, S],
    # out and go [DV, H, NQ, S]
    q = torch.tensor(qd.reshape(S, H, NQ, D), requires_grad=True)
    k = torch.tensor(kd.reshape(S, HK, NKV, D), requires_grad=True)
    v = torch.tensor(vd.reshape(S, HK, NKV, DV), requires_grad=True)
    m = torch.tensor(md.reshape(S, 1, NQ, NKV))
    go = torch.tensor(gd.reshape(S, NQ, H, DV)).permute(0, 2, 1, 3)  # -> [S, H, NQ, DV]
    rr = H // HK
    kr = k.repeat_interleave(rr, dim=1)
    vr = v.repeat_interleave(rr, dim=1)
    s = torch.einsum('shid,shjd->shij', q, kr)
    if softcap != 0.0:
        s = softcap * torch.tanh(s * (scale / softcap))
    else:
        s = s * scale
    n_head_log2 = 1 << int(np.floor(np.log2(H)))
    m0 = 2.0 ** (-max_bias / n_head_log2)
    m1 = 2.0 ** (-(max_bias / 2.0) / n_head_log2)
    slopes = torch.tensor([1.0 if max_bias <= 0 else (m0 ** (h + 1) if h < n_head_log2 else m1 ** (2 * (h - n_head_log2) + 1))
                           for h in range(H)], dtype=torch.float64).view(1, H, 1, 1)
    s = s + torch.where(torch.isinf(m), m, slopes * m)
    if has_sinks:
        sink = torch.tensor(sd, dtype=torch.float64).view(1, H, 1, 1).expand(S, H, NQ, 1)
        p = torch.softmax(torch.cat([s, sink], dim=-1), dim=-1)[..., :NKV]
    else:
        p = torch.softmax(s, dim=-1)
    out = torch.einsum('shij,shjd->shid', p, vr)
    (out * go).sum().backward()
    # back to ggml layouts
    return [q.grad.numpy().reshape(-1), k.grad.numpy().reshape(-1), v.grad.numpy().reshape(-1)], \
           out.permute(0, 2, 1, 3).detach().numpy().reshape(-1)


def rel(a, b):
    return float(np.sqrt(((a - b) ** 2).sum() / max((b ** 2).sum(), 1e-30)))


def check_bins(folder):
    # only the PyTorch half, on .bin files fa-back-check wrote elsewhere (e.g. on a card PC without torch)
    fails = 0
    for f in sorted(os.listdir(folder)):
        if not f.endswith('.bin'):
            continue
        hdr, fl, arrs = load(os.path.join(folder, f))
        grads, out = reference(hdr, fl, arrs)
        errs = [rel(arrs[7 + i], grads[i]) for i in range(3)]
        ok = max(errs) < 1e-5
        fails += not ok
        print(f'{f[:-4]:<28} torch: {"PASS" if ok else "FAIL"}  dq {errs[0]:.1e} dk {errs[1]:.1e} dv {errs[2]:.1e}'
              f'  (out {rel(arrs[6], out):.1e})')
    print('ALL PASS' if fails == 0 else f'{fails} FAILED')
    sys.exit(1 if fails else 0)


def main():
    if len(sys.argv) == 3 and sys.argv[1] == '--bins':
        check_bins(sys.argv[2])
    work = tempfile.mkdtemp(prefix='fa-back-')
    exe = os.path.join(work, 'fa-back-check')
    subprocess.check_call(['c++', '-std=c++17', '-O2', os.path.join(HERE, 'fa-back-check.cpp'), '-o', exe,
                           '-I', os.path.join(SRC, 'ggml', 'include'), '-L', BIN, '-lggml', '-lggml-base', f'-Wl,-rpath,{BIN}'])
    backends = ['CPU']
    if any(f.startswith('libggml-vulkan') for f in os.listdir(BIN)):
        backends.append('Vulkan0')
    if any(f.startswith('libggml-cuda') for f in os.listdir(BIN)):
        backends.append('CUDA0')
    backends = os.environ.get('FA_BACK_BACKENDS', ','.join(backends)).split(',')

    fails = 0
    for be in backends:
        env = {**os.environ}
        if be.startswith('Vulkan'):
            env.setdefault('GGML_VK_VISIBLE_DEVICES', '0')
        r = subprocess.run([exe, be, work], capture_output=True, text=True, env=env)
        for line in r.stdout.splitlines():
            if 'FAIL' in line and 'non-flash' in line:
                fails += 1
            print(line.replace('ALL PASS', '').strip()) if line.strip() not in ('ALL PASS',) else None
        if r.returncode not in (0, 1) or 'no backend' in r.stderr:
            print(f'{be}: did not run ({r.stderr.strip().splitlines()[-1] if r.stderr.strip() else r.returncode})')
            fails += 1
            continue
        for f in sorted(os.listdir(work)):
            if torch is None:
                break
            if not f.endswith(f'-{be}.bin'):
                continue
            hdr, fl, arrs = load(os.path.join(work, f))
            grads, out = reference(hdr, fl, arrs)
            kv_f16 = f.startswith('topk-f16kv')
            tol = 1e-5
            errs = [rel(arrs[7 + i], grads[i]) for i in range(3)]
            ok = max(errs) < tol
            fails += not ok
            print(f'{f[:-4]:<28} torch: {"PASS" if ok else "FAIL"}  dq {errs[0]:.1e} dk {errs[1]:.1e} dv {errs[2]:.1e}'
                  f'  (out {rel(arrs[6], out):.1e}){"  f16 K/V" if kv_f16 else ""}')
    if torch is None:
        print('torch: not installed, PyTorch comparison skipped')
    print('ALL PASS' if fails == 0 else f'{fails} FAILED')
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
