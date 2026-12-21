#!/usr/bin/env python3
# Lamplight 0400-0402 linattn-back test: the backward of the linear-attention ops against PyTorch autograd.
#   python3 lamplight/tests/linattn-back.py <folder with libggml-base and libggml-cpu (e.g. build/bin)>
# Needs torch (CPU is enough) and numpy. Nothing downloaded, nothing written.
# For ssm_conv, ssm_scan (Mamba-2, with K state slots) and gated_delta_net (scalar gate and KDA, v heads sharing k
# heads, sequences sharing k), on the shapes of Mistral Nano 5 (NemoChonk) and Nemotron Cascade 3 made tiny, it runs
# the op forward on the ggml CPU backend, then the _back op with a random upstream grad, and compares every grad with
# torch.autograd on a float64 copy of the forward written from the op's definition. The GPU backends are compared
# with this CPU result by test-backend-ops (eval mode: SSM_CONV_BACK, SSM_SCAN_BACK, GATED_DELTA_NET_BACK; grad mode:
# *_GRAD against finite differences).
import ctypes as C, os, sys
import numpy as np
import torch

LIB = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else sys.exit('usage: linattn-back.py <folder with libggml-base, libggml-cpu>')
ext = '.dylib' if sys.platform == 'darwin' else ('.dll' if os.name == 'nt' else '.so')
pre = '' if os.name == 'nt' else 'lib'
base = C.CDLL(os.path.join(LIB, pre + 'ggml-base' + ext), mode=C.RTLD_GLOBAL)
cpu = C.CDLL(os.path.join(LIB, pre + 'ggml-cpu' + ext), mode=C.RTLD_GLOBAL)

class InitParams(C.Structure):
    _fields_ = [('mem_size', C.c_size_t), ('mem_buffer', C.c_void_p), ('no_alloc', C.c_bool)]

P = C.c_void_p
I64 = C.c_int64
def sig(lib, name, res, *args):
    f = getattr(lib, name)
    f.restype, f.argtypes = res, list(args)
    return f
ggml_init = sig(base, 'ggml_init', P, InitParams)
ggml_free = sig(base, 'ggml_free', None, P)
new4 = sig(base, 'ggml_new_tensor_4d', P, P, C.c_int, I64, I64, I64, I64)
new1 = sig(base, 'ggml_new_tensor_1d', P, P, C.c_int, I64)
nelements = sig(base, 'ggml_nelements', I64, P)
get_data = sig(base, 'ggml_get_data', P, P)
reshape3 = sig(base, 'ggml_reshape_3d', P, P, P, I64, I64, I64)
reshape2 = sig(base, 'ggml_reshape_2d', P, P, P, I64, I64)
ssm_conv = sig(base, 'ggml_ssm_conv', P, P, P, P)
ssm_scan = sig(base, 'ggml_ssm_scan', P, P, P, P, P, P, P, P, P, I64)
gdn = sig(base, 'ggml_gated_delta_net', P, P, P, P, P, P, P, P, I64)
conv_back = sig(base, 'ggml_ssm_conv_back', P, P, P, P, P)
scan_back = sig(base, 'ggml_ssm_scan_back', P, P, P, P)
gdn_back = sig(base, 'ggml_gated_delta_net_back', P, P, P, P)
new_graph = sig(base, 'ggml_new_graph', P, P)
expand = sig(base, 'ggml_build_forward_expand', None, P, P)
compute = sig(cpu, 'ggml_graph_compute_with_ctx', C.c_int, P, P, C.c_int)
F32, I32 = 0, 26

rng = np.random.default_rng(7)
fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({why})' if why and not ok else ''))
    fails += not ok

class Ctx:
    def __init__(self):
        self.ctx = ggml_init(InitParams(512 * 1024 * 1024, None, False))
    def t(self, *ne, data=None, i32=False):
        ne = list(ne) + [1] * (4 - len(ne))
        x = new4(self.ctx, I32 if i32 else F32, *ne)
        if data is not None:
            self.set(x, data)
        return x
    def set(self, x, arr):
        arr = np.ascontiguousarray(arr, dtype=np.int32 if arr.dtype.kind == 'i' else np.float32).reshape(-1)
        assert arr.size == nelements(x)
        C.memmove(get_data(x), arr.ctypes.data, arr.nbytes)
    def get(self, x, n=None):
        n = nelements(x) if n is None else n
        return np.ctypeslib.as_array(C.cast(get_data(x), C.POINTER(C.c_float)), shape=(n,)).copy()
    def run(self, out):
        g = new_graph(self.ctx)
        expand(g, out)
        assert compute(self.ctx, g, 4) == 0
    def free(self):
        ggml_free(self.ctx)

def rnd(*shape, lo=-1.0, hi=1.0):
    return rng.uniform(lo, hi, size=shape).astype(np.float32)

def close(name, got, want):
    want = want.detach().numpy().reshape(-1)
    err = np.abs(got - want).max()
    scale = max(np.abs(want).max(), 1e-3)
    check(name, err <= 2e-4 * scale + 1e-5, f'max err {err:.3g}, max {scale:.3g}')

T = lambda a: torch.tensor(a, dtype=torch.float64, requires_grad=True)

# ---- ssm_conv: numpy arrays are [s][c][t] (ggml ne reversed)
def test_conv(d_conv, d_inner, n_t, n_s):
    sx, w, dy = rnd(n_s, d_inner, d_conv - 1 + n_t), rnd(d_inner, d_conv), rnd(n_s, n_t, d_inner)
    c = Ctx()
    tsx, tw, tdy = c.t(d_conv - 1 + n_t, d_inner, n_s, data=sx), c.t(d_conv, d_inner, data=w), c.t(d_inner, n_t, n_s, data=dy)
    tsx3 = reshape3(c.ctx, tsx, d_conv - 1 + n_t, d_inner, n_s)
    tw2 = reshape2(c.ctx, tw, d_conv, d_inner)
    tdy3 = reshape3(c.ctx, tdy, d_inner, n_t, n_s)
    back = conv_back(c.ctx, tsx3, tw2, tdy3)
    c.run(back)
    g = c.get(back)
    c.free()
    x, ww = T(sx), T(w)
    y = torch.stack([sum(x[:, :, t + k] * ww[:, k] for k in range(d_conv)) for t in range(n_t)], dim=1)  # [s][t][c]
    (y * torch.tensor(dy, dtype=torch.float64)).sum().backward()
    tag = f'conv d_conv={d_conv} d_inner={d_inner} n_t={n_t} n_s={n_s}'
    close(tag + ' d sx', g[:sx.size], x.grad)
    close(tag + ' d w', g[sx.size:sx.size + w.size], ww.grad)

# ---- ssm_scan Mamba-2: x [s][t][h][i], dt [s][t][h], A [h], B/C [s][t][g][n], s0 [rs][h][i][n]
def test_scan(d_state, head_dim, n_head, n_group, n_t, n_s, K):
    s0 = rnd(n_s, n_head, head_dim, d_state, lo=-0.3, hi=0.3)
    x, dt = rnd(n_s, n_t, n_head, head_dim), rnd(n_s, n_t, n_head, lo=-2, hi=2)
    A = rnd(n_head, lo=-1.0, hi=-0.3)
    B, Cm = rnd(n_s, n_t, n_group, d_state), rnd(n_s, n_t, n_group, d_state)
    ids = np.arange(n_s, dtype=np.int32)[::-1].copy()
    n_y = x.size
    dout = rnd(n_y + K * s0.size)
    c = Ctx()
    ts = c.t(d_state, head_dim, n_head, n_s, data=s0)
    tx = c.t(head_dim, n_head, n_t, n_s, data=x)
    tdt = new4(c.ctx, F32, n_head, n_t, n_s, 1); c.set(tdt, dt); tdt = reshape3(c.ctx, tdt, n_head, n_t, n_s)
    tA = reshape2(c.ctx, c.t(1, n_head, data=A), 1, n_head)
    tB, tC = c.t(d_state, n_group, n_t, n_s, data=B), c.t(d_state, n_group, n_t, n_s, data=Cm)
    tids = new1(c.ctx, I32, n_s); c.set(tids, ids)
    fwd = ssm_scan(c.ctx, ts, tx, tdt, tA, tB, tC, tids, K)
    tdo = new1(c.ctx, F32, n_y + K * s0.size); c.set(tdo, dout)
    back = scan_back(c.ctx, fwd, tdo)
    c.run(back)
    nd = x.size + dt.size + A.size + B.size + Cm.size
    g = c.get(back, nd)
    c.free()
    xt, dtt, At, Bt, Ct = T(x), T(dt), T(A), T(B), T(Cm)
    st = torch.tensor(s0, dtype=torch.float64)[torch.tensor(ids.astype(np.int64))]  # [s][h][i][n]
    hg = n_head // n_group
    ys, snaps = [], {}
    for t in range(n_t):
        sp = torch.nn.functional.softplus(dtt[:, t])                    # [s][h]
        a = torch.exp(sp * At)                                           # [s][h]
        Bh = Bt[:, t].repeat_interleave(hg, dim=1)                       # [s][h][n]
        Ch = Ct[:, t].repeat_interleave(hg, dim=1)
        st = a[:, :, None, None] * st + (sp[:, :, None] * xt[:, t])[..., None] * Bh[:, :, None, :]
        ys.append((st * Ch[:, :, None, :]).sum(-1))                      # [s][h][i]
        snaps[n_t - 1 - t] = st
    y = torch.stack(ys, dim=1)                                           # [s][t][h][i]
    do = torch.tensor(dout, dtype=torch.float64)
    loss = (y.reshape(-1) * do[:n_y]).sum()
    for slot in range(K):
        if slot < n_t:
            loss = loss + (snaps[slot].reshape(-1) * do[n_y + slot * s0.size:n_y + (slot + 1) * s0.size]).sum()
    loss.backward()
    tag = f'scan d_state={d_state} head_dim={head_dim} heads={n_head} groups={n_group} n_t={n_t} n_s={n_s} K={K}'
    o = 0
    for name, ref in (('x', xt), ('dt', dtt), ('A', At), ('B', Bt), ('C', Ct)):
        n = ref.numel()
        close(f'{tag} d {name}', g[o:o + n], ref.grad)
        o += n

# ---- gated delta net: q/k [sk][t][hk][S], v [s][t][h][S], g [s][t][h][g0], beta [s][t][h], state [s][h][j][i]
def test_gdn(S, Hk, rep, n_t, n_s, rk3, K, kda):
    H = Hk * rep
    nsk = n_s // rk3
    q, k = rnd(nsk, n_t, Hk, S, lo=-0.5, hi=0.5), rnd(nsk, n_t, Hk, S, lo=-0.5, hi=0.5)
    v = rnd(n_s, n_t, H, S)
    g0 = S if kda else 1
    g = rnd(n_s, n_t, H, g0, lo=-1.0, hi=-0.05)
    beta = rnd(n_s, n_t, H, lo=0.1, hi=0.9)
    s0 = rnd(n_s, H, S, S, lo=-0.2, hi=0.2)
    n_o = v.size
    dout = rnd(n_o + K * s0.size)
    c = Ctx()
    tq, tk = c.t(S, Hk, n_t, nsk, data=q), c.t(S, Hk, n_t, nsk, data=k)
    tv = c.t(S, H, n_t, n_s, data=v)
    tg, tb = c.t(g0, H, n_t, n_s, data=g), c.t(1, H, n_t, n_s, data=beta)
    ts = c.t(S, S, H, n_s, data=s0)
    fwd = gdn(c.ctx, tq, tk, tv, tg, tb, ts, K)
    tdo = new1(c.ctx, F32, n_o + K * s0.size); c.set(tdo, dout)
    back = gdn_back(c.ctx, fwd, tdo)
    c.run(back)
    nd = q.size + k.size + v.size + g.size + beta.size
    gg = c.get(back, nd)
    c.free()
    qt, kt, vt, gt, bt = T(q), T(k), T(v), T(g), T(beta)
    M = torch.tensor(s0, dtype=torch.float64)                            # [s][h][j][i] = S[i][j]
    seq_k = torch.arange(n_s) // rk3
    head_k = torch.arange(H) % Hk
    scale = 1.0 / np.sqrt(S)
    outs, snaps = [], {}
    for t in range(n_t):
        kk = kt[seq_k][:, t][:, head_k]                                  # [s][h][i]
        qq = qt[seq_k][:, t][:, head_k]
        a = torch.exp(gt[:, t])                                          # [s][h][g0]
        Mp = M * a[:, :, None, :]                                        # row i scaled (KDA) or all (scalar)
        pred = (Mp * kk[:, :, None, :]).sum(-1)                          # [s][h][j]
        delta = bt[:, t][..., None] * (vt[:, t] - pred)
        M = Mp + delta[..., None] * kk[:, :, None, :]
        outs.append(scale * (M * qq[:, :, None, :]).sum(-1))             # [s][h][j]
        snaps[n_t - 1 - t] = M
    o = torch.stack(outs, dim=1)                                         # [s][t][h][j]
    do = torch.tensor(dout, dtype=torch.float64)
    loss = (o.reshape(-1) * do[:n_o]).sum()
    for slot in range(K):
        if slot < n_t:
            # slot layout [S, S, H, n_s] = [s][h][j][i]
            loss = loss + (snaps[slot].reshape(-1) * do[n_o + slot * s0.size:n_o + (slot + 1) * s0.size]).sum()
    loss.backward()
    tag = f'gdn S={S} k_heads={Hk} rep={rep} n_t={n_t} n_s={n_s} rk3={rk3} K={K} kda={kda}'
    off = 0
    for name, ref in (('q', qt), ('k', kt), ('v', vt), ('g', gt), ('beta', bt)):
        n = ref.numel()
        close(f'{tag} d {name}', gg[off:off + n], ref.grad)
        off += n

torch.set_num_threads(4)
test_conv(4, 24, 9, 2)
test_conv(4, 128, 1, 1)
for n_t in (1, 5, 17):
    test_scan(16, 8, 4, 2, n_t, 2, 1)      # Cascade 3 Mamba-2 made tiny (heads share B, C per group)
    test_scan(32, 4, 2, 1, n_t, 1, 3)
    test_gdn(8, 2, 2, n_t, 2, 1, 1, False)  # NemoChonk: v heads share k heads
    test_gdn(8, 1, 1, n_t, 4, 2, 2, False)  # sequences share k
    test_gdn(16, 2, 1, n_t, 1, 1, 3, True)  # KDA gate
print('linattn-back:', 'ALL PASS' if fails == 0 else f'{fails} FAILED')
sys.exit(1 if fails else 0)
