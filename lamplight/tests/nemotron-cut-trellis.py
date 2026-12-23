#!/usr/bin/env python3
"""Lamplight 0410 check: a cut Nemotron-H MoE brain (WickTrim) with trellis-coded (TRL) experts loads and runs.

Models' WickTrim Cascade 3 keeps a different expert count per MoE layer (0396) and codes the experts on TRL1-6 with
Hadamard sides of 128 points on the 2688-wide side and 64 points on the 1856-wide side (1856 is a multiple of 64, not
of 128). This makes the tiny cut brain of nemotron-cut-hf-match.py in that shape ('wide': hidden 384, expert rows
320), converts it, and replaces every expert tensor with random TRL codes and sides the way a coded GGUF carries them
(blk.N.ffn_{up,down}_exps.weight as TRLk [K, N, E], .trellis_s16 [K/16, E], .trellis_pre [K, E], .trellis_post [N, E],
trellis.desc.<name> = rows kind/block/shards, cols kind/block/shards, parts): up 384 -> 320 with a 128-point input side
and a 64-point output side, down 320 -> 384 with a 64-point input side and a 128-point output side. The reference
file holds the same experts decoded to f32 by ggml_trellis_dequantize_expert. Both must give the same odds (max KLD,
same top) on the processor and, when a Vulkan build is given, on Vulkan (-ngl 99), for every code width asked.

usage: nemotron-cut-trellis.py <build/bin> [<vulkan build/bin>] [bits ...]   (torch and transformers 5.27+)
"""
import ctypes, os, re, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.normpath(os.path.join(HERE, '..', '..'))
if os.path.isfile(os.path.join(TREE, 'llama.cpp', 'CMakeLists.txt')): TREE = os.path.join(TREE, 'llama.cpp')  # Lamplight 0452: llama.cpp's files live in llama.cpp/
sys.path.insert(0, os.path.join(TREE, 'gguf-py'))
if len(sys.argv) < 2:
    sys.exit(__doc__)
BIN = sys.argv[1]
VK = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].isdigit() else None
BITS = [int(a) for a in sys.argv[2:] if a.isdigit()] or [2, 3, 4]
MAKER = os.path.join(HERE, 'nemotron-cut-hf-match.py')
TEXT = os.path.join(TREE, 'README.md')  # any text of 512 tokens or more: the odds compared are the two files'
N_CTX = 256

import numpy as np, gguf  # noqa: E402

fails = []


def check(ok, what):
    print(('PASS ' if ok else 'FAIL ') + what)
    if not ok:
        fails.append(what)


def kld(binp, model, base, extra=(), env=None):
    p = subprocess.run([os.path.join(binp, 'llama-perplexity'), '-m', model, '--kl-divergence-base', base,
                        '--kl-divergence', '-c', str(N_CTX), '-b', str(N_CTX), '-t', '4', '-v', *extra],
                       capture_output=True, text=True, env=dict(os.environ, **(env or {})))
    out = p.stdout + p.stderr
    mx = re.search(r'Maximum KLD:\s+([0-9.e-]+)', out); top = re.search(r'Same top p:\s+([0-9.]+)', out)
    if not mx: print(out[-2500:])
    return (float(mx.group(1)) if mx else None), (float(top.group(1)) if top else None), out


def maker(args):
    r = subprocess.run([sys.executable, MAKER, BIN] + args, capture_output=True, text=True)
    if r.returncode: print(r.stdout[-1500:], r.stderr[-3000:])
    return r.returncode == 0


lib = ctypes.CDLL(os.path.join(BIN, 'libggml-base.so'))
lib.ggml_trellis_dequantize_expert.restype = ctypes.c_bool
lib.ggml_trellis_dequantize_expert.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
                                               ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                               ctypes.c_int, ctypes.c_void_p]


def code_experts(src, coded, dense, bits, seed):
    """coded: the experts as random TRL codes with sides; dense: the same experts decoded to f32"""
    rd = gguf.GGUFReader(src)
    arch = rd.fields['general.architecture'].contents()
    rng = np.random.default_rng(seed)
    # a coded file stores TRL1-6 as NariQ's ids 44..49 and says trellis.version = 1; gguf.cpp moves them to ggml's
    # GGML_TYPE_TRL1-6 (46..51), the ids ggml_trellis_dequantize_expert takes
    qtype = gguf.GGMLQuantizationType(int(gguf.GGMLQuantizationType.TRL1) + bits - 1)
    ggml_type = 46 + bits - 1
    wc = gguf.GGUFWriter(coded, arch=arch, endianess=rd.endianess)
    wd = gguf.GGUFWriter(dense, arch=arch, endianess=rd.endianess)
    for f in rd.fields.values():
        if f.name.startswith('GGUF.') or f.name == 'general.architecture':
            continue
        vt = f.types[0]
        sub = f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
        for w in (wc, wd):
            w.add_key_value(f.name, f.contents(), vt, sub_type=sub)
    wc.add_uint32('trellis.version', 1)
    n_coded = 0
    for t in rd.tensors:
        m = re.fullmatch(r'(blk\.\d+\.ffn_(up|down)_exps)\.weight', t.name)
        if not m:
            for w in (wc, wd):
                w.add_tensor(t.name, np.array(t.data), raw_shape=list(reversed([int(x) for x in t.shape])), raw_dtype=t.tensor_type)
            continue
        K, N, E = (int(x) for x in t.shape)  # ggml order
        rows_block, cols_block = (64, 128) if m.group(2) == 'up' else (128, 64)
        assert K % cols_block == 0 and N % rows_block == 0, (t.name, K, N)
        desc = np.array([1, rows_block, 1, 1, cols_block, 1, 1, N], np.int32)
        codes = rng.integers(0, 256, size=E * N * K * 2 * bits // 16, dtype=np.uint8)
        s16 = (rng.uniform(0.6, 1.4, size=(E, K // 16)) * 0.06 / 70).astype(np.float16)  # |v| ~ 70 -> weights ~ 0.06
        pre = rng.choice([-1.0, 1.0], size=(E, K)).astype(np.float32)
        post = rng.uniform(0.8, 1.2, size=(E, N)).astype(np.float32) * rng.choice([-1.0, 1.0], size=(E, N)).astype(np.float32)
        dq = np.zeros((E, N, K), np.float32)
        for e in range(E):
            ok = lib.ggml_trellis_dequantize_expert(ggml_type, codes.ctypes.data, K, N, e, s16.ctypes.data, pre.ctypes.data,
                                                    post.ctypes.data, desc.ctypes.data, len(desc), dq[e].ctypes.data)
            assert ok, (t.name, e)
        wc.add_tensor(t.name, codes.reshape(E, N, K * 2 * bits // 16), raw_dtype=qtype)  # gguf-py takes the byte shape
        wc.add_tensor(m.group(1) + '.trellis_s16', s16)
        wc.add_tensor(m.group(1) + '.trellis_pre', pre)
        wc.add_tensor(m.group(1) + '.trellis_post', post)
        wc.add_key_value('trellis.desc.' + m.group(1), desc.tolist(), gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.INT32)
        wd.add_tensor(t.name, dq)
        n_coded += 1
    for w in (wc, wd):
        w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    return n_coded


keep = os.environ.get('NEMO_TRL_DIR')  # a folder to keep the files in (looking into a failure), else a temporary one
with tempfile.TemporaryDirectory() as tmp:
    if keep:
        os.makedirs(keep, exist_ok=True)
        tmp = keep
    check(maker(['--make', tmp, 'wide']), 'tiny cut brain made in the wide shape (hidden 384, expert rows 320)')
    src = os.path.join(tmp, 'cut.gguf')
    check(maker(['--convert', os.path.join(tmp, 'cut'), src, 'f32']) and os.path.exists(src), 'cut brain converted (f32)')
    for bits in BITS:
        coded, dense = os.path.join(tmp, f'trl{bits}.gguf'), os.path.join(tmp, f'trl{bits}-dense.gguf')
        n = code_experts(src, coded, dense, bits, seed=bits)
        check(n == 6, f'TRL{bits}: 3 MoE layers x up, down coded ({n} tensors)')
        base = os.path.join(tmp, f'trl{bits}.kld')
        p = subprocess.run([os.path.join(BIN, 'llama-perplexity'), '-m', dense, '--kl-divergence-base', base, '-f', TEXT,
                            '--chunks', '2', '-c', str(N_CTX), '-b', str(N_CTX), '-t', '4'], capture_output=True, text=True)
        if p.returncode: print((p.stdout + p.stderr)[-2000:])
        check(p.returncode == 0 and os.path.exists(base), f'TRL{bits}: decoded reference odds saved')
        m, t, out = kld(BIN, coded, base)
        check(re.search(r'n_expert\s+=\s+\[0, 8, 0, 5, 0, 3\]', out) is not None, f'TRL{bits}: coded cut file loads with 0, 8, 0, 5, 0, 3 experts')
        check(m is not None and m < 1e-3 and t is not None and t >= 99.0, f'TRL{bits} CPU: coded vs decoded: max KLD {m}, same top {t}%')
        if VK:
            # Vulkan's own rounding moves this random tiny brain's flat odds (the decoded f32 file on Vulkan: mean KLD
            # up to about 5e-4, max 0.04 against the processor); the coded experts' int8 input (trellis_mvq, from 5
            # tokens) adds up to about 1e-3 more (TRL3: 7e-4 over 6e-6). The fused input side (0410, trellis_q8_runs)
            # must give exactly the unfused odds.
            def mean_kld(out):
                r = re.search(r'Mean\s+KLD:\s+([0-9.e-]+)', out)
                return float(r.group(1)) if r else None
            _, _, out_d = kld(VK, dense, base, ('-ngl', '99'))
            m, t, out = kld(VK, coded, base, ('-ngl', '99'))
            _, _, out_u = kld(VK, coded, base, ('-ngl', '99'), env={'LAMPLIGHT_TRELLIS_VK_Q8_RUNS': '0'})
            on_vk = re.search(r'offloaded \d+/\d+ layers to GPU', out) is not None
            fl, mc = mean_kld(out_d), mean_kld(out)
            check(on_vk and fl is not None and mc is not None and mc <= fl + 2e-3 and t is not None and t >= 97.0,
                  f'TRL{bits} Vulkan: coded vs decoded: mean KLD {mc} (decoded f32 on Vulkan {fl}), max {m}, same top {t}%')
            summary = lambda o: re.findall(r'(?:Mean\s+KLD|Maximum KLD|Same top p):.*', o)
            check(summary(out) == summary(out_u) and summary(out), f'TRL{bits} Vulkan: fused input side gives the unfused odds')

print(f'\n{"all pass" if not fails else str(len(fails)) + " failed"}')
sys.exit(1 if fails else 0)
