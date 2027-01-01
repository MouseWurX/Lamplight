#!/usr/bin/env python3
"""Lamplight 0659: an Edge0 pack (Edge0-120B, Edge0-145B; "strata pack index v3", Q3_K build) to one GGUF that Lamplight
runs as a Qwen 4 mixture-of-experts file with latent experts (0658). No weight is made anew: every quantized block is
copied, in another order. The one change is to the experts' way down: its rows are divided by the pack's column scales
(Strata divides the narrow input by them instead), which touches only each block's own scale.

    python3 edge0-to-gguf.py <pack> <out.gguf>
        <pack>            a folder with the pack, or hf:<owner>/<name> to read it from Hugging Face piece by piece, so the
                          pack itself is never stored
        --dense q4|q8     the ways down and up, 1.3 or 2.5 GiB (default q4, what the pack's own settings use)
        --no-mtp          leave out the guessing head (0.8 GiB)
        --table <gguf>    take the n-gram table from this Qwen3.8-Flash-Next GGUF instead of the pack (51 GB)
        --merge-gate-up   gate and up of each expert in one tensor
        --table-hole      tests only: leave the n-gram table's place in the file empty (zeros, no space used)

An interrupted run goes on where it stopped when started again with the same options (<out.gguf>.progress).

The pack, as read here (checked block by block against Qwen3.8-Flash-Next, see lamplight/tests/edge0-pack.py):
  model-skeleton.gguf     all weights but the experts, the guessing head and the n-gram table
  native_experts.txt      one line a layer: gate/up type, down type, offset in experts.bin, bytes an expert
  experts.bin             an expert: gate [n_ff rows of n_latent], up (the same), down [n_latent rows of n_ff]
  labels.bin              int32 [layer][expert]: which of the layer's 8 down/up pairs the expert uses
  latent_dense_q<4|8>.bin a layer: down [8*n_latent rows of n_embd], then up, pair after pair [8][n_embd rows of n_latent]
  scales/l<layer>.f32     n_latent floats: the experts' gate and up columns hold weight * scale
  mtp/dense.bin, .txt     the guessing head but its experts, named as in the Qwen checkpoint, norms with their 1 added
  mtp/experts.bin         an expert: 2-bit codes of gate row 0, up row 0, gate row 1, ... then down; then all block scales
  ple-fp8.gguf            the n-gram table, FP8 bytes typed I8, and its scale as strata.ple.scale
Edge0's licence (Edge0 Community Model License 1.0 and the Qwen Community License 1.0) goes with the converted file.
"""
import argparse
import collections
import concurrent.futures
import json
import os
import re
import struct
import sys
import time
import urllib.error
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'llama.cpp', 'gguf-py'))
import gguf  # noqa: E402

T = gguf.GGMLQuantizationType
V = gguf.GGUFValueType
ARCH = 'qwen4exp'
PIECE = 64 << 20
AT_ONCE = 4
SCALARS = {V.UINT8: 'B', V.INT8: 'b', V.UINT16: 'H', V.INT16: 'h', V.UINT32: 'I', V.INT32: 'i', V.FLOAT32: 'f',
           V.BOOL: '?', V.UINT64: 'Q', V.INT64: 'q', V.FLOAT64: 'd'}


class Folder:
    def __init__(self, path):
        self.path = path

    def size(self, name):
        return os.path.getsize(os.path.join(self.path, name))

    def read(self, name, off=0, n=None):
        with open(os.path.join(self.path, name), 'rb') as f:
            f.seek(off)
            b = f.read() if n is None else f.read(n)
        if n is not None and len(b) != n:
            raise SystemExit(f'{name}: {len(b)} bytes at {off}, expected {n}')
        return b


class HuggingFace:
    def __init__(self, repo):
        self.base = f'https://huggingface.co/{repo}/resolve/main/'
        self.sizes, self.windows = {}, {}

    def _open(self, name, off, n):
        # no account, no token, nothing about the person: a plain range request
        h = {'User-Agent': 'python-urllib'}
        if off is not None:
            h['Range'] = f'bytes={off}-{off + n - 1}'
        return urllib.request.urlopen(urllib.request.Request(self.base + name, headers=h), timeout=60)

    def _try(self, name, off, n):
        for i in range(12):
            try:
                with self._open(name, off, n) as r:
                    total = r.headers.get('Content-Range', '').rpartition('/')[2]
                    b = r.read()
                if n is not None and len(b) != n:
                    raise OSError(f'{len(b)} bytes of {n}')
                return b, int(total) if total.isdigit() else len(b)
            except (urllib.error.URLError, OSError) as e:
                if getattr(e, 'code', 0) in (401, 403, 404, 416) or i == 11:
                    raise SystemExit(f'{name}: {e}')
                time.sleep(min(60, 3 * 2**i))
        raise AssertionError

    def size(self, name):
        if name not in self.sizes:
            self.sizes[name] = self._try(name, 0, 1)[1]
        return self.sizes[name]

    def read(self, name, off=0, n=None):
        if n is None or n >= PIECE // 4:
            return self._try(name, None if n is None else off, n)[0]
        # small parts lie next to each other: one request for a whole window of them
        b = b''
        while len(b) < n:
            i = (off + len(b)) // PIECE
            if (name, i) not in self.windows:
                while len(self.windows) >= 4:
                    self.windows.pop(next(iter(self.windows)))
                self.windows[name, i] = self._try(name, i * PIECE, min(PIECE, self.size(name) - i * PIECE))[0]
            at = off + len(b) - i * PIECE
            got = self.windows[name, i][at:at + n - len(b)]
            if not got:
                raise SystemExit(f'{name}: ends before {off + n}')
            b += got
        return b


class Header:
    """A GGUF's keys and tensor places, read from its first bytes alone."""
    def __init__(self, src, name):
        size, n = src.size(name), 1 << 20
        while True:
            self.b, self.p = src.read(name, 0, min(n, size)), 0
            try:
                self._parse()
                break
            except struct.error:
                if n >= size:
                    raise SystemExit(f'{name}: not a whole GGUF')
                n *= 4
        del self.b

    def _u(self, f):
        v, = struct.unpack_from('<' + f, self.b, self.p)
        self.p += struct.calcsize('<' + f)
        return v

    def _s(self):
        n = self._u('Q')
        if self.p + n > len(self.b):
            raise struct.error
        self.p += n
        return self.b[self.p - n:self.p].decode('utf-8')

    def _v(self, t):
        return self._s() if t == V.STRING else self._u(SCALARS[t])

    def _parse(self):
        if self.b[:4] != b'GGUF':
            raise SystemExit('not a GGUF')
        self.p = 8
        nt, nk = self._u('Q'), self._u('Q')
        self.kv, self.tensors = {}, {}
        for _ in range(nk):
            k, t, sub = self._s(), V(self._u('I')), None
            if t == V.ARRAY:
                sub = V(self._u('I'))
                v = [self._v(sub) for _ in range(self._u('Q'))]
            else:
                v = self._v(t)
            self.kv[k] = (v, t, sub)
        for _ in range(nt):
            n = self._s()
            ne = [self._u('Q') for _ in range(self._u('I'))]
            self.tensors[n] = [ne, self._u('I'), self._u('Q')]
        al = self.kv.get('general.alignment', (32,))[0]
        self.data = (self.p + al - 1) // al * al

    def value(self, k):
        return self.kv[k][0]


def nbytes(ne, t):
    blk, size = gguf.GGML_QUANT_SIZES[t]
    assert ne[0] % blk == 0, (ne, t)
    return int(np.prod(ne, dtype=np.int64)) // blk * size


class Out:
    """The tensors in order, each with a maker that yields its bytes."""
    def __init__(self):
        self.items = []

    def add(self, name, ne, t, make):
        self.items.append((name, [int(x) for x in ne], T(t), make))


def u8(b):
    return np.frombuffer(b, np.uint8)


def merge_rows(src, name, a, b):
    # [a | b]: rows of the same input one after the other
    return lambda: iter((src.read(name, *a), src.read(name, *b)))


def copy(src, name, off, n):
    def make():
        # from Hugging Face several pieces at once, handed on in order
        todo = [(off + o, min(PIECE, n - o)) for o in range(0, n, PIECE)]
        if len(todo) == 1 or isinstance(src, Folder):
            for o, k in todo:
                yield src.read(name, o, k)
            return
        with concurrent.futures.ThreadPoolExecutor(AT_ONCE) as ex:
            ahead = collections.deque()
            for o, k in todo:
                ahead.append(ex.submit(src.read, name, o, max(k, 1)))
                if len(ahead) >= AT_ONCE:
                    yield ahead.popleft().result()
            while ahead:
                yield ahead.popleft().result()
    return make


def divide_rows(blocks, scale, size):
    """Quantized rows [rows, bytes] with an F16 scale at the start of each block: every row divided by its own number."""
    b = blocks.reshape(len(scale), -1, size).copy()
    d = b[:, :, :2].copy().view(np.float16)[:, :, 0].astype(np.float32) / scale[:, None]
    b[:, :, :2] = d.astype('<f2')[:, :, None].view(np.uint8)
    return b


def mtp_expert(raw, n_ff, n_embd):
    """One 2-bit expert of mtp/experts.bin as Q2_0 blocks: gate, up [n_ff, bytes], down [n_embd, bytes]."""
    n_codes = 3 * n_ff * n_embd // 4
    codes = raw[:n_codes].reshape(-1, 16)
    scales = raw[n_codes:].reshape(-1, 2)
    blocks = np.concatenate([scales, codes], axis=1)
    n_gu = 2 * n_ff * n_embd // 64
    gu = blocks[:n_gu].reshape(n_ff, 2, -1)
    return gu[:, 0], gu[:, 1], blocks[n_gu:].reshape(n_embd, -1)


def plan(src, a):
    skel_name = 'model-skeleton.gguf'
    skel = Header(src, skel_name)
    if skel.value('general.architecture') != ARCH:
        raise SystemExit(f'{skel_name}: not a {ARCH} file')
    n_layer = skel.value(f'{ARCH}.block_count')
    n_exp = skel.value(f'{ARCH}.expert_count')
    n_embd = skel.value(f'{ARCH}.embedding_length')
    n_ff = skel.value(f'{ARCH}.expert_feed_forward_length')
    text = src.read('native_experts.txt').decode()
    m = re.search(r'expert_embd (\d+), expert_ff (\d+)', text)
    rows = [[int(x) for x in ln.split()] for ln in text.splitlines() if ln.strip() and not ln.startswith('#')]
    if not m or int(m[2]) != n_ff or [r[0] for r in rows] != list(range(n_layer)):
        raise SystemExit('native_experts.txt: not the layout this script knows (latent, one line a layer)')
    n_lat = int(m[1])
    if any(r[1:3] != [T.Q3_K, T.IQ4_NL] for r in rows):
        raise SystemExit(f'expert types {sorted({tuple(r[1:3]) for r in rows})}: only the Q3_K build (gate/up Q3_K, down IQ4_NL) is read, use the -q3k pack')
    b_gu, b_dn = nbytes([n_lat, n_ff], T.Q3_K), nbytes([n_ff, n_lat], T.IQ4_NL)
    if any(r[4] != 2 * b_gu + b_dn for r in rows):
        raise SystemExit('native_experts.txt: an expert has another size than its types say')
    labels = np.frombuffer(src.read('labels.bin'), '<i4').reshape(n_layer, n_exp)
    n_group = int(labels.max()) + 1
    dense_t = {'q4': T.Q4_0, 'q8': T.Q8_0}[a.dense]
    dense_name = f'latent_dense_{a.dense}.bin'
    b_dense = nbytes([n_embd, n_lat * n_group], dense_t)
    if labels.min() < 0 or src.size(dense_name) != 2 * b_dense * n_layer:
        raise SystemExit(f'{dense_name}: its size does not fit {n_group} pairs of {n_lat} by {n_embd}')
    print(f'{n_layer} layers, {n_exp} experts of {n_lat} by {n_ff} in {n_group} pairs, {a.dense} ways down and up')

    out = Out()
    left = dict(skel.tensors)

    def place(name):
        ne, t, off = left.pop(name)
        return ne, t, (skel.data + off, nbytes(ne, t))

    def one(name):
        ne, t, (off, n) = place(name)
        out.add(name, ne, t, copy(src, skel_name, off, n))

    # products that read the same input go in as one, as our converter writes them (conversion/qwen4exp.py)
    N = gguf.TENSOR_NAMES
    M = gguf.MODEL_TENSOR
    merges = [(M.HC_ATTN_DOWN_INJECT, M.HC_ATTN_DOWN, M.HC_ATTN_INJECT), (M.HC_FFN_DOWN_INJECT, M.HC_FFN_DOWN, M.HC_FFN_INJECT),
              (M.ATTN_QKV_GATE, M.ATTN_QKV, M.ATTN_GATE), (M.SSM_BETA_ALPHA_CAT, M.SSM_BETA, M.SSM_ALPHA)]
    for name in [n for n in left if not n.startswith('blk.')]:
        one(name)
    for il in range(n_layer):
        for m_to, m_a, m_b in merges:
            na, nb = (N[x].format(bid=il) + '.weight' for x in (m_a, m_b))
            if na in left and nb in left and left[na][1] == left[nb][1]:
                (ea, t, pa), (eb, _, pb) = place(na), place(nb)
                out.add(N[m_to].format(bid=il) + '.weight', [ea[0], ea[1] + eb[1]], t, merge_rows(src, skel_name, pa, pb))
        for name in [n for n in left if n.startswith(f'blk.{il}.')]:
            one(name)

        group = np.eye(n_group, dtype='<f4')[labels[il]]
        out.add(f'blk.{il}.ffn_latent_group.weight', [n_group, n_exp], T.F32, lambda g=group: iter((g.tobytes(),)))

        def down(il=il):
            scale = np.frombuffer(src.read(f'scales/l{il}.f32'), '<f4')
            if len(scale) != n_lat or not (scale > 0).all():
                raise SystemExit(f'scales/l{il}.f32: not {n_lat} numbers above 0')
            b = u8(src.read(dense_name, 2 * il * b_dense, b_dense))
            yield divide_rows(b, np.tile(scale, n_group), gguf.GGML_QUANT_SIZES[dense_t][1]).tobytes()

        def up(il=il):
            b = u8(src.read(dense_name, (2 * il + 1) * b_dense, b_dense))
            yield b.reshape(n_group, n_embd, -1).transpose(1, 0, 2).tobytes()
        out.add(f'blk.{il}.ffn_latent_down.weight', [n_embd, n_lat * n_group], dense_t, down)
        out.add(f'blk.{il}.ffn_latent_up.weight', [n_lat * n_group, n_embd], dense_t, up)

        off, stride = rows[il][3:5]
        held = {}

        def part(lo, hi, il=il, off=off, stride=stride, held=held):
            def make():
                if il not in held:
                    held[il] = np.concatenate([u8(b) for b in copy(src, 'experts.bin', off, stride * n_exp)()]).reshape(n_exp, stride)
                yield held[il][:, lo:hi].tobytes()
                if hi == stride:
                    held.clear()
            return make
        if a.merge_gate_up:
            out.add(f'blk.{il}.ffn_gate_up_exps.weight', [n_lat, 2 * n_ff, n_exp], T.Q3_K, part(0, 2 * b_gu))
        else:
            out.add(f'blk.{il}.ffn_gate_exps.weight', [n_lat, n_ff, n_exp], T.Q3_K, part(0, b_gu))
            out.add(f'blk.{il}.ffn_up_exps.weight', [n_lat, n_ff, n_exp], T.Q3_K, part(b_gu, 2 * b_gu))
        out.add(f'blk.{il}.ffn_down_exps.weight', [n_ff, n_lat, n_exp], T.IQ4_NL, part(2 * b_gu, stride))

    kv = dict(skel.kv)
    if not a.no_mtp:
        plan_mtp(src, out, kv, n_layer, n_exp, n_embd, n_ff, a)
    plan_table(src, out, kv, a)

    for k in ('general.architecture', 'general.size_label', 'general.file_type'):
        kv.pop(k, None)
    try:
        name = json.loads(src.read('model.json'))['display_name']
    except (SystemExit, OSError, KeyError, ValueError):
        name = 'Edge0'
    kv['general.name'] = (name, V.STRING, None)
    kv['general.license'] = ('other', V.STRING, None)
    kv['general.license.name'] = ('Edge0 Community Model License 1.0 and Qwen Community License 1.0', V.STRING, None)
    kv[f'{ARCH}.expert_latent_length'] = (n_lat, V.UINT32, None)
    kv[f'{ARCH}.expert_latent_groups'] = (n_group, V.UINT32, None)
    return kv, out


def plan_mtp(src, out, kv, il, n_exp, n_embd, n_ff, a):
    dense = {}
    for ln in src.read('mtp/dense.txt').decode().splitlines():
        if ln.strip() and not ln.startswith('#'):
            n, t, r, c, off, size = ln.split()
            r, c, off, size = int(r), int(c), int(off), int(size)
            t = {'q8_0': T.Q8_0, 'bf16': T.BF16, 'f32': T.F32}[t]
            if size != nbytes([c, r], t):
                raise SystemExit(f'mtp/dense.txt: {n} has another size than its type says')
            dense[n] = (r, c, t, off, size)
    name = 'mtp/dense.bin'
    n_q = kv[f'{ARCH}.attention.indexer.head_count'][0] * kv[f'{ARCH}.attention.indexer.key_length'][0]
    b = f'blk.{il}.'

    def put(to, n, vec=False):
        r, c, t, off, size = dense.pop(n)
        out.add(b + to, [c] if vec else [c, r], t, copy(src, name, off, size))

    def joined(to, n1, n2):
        r1, c1, t, o1, s1 = dense.pop(n1)
        r2, c2, t2, o2, s2 = dense.pop(n2)
        assert (c1, t) == (c2, t2)
        out.add(b + to, [c1, r1 + r2], t, merge_rows(src, name, (o1, s1), (o2, s2)))

    for hc, n in (('hc_attn', 'attn_hyper_connection'), ('hc_ffn', 'mlp_hyper_connection'), ('nextn.hc_head', 'hyper_connection_mixer')):
        put(hc + '_norm.weight', n + '.hc_norm.weight', True)
        put(hc + '_up.weight', n + '.input_mix_weight_up.weight')
        if hc == 'nextn.hc_head':
            put(hc + '_down.weight', n + '.input_mix_weight_down.weight')
        else:
            joined(hc + '_down_inject.weight', n + '.input_mix_weight_down.weight', n + '.block_inject_weight.weight')
    for to, n in (('attn_q', 'q_proj'), ('attn_k', 'k_proj'), ('attn_v', 'v_proj'), ('attn_output', 'o_proj')):
        put(to + '.weight', f'self_attn.{n}.weight')
    for to, n in (('attn_q_norm', 'q_norm'), ('attn_k_norm', 'k_norm'), ('indexer.q_norm', 'indexer.q_layernorm'), ('indexer.k_norm', 'indexer.k_layernorm')):
        put(to + '.weight', f'self_attn.{n}.weight', True)
    r, c, t, off, size = dense.pop('self_attn.indexer.index_qk_proj.weight')
    row = size // r
    out.add(b + 'indexer.q_proj.weight', [c, n_q], t, copy(src, name, off, n_q * row))
    out.add(b + 'indexer.k_proj.weight', [c, r - n_q], t, copy(src, name, off + n_q * row, size - n_q * row))
    put('ffn_gate_inp.weight', 'mlp.gate.weight')
    put('ffn_gate_inp_shexp.weight', 'mlp.shared_expert_gate.weight')
    for x in ('gate', 'up', 'down'):
        put(f'ffn_{x}_shexp.weight', f'mlp.shared_expert.{x}_proj.weight')
    put('nextn.enorm.weight', 'pre_fc_norm_embedding.weight', True)
    put('nextn.hnorm.weight', 'pre_fc_norm_hidden.weight', True)
    (r1, c1, t, o1, s1), (r2, c2, t2, o2, s2) = dense.pop('fc_embedding.weight'), dense.pop('fc_hidden.weight')
    assert (r1, t) == (r2, t2)
    out.add(b + 'nextn.eh_proj.weight', [c1 + c2, r1], t, lambda: iter((np.concatenate(
        [u8(src.read(name, o1, s1)).reshape(r1, -1), u8(src.read(name, o2, s2)).reshape(r2, -1)], axis=1).tobytes(),)))
    if dense:
        raise SystemExit(f'mtp/dense.txt: parts this script does not know: {sorted(dense)}')

    size = nbytes([n_embd, n_ff], T.Q2_0) * 2 + nbytes([n_ff, n_embd], T.Q2_0)
    if src.size('mtp/experts.bin') != size * n_exp:
        raise SystemExit('mtp/experts.bin: not 2-bit full-width experts')
    held = {}

    def part(which):
        def make():
            if not held:
                raw = np.concatenate([u8(x) for x in copy(src, 'mtp/experts.bin', 0, size * n_exp)()]).reshape(n_exp, size)
                ex = [mtp_expert(x, n_ff, n_embd) for x in raw]
                for i, k in enumerate(('gate', 'up', 'down')):
                    held[k] = np.stack([e[i] for e in ex])
            if which == 'gate_up':
                yield np.concatenate([held['gate'], held['up']], axis=1).tobytes()
            else:
                yield held[which].tobytes()
            if which == 'down':
                held.clear()
        return make
    if a.merge_gate_up:
        out.add(b + 'ffn_gate_up_exps.weight', [n_embd, 2 * n_ff, n_exp], T.Q2_0, part('gate_up'))
    else:
        out.add(b + 'ffn_gate_exps.weight', [n_embd, n_ff, n_exp], T.Q2_0, part('gate'))
        out.add(b + 'ffn_up_exps.weight', [n_embd, n_ff, n_exp], T.Q2_0, part('up'))
    out.add(b + 'ffn_down_exps.weight', [n_ff, n_embd, n_exp], T.Q2_0, part('down'))

    # one more layer: full attention with the sparse pick, as the other attention layers
    ratio = max(kv[f'{ARCH}.attention.compress_ratios'][0])
    kv[f'{ARCH}.block_count'] = (il + 1, V.UINT32, None)
    kv[f'{ARCH}.nextn_predict_layers'] = (1, V.UINT32, None)
    for k, v in (('attention.recurrent_layers', False), ('attention.compress_ratios', ratio)):
        old, t, sub = kv[f'{ARCH}.{k}']
        kv[f'{ARCH}.{k}'] = (old + [v], t, sub)


def plan_table(src, out, kv, a):
    to = 'per_layer_token_embd'
    if a.table:
        folder, name = Folder(os.path.dirname(os.path.abspath(a.table))), os.path.basename(a.table)
        h = Header(folder, name)
        for k in (to + '.weight', to + '.scale'):
            if k in h.tensors:
                ne, t, off = h.tensors[k]
                out.add(k, ne, t, copy(folder, name, h.data + off, nbytes(ne, T(t))))
        if to + '.weight' not in h.tensors:
            raise SystemExit(f'{a.table}: no n-gram table in it (in a split file it is often in the last part)')
        same = [f'{ARCH}.ple.{k}' for k in ('head_offsets', 'head_vocab_sizes', 'layer_multipliers')]
        if all(k in h.kv for k in same) and any(h.value(k) != kv[k][0] for k in same):
            raise SystemExit(f'{a.table}: its n-gram table belongs to another model')
        rows = h.tensors[to + '.weight'][0]
    else:
        name = 'ple-fp8.gguf'
        h = Header(src, name)
        (ne, t, off), = h.tensors.values()
        if t != T.I8:
            raise SystemExit(f'{name}: not FP8 bytes')
        scale = np.array([h.value('strata.ple.scale')], '<f4')
        out.add(to + '.scale', [1], T.F32, lambda: iter((scale.tobytes(),)))
        n = int(np.prod(ne, dtype=np.int64))
        out.add(to + '.weight', ne, T.F8_E4M3, None if a.table_hole else copy(src, name, h.data + off, n))
        rows = ne
    need = max(o + s for o, s in zip(kv[f'{ARCH}.ple.head_offsets'][0], kv[f'{ARCH}.ple.head_vocab_sizes'][0]))
    if rows[0] != kv[f'{ARCH}.embedding_length_per_layer_input'][0] or rows[1] < need:
        raise SystemExit(f'n-gram table of {rows}: too small, {need} rows needed')


def write(path, kv, out):
    w = gguf.GGUFWriter(path + '.head', ARCH)
    for k, (v, t, sub) in kv.items():
        w.add_key_value(k, v, t, sub_type=sub)
    al, places, off = w.data_alignment, [], 0
    for name, ne, t, _ in out.items:
        n = nbytes(ne, t)
        w.add_tensor_info(name, list(reversed(ne)), np.dtype(np.float32), n, raw_dtype=t)
        places.append((off, n))
        off += (n + al - 1) // al * al
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file(); w.close()
    with open(path + '.head', 'rb') as f:
        head = f.read()
    os.remove(path + '.head')
    head += b'\0' * (-len(head) % al)

    note = path + '.progress'
    done = 0
    if os.path.exists(path):
        with open(path, 'rb') as f:
            same = f.read(len(head)) == head
        if not same or not os.path.exists(note):
            raise SystemExit(f'{path} is there already and is not an unfinished run with these options: move it first')
        with open(note) as f:
            done = int(f.read())
        print(f'going on after {done} of {len(places)} tensors')
    total, t0, got = off, time.time(), 0
    with open(path, 'r+b' if done else 'wb') as f:
        if not done:
            f.write(head)
            f.truncate(len(head) + total)
        for i, ((name, _, _, make), (o, n)) in enumerate(zip(out.items, places)):
            if i < done:
                continue
            if make is not None:
                f.seek(len(head) + o)
                wrote = 0
                for b in make():
                    f.write(b)
                    wrote += len(b)
                if wrote != n:
                    raise SystemExit(f'{name}: {wrote} bytes made, {n} expected')
                got += n
            f.flush()
            with open(note + '.new', 'w') as g:
                g.write(str(i + 1))
            os.replace(note + '.new', note)
            if i % 50 == 0 or i + 1 == len(places):
                print(f'{i + 1}/{len(places)} {name}  {(o + n) / 1e9:.1f} of {total / 1e9:.1f} GB, {got / 1e6 / max(1e-3, time.time() - t0):.0f} MB/s', flush=True)
    os.remove(note)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('pack')
    p.add_argument('out')
    p.add_argument('--dense', choices=('q4', 'q8'), default='q4')
    p.add_argument('--no-mtp', action='store_true')
    p.add_argument('--table')
    p.add_argument('--merge-gate-up', action='store_true')
    p.add_argument('--table-hole', action='store_true', help=argparse.SUPPRESS)
    a = p.parse_args()
    src = HuggingFace(a.pack[3:]) if a.pack.startswith('hf:') else Folder(a.pack)
    kv, out = plan(src, a)
    write(a.out, kv, out)
    print(f'done: {a.out}')


if __name__ == '__main__':
    main()
