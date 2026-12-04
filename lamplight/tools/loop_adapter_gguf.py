#!/usr/bin/env python3
"""Lamplight 0177: put a looped Flash-Next adapter (version 3, ckpt_final.safetensors) into a qwen4exp GGUF.

  python3 loop_adapter_gguf.py --base brain.gguf --adapter ckpt_final.safetensors [--meta ckpt_final.json]
                               --out looped.gguf [--passes 2]

The base is any qwen4exp GGUF Lamplight reads (any quant, one file; join a split one with llama-gguf-split --merge).
Its tensors are copied as they are, without reading them into memory; an MTP block is left out (a looped file runs
without one). The adapter's tensors are added in F32 under the names src/models/qwen4exp-loop.cpp reads, with the
loop keys. --passes sets how many passes the file has cache slots for (LLAMA_LOOP_PASSES picks 1 to this at run time;
each extra pass costs the core's share of the cache again).

What changes on the way in (the same sums, Lamplight's layout):
  - each LoRA's scale (lora_alpha / rank) is folded into B; its pass and remaining-pass rank gates become two tables,
    1 + pass gate and remaining-pass gate, one row per extra pass slot
  - the entry's and the mixers' gate bases are added to their pass gates in the same way
  - linear-attention LoRAs get the value-head reordering the converter gives the base weights (rows of B for
    in_proj_qkv's value part, in_proj_z, in_proj_a and in_proj_b; columns of A for out_proj)
The adapter layout follows alesha-pro/Looped-Qwen3.8-Flash-Next and jasontitus/loopedqwen-next (both MIT); its sidecar
JSON (core_start, core_end, coda_lora_layers, t_max, lora_alpha, mode, per_pass_conditioning) is read when given,
with the defaults those projects use (16, 32, 8, 3, 32.0, gated_workspace, true).
"""
import argparse, json, os, struct, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'gguf-py'))
from gguf import GGUFReader, GGUFWriter, GGUFValueType  # noqa: E402

ARCH = 'qwen4exp'
# adapter target -> (Lamplight site name, value-head reorder: None, 'rows', 'rows_v' (qkv's value rows), 'rows1', 'cols')
SITES = {
    'linear_attn.in_proj_qkv':     ('attn_qkv',       'rows_v'),
    'linear_attn.in_proj_z':       ('attn_gate',      'rows'),
    'linear_attn.in_proj_b':       ('ssm_beta',       'rows1'),
    'linear_attn.in_proj_a':       ('ssm_alpha',      'rows1'),
    'linear_attn.out_proj':        ('ssm_out',        'cols'),
    'self_attn.q_proj':            ('attn_q',         None),
    'self_attn.k_proj':            ('attn_k',         None),
    'self_attn.v_proj':            ('attn_v',         None),
    'self_attn.o_proj':            ('attn_output',    None),
    'mlp.shared_expert.gate_proj': ('ffn_gate_shexp', None),
    'mlp.shared_expert.up_proj':   ('ffn_up_shexp',   None),
    'mlp.shared_expert.down_proj': ('ffn_down_shexp', None),
    'mlp.gate':                    ('ffn_gate_inp',   None),
}


def read_safetensors(path):
    """name -> float32 array, with no torch (F32, F16 and BF16)."""
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        head = json.loads(f.read(n))
    raw = np.memmap(path, np.uint8, 'r', offset=8 + n)
    out = {}
    for name, h in head.items():
        if name == '__metadata__':
            continue
        a, b = h['data_offsets']
        buf = raw[a:b]
        dt = h['dtype']
        if dt == 'F32':
            x = buf.view(np.float32)
        elif dt == 'F16':
            x = buf.view(np.float16).astype(np.float32)
        elif dt == 'BF16':
            x = (buf.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        else:
            sys.exit(f'{name}: dtype {dt} is not supported')
        out[name] = np.array(x, np.float32).reshape(h['shape'])
    return out


def v_perm(n_k, n_v, head_dim):
    """grouped-by-key-head to tiled value heads, as conversion/qwen.py _reorder_v_heads does."""
    return np.arange(n_v * head_dim).reshape(n_k, n_v // n_k, head_dim).transpose(1, 0, 2).reshape(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--adapter', required=True)
    ap.add_argument('--meta', help='the sidecar JSON (default: next to the adapter, if there)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--passes', type=int, default=2, help='cache slots for this many passes (2 to 8)')
    a = ap.parse_args()
    if not 2 <= a.passes <= 8:
        sys.exit('--passes must be 2 to 8')

    meta_path = a.meta or os.path.splitext(a.adapter)[0] + '.json'
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    lc = meta.get('loop_config', meta) if isinstance(meta.get('loop_config'), dict) else meta
    core_start = int(lc.get('core_start', 16))
    core_end = int(lc.get('core_end', 32))
    n_coda = int(lc.get('coda_lora_layers', 8))
    t_max = int(lc.get('t_max', lc.get('T_max', meta.get('T_max', meta.get('t_max', 3)))))
    alpha = float(lc.get('lora_alpha', 32.0))
    per_pass = bool(lc.get('per_pass_conditioning', True))
    mode = str(lc.get('mode', 'gated_workspace'))
    if mode != 'gated_workspace':
        sys.exit(f'adapter mode {mode!r}: only gated_workspace is supported')

    T = read_safetensors(a.adapter)
    if not any(k.startswith('core_steps.') for k in T):
        sys.exit('not a version-3 adapter (no core_steps.* tensors)')

    r = GGUFReader(a.base)
    if r.fields['general.architecture'].contents() != ARCH:
        sys.exit(f'{a.base} is not a {ARCH} file')
    kv = {f.name: f for f in r.fields.values()}
    get = lambda k, d=None: kv[f'{ARCH}.{k}'].contents() if f'{ARCH}.{k}' in kv else d
    if any(k.startswith(f'{ARCH}.loop.') for k in kv):
        sys.exit(f'{a.base} already has a loop')
    if 'split.count' in kv and kv['split.count'].contents() > 1:
        sys.exit(f'{a.base} is one part of a split file: join it first (llama-gguf-split --merge)')
    n_embd = int(get('embedding_length'))
    hc = int(get('hyper_connection.count'))
    n_all = int(get('block_count'))
    n_mtp = int(get('nextn_predict_layers', 0) or 0)
    n_layer = n_all - n_mtp
    n_k, n_v, hdim = int(get('ssm.group_count')), int(get('ssm.time_step_rank')), int(get('ssm.state_size'))
    hd = hc * n_embd
    if not (0 < core_start < core_end < n_layer) or core_end + n_coda > n_layer:
        sys.exit(f'core [{core_start}, {core_end}) and {n_coda} coda layers do not fit {n_layer} layers')
    if T['workspace_entry.entry_b'].shape[0] != hd:
        sys.exit(f'the adapter is for a hc width of {T["workspace_entry.entry_b"].shape[0]}, the base has {hd}')

    slots = a.passes - 1
    n_file_slots = T['workspace_entry.g_state_pass'].shape[0] if 'workspace_entry.g_state_pass' in T else 1
    trained_slot = max(0, min(t_max - 2, n_file_slots - 1))

    def rows(name, n):
        """slots rows of a pass table (row i = slot min(i, last)), or zeros when the adapter has none"""
        if not per_pass or name not in T:
            return np.zeros((slots, n), np.float32)
        t = T[name].reshape(T[name].shape[0], -1)
        return np.stack([t[min(i, t.shape[0] - 1)] for i in range(slots)]).astype(np.float32)

    def gate_pair(base, pass_name, rem_name, n):
        return (rows(pass_name, n) + base.reshape(1, n)).astype(np.float32), rows(rem_name, n)

    w = GGUFWriter(a.out, ARCH)
    for f in r.fields.values():
        if f.name.startswith('GGUF.') or f.name == 'general.architecture':
            continue
        v = f.contents()
        if n_mtp:
            if f.name == f'{ARCH}.block_count':
                v = n_layer
            elif f.name == f'{ARCH}.nextn_predict_layers':
                v = 0
            elif f.types[0] == GGUFValueType.ARRAY and f.name.startswith(f'{ARCH}.') and len(f.data) == n_all:
                v = v[:n_layer]  # per-layer arrays lose the MTP block's entry
        if f.types[0] == GGUFValueType.ARRAY:
            if len(f.data) == 0:
                continue
            w.add_key_value(f.name, v, GGUFValueType.ARRAY, sub_type=f.types[-1])
        else:
            w.add_key_value(f.name, v, f.types[0])
    w.add_uint32(f'{ARCH}.loop.start', core_start)
    w.add_uint32(f'{ARCH}.loop.end', core_end)
    w.add_uint32(f'{ARCH}.loop.count', a.passes)
    w.add_uint32(f'{ARCH}.loop.trained_slot', trained_slot)

    n_copied = 0
    for t in r.tensors:
        if n_mtp and (t.name.startswith('nextn.') or (t.name.startswith('blk.') and int(t.name.split('.')[1]) >= n_layer)):
            continue
        w.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)  # the file's own bytes, read as they are written
        n_copied += 1

    def add(name, x):
        w.add_tensor(name, np.ascontiguousarray(x, np.float32))

    e = 'workspace_entry.'
    add('loop_entry_norm_s.weight', T[e + 'norm_s.weight'].reshape(hc, n_embd))
    add('loop_entry_norm_a.weight', T[e + 'norm_a.weight'].reshape(hc, n_embd))
    add('loop_entry_a.weight', T[e + 'entry_a'])
    add('loop_entry_b.weight', T[e + 'entry_b'])
    for g, (pn, rn) in (('gs', ('g_state_pass', 'g_state_rem')), ('gm', ('g_mix_pass', 'g_mix_rem'))):
        p, q = gate_pair(T[e + ('g_state_base' if g == 'gs' else 'g_mix_base')], e + pn, e + rn, hd)
        add(f'loop_entry_{g}.weight', p)
        add(f'loop_entry_{g}.rem', q)

    pv = v_perm(n_k, n_v, hdim) if n_k != n_v else None
    p1 = v_perm(n_k, n_v, 1) if n_k != n_v else None
    qk = 2 * n_k * hdim
    n_lora = 0
    for il in range(core_start, core_end + n_coda):
        core = il < core_end
        pre = f'core_steps.{il - core_start}.layer.' if core else f'coda.{il - core_end}.'
        if core:
            m = f'core_steps.{il - core_start}.mixer.'
            if m + 'mix_a' in T:
                add(f'blk.{il}.loop_mix_norm.weight', T[m + 'norm.weight'].reshape(hc, n_embd))
                add(f'blk.{il}.loop_mix_a.weight', T[m + 'mix_a'])
                add(f'blk.{il}.loop_mix_b.weight', T[m + 'mix_b'])
                for g, base, (pn, rn) in (('gamma', 'gamma', ('gamma_pass', 'gamma_rem')),
                                          ('kappa', 'delta_kappa', ('dkappa_pass', 'dkappa_rem'))):
                    p, q = gate_pair(T[m + base], m + pn, m + rn, hd)
                    add(f'blk.{il}.loop_mix_{g}.weight', p)
                    add(f'blk.{il}.loop_mix_{g}.rem', q)
        for target, (site, reorder) in SITES.items():
            if pre + target + '.lora_a' not in T:
                continue
            A = T[pre + target + '.lora_a'].copy()
            B = T[pre + target + '.lora_b'] * (alpha / A.shape[0] if alpha > 0 else 1.0)
            if pv is not None and reorder == 'rows_v':
                B = np.concatenate([B[:qk], B[qk:][pv]])
            elif pv is not None and reorder == 'rows':
                B = B[pv]
            elif p1 is not None and reorder == 'rows1':
                B = B[p1]
            elif pv is not None and reorder == 'cols':
                A = A[:, pv]
            add(f'blk.{il}.loop_lora_a.{site}', A)
            add(f'blk.{il}.loop_lora_b.{site}', B)
            if core:
                rank = A.shape[0]
                gp = rows(pre + target + '.pass_delta', rank) + 1.0
                gr = rows(pre + target + '.rem_delta', rank)
                add(f'blk.{il}.loop_lora_g.{site}', gp)
                add(f'blk.{il}.loop_lora_g.{site}.rem', gr)
            n_lora += 1

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=True)
    w.close()
    print(f'{a.out}: {n_copied} base tensors{" (MTP block left out)" if n_mtp else ""}, core [{core_start}, {core_end}), '
          f'{n_lora} low-rank changes, cache slots for {a.passes} passes, trained slot {trained_slot}, alpha {alpha}')


if __name__ == '__main__':
    main()
