#!/usr/bin/env python3
"""Lamplight 0172: split each layer's experts into a busy part and a rare part, so each part can get its own type
(a GGUF tensor has one type). Off by default: Lamplight loads the result only with LAMPLIGHT_EXPERT_SPLIT=1.

  split-experts.py --plan split.json --in brain.gguf --out brain-split.gguf [--imatrix im.gguf --imatrix-out im-split.gguf]

split.json: {"busy": {"<layer>": [expert ids], ...}} (Bob's ik_plan.py --split writes it). Layers not listed stay as
they are. For a listed layer every experts tensor (ffn_gate_exps, ffn_up_exps, ffn_down_exps, ffn_gate_up_exps)
becomes:
  blk.N.ffn_*_exps       the busy experts in the order given, then one zero expert
  blk.N.ffn_*_exps_rare  the other experts in id order, then one zero expert
  blk.N.ffn_exps_split   F32 [n_expert, 2]: each expert's slot in the busy part, then its slot in the rare part; an
                         expert that lives in the other part points at this part's zero expert
and the file gets lamplight.expert_split = 1. The router is not touched: the picks are the same, only where each
expert's weights live changes. Any type can be split (whole experts are copied byte for byte; a zero expert is zero
bytes, which every llama.cpp type reads as zeros), but the usual way is to split the BF16 brain and its imatrix, then
give each part its type with llama-quantize --tensor-type-file (run it with LAMPLIGHT_EXPERT_SPLIT=1).
The zero expert costs one expert of space per part. Each pick runs in both parts (once for real, once on the zero
expert), so long reads do about twice the expert sums; one word at a time reads one extra zero expert per part.
Unproven in our lab, as we have yet to test.
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'gguf-py'))
import numpy as np  # noqa: E402
import gguf  # noqa: E402

PARTS = ('ffn_gate_exps', 'ffn_up_exps', 'ffn_down_exps', 'ffn_gate_up_exps')
KEY = 'lamplight.expert_split'


def load_plan(path, n_layer, n_expert):
    plan = json.load(open(path, encoding='utf-8'))
    busy = {}
    for k, ids in plan.get('busy', {}).items():
        il = int(k)
        ids = [int(e) for e in ids]
        if not 0 <= il < n_layer:
            sys.exit(f'split-experts: layer {il} is not in the brain (0..{n_layer - 1})')
        if len(set(ids)) != len(ids) or any(not 0 <= e < n_expert for e in ids):
            sys.exit(f'split-experts: layer {il}: busy ids must be distinct and in 0..{n_expert - 1}')
        if not 1 <= len(ids) < n_expert:
            sys.exit(f'split-experts: layer {il}: want 1 to {n_expert - 1} busy experts, got {len(ids)}')
        busy[il] = ids
    if not busy:
        sys.exit('split-experts: the plan lists no layers')
    return busy


def slots(ids, n_expert):
    """(busy order, rare order, F32 [2, n_expert] table) for one layer"""
    rare = [e for e in range(n_expert) if e not in set(ids)]
    t = np.zeros((2, n_expert), np.float32)
    t[0, :] = len(ids)   # the busy part's zero expert
    t[1, :] = len(rare)  # the rare part's zero expert
    for s, e in enumerate(ids): t[0, e] = s
    for s, e in enumerate(rare): t[1, e] = s
    return ids, rare, t


def with_zero(data, order):
    """the experts in `order` along numpy axis 0 (GGUF's last), then one zero expert"""
    part = np.asarray(data[order])
    return np.concatenate([part, np.zeros((1,) + part.shape[1:], part.dtype)], axis=0)


def copy_fields(reader, writer, skip=()):
    for field in reader.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith('GGUF.') or field.name in skip:
            continue
        vt = field.types[0]
        sub = field.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), vt, sub_type=sub)


def split_layer_name(name):
    """(layer, part) for blk.N.<part>.weight, else None"""
    f = name.split('.')
    if len(f) == 4 and f[0] == 'blk' and f[2] in PARTS and f[3] == 'weight':
        return int(f[1]), f[2]
    return None


def split_brain(src, dst, busy_plan):
    r = gguf.GGUFReader(src)
    arch = r.fields[gguf.Keys.General.ARCHITECTURE].contents()
    if KEY in r.fields:
        sys.exit('split-experts: the brain is split already')
    n_layer = int(r.fields[f'{arch}.block_count'].contents())
    n_expert = int(r.fields[f'{arch}.expert_count'].contents())
    busy = load_plan(busy_plan, n_layer, n_expert)
    names = {t.name for t in r.tensors}
    for il in busy:
        if not any(f'blk.{il}.{p}.weight' in names for p in PARTS):
            sys.exit(f'split-experts: layer {il} has no experts tensors')
        for extra in ('scale', 'bias', 'input_scale'):
            if any(f'blk.{il}.{p}.{extra}' in names for p in PARTS):
                sys.exit(f'split-experts: layer {il} has expert {extra} tensors, which the split does not handle yet')
    w = gguf.GGUFWriter(dst, arch, use_temp_file=False)
    copy_fields(r, w)
    w.add_uint32(KEY, 1)
    out = []  # (name, array, type) in file order
    for t in r.tensors:
        hit = split_layer_name(t.name)
        if hit is None or hit[0] not in busy:
            out.append((t.name, t.data, t.tensor_type))
            continue
        il, part = hit
        if t.data.shape[0] != n_expert:
            sys.exit(f'split-experts: {t.name} has {t.data.shape[0]} experts, the brain says {n_expert}')
        b, rr, table = slots(busy[il], n_expert)
        out.append((t.name, with_zero(t.data, b), t.tensor_type))
        out.append((f'blk.{il}.{part}_rare.weight', with_zero(t.data, rr), t.tensor_type))
        if f'blk.{il}.ffn_exps_split.weight' not in {o[0] for o in out}:
            out.append((f'blk.{il}.ffn_exps_split.weight', table, gguf.GGMLQuantizationType.F32))
    for name, data, ty in out:
        w.add_tensor_info(name, data.shape, data.dtype, data.nbytes, ty)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file()
    for name, data, ty in out:
        w.write_tensor_data(np.ascontiguousarray(data), tensor_endianess=r.endianess)
    w.close()
    return busy, n_expert


def split_imatrix(src, dst, busy, n_expert):
    """the imatrix's per-expert rows go with their experts; the zero experts get count 0 (quantize reads 1s there)"""
    r = gguf.GGUFReader(src)
    arch = gguf.Keys.General.ARCHITECTURE
    w = gguf.GGUFWriter(dst, r.fields[arch].contents() if arch in r.fields else '', use_temp_file=False)
    if arch not in r.fields:  # llama-imatrix writes none; the writer adds one, so take it out again
        for kv in w.kv_data: kv.pop(arch, None)
    copy_fields(r, w)
    out = []
    for t in r.tensors:
        base, _, kind = t.name.rpartition('.')
        if kind == 'stats' and split_layer_name(base) and split_layer_name(base)[0] in busy:
            # per-tensor statistics (llama-imatrix --show-statistics), not per expert: both parts keep the whole one
            il, part = split_layer_name(base)
            out.append((t.name, t.data, t.tensor_type)); out.append((f'blk.{il}.{part}_rare.weight.stats', t.data, t.tensor_type))
            continue
        hit = split_layer_name(base) if kind in ('in_sum2', 'counts', 'in_sum') else None
        if hit is None or hit[0] not in busy:
            out.append((t.name, t.data, t.tensor_type))
            continue
        il, part = hit
        if t.data.shape[0] != n_expert:
            sys.exit(f'split-experts: imatrix {t.name} has {t.data.shape[0]} rows, the brain has {n_expert} experts')
        b, rr, _ = slots(busy[il], n_expert)
        out.append((t.name, with_zero(t.data, b), t.tensor_type))
        out.append((f'blk.{il}.{part}_rare.weight.{kind}', with_zero(t.data, rr), t.tensor_type))
    for name, data, ty in out:
        w.add_tensor_info(name, data.shape, data.dtype, data.nbytes, ty)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file()
    for name, data, ty in out:
        w.write_tensor_data(np.ascontiguousarray(data), tensor_endianess=r.endianess)
    w.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--plan', required=True); ap.add_argument('--in', dest='src', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--imatrix', default=None, help='a GGUF imatrix of the same brain (llama-imatrix --output-format gguf)')
    ap.add_argument('--imatrix-out', default=None)
    a = ap.parse_args()
    if (a.imatrix is None) != (a.imatrix_out is None):
        sys.exit('split-experts: --imatrix and --imatrix-out go together')
    if a.imatrix and a.imatrix.endswith('.dat'):
        sys.exit('split-experts: only the GGUF imatrix format is split (llama-imatrix --output-format gguf)')
    busy, n_expert = split_brain(a.src, a.out, a.plan)
    if a.imatrix:
        split_imatrix(a.imatrix, a.imatrix_out, busy, n_expert)
    nb = sum(len(v) for v in busy.values())
    print(f'split-experts: {len(busy)} layers split, {nb} busy and {len(busy) * n_expert - nb} rare experts -> {a.out}')


if __name__ == '__main__':
    main()
