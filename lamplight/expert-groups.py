#!/usr/bin/env python3
"""Lamplight 0307: put each listed layer's experts into up to 8 groups, each group in its own tensors, so each group can
have its own type (a GGUF tensor has one type). Off by default: Lamplight loads the result only with
LAMPLIGHT_EXPERT_GROUPS=1. Replaces 0172's two-part split (PR 46: busy and rare).

  expert-groups.py --plan groups.json --in brain.gguf --out brain-groups.gguf [--imatrix im.gguf --imatrix-out im-groups.gguf]

groups.json: {"layers": {"<layer>": [group of expert 0, group of expert 1, ...]}}, groups 0 to 7 numbered without
gaps; or {"layers": {"<layer>": {"1": [ids], "2": [ids]}}}, where the experts not listed are group 0. Layers not listed
stay as they are. For a listed layer every experts tensor (ffn_gate_exps, ffn_up_exps, ffn_down_exps, ffn_gate_up_exps)
becomes:
  blk.N.ffn_*_exps.weight      group 0's experts, in ascending expert order
  blk.N.ffn_*_exps.gG.weight   group G's experts, in ascending expert order
and the file gets lamplight.expert_groups = 1 and lamplight.expert_group.N (int32, one group a expert). The router, the
expert biases and scales are not touched: the picks are the same, only where each expert's weights live changes.
Whole experts are copied byte for byte, so a piece in any type (stock, trellis TRL2-4 with its per-expert sides) can be
put in a group as it is; the usual test way is to group the BF16/F32 brain and its imatrix, then give each group its
type with llama-quantize --tensor-type (run it with LAMPLIGHT_EXPERT_GROUPS=1).
Cost: each pick runs in every group of its layer (once for real, the other times on a stand-in that is then multiplied
by 0), so the expert sums grow with the number of groups. Unproven in our lab, as we have yet to test.
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'gguf-py'))
import numpy as np  # noqa: E402
import gguf  # noqa: E402

PARTS = ('ffn_gate_exps', 'ffn_up_exps', 'ffn_down_exps', 'ffn_gate_up_exps')
SIDES = ('trellis_s16', 'trellis_pre', 'trellis_post')  # Lamplight 0139: one row per expert
KEY = 'lamplight.expert_groups'


def load_plan(path, n_layer, n_expert):
    plan = json.load(open(path, encoding='utf-8'))
    out = {}
    for k, v in plan.get('layers', {}).items():
        il = int(k)
        if not 0 <= il < n_layer:
            sys.exit(f'expert-groups: layer {il} is not in the brain (0..{n_layer - 1})')
        if isinstance(v, dict):
            g = [0] * n_expert
            for gk, ids in v.items():
                for e in ids:
                    if not 0 <= int(e) < n_expert or g[int(e)] != 0:
                        sys.exit(f'expert-groups: layer {il}: expert {e} is out of range or in two groups')
                    g[int(e)] = int(gk)
        else:
            g = [int(x) for x in v]
        if len(g) != n_expert or any(not 0 <= x <= 7 for x in g):
            sys.exit(f'expert-groups: layer {il}: want {n_expert} groups from 0 to 7')
        n = max(g) + 1
        if sorted(set(g)) != list(range(n)):
            sys.exit(f'expert-groups: layer {il}: groups must be numbered 0..{n - 1} without gaps')
        if n > 1:
            out[il] = g
    if not out:
        sys.exit('expert-groups: the plan puts no layer in two or more groups')
    return out


def members(g, grp):
    return [e for e, x in enumerate(grp) if x == g]


def copy_fields(reader, writer, skip=()):
    for field in reader.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith('GGUF.') or field.name in skip:
            continue
        vt = field.types[0]
        sub = field.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), vt, sub_type=sub)


def parse(name):
    """(layer, part, tail) for blk.N.<part>.<tail> with tail 'weight' or a trellis side, else None"""
    f = name.split('.')
    if len(f) == 4 and f[0] == 'blk' and f[2] in PARTS and (f[3] == 'weight' or f[3] in SIDES):
        return int(f[1]), f[2], f[3]
    return None


def group_name(il, part, g, tail):
    return f'blk.{il}.{part}.{tail}' if g == 0 else f'blk.{il}.{part}.g{g}.{tail}'


def write_out(w, out, endianess):
    for name, data, ty in out:
        w.add_tensor_info(name, data.shape, data.dtype, data.nbytes, ty)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file()
    for name, data, ty in out:
        w.write_tensor_data(np.ascontiguousarray(data), tensor_endianess=endianess)
    w.close()


def group_brain(src, dst, plan_path):
    r = gguf.GGUFReader(src)
    arch = r.fields[gguf.Keys.General.ARCHITECTURE].contents()
    if KEY in r.fields:
        sys.exit('expert-groups: the brain is in groups already')
    n_layer = int(r.fields[f'{arch}.block_count'].contents())
    n_expert = int(r.fields[f'{arch}.expert_count'].contents())
    plan = load_plan(plan_path, n_layer, n_expert)
    names = {t.name for t in r.tensors}
    for il in plan:
        if not any(f'blk.{il}.{p}.weight' in names for p in PARTS):
            sys.exit(f'expert-groups: layer {il} has no experts tensors')
    w = gguf.GGUFWriter(dst, arch, use_temp_file=False)
    copy_fields(r, w)
    w.add_uint32(KEY, 1)
    for il, g in sorted(plan.items()):
        w.add_array(f'lamplight.expert_group.{il}', [int(x) for x in g])
    out = []
    for t in r.tensors:
        hit = parse(t.name)
        if hit is None or hit[0] not in plan:
            out.append((t.name, t.data, t.tensor_type))
            continue
        il, part, tail = hit
        grp = plan[il]
        if t.data.shape[0] != n_expert:
            sys.exit(f'expert-groups: {t.name} has {t.data.shape[0]} experts, the brain says {n_expert}')
        for g in range(max(grp) + 1):
            out.append((group_name(il, part, g, tail), np.asarray(t.data[members(g, grp)]), t.tensor_type))
    write_out(w, out, r.endianess)
    return plan


def group_imatrix(src, dst, plan):
    """the imatrix's per-expert rows go with their experts"""
    r = gguf.GGUFReader(src)
    arch = gguf.Keys.General.ARCHITECTURE
    w = gguf.GGUFWriter(dst, r.fields[arch].contents() if arch in r.fields else '', use_temp_file=False)
    if arch not in r.fields:  # llama-imatrix writes none; the writer adds one, so take it out again
        for kv in w.kv_data:
            kv.pop(arch, None)
    copy_fields(r, w)
    out = []
    for t in r.tensors:
        base, _, kind = t.name.rpartition('.')
        hit = parse(base)
        if hit is None or hit[2] != 'weight' or hit[0] not in plan:
            out.append((t.name, t.data, t.tensor_type))
            continue
        il, part, _ = hit
        grp = plan[il]
        for g in range(max(grp) + 1):
            data = t.data if kind == 'stats' else np.asarray(t.data[members(g, grp)])
            out.append((group_name(il, part, g, 'weight') + '.' + kind, data, t.tensor_type))
    write_out(w, out, r.endianess)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--plan', required=True); ap.add_argument('--in', dest='src', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--imatrix', default=None, help='a GGUF imatrix of the same brain (llama-imatrix --output-format gguf)')
    ap.add_argument('--imatrix-out', default=None)
    a = ap.parse_args()
    if (a.imatrix is None) != (a.imatrix_out is None):
        sys.exit('expert-groups: --imatrix and --imatrix-out go together')
    plan = group_brain(a.src, a.out, a.plan)
    if a.imatrix:
        group_imatrix(a.imatrix, a.imatrix_out, plan)
    print(f'expert-groups: {len(plan)} layers in groups (up to {max(max(g) for g in plan.values()) + 1}) -> {a.out}')


if __name__ == '__main__':
    main()
