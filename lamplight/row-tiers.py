#!/usr/bin/env python3
"""Lamplight 0310: split a table read by rows (token_embd, qwen4exp's per_layer_token_embd) by row into up to 4 tier
tensors, so each tier can have its own type (a GGUF tensor has one type): busy rows can keep more bits than rare ones.
Off by default: Lamplight loads the result only with LAMPLIGHT_ROW_TIERS=1.

  row-tiers.py --plan tiers.json --in brain.gguf --out brain-tiers.gguf

tiers.json: {"<table>": {"1": [rows], "2": [rows], "3": [rows]}} (rows not listed are tier 0), or
{"<table>": {"tier_of_row": "<file.npy>"}} with one tier (0 to 3) per row (an int array, for big tables).
<table> is the tensor name without ".weight". Each listed table becomes:
  <table>.t<k>.weight   tier k's rows, in ascending row order, in the table's own type and width
  <table>.tier_map      I32 [n_rows]: slot << 2 | tier for each row
and the file gets lamplight.row_tiers = 1. Rows are copied byte for byte. Give each tier its type with
llama-quantize --tensor-type '<table>\\.t<k>=<type>' (run it with LAMPLIGHT_ROW_TIERS=1), or write the tiers from
pieces that are already coded. A table that is also the output head (tied) can't be in tiers.
Cost: each tier gathers every row of a batch and keeps its own (the others are multiplied by 0): a few extra small
gathers a batch. The map stays in RAM (4 bytes a row). Unproven in our lab, as we have yet to test.
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'gguf-py'))
import numpy as np  # noqa: E402
import gguf  # noqa: E402

KEY = 'lamplight.row_tiers'


def tiers_of(spec, n_rows, base_dir):
    if 'tier_of_row' in spec:
        t = np.load(os.path.join(base_dir, spec['tier_of_row'])).astype(np.int64).reshape(-1)
    else:
        t = np.zeros(n_rows, np.int64)
        for k, rows in spec.items():
            rows = np.asarray(rows, np.int64)
            if np.any(rows < 0) or np.any(rows >= n_rows) or np.any(t[rows] != 0):
                sys.exit(f'row-tiers: tier {k}: rows out of range or in two tiers')
            t[rows] = int(k)
    if t.shape[0] != n_rows or t.min() < 0 or t.max() > 3:
        sys.exit(f'row-tiers: want {n_rows} tiers from 0 to 3')
    n = int(t.max()) + 1
    if sorted(set(t.tolist())) != list(range(n)):
        sys.exit(f'row-tiers: tiers must be numbered 0..{n - 1} without gaps')
    if n > 1 << 29 or n_rows >= 1 << 29:
        sys.exit('row-tiers: too many rows for the map (slot << 2 | tier in an int32)')
    return t, n


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--plan', required=True); ap.add_argument('--in', dest='src', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    plan = json.load(open(a.plan, encoding='utf-8'))
    r = gguf.GGUFReader(a.src)
    arch = r.fields[gguf.Keys.General.ARCHITECTURE].contents()
    if KEY in r.fields:
        sys.exit('row-tiers: the brain has tables in tiers already')
    names = {t.name: t for t in r.tensors}
    for table in plan:
        if f'{table}.weight' not in names:
            sys.exit(f'row-tiers: the brain has no {table}.weight')
        if table == 'token_embd' and 'output.weight' not in names:
            sys.exit('row-tiers: token_embd is also the output head (no output.weight); a tied table cannot be in tiers')
    w = gguf.GGUFWriter(a.out, arch, use_temp_file=False)
    for field in r.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith('GGUF.'):
            continue
        vt = field.types[0]
        if vt == gguf.GGUFValueType.ARRAY and len(field.data) == 0:
            continue
        w.add_key_value(field.name, field.contents(), vt, sub_type=field.types[-1] if vt == gguf.GGUFValueType.ARRAY else None)
    w.add_uint32(KEY, 1)
    out = []
    for t in r.tensors:
        table = t.name[:-7] if t.name.endswith('.weight') else None
        if table not in plan:
            out.append((t.name, t.data, t.tensor_type))
            continue
        data = t.data  # numpy order: [rows, row bytes or values]
        n_rows = data.shape[0]
        tier, n = tiers_of(plan[table], n_rows, os.path.dirname(os.path.abspath(a.plan)))
        slot = np.zeros(n_rows, np.int64)
        for k in range(n):
            rows = np.nonzero(tier == k)[0]
            slot[rows] = np.arange(len(rows))
            out.append((f'{table}.t{k}.weight', np.asarray(data[rows]), t.tensor_type))
        out.append((f'{table}.tier_map', ((slot << 2) | tier).astype(np.int32), gguf.GGMLQuantizationType.I32))
        print(f'row-tiers: {table}: ' + ', '.join(f'tier {k} {int((tier == k).sum())} rows' for k in range(n)))
    for name, data, ty in out:
        w.add_tensor_info(name, data.shape, data.dtype, data.nbytes, ty)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file()
    for name, data, ty in out:
        w.write_tensor_data(np.ascontiguousarray(data), tensor_endianess=r.endianess)
    w.close()


if __name__ == '__main__':
    main()
