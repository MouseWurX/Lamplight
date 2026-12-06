#!/usr/bin/env python3
# Lamplight 0244: measure ggml-vulkan's guessed choices on this card and write a tuning table (GGML_VK_TUNING).
#
# Port of FLYX's `cuda_bench tune` (enwove/flyx, Apache-2.0, Copyright 2026 The flyx Authors): every choice is timed
# on the card itself and only a measured winner goes in the table. Here the choices are the ones ggml-vulkan makes by
# vendor guesses: 8-bit activations (MMVQ) or not, the matrix-vector workgroup size, and whether rounds of 9..16 rows
# take the vector kernels (round_rows 16) or the tiled ones.
#
# usage: vk-tune.py --bin build/bin/test-backend-ops [--device Vulkan0] [--types q4_K,q6_K] [--out table.txt]
#
# It times test-backend-ops' perf cases for the 27B's shapes (m=17408,k=5120 and m=5120,k=17408) at 1, 4 and 16 rows.
# A choice goes in the table only when it beats the default by more than --margin (default 3%). Keep the table per
# card (lamplight/vulkan-tuning/<card>.txt) and turn it on with GGML_VK_TUNING=<file>.
import argparse
import datetime
import os
import re
import subprocess
import sys
import tempfile

TYPES = ["q4_K", "q6_K", "q5_K", "q3_K", "q2_K", "iq3_xxs", "iq3_s", "iq4_xs", "q8_0", "f16"]
SHAPES = [(17408, 5120), (5120, 17408)]
LINE = re.compile(r"^\s*MUL_MAT\((?P<params>[^)]*)\):.*?(?P<us>[0-9.]+) us/run")


def run_perf(args, rows, ttype, table_text):
    """Sum of us/run over SHAPES for one type and row count under a tuning table."""
    env = dict(os.environ)
    env.pop("GGML_VK_ROUND_ROWS", None)
    env.pop("GGML_VK_FORCE_MMVQ", None)
    env.pop("GGML_VK_DISABLE_MMVQ", None)
    env.pop("GGML_VK_EXACT_ROUNDS", None)
    path = None
    if table_text:
        fd, path = tempfile.mkstemp(suffix=".txt", prefix="vk-tune-")
        with os.fdopen(fd, "w") as f:
            f.write(table_text)
        env["GGML_VK_TUNING"] = path
    shapes = "|".join(f"m={m},n={rows},k={k}" for m, k in SHAPES)
    regex = f"^type_a={re.escape(ttype)},type_b=f32,({shapes}),bs=\\[1,1\\],"
    cmd = [args.bin, "perf", "-b", args.device, "-o", "MUL_MAT", "-p", regex]
    try:
        out = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=args.timeout).stdout
    finally:
        if path:
            os.unlink(path)
    total, found = 0.0, 0
    for line in out.splitlines():
        m = LINE.match(line)
        if m and "not supported" not in line:
            total += float(m.group("us"))
            found += 1
    if found != len(SHAPES):
        return None
    return total


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bin", required=True, help="test-backend-ops binary")
    ap.add_argument("--device", default="Vulkan0")
    ap.add_argument("--types", default=",".join(TYPES))
    ap.add_argument("--rows", default="1,4,16")
    ap.add_argument("--margin", type=float, default=0.03, help="a choice must beat the default by this fraction")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--name", default="", help="device name substring for the table's section (default: the device)")
    ap.add_argument("--out", default="-")
    args = ap.parse_args()

    rows_list = [int(r) for r in args.rows.split(",")]
    rules, notes = [], []
    round_rows_votes = []

    for t in [x.strip() for x in args.types.split(",") if x.strip()]:
        base = {r: run_perf(args, r, t, "") for r in rows_list}
        if base.get(rows_list[0]) is None:
            notes.append(f"# {t}: no perf cases or not supported, skipped")
            continue
        # workgroup size: measured at 1 row (it does not depend on rows)
        best_wg, best_wg_us = None, base[1] if 1 in base else None
        if 1 in base and base[1] is not None:
            for wg in ("large", "subgroup"):
                us = run_perf(args, 1, t, f"dmmv_wg {t} {wg}\n")
                if us is not None and us < best_wg_us * (1 - args.margin):
                    best_wg, best_wg_us = wg, us
            notes.append(f"# {t} 1 row: default {base[1]:.1f} us" + (f", {best_wg} {best_wg_us:.1f} us" if best_wg else ""))
            if best_wg:
                rules.append(f"dmmv_wg {t} {best_wg}")
        wg_rule = f"dmmv_wg {t} {best_wg}\n" if best_wg else ""
        # 8-bit activations, per row count
        for r in rows_list:
            if base.get(r) is None:
                continue
            ref = run_perf(args, r, t, wg_rule) if wg_rule else base[r]
            if r == 16:
                # rounds of 16 rows: tiled (the default) against the vector kernels
                vec = run_perf(args, r, t, wg_rule + "round_rows = 16\n")
                if vec is not None and ref is not None:
                    round_rows_votes.append(vec < ref * (1 - args.margin))
                    notes.append(f"# {t} 16 rows: tiled {ref:.1f} us, vector {vec:.1f} us")
                    if vec < ref:
                        ref = vec
                        wg_rule += "round_rows = 16\n"
            for mode in ("on", "off"):
                us = run_perf(args, r, t, wg_rule + f"mmvq {t} {r} {mode}\n")
                if us is not None and ref is not None and us < ref * (1 - args.margin):
                    rules.append(f"mmvq {t} {r if r == 1 else '2-16' if r == 4 else '9-16'} {mode}")
                    notes.append(f"# {t} {r} row{'' if r == 1 else 's'}: mmvq {mode} {us:.1f} us against {ref:.1f} us")
                    break
        sys.stderr.write(f"vk-tune: {t} done\n")

    # wider rows: only when most types measured faster on the vector kernels
    if round_rows_votes and sum(round_rows_votes) * 2 > len(round_rows_votes):
        rules.insert(0, "round_rows = 16")

    name = args.name
    if not name:
        probe = subprocess.run([args.bin, "support", "-b", args.device, "-o", "NONE"], capture_output=True, text=True)
        m = re.search(r"Device description: (.*)", probe.stdout + probe.stderr)
        name = m.group(1).strip() if m else "*"
    lines = [
        "# Lamplight Vulkan tuning table (GGML_VK_TUNING), written by lamplight/tools/vk-tune.py",
        f"# {datetime.date.today().isoformat()}, {name}, margin {args.margin:.0%}",
        "# Port of FLYX's per-GPU tuning tables (enwove/flyx, Apache-2.0).",
        *notes,
        f"device = {name}",
        *rules,
        "",
    ]
    text = "\n".join(lines)
    if args.out == "-":
        sys.stdout.write(text)
    else:
        with open(args.out, "w") as f:
            f.write(text)
        sys.stderr.write(f"vk-tune: wrote {args.out} ({len(rules)} rules)\n")


if __name__ == "__main__":
    main()
