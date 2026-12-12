#!/usr/bin/env python3
"""
Checked vs. unchecked, for one input (ASCII or packed), as a grid: one row per extraction (k-mers,
spaced k-mers with a single mask, with multiple masks), one column per CPU. Each panel has the main
techniques on the x-axis, with the callback of one k-mer at a time: the scalar loop (from ASCII the
chunked one, from packed input the bytewise one; for spaced k-mers with PEXT and with the
butterfly network), and the SIMD loop of each arch. Each technique has up to four bars: the
checked (dark) and unchecked (light) form, for each compiler (Clang plain, GCC hatched), in the
color of the CPU.

The values are those of plot_checked_vs_unchecked_per_cpu.py: at the fixed point of k, encoding,
layout, and mask set, averaged over the masks that both forms have, see load_pair_pivot() there. The
CPU and compiler come from the result folders, see platform_from_csv_path() in plot_common.py; the
compilers of a CPU share its column, and are told apart by their family only.

Usage example:
  python plot/figures/plot_checked_vs_unchecked_grid.py --input ascii \\
      --dir results/AMD_EPYC_9655/Clang_21/barrier --dir results/AMD_EPYC_9655/GCC_15/barrier \\
      --dir results/Apple_M5/Apple_Clang_21/barrier \\
      --sink barrier --out figures/Summaries/checked_vs_unchecked_ascii_grid.png

If --out is omitted, shows interactively.
"""

import argparse
import os
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Such a cheat to import stuff in python...
# See https://stackoverflow.com/a/22956038
sys.path.insert(0, '.')
from plot_common import *
from plot_checked_vs_unchecked_per_cpu import SIMD_ARCHS, load_pair_pivot

mpl.rcParams["hatch.linewidth"] = 0.7

# The rows: the extraction, and the unchecked table of each input, whose checked table has
# "_checked" for "_unchecked".
ROWS = {
    "k-mers": {
        "ascii":  "kmer_extract_ascii_unchecked.csv",
        "packed": "kmer_extract_packed_unchecked.csv",
    },
    "Spaced k-mers, one mask": {
        "ascii":  "spaced_kmer_extract_ascii_unchecked_single.csv",
        "packed": "spaced_kmer_extract_packed_unchecked_single.csv",
    },
    "Spaced k-mers, several masks": {
        "ascii":  "spaced_kmer_extract_ascii_unchecked_multi.csv",
        "packed": "spaced_kmer_extract_packed_unchecked_multi.csv",
    },
}

# The forms, in the order of the bars.
FORMS = ["checked", "unchecked"]

# The techniques of each row and input, in plot order; each CPU has those of its archs.
LOOP = {"ascii": "chunked", "packed": "bytewise"}


def techniques(row: str, loop: str) -> list[str]:
    if row == "k-mers":
        return [f"{loop}_scalar"] + [f"{loop}_simd_{arch}_scalars" for arch in SIMD_ARCHS]
    return [f"{loop}_scalar_butterfly"] + [
        f"{loop}_simd_butterfly_{arch}_scalars" for arch in SIMD_ARCHS
    ] + [f"{loop}_scalar_pext"]


def main():
    ap = argparse.ArgumentParser(
        description="Checked vs. unchecked: one row per extraction, one column per CPU."
    )
    ap.add_argument(
        "--dir", action="append", default=[],
        help="CPU/compiler directory with the tables, e.g. results/<CPU>/<Compiler>/barrier "
             "(repeatable).",
    )
    ap.add_argument("--input", choices=["ascii", "packed"], required=True, help="The input.")
    ap.add_argument("--title", default=None, help="Figure title override.")
    ap.add_argument(
        "--out", default=None, help="Output image path (if omitted, show interactively)."
    )
    add_unit_scale_args(ap)
    args = ap.parse_args()
    if not args.dir:
        raise SystemExit("No input directories. Provide --dir ...")
    require_distinct_runs(args.dir)

    # The directories by CPU, in the order of the other plots across CPUs, and within each CPU by
    # compiler family.
    by_cpu = {}
    for d in sorted(args.dir, key=lambda d: platform_compiler_sort_key(platform_from_csv_path(
        os.path.join(d, "x.csv")
    ))):
        cpu, _, compiler = platform_from_csv_path(os.path.join(d, "x.csv")).rpartition(", ")
        by_cpu.setdefault(cpu, []).append((infer_compiler(compiler), d))
    cpus = list(by_cpu)
    compilers = [c for c in COMPILER_ORDER if any(c == f for e in by_cpu.values() for f, _ in e)]

    # pivots[row][cpu][compiler] = pivot of technique x form, in the display unit.
    pivots = {}
    for row, files in ROWS.items():
        unchecked = files[args.input]
        checked = unchecked.replace("_unchecked", "_checked")
        pivots[row] = {}
        for cpu, entries in by_cpu.items():
            for compiler, d in entries:
                paths = [os.path.join(d, f) for f in (unchecked, checked)]
                if not all(os.path.isfile(p) for p in paths):
                    raise SystemExit(f"{d}: missing {unchecked} or {checked}")
                _, pivot = load_pair_pivot(*paths, args.unit, "full")
                pivots[row].setdefault(cpu, {})[compiler] = pivot

    loop = LOOP[args.input]
    fig, axes = plt.subplots(
        len(ROWS), len(cpus), figsize=(5.2 * len(cpus), 3.8 * len(ROWS) + 0.5), squeeze=False,
        layout="constrained",
    )
    # The places of the techniques of each CPU, which its rows share, by their short_label(), in
    # plot order.
    places = {cpu: [] for cpu in cpus}
    for row in ROWS:
        for cpu in cpus:
            present = set().union(*(p.index for p in pivots[row][cpu].values()))
            for t in techniques(row, loop):
                if t in present and short_label(t) not in places[cpu]:
                    places[cpu].append(short_label(t))
    order_of = list(dict.fromkeys(
        short_label(t) for row in reversed(ROWS) for t in techniques(row, loop)
    ))
    for cpu in cpus:
        places[cpu].sort(key=order_of.index)
    for r, row in enumerate(ROWS):
        order = techniques(row, loop)
        for c, cpu in enumerate(cpus):
            ax = axes[r][c]
            apply_yscale(ax, args.scale)
            per_compiler = pivots[row].get(cpu, {})
            shown = [t for t in order if any(t in p.index for p in per_compiler.values())]
            bars = [(compiler, form) for compiler in compilers if compiler in per_compiler
                    for form in FORMS]
            width = 0.8 / len(bars)
            color = color_for_platform(infer_platform(cpu))
            values = []
            for i, (compiler, form) in enumerate(bars):
                pivot = per_compiler.get(compiler)
                if pivot is None:
                    continue
                vals = pivot.reindex(index=shown)[form].values
                values.extend(vals)
                xpos = np.array([places[cpu].index(short_label(t)) for t in shown])
                xpos = xpos - 0.4 + width * (i + 0.5)
                ax.bar(
                    xpos, vals, width=width,
                    color=lighter(color) if form == "unchecked" else color,
                    hatch=hatch_for_compiler(compiler), edgecolor="white", linewidth=0,
                    zorder=3,
                )
                for x, value in zip(xpos, vals):
                    if pd.notna(value):
                        label_bar(ax, x, value, width)
            ax.set_xlim(-0.6, len(places[cpu]) - 0.4)
            y_min, y_max = compute_axis_limits(values, args.scale)
            ax.set_ylim(
                args.y_min if args.y_min is not None else y_min,
                args.y_max if args.y_max is not None else y_max,
            )
            ax.grid(True, axis="y", which="major", linestyle="--", alpha=0.5, zorder=0)
            if r == 0:
                ax.set_title(cpu)
            if c == 0:
                suite = os.path.splitext(ROWS[row][args.input])[0]
                name = f"{row}, k = {FIXED_POINT['k']}" if row == "k-mers" else row
                if suite.endswith("_multi"):
                    masks = masks_per_position(args.dir, FIXED_POINT["mask_set"])
                    name = row.replace("several masks", f"{masks} masks per position")
                # Their unit is that of the axis, and the row is named on the left of it.
                ax.set_ylabel(ylabel_for_unit(args.unit, suite))
                ax.annotate(
                    name.replace(", ", ",\n"), (0, 0.5), xycoords="axes fraction",
                    xytext=(-68, 0), textcoords="offset points", rotation=90, ha="right",
                    va="center", multialignment="center", fontweight="bold",
                    fontsize=mpl.rcParams["axes.labelsize"],
                )
    # The labels of the techniques under the lowest row only.
    for c, cpu in enumerate(cpus):
        label_columns(axes[:, [c]], list(axes[:, c]), range(len(places[cpu])), places[cpu],
                      rotation=0)

    # The forms by shade and the compilers by hatch, in gray, as the colors are those of the CPUs.
    handles = [
        mpl.patches.Patch(facecolor=COMPILER_GRAY, label="checked (dark)"),
        mpl.patches.Patch(facecolor=lighter(COMPILER_GRAY), label="unchecked (light)"),
    ] + [
        mpl.patches.Patch(facecolor=COMPILER_GRAY, hatch=hatch_for_compiler(c), edgecolor="white",
                          linewidth=0, label=c)
        for c in compilers
    ]
    input_name = {"ascii": "from ASCII", "packed": "from packed input"}[args.input]
    title_and_legend(
        fig, args.title or f"Checked vs. unchecked, {input_name}", handles,
        [h.get_label() for h in handles], len(handles),
    )
    fit_bar_labels(fig, y_max=args.y_max)
    fit_ylabels(fig)

    out = apply_unit_scale_suffix(args.out, args.unit, args.scale, args.sink)
    if out:
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        fig.savefig(out, dpi=300)
        print(f"Wrote {out}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
