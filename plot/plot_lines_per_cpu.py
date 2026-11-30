#!/usr/bin/env python3
"""
Lines over a case parameter, one panel per CPU, with both compilers in each panel: the k-mer
suites over k, and the bit extraction over the mask weight (popcount) or the number of blocks
(runs). Each variant has its color; Clang is a solid line, GCC a dashed one (GCC 14 and 15 count
as GCC). The variants that re-extract each k-mer anew, dashed in the single-run plots, are marked
with crosses instead. The panels share their y-axis, and one legend below them names the variants
and the compilers.

Reads one suite from each given result folder (--dir results/<CPU>/<Compiler>/<mode> with
--suite), or the given CSVs (--file). Nothing is averaged: each point is one case. The k-mer
suites are plotted at one encoding and layout (--encoding, --layout; ACGT and LSB by default, as
the fixed point of plot_common.py).

Usage example:
  python plot/plot_lines_per_cpu.py --suite kmer_extract_ascii_checked --mode supp --sink barrier \\
      --dir results/AMD_EPYC_9655/Clang_21/barrier --dir results/AMD_EPYC_9655/GCC_15/barrier \\
      --dir results/Apple_M5/Apple_Clang_21/barrier \\
      --out figures/Summaries/kmer_extract_ascii_checked_lines_per_cpu_supp.png

If --out is omitted, shows interactively.
"""

import argparse
import math
import os
import sys

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, '.')
from plot_common import (
    BENCHMARK_COLORS,
    BENCHMARK_LINESTYLES,
    BENCHMARK_ORDER,
    FIXED_POINT,
    add_mode_arg,
    add_unit_scale_args,
    add_variants_arg,
    apply_unit_scale_suffix,
    apply_yscale,
    at_fixed_point,
    benchmark_label,
    check_variants,
    compute_axis_limits,
    convert_for_display,
    infer_compiler,
    infer_platform,
    parse_case_fields,
    platform_compiler_sort_key,
    platform_from_csv_path,
    read_results_csv,
    require_distinct_runs,
    require_unique_variants,
    select_variants,
    single_suite,
    suite_title,
    variants_form,
    warn,
    ylabel_for_unit,
)

# The case field on the x-axis, by the field that a suite has, with its label and range.
X_FIELDS = {
    "k":        ("k-mer size (k)", (1, 32)),
    "popcount": ("Mask weight (popcount)", (0, 64)),
    "runs":     ("Number of blocks (runs of 1s)", (0, 32)),
}

COMPILER_LINESTYLES = {"Clang": "solid", "GCC": "dashed"}


def load(path, args):
    """The rows of one CSV, with their CPU (panel) and compiler family, at the fixed point."""
    df = read_results_csv(path)
    raw = platform_from_csv_path(path)
    cpu, _, compiler = raw.rpartition(", ")
    df["cpu"] = cpu or raw
    df["compiler"] = infer_compiler(raw)
    if df["compiler"].iloc[0] not in COMPILER_LINESTYLES:
        raise SystemExit(f"{path}: no line style for the compiler of {raw}, see "
                         "COMPILER_LINESTYLES")
    fixed = {**FIXED_POINT, "encoding": args.encoding, "layout": args.layout}
    # The x field: the one field of X_FIELDS that every case has.
    fields = parse_case_fields(df)
    xfields = [f for f in X_FIELDS if f in fields.columns]
    if len(xfields) != 1 or fields[xfields[0]].isna().any():
        raise SystemExit(f"{path}: expected one of the fields {sorted(X_FIELDS)} in every case, "
                         f"found {xfields}")
    return at_fixed_point(df, keep=(xfields[0],), fixed=fixed)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dir", action="append", default=[],
                        help="Result folder of one CPU, compiler and mode (repeatable)")
    parser.add_argument("--suite", default=None, help="The suite to read from each --dir")
    parser.add_argument("--file", action="append", default=[], help="CSV file (repeatable)")
    parser.add_argument("--encoding", default=FIXED_POINT["encoding"],
                        help="Encoding of the rows of the k-mer suites (default: acgt)")
    parser.add_argument("--layout", default=FIXED_POINT["layout"],
                        help="Layout of the rows of the k-mer suites (default: lsb)")
    parser.add_argument("--title", default=None, help="Figure title (default: the title of "
                        "the suite, see suite_title())")
    parser.add_argument("--out", default=None, help="Output image file; if omitted, shows "
                        "interactively")
    add_mode_arg(parser)
    add_variants_arg(parser)
    add_unit_scale_args(parser)
    args = parser.parse_args()
    form = variants_form(args.variants)

    files = list(args.file)
    if args.dir:
        if not args.suite:
            parser.error("--dir needs --suite")
        files += [os.path.join(d, f"{args.suite}.csv") for d in args.dir]
    require_distinct_runs(files)
    present = [f for f in files if os.path.isfile(f)]
    for f in files:
        if f not in present:
            warn(f"{f} missing, leaving it out of the plot")
    if not present:
        raise SystemExit("None of the input CSV files exist")

    df = pd.concat([load(f, args) for f in present], ignore_index=True)
    require_unique_variants(df)
    suite = single_suite(df)
    runs = df[["cpu", "compiler"]].drop_duplicates()
    df = select_variants(df, args.mode, args.variants).copy()
    check_variants(
        args.variants,
        {f"{r.cpu}, {r.compiler}": set(
            df.loc[(df["cpu"] == r.cpu) & (df["compiler"] == r.compiler), "benchmark"]
        ) for r in runs.itertuples()},
        benchmark_label,
    )
    fields = parse_case_fields(df)
    xfields = [f for f in X_FIELDS if f in fields.columns]
    if len(xfields) != 1:
        raise SystemExit(f"Expected one case field of {sorted(X_FIELDS)} in {present}, "
                         f"found {xfields}")
    xfield = xfields[0]
    df["x"] = pd.to_numeric(fields[xfield])
    df["display_value"] = convert_for_display(df["ns_per_op"], args.unit)

    # The CPUs in the order of the other plots across CPUs, see plot_common.py.
    cpus = sorted(df["cpu"].unique(), key=platform_compiler_sort_key)
    names = [b for b in args.variants or BENCHMARK_ORDER if b in set(df["benchmark"])]
    names += [b for b in df["benchmark"].drop_duplicates() if b not in names]
    compilers = [c for c in COMPILER_LINESTYLES if c in set(df["compiler"])]

    ncols = 2 if len(cpus) > 1 else 1
    nrows = math.ceil(len(cpus) / ncols)
    # The legend below the panels, in four columns, gets its own height, of about a third of an
    # inch per row.
    legend_rows = math.ceil((len(names) + len(compilers)) / 4)
    legend_height = 0.32 * legend_rows + 0.2
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(7.5 * ncols, 4.6 * nrows + legend_height),
        sharey=True, squeeze=False,
    )
    label, xlim = X_FIELDS[xfield]
    for ax, cpu in zip(axes.flat, cpus):
        part = df[df["cpu"] == cpu]
        for name in names:
            # Re-extracting variants, dashed in the single-run plots, get crosses here, as the
            # line style shows the compiler.
            marker = "x" if BENCHMARK_LINESTYLES.get(name) == "dashed" else "."
            for compiler in compilers:
                g = part[(part["benchmark"] == name) & (part["compiler"] == compiler)]
                if g.empty:
                    continue
                g = g.sort_values("x")
                ax.plot(
                    g["x"], g["display_value"], color=BENCHMARK_COLORS.get(name, "black"),
                    linestyle=COMPILER_LINESTYLES[compiler], marker=marker, markersize=4,
                    linewidth=1.6,
                )
        ax.set_title(infer_platform(cpu) if infer_platform(cpu) != "Other" else cpu)
        ax.set_xlim(*xlim)
        ax.grid(True, which="both", linestyle="--", alpha=0.4)
        apply_yscale(ax, args.scale)
    for ax in axes[-1]:
        ax.set_xlabel(label)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel_for_unit(args.unit, suite))
    for ax in list(axes.flat)[len(cpus):]:
        ax.set_visible(False)
    y_min, y_max = compute_axis_limits(df["display_value"], args.scale)
    axes[0, 0].set_ylim(args.y_min if args.y_min is not None else y_min,
                        args.y_max if args.y_max is not None else y_max)

    # One legend for all panels: the variants by color (and crosses), then the compilers.
    handles = [
        Line2D([], [], color=BENCHMARK_COLORS.get(name, "black"), linewidth=1.6,
               marker="x" if BENCHMARK_LINESTYLES.get(name) == "dashed" else ".")
        for name in names
    ] + [
        Line2D([], [], color="0.4", linestyle=COMPILER_LINESTYLES[c], linewidth=1.6)
        for c in compilers
    ]
    labels = [benchmark_label(name) for name in names] + compilers
    fig.suptitle(args.title or suite_title(suite, present, (xfield,), form))
    bottom = legend_height / fig.get_figheight()
    fig.tight_layout(rect=(0, bottom, 1, 1))
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, bottom), ncol=4,
               frameon=False, handlelength=3, fontsize=11)

    out = apply_unit_scale_suffix(args.out, args.unit, args.scale, args.sink)
    if out:
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        fig.savefig(out, dpi=300)
        print(f"Wrote {out}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
