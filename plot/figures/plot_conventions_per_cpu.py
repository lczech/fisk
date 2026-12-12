#!/usr/bin/env python3
"""
Conventions: each (encoding, layout) combination of a variant side by side, one panel per
CPU/compiler.

Reads the table of one suite, such as kmer_extract_ascii_checked.csv, of one or more CPU/compiler
directories; tables of several suites with shared variant names, such as the checked and unchecked
suite of a pair, are refused. Takes k and the multi-mask set at their FIXED_POINT of plot_common.py
(31, W22L31); averages over the masks left, with each variant of a combination over the same cases
(the others are left out with a warning); and draws a grid of grouped bar charts: x-axis =
technique, one bar per combination of the conventions that the suite varies, which are the encoding
and the layout, or one of them; with --vary, of that one only, with the other at the fixed point.
Only techniques benchmarked with at least two combinations are shown, as the others have nothing to
compare here; directories without any such technique (e.g. results from before the encoding and
layout were recorded) are skipped.

The panel label is the CPU and compiler of each CSV, e.g.
"results/AMD_EPYC_9684X/Clang_17/sum/kmer_extract_ascii_checked.csv" -> "AMD EPYC 9684X, Clang 17",
see platform_from_csv_path() in plot_common.py.

Usage examples:
  python plot/figures/plot_conventions_per_cpu.py \
      --glob "results/*/*/sum/kmer_extract_ascii_*checked.csv" \
      --out results/Summaries/kmer_extract_ascii_conventions_per_cpu.png

  python plot/figures/plot_conventions_per_cpu.py \
      --file results/AMD_Ryzen_7_Pro_4750U/GCC_14/sum/sequence_pack_checked.csv --unit ns

If --out is omitted, shows interactively.
"""

import argparse
import glob
import os
import sys

import pandas as pd

# Such a cheat to import stuff in python...
# See https://stackoverflow.com/a/22956038
sys.path.insert(0, '.')
from plot_common import *


# The conventions, in the order of the bars, those of the fixed point first. Rows without a field
# have the value of DEFAULTS, as for result files from before the field was recorded.
FIELDS = {
    "encoding": ["acgt", "actg"],
    "layout": ["lsb", "msb"],
}
DEFAULTS = {"encoding": "acgt", "layout": "msb"}

# Hue by encoding, shade by layout, for the full combination; the PAIR_COLORS where a suite or
# figure varies only one of the two.
COMBO_COLORS = {
    ("acgt", "lsb"): "#4C72B0",
    ("acgt", "msb"): "#A1B8DC",
    ("actg", "lsb"): "#DD8452",
    ("actg", "msb"): "#F0BFA0",
}


def combo_axes(fields):
    """The bar keys, labels and colors of the combinations of the given fields, in plot order."""
    axes, labels, colors = [], {}, {}
    for encoding in FIELDS["encoding"]:
        for layout in FIELDS["layout"]:
            values = {"encoding": encoding, "layout": layout}
            key = "_".join(values[f] for f in fields)
            if key in labels:
                continue
            axes.append(key)
            labels[key] = " / ".join(values[f].upper() for f in fields)
            colors[key] = COMBO_COLORS[(encoding, layout)]
    if len(axes) == 2:
        colors = dict(zip(axes, PAIR_COLORS))
    return axes, labels, colors


def load_tables(csv_paths, mode, variants, vary):
    """The rows of the tables of one directory, of the variants of `mode` or the given `variants`,
    see select_variants(), with their case split into columns, and the convention fields that they
    vary, out of those of `vary`, with the others at the fixed point."""
    df = pd.concat([read_results_csv(p) for p in csv_paths], ignore_index=True)
    require_unique_variants(df)
    df = at_fixed_point(df, keep=vary)
    df = select_variants(parse_case_fields(df), mode, variants).copy()
    fields = [f for f in FIELDS if f in df.columns and df[f].nunique() > 1]
    for field in FIELDS:
        if field not in df.columns:
            df[field] = DEFAULTS[field]
        df[field] = df[field].fillna(DEFAULTS[field])
    return df, fields


def load_technique_combo_pivot(csv_paths, unit, mode, variants, vary, fields):
    """
    Load the CSVs of one directory and return (suite, pivot), with pivot index = technique,
    columns = the combinations of `fields` present, values in the display unit. Only techniques
    with at least two combinations are kept. The mean over the other case fields is taken in ns/op
    space, and only then converted, see convert_for_display().
    """
    df, _ = load_tables(csv_paths, mode, variants, vary)
    suite = single_suite(df)
    if suite is None:
        raise ValueError(f"Expected the tables of one suite in {csv_paths}")

    df["combo"] = df[fields].agg("_".join, axis=1) if fields else ""
    df = require_complete_variants(df, group=("combo",))
    pivot = df.pivot_table(index="benchmark", columns="combo", values="ns_per_op", aggfunc="mean")
    pivot = pivot[pivot.notna().sum(axis=1) >= 2]
    pivot = convert_for_display(pivot, unit)

    axes, _, _ = combo_axes(fields)
    ordered = [b for b in variants or BENCHMARK_ORDER if b in pivot.index]
    ordered += [b for b in pivot.index if b not in ordered]
    pivot = pivot.reindex(index=ordered, columns=[a for a in axes if a in pivot.columns])
    return suite, pivot


def main():
    ap = argparse.ArgumentParser(
        description="Variants per (encoding, layout) combination, one panel per CPU."
    )
    ap.add_argument(
        "--file", action="append", default=[],
        help="Input CSV (repeatable); the CSVs of one CPU/compiler directory go into one panel.",
    )
    ap.add_argument(
        "--glob", action="append", default=[],
        help='Glob pattern for input CSVs (repeatable), e.g. '
             '"results/*/*/sum/kmer_extract_ascii_*.csv".',
    )
    ap.add_argument(
        "--out", default=None,
        help="Output image path (if omitted, show interactively).",
    )
    ap.add_argument(
        "--title", default=None,
        help="Figure title override (default: derived from the suite name).",
    )
    ap.add_argument(
        "--vary", choices=list(FIELDS), default=None,
        help="Compare the values of this convention only, with the other one at the fixed point "
             "(default: both).",
    )
    add_mode_arg(ap)
    add_variants_arg(ap)
    ap.add_argument(
        "--per", choices=["run", "technique"], default="run",
        help="One panel per CPU and compiler (default), or one per technique, with the CPUs on the "
             "x-axis.",
    )
    ap.add_argument(
        "--share-y", action="store_true",
        help="With --per technique: the same y-range for all panels.",
    )
    ap.add_argument(
        "--short-labels", action="store_true",
        help="Label the techniques with what they differ in, see short_label(), and add what they "
             "have in common to the title: --common.",
    )
    ap.add_argument(
        "--common", default=None,
        help="The text to add to the title (default: the conventions that the bars are per)",
    )
    add_unit_scale_args(ap)
    args = ap.parse_args()

    files = list(args.file)
    for pattern in args.glob:
        files.extend(sorted(glob.glob(pattern)))
    if not files:
        raise SystemExit("No input files. Provide --file ... or --glob ...")
    require_distinct_runs(files)
    form = variants_form(args.variants)
    vary = (args.vary,) if args.vary else tuple(FIELDS)

    # The tables of one directory go into one panel.
    groups = {}
    for path in files:
        groups.setdefault(os.path.dirname(path), []).append(path)

    # The conventions that any of the directories vary.
    fields = []
    for paths in groups.values():
        tables = load_tables(paths, args.mode, args.variants, vary)
        fields += [f for f in tables[1] if f not in fields]
    fields = [f for f in FIELDS if f in fields]
    # Not an error: a suite with one encoding and layout has nothing to compare here.
    if not fields:
        warn(f"Nothing to plot: the tables {files} have a single encoding and layout")
        return

    def load(paths, unit):
        return load_technique_combo_pivot(paths, unit, args.mode, args.variants, vary, fields)

    usable = []
    for paths in groups.values():
        if load(paths, args.unit)[1].empty:
            warn(f"Skipping {paths}: no technique with more than one encoding/layout combination")
        else:
            usable.append(paths)
    # Not an error: expected for result files from before encoding and layout were recorded.
    if not usable:
        warn(
            "Nothing to plot: no input file has a technique with several encoding/layout "
            "combinations"
        )
        return

    check_variants(
        args.variants,
        {platform_from_csv_path(p[0]): set(load(p, args.unit)[1].index) for p in groups.values()},
        benchmark_label,
    )

    _, labels, colors = combo_axes(fields)
    out = apply_unit_scale_suffix(args.out, args.unit, args.scale, args.sink)
    plot_axis_grid(
        usable, load, labels, colors,
        args.common or "per " + " and ".join(fields),
        out, args.unit, args.scale, args.y_min, args.y_max, args.title,
        xtick_label=short_label if args.short_labels else benchmark_label, title_vary=fields,
        title_form=form, per=args.per, share_y=args.share_y,
    )


if __name__ == "__main__":
    main()
