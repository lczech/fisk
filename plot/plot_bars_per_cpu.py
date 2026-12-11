#!/usr/bin/env python3
"""
Cross-platform benchmark summary plot.

Reads multiple benchmark CSV files (same schema: suite,case,benchmark,ns_per_op), computes
per-(benchmark, platform, compiler) mean over cases, and plots a grouped bar chart. The cases are
those at the fixed point of plot_common.py (k = 31, ACGT, LSB, the mask set W22L31), for the case
fields that a suite has and that no --case-filter sets, so that the means are only over the
remaining fields, such as the masks of a set; each variant needs all the cases of the others, see
require_complete_variants(). With --mark-other, a short line on each bar shows the mean at another
value of one field, such as the ACGT encoding.

- x-axis: benchmark (implementation name)
- for each benchmark: bars for each platform/compiler combination
- color: platform (CPU model or family, by brand), see PLATFORM_COLORS in plot_common.py
- hatch: compiler
- y-axis: mean ns/op across cases

Platform label is the CPU and compiler of the CSV, see platform_from_csv_path() in plot_common.py.
Example:
    results/AMD_EPYC_9684X/Clang_17/sum/bit_extract_weights.csv
-> raw label "AMD EPYC 9684X, Clang 17"

The platform and compiler are then inferred by case-insensitive substring matching
against PLATFORM_ORDER and COMPILER_ORDER.

Usage examples:
  python plot_bars_per_cpu.py \
      --file results/AMD_EPYC_9684X/Clang_17/sum/bit_extract_weights.csv \
      --file results/AMD_EPYC_9684X/GCC_15/sum/bit_extract_weights.csv \
      --suite bit_extract_weights \
      --out pext_platforms.png

  python plot_bars_per_cpu.py --glob "artifacts/*/pext.csv" --suite PEXT

  # Bars at the fixed point, with a line on each bar at the MSB layout:
  python plot_bars_per_cpu.py --glob "results/*/*/barrier/kmer_extract_ascii_checked.csv" \
      --mark-other "layout=msb" --mark-label "MSB layout"

  # Restrict to rows whose "case" column (e.g. "layout=msb;k=17") matches given fields:
  python plot_bars_per_cpu.py --glob "results/*/*/sum/kmer_extract_packed_unchecked.csv" \
      --case-filter "layout=msb" --case-filter "k<=29" --mode main \
      --out kmer_extract_packed_msb_narrow_width.png

If --out is omitted, shows interactively.
"""

from __future__ import annotations

import argparse
import glob
import math
import os, sys, re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
import pandas as pd
import matplotlib as mpl
import numpy as np

# hard coded line with for this case
mpl.rcParams["hatch.linewidth"] = 0.7


# Such a cheat to import stuff in python...
# See https://stackoverflow.com/a/22956038
sys.path.insert(0, '.')
import plot_common
from plot_common import *


def load_one(
    csv_path: str,
    raw_label: str | None = None,
    plot_benchmarks: set[str] | None = None,
    suffixes: dict[str, str] | None = None,
    prefixes: tuple[str, ...] = (),
) -> pd.DataFrame:
    # All cases: the fixed point and --mark-other pick the rows below.
    if Path(csv_path).parent.name == DUOHASH_FOLDER:
        df = read_duohash_csv(csv_path)
    else:
        df = read_results_csv(csv_path)

    if raw_label is None:
        raw_label = platform_from_csv_path(csv_path)

    platform = infer_platform(raw_label)
    compiler = infer_compiler(raw_label)

    df["raw_label"] = raw_label
    df["platform"] = platform
    df["compiler"] = compiler

    # The variants of the suites of --suite-suffix, under their names with the suffix.
    if suffixes:
        df["benchmark"] = df["benchmark"] + df["suite"].map(suffixes).fillna("")

    # The variants to plot, and those of the `prefixes` of --default-algorithm.
    if plot_benchmarks is not None:
        df = df[df["benchmark"].isin(plot_benchmarks) | df["benchmark"].str.startswith(prefixes)]

    return df


def series_sort_key(series_name: str) -> tuple[int, int, str]:
    """
    Series name format: '<platform> | <compiler>'
    """
    if " | " in series_name:
        platform, compiler = series_name.split(" | ", 1)
    else:
        platform, compiler = series_name, "Other"

    try:
        p_idx = PLATFORM_ORDER.index(platform)
    except ValueError:
        p_idx = len(PLATFORM_ORDER)

    try:
        c_idx = COMPILER_ORDER.index(compiler)
    except ValueError:
        c_idx = len(COMPILER_ORDER)

    return (p_idx, c_idx, series_name)


def parse_merge(text: str, least: int = 2) -> tuple[str, list[str]]:
    """A --merge argument, LABEL=A+B, of at least `least` names. A "\\n" in the label breaks the
    line."""
    label, _, names = text.replace("\\n", "\n").partition("=")
    if not label or not all(names.split("+")) or len(names.split("+")) < least:
        raise argparse.ArgumentTypeError(f"not LABEL=A+B: {text!r}")
    return label, names.split("+")


def parse_suite_suffix(text: str) -> tuple[str, str]:
    """A --suite-suffix argument, SUITE=SUFFIX."""
    suite, _, suffix = text.partition("=")
    if not suite or not suffix:
        raise argparse.ArgumentTypeError(f"not SUITE=SUFFIX: {text!r}")
    return suite, suffix


def nice_tick_step(ymax: float, target_ticks: int = 10) -> float:
    """
    Pick a "nice" step (1/2/5 times a power of ten) giving roughly `target_ticks` ticks between 0
    and `ymax`. Reproduces the previous hardcoded step=1 for the y-axis ranges already in use
    (YLIM 6, 10) while still giving a sensible number of ticks for a much smaller --y-max (e.g.
    0.7) instead of collapsing to just "0" and "1" the way a fixed integer step did.
    """
    if ymax <= 0:
        return 1.0
    raw_step = ymax / target_ticks
    magnitude = 10 ** math.floor(math.log10(raw_step))
    for m in (1, 2, 5, 10):
        step = m * magnitude
        if step >= raw_step:
            return step
    return 10 * magnitude


def apply_case_filters(
    df: pd.DataFrame, filters: list[str], defaults: list[str] | None = None, other_fields=()
) -> pd.DataFrame:
    """
    Filter rows by fields parsed out of the "case" column (e.g. "layout=msb;k=17" -> fields
    "layout"="msb", "k"="17"), so a caller can restrict a chart to e.g. one Layout or one k-range
    without the CSV needing a dedicated column for it. Each filter is "key<op>value" with op one of
    =, <=, >=, <, > (e.g. "layout=msb", "k<=29"); comparison operators coerce both sides to numbers,
    "=" compares as strings. Multiple filters are ANDed together.

    Each default is "key=value", used for rows whose case lacks that field, e.g. result files from
    before the field was recorded, so that filtering on it does not drop them.

    A filter on a field of `other_fields` that `df` lacks is left out, such as k in the panel of a
    suite of spaced k-mers next to one of k-mers; a field of neither stops, as a typo would.
    """
    if not filters:
        return df
    df = parse_case_fields(df)
    for d in defaults or []:
        key, sep, val = d.partition("=")
        if not sep or not key:
            raise SystemExit(f"Invalid --case-default {d!r}, expected e.g. 'layout=msb'")
        if key not in df.columns:
            df[key] = val
        df[key] = df[key].fillna(val)
    for f in filters:
        m = re.match(r'^([A-Za-z_][A-Za-z0-9_]*)\s*(<=|>=|<|>|=)\s*(.+)$', f)
        if not m:
            raise SystemExit(f"Invalid --case-filter {f!r}, expected e.g. 'k<=29' or 'layout=msb'")
        key, op, val = m.group(1), m.group(2), m.group(3)
        if key not in df.columns and key in other_fields:
            continue
        if key not in df.columns:
            case_keys = sorted(set(df.columns) - {"suite", "case", "benchmark", "ns_per_op"})
            raise SystemExit(f"--case-filter key {key!r} not found in case fields: {case_keys}")
        if op == "=":
            df = df[df[key] == val]
        else:
            col = pd.to_numeric(df[key])
            val_num = float(val)
            if op == "<=":
                df = df[col <= val_num]
            elif op == ">=":
                df = df[col >= val_num]
            elif op == "<":
                df = df[col < val_num]
            else:
                df = df[col > val_num]
    return df


def main(argv=None) -> None:

    # --------------------------------------
    #      CLI args
    # --------------------------------------

    ap = argparse.ArgumentParser(description="Cross-platform grouped bar plot (mean over cases).")
    ap.add_argument(
        "--file",
        action="append",
        default=[],
        help="CSV file path. Can be given multiple times.",
    )
    ap.add_argument(
        "--glob",
        action="append",
        default=[],
        help="Glob pattern(s) for CSV files, e.g. 'artifacts/*/pext.csv'. Can be given multiple times.",
    )
    ap.add_argument(
        "--suite", action="append", default=[],
        help="Suite name to filter (recommended). If omitted, all suites are combined. Several "
             "make a panel each, see --arrange.",
    )
    ap.add_argument(
        "--suite-suffix", action="append", default=[], type=parse_suite_suffix,
        metavar="SUITE=SUFFIX",
        help="Append SUFFIX to the variant names of SUITE, as in --variants, so that suites with "
             "the same variants, such as the checked and the unchecked suite of a pair, can share "
             "a panel (repeatable).",
    )
    ap.add_argument(
        "--panel-title", action="append", default=[],
        help="The title of the panel of each --suite, where there are several.",
    )
    ap.add_argument(
        "--arrange", choices=["row", "column"], default="row",
        help="The panels of several --suite next to each other (default), with the widths by their "
             "number of bars, or below each other, with the labels of the variants once.",
    )
    ap.add_argument(
        "--panel-height", type=float, default=None,
        help="Height of a panel in inches, without the labels of the variants (default: 4.6, or 5 "
             "with horizontal labels).",
    )
    ap.add_argument(
        "--own-y-range", action="store_true",
        help="Give each panel of several --suite its own range of the y-axis, from its values "
             "(default: one range for the panels of each unit). Excludes --y-min and --y-max.",
    )
    ap.add_argument(
        "--width", type=float, default=None,
        help="Width of the figure in inches (default: by the number of bars).",
    )
    ap.add_argument(
        "--group-gap", type=float, default=1.75,
        help="The space between the groups of bars of the variants, in bars (default: 1.75).",
    )
    ap.add_argument(
        "--benchmark", action="append", default=[],
        help="Include and order a benchmark (repeatable); overrides the default variant sets. "
             "Unlike --variants, without its checks.",
    )
    add_variants_arg(ap)
    ap.add_argument(
        "--case-filter",
        action="append",
        default=[],
        help="Filter rows by a 'case' field, e.g. 'layout=msb' or 'k<=29'. Can be given multiple "
             "times (ANDed together). See apply_case_filters() for the supported operators.",
    )
    ap.add_argument(
        "--case-default",
        action="append",
        default=[],
        help="Value for a 'case' field in rows that lack it, e.g. 'layout=msb', applied before "
             "--case-filter. Can be given multiple times.",
    )
    ap.add_argument(
        "--prefer-case", default=None, metavar="FIELD=VALUE",
        help="Of each variant in each run, the rows at this value of a case field, e.g. "
             "'layout=lsb', where it has them, and else at the one other value that it has, as for "
             "variants that exist in one layout only; see prefer_case() in plot_common.py. The "
             "field is then left free of the fixed point.",
    )
    ap.add_argument(
        "--mark-other", default=None,
        help="Show the mean at another value of one case field, e.g. 'layout=msb', as a short line "
             "on each bar, with the cases of the bar otherwise.",
    )
    ap.add_argument(
        "--mark-label", default=None,
        help="Legend label of the --mark-other lines (default: the --mark-other value).",
    )
    add_mode_arg(ap)
    ap.add_argument(
        "--untight",
        action="store_true",
        help="Use fixed figure margins instead of a tight layout.",
    )
    ap.add_argument(
        "--no-legend",
        action="store_true",
        help="Hide legend in the plot.",
    )
    ap.add_argument(
        "--legend-outside", action="store_true",
        help="Place the legend above the axes, below the title.",
    )
    ap.add_argument(
        "--title",
        default=None,
        help="Plot title override (default: the title of the suite, see suite_title()).",
    )
    ap.add_argument(
        "--whiskers", action="store_true",
        help="Show the fastest and the slowest of the cases that each bar is the mean of.",
    )
    ap.add_argument(
        "--merge", action="append", default=[], type=parse_merge, metavar="LABEL=A+B",
        help="Show, of the --variants A, B, and so on, the first that each run has, as one, with "
             "the label; the others are left out of that run (repeatable).",
    )
    ap.add_argument(
        "--fastest", action="append", default=[], type=parse_merge, metavar="LABEL=A+B",
        help="Show the fastest of the --variants A and B in each run as one, with the label "
             "(repeatable).",
    )
    ap.add_argument(
        "--default-algorithm", default=None, type=lambda text: parse_merge(text, least=1),
        metavar="LABEL=PREFIX+PREFIX",
        help="Show the default algorithm of each run first, with the label: the one variant whose "
             "name starts with one of the PREFIXes, as the rows of the suites of the wrappers name "
             "it, such as for_each_kmer_canonical_ascii_checked_ (see for_each_time() in "
             "plot_common.py), also with --variants, none of which it may match.",
    )
    ap.add_argument(
        "--short-labels", action="store_true",
        help="Label the variants with what they differ in, see short_label(), horizontally, in a "
             "figure of a fixed size, whose axes are at the same place in all such figures.",
    )
    ap.add_argument(
        "--column", action="store_true",
        help="A figure for one column of a page, with horizontal labels and a legend with narrow "
             "spacing.",
    )
    ap.add_argument(
        "--panel", default=None,
        help="The letter of the plot as a panel of a figure, such as a, before the title.",
    )
    add_unit_scale_args(ap)
    ap.add_argument(
        "--out",
        default=None,
        help="Output image path (if omitted, show interactively).",
    )
    ap.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="DPI for saved figure (default: 300).",
    )
    args = ap.parse_args(argv)

    # --------------------------------------
    #      Load the data
    # --------------------------------------

    if args.variants and args.benchmark:
        ap.error("--variants and --benchmark exclude each other")
    form = variants_form(args.variants)
    if args.column:
        plot_common.PRINT_WIDTH = COLUMN_PRINT_WIDTH
    chosen = args.variants or args.benchmark
    plot_benchmarks = set(chosen) if chosen else benchmarks_for_mode(args.mode)

    files: list[str] = list(args.file)
    for pattern in args.glob:
        files.extend(sorted(glob.glob(pattern)))

    files = [f for f in files if f]
    if not files:
        raise SystemExit("No input files. Provide --file ... or --glob ...")
    # The tables of one suite are of distinct runs; the panels of several suites can have the
    # tables of one run each, such as bit_extract_weights.csv and bit_extract_blocks.csv.
    by_name = {}
    for f in files:
        by_name.setdefault(Path(f).name, []).append(f)
    for group in by_name.values():
        require_distinct_runs(group)

    suffixes = dict(args.suite_suffix)
    default = args.default_algorithm[1] if args.default_algorithm else []
    # A prefix that matches a variant of the figure, such as a baseline, picks the wrong row.
    if chosen and any(name.startswith(tuple(default)) for name in chosen):
        ap.error("A prefix of --default-algorithm matches a variant of --variants")
    dfs = [
        load_one(f, plot_benchmarks=plot_benchmarks, suffixes=suffixes, prefixes=tuple(default))
        for f in files
    ]
    df = pd.concat(dfs, ignore_index=True)

    required_cols = {"suite", "case", "benchmark", "ns_per_op", "platform", "compiler"}
    missing = required_cols - set(df.columns)
    if missing:
        raise SystemExit(f"Missing required columns in input CSV(s): {sorted(missing)}")

    # The panels: one per --suite, or one of all rows.
    suites = args.suite or [None]
    if args.panel_title and len(args.panel_title) != len(suites):
        ap.error("Give one --panel-title per --suite")
    if args.own_y_range and (args.y_min is not None or args.y_max is not None):
        ap.error("--own-y-range excludes --y-min and --y-max")
    available = set(df["suite"].astype(str))
    for s in [*suites, *suffixes]:
        if s is not None and s not in available:
            raise SystemExit(f"No rows for suite='{s}'. Available suites: {sorted(available)}")
    if args.suite:
        df = df[df["suite"].isin(args.suite)]
    # The case fields of the panels, each of which a --case-filter needs in one panel at least, see
    # apply_case_filters().
    case_fields = {key for case in df["case"].dropna() for key in parse_case(str(case))}
    # One k-mer per call, except with --variants: figures show one callback form, see
    # callback_form().
    if args.variants is None:
        df = select_callback_form(df, "scalars")
    # Without --suite, the one panel has the rows of all suites, whose variants need distinct names,
    # see --suite-suffix; each --suite is a panel of its own.
    if not args.suite:
        require_unique_variants(df)

    def case_key(f):
        return re.match(r'^[A-Za-z_][A-Za-z0-9_]*', f).group(0)

    preferred = case_key(args.prefer_case) if args.prefer_case else None
    if preferred and preferred in {case_key(f) for f in args.case_filter}:
        ap.error(f"--prefer-case and --case-filter both set the case field {preferred!r}")
    if preferred and args.mark_other and case_key(args.mark_other) == preferred:
        ap.error(f"--prefer-case and --mark-other both set the case field {preferred!r}")

    def select(rows, filters, keep):
        """The rows of the bars: at the fixed point, except for the fields in `keep` and those of
        `filters`, which are applied, and that of --prefer-case, which is chosen per variant."""
        keep = set(keep) | {case_key(f) for f in filters} | ({preferred} if preferred else set())
        rows = at_fixed_point(rows, keep=keep)
        rows = apply_case_filters(rows, filters, args.case_default, case_fields)
        group = ("platform", "compiler")
        if preferred:
            rows = prefer_case(rows, args.prefer_case, group=group)
        return require_complete_variants(
            rows, group=group, ignore=(preferred,) if preferred else ()
        )

    def prepare(rows, suite):
        """The bars of one panel, of the rows of one suite (or of all), as a dict: the suite, the
        pivot of the means (variants x series, in plot order), the ends of the --whiskers, and the
        means of --mark-other, if any."""
        all_rows = rows
        rows = select(all_rows, args.case_filter, ())
        if rows.empty:
            raise SystemExit(
                f"No rows left at the fixed point and --case-filter {args.case_filter}"
            )
        if args.variants is None:
            require_callback_form(rows, "scalars")
        runs = list(dict.fromkeys(rows["raw_label"]))
        check_variants(
            args.variants,
            {r: set(rows.loc[rows["raw_label"] == r, "benchmark"]) for r in runs}, benchmark_label,
        )
        rows = rows.copy()

        # The first of the variants of --merge that each run has, in their order, under the name of
        # the first of them; the others are left out of that run.
        for text, members in args.merge:
            group = rows[rows["benchmark"].isin(members)]
            rank = group["benchmark"].map(members.index)
            first = rank.groupby(group["raw_label"]).transform("min")
            rows = rows.drop(group.index[rank != first])
            rows["benchmark"] = rows["benchmark"].replace(dict.fromkeys(members[1:], members[0]))
            labels[members[0]] = text

        # The fastest of the variants of --fastest, by their mean in each run, likewise.
        for text, members in args.fastest:
            group = rows[rows["benchmark"].isin(members)]
            means = group.groupby(["raw_label", "benchmark"])["ns_per_op"].mean()
            fastest = set(means.groupby(level="raw_label").idxmin())
            keep = [pair in fastest for pair in zip(group["raw_label"], group["benchmark"])]
            rows = rows.drop(group.index[~np.array(keep)])
            rows["benchmark"] = rows["benchmark"].replace(dict.fromkeys(members[1:], members[0]))
            labels[members[0]] = text

        # The default algorithm of each run, the one variant with a prefix of --default-algorithm,
        # under the name of the first prefix.
        if default:
            group = rows[rows["benchmark"].str.startswith(tuple(default))]
            for run in runs:
                found = sorted(set(group.loc[group["raw_label"] == run, "benchmark"]))
                if len(found) != 1:
                    raise SystemExit(f"{run}: expected one variant of {default}, got {found}")
            rows.loc[group.index, "benchmark"] = default[0]
            labels[default[0]] = args.default_algorithm[0]

        # The Neon variants at the place of their SSE2 ones, see arch_slot(), where both are there:
        # no CPU has both, and both are 128 bits wide.
        present = set(rows["benchmark"])
        for name in sorted(present):
            slot = arch_slot(name)
            if slot != name and slot in present:
                labels[slot] = slot_labels([slot, name], label_of)[slot]
                rows["benchmark"] = rows["benchmark"].replace({name: slot})
        if rows.groupby(["raw_label", "benchmark", "case"]).size().gt(1).any():
            raise SystemExit("A run has both variants of one place of the x-axis")

        # Aggregate: mean over cases for each (benchmark, platform, compiler), in ns/op space --
        # converting to the display unit happens after, on the aggregated means only. Converting
        # each row to throughput first and then averaging would be a different, non-equivalent
        # statistic (see convert_for_display()'s docstring).
        def aggregate(part):
            agg = (
                part.groupby(["benchmark", "platform", "compiler"], as_index=False)["ns_per_op"]
                    .mean()
                    .rename(columns={"ns_per_op": "mean_ns_per_op"})
            )
            agg["display_value"] = convert_for_display(agg["mean_ns_per_op"], args.unit)
            agg["series"] = agg["platform"] + " | " + agg["compiler"]
            return agg.pivot(index="benchmark", columns="series", values="display_value")

        pivot = aggregate(rows)
        # Stable orders: the variants as given, the series by platform, then compiler.
        order = [arch_slot(b) for b in [*default[:1], *(chosen or BENCHMARK_ORDER)]]
        benchmark_order = [b for b in dict.fromkeys(order) if b in pivot.index]
        benchmark_order += [b for b in pivot.index if b not in benchmark_order]
        pivot = pivot.reindex(index=benchmark_order,
                              columns=sorted(pivot.columns, key=series_sort_key))
        # The ends of the --whiskers, where each bar is over several cases.
        ends = None
        if args.whiskers:
            ends = rows.groupby(["benchmark", "platform", "compiler"])["ns_per_op"].agg(
                ["min", "max"]
            )
            ends = convert_for_display(ends, args.unit)
        # The rows of --mark-other: the same cases as the bars, with the other value of its field.
        others = None
        if args.mark_other:
            field = case_key(args.mark_other)
            filters = [f for f in args.case_filter if case_key(f) != field] + [args.mark_other]
            other_rows = select(all_rows, filters, (field,))
            if len(other_rows):
                others = aggregate(other_rows).reindex(index=pivot.index, columns=pivot.columns)
        return {"suite": single_suite(rows), "pivot": pivot, "ends": ends, "others": others}

    def label_of(name):
        return short_label(name) if args.short_labels else benchmark_label(name)

    labels = {}  # The labels of the merged variants.
    panels = [prepare(df if s is None else df[df["suite"] == s], s) for s in suites]

    # --------------------------------------
    #      Generate the plot
    # --------------------------------------

    # Auto-scale from the data of the panels of each unit, which share their y-range (such as those
    # of DuoHash, per spaced k-mer with one mask and per position with all masks, have one each), or
    # of each panel with --own-y-range, unless explicitly overridden -- --y-max is also what sets a
    # shared ceiling across a family of separate per-CPU/per-suite invocations (driven from the
    # shell wrapper scripts), which is when the truncation ("torn bar") mechanism below can actually
    # fire; by default nothing exceeds its own auto-computed ceiling so it stays dormant. Each panel
    # has its limits as "y_min", "y_lim", and "y_max", the height up to which its bars are drawn.
    units = {}
    for p in panels:
        p["ylabel"] = ylabel_for_unit(args.unit, p["suite"])
        units.setdefault(p["ylabel"], []).append(p)
    for group in [[p] for p in panels] if args.own_y_range else units.values():
        values = np.concatenate([
            part.values.flatten() for p in group for part in (p["pivot"], p["ends"], p["others"])
            if part is not None
        ])
        default_y_min, default_y_max = compute_axis_limits(values, args.scale)
        for p in group:
            p["y_min"] = args.y_min if args.y_min is not None else default_y_min
            if args.y_max is not None:
                p["y_lim"] = args.y_max
                # Reserve headroom above y_max for the truncated-bar annotation text (see below);
                # tuned originally for the ns/op scale (an explicit y_lim ~10) and kept
                # proportional to y_lim so it degrades gracefully at other scales/units. Only
                # reserved for an explicit --y-max: the auto-computed default already includes its
                # own headroom (compute_axis_limits()) and nothing in the data exceeds it, so
                # shrinking y_max further here would truncate the tallest bar even though no
                # ceiling was actually requested.
                p["y_max"] = 0.88 * p["y_lim"] if p["y_lim"] <= 20 else p["y_lim"]
            else:
                p["y_lim"] = p["y_max"] = default_y_max

    # The group of each variant has a bar for each of the series that have the variant, so that its
    # width depends on their number; the axis is in bars, with a gap between the groups.
    bar_w = 1.0
    gap = args.group_gap
    for p in panels:
        present = p["pivot"].notna().values
        counts = present.sum(axis=1)
        p["present"], p["counts"] = present, counts
        p["starts"] = np.concatenate([[0.0], np.cumsum(counts[:-1] + gap)])
        p["x"] = p["starts"] + (counts - 1) / 2
        p["labels"] = [labels.get(b) or label_of(b) for b in p["pivot"].index]
        p["extent"] = p["starts"][-1] + counts[-1] + gap

    # The axes are at least 4 inches high above the rotated labels of the benchmarks; panels in a
    # row have widths by their number of bars, so that all bars have one width.
    label_lines = [line for p in panels for label in p["labels"] for line in label.split("\n")]
    horizontal = args.short_labels or args.column
    label_height = 0 if horizontal else 0.095 * max(map(len, label_lines))
    n_bars = max(len(p["pivot"].index) for p in panels)
    if args.arrange == "row":
        n_bars = sum(len(p["pivot"].index) for p in panels)
    fig_width = 12 if args.short_labels else max(10, 0.9 * n_bars + 4)
    if args.column:
        fig_width = COLUMN_FIGURE_WIDTH
    if args.width is not None:
        fig_width = args.width
    if args.panel_height is not None:
        fig_height = args.panel_height
    else:
        fig_height = 5 if horizontal else 4.6
    several = len(panels) > 1
    if several:
        nrows, ncols = (len(panels), 1) if args.arrange == "column" else (1, len(panels))
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(fig_width, fig_height * nrows + label_height), squeeze=False,
            layout="constrained",
            width_ratios=[p["extent"] for p in panels] if ncols > 1 else None,
        )
        axes = list(axes.flat)
        # Some space between the panels, for the title of one and the labels of the other.
        fig.get_layout_engine().set(h_pad=0.15, w_pad=0.15)
    else:
        fig, ax = plt.subplots(figsize=(fig_width, fig_height + label_height))
        axes = [ax]

    series = list(dict.fromkeys(s for p in panels for s in p["pivot"].columns))
    series.sort(key=series_sort_key)
    names = platform_names(s.split(" | ", 1)[0] for s in series)
    previous = None
    for ax, p in zip(axes, panels):
        pivot, ends, others, present = p["pivot"], p["ends"], p["others"], p["present"]
        starts, benchmarks, y_max = p["starts"], p["pivot"].index.tolist(), p["y_max"]
        for j, s in enumerate(pivot.columns):
            platform, compiler = s.split(" | ", 1)
            rows = np.flatnonzero(present[:, j])
            vals = pivot[s].values[rows]
            xpos = starts[rows] + present[rows, :j].sum(axis=1) * bar_w
            plot_vals = [min(v, y_max) for v in vals]
            bars = ax.bar(
                xpos, plot_vals, width=bar_w,
                color=color_for_platform(platform), hatch=hatch_for_compiler(compiler),
                edgecolor="white", linewidth=0.0,
            )
            if others is not None:
                ax.hlines(
                    [min(v, y_max) for v in others[s].values[rows]], xpos - 0.45 * bar_w,
                    xpos + 0.45 * bar_w, color="black", linewidth=1.6, zorder=6,
                )
            for xi, row, v in zip(xpos, rows, vals):
                if ends is not None:
                    low, high = sorted(ends.loc[(benchmarks[row], platform, compiler)])
                    ax.errorbar(
                        xi, v, yerr=[[v - low], [high - v]], fmt="none", ecolor="black",
                        elinewidth=0.8, capsize=2, zorder=4,
                    )
                if pd.notna(v) and v <= y_max:
                    label_bar(ax, xi, v, bar_w, outline=ends is not None)
            draw_torn_bars(ax, xpos, vals, bars, y_max)

        if several and args.panel_title:
            ax.set_title(args.panel_title[axes.index(ax)])
        # Once in a row, and again where the unit changes.
        if ax is axes[0] or args.arrange == "column" or p["ylabel"] != previous:
            ax.set_ylabel(p["ylabel"])
        previous = p["ylabel"]
        ax.set_xticks(p["x"])
        # In a column, the panels have the same variants, labeled under the lowest.
        if several and args.arrange == "column" and ax is not axes[-1]:
            ax.set_xticklabels([""] * len(p["x"]))
        elif horizontal:
            ax.set_xticklabels(p["labels"])
        else:
            ax.set_xticklabels(p["labels"], rotation=45, ha="right")
        apply_yscale(ax, args.scale)
        ax.set_ylim(p["y_min"], p["y_lim"])
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        ax.set_xlim(-0.5 - gap / 2, p["extent"] - 0.5 - gap / 2)

    # --------------------------------------
    #      Axes and finalization
    # --------------------------------------

    suite = panels[0]["suite"]
    title = args.title or suite_title(suite, files, form=form)
    if args.panel:
        title = f"({args.panel}) {title}"

    # The CPUs by color, and the compilers by hatch.
    cpus = list(dict.fromkeys(s.split(" | ", 1)[0] for s in series))
    compilers = [c for c in [*COMPILER_ORDER, "Other"]
                 if any(s.endswith(f" | {c}") for s in series)]
    legend = legend_by_cpu_and_compiler(
        [mpl.patches.Patch(facecolor=color_for_platform(c)) for c in cpus],
        [names[c] for c in cpus],
        [mpl.patches.Patch(facecolor=COMPILER_GRAY, edgecolor="white", linewidth=0,
                           hatch=hatch_for_compiler(c)) for c in compilers],
        compilers,
    )
    extra = []
    if any(p["others"] is not None for p in panels):
        extra.append((Line2D([], [], color="black", linewidth=1.6),
                      args.mark_label or args.mark_other))
    if any(p["ends"] is not None for p in panels):
        extra.append((Line2D([], [], color="black", linewidth=0.8), "min/max"))
    for handle, text in extra:
        # In a column of its own.
        rows_ = len(legend["labels"]) // legend["ncol"]
        legend["handles"] += [handle] + [mpl.patches.Patch(visible=False)] * (rows_ - 1)
        legend["labels"] += [text] + [""] * (rows_ - 1)
        legend["ncol"] += 1
    spacing = COLUMN_LEGEND if args.column else {}

    if several:
        if not args.no_legend:
            title_and_legend(fig, title, legend["handles"], legend["labels"], legend["ncol"],
                             **spacing)
        else:
            figure_title(fig, title)
        fit_bar_labels(fig, None if args.own_y_range else [
            [ax for ax, p in zip(axes, panels) if p["ylabel"] == unit] for unit in units
        ], args.y_max)
        fit_ylabels(fig)
    else:
        ax = axes[0]
        title = wrap_title(title, fig.get_figwidth() - (0.4 if args.column else 1.6))
        ax.set_title(title)
        if not args.no_legend:
            placement = {"loc": "upper right", **spacing}
            if args.legend_outside:
                # Above the axes, with the figure taller by the legend, so that the axes keep
                # their height.
                rows_ = len(legend["labels"]) // legend["ncol"]
                fig.set_size_inches(fig.get_figwidth(), fig.get_figheight() + 0.35 * rows_)
                placement = {"loc": "lower center", "bbox_to_anchor": (0.5, 1.0),
                             "frameon": False, **spacing}
                ax.set_title(title, pad=14 + 19 * rows_)
            ax.legend(**legend, **placement)

        def lay_out():
            if args.short_labels:
                # Margins in inches, the same for all figures.
                w, h = fig.get_size_inches()
                fig.subplots_adjust(left=0.9 / w, right=1 - 0.1 / w, bottom=0.45 / h,
                                    top=1 - 1.15 / h)
            elif args.untight:
                fig.subplots_adjust(left=0.07, right=0.99, bottom=0.28, top=0.94)
            else:
                fig.tight_layout(pad=0.3)

        lay_out()
        fit_bar_labels(fig, y_max=args.y_max)
        top = panels[0]["y_max"] if args.y_max is not None else ax.get_ylim()[1]
        if args.scale == "linear" and top <= 20:
            step = nice_tick_step(top)
            ax.set_yticks(np.arange(0, top * (1 + 1e-9), step))
        # Again, for the width of the new tick labels.
        lay_out()

    if args.out:
        out = apply_unit_scale_suffix(args.out, args.unit, args.scale, args.sink)
        parent = str(Path(out).parent)
        if parent not in ("", "."):
            os.makedirs(parent, exist_ok=True)

        fig.savefig(out, dpi=args.dpi)
        print(f"Wrote {out}")
    else:
        plt.show()
    plt.close(fig)


def draw_torn_bars(ax, xpos, vals, bars, y_max):
    """Mark the bars of `vals` that are higher than `y_max`, which are drawn up to it, with a cut,
    and write their true value above them. The cut geometry (depth, slope, amplitude) is a fraction
    of `y_max`, so that it keeps the proportions it was tuned at (y_max ~= 10, in ns/op)."""
    cut_scale = y_max / 10.0
    for xi, true_v, bar in zip(xpos, vals, bars):
        if not (pd.notna(true_v) and true_v > y_max):
            continue
        x_left = bar.get_x()
        width = bar.get_width()
        # The white patch slightly wider, so that it reaches the bar outline.
        overhang = width * 0.01
        xl, xr = x_left - overhang, x_left + width + overhang
        y_bottom_left, y_top_left = y_max - 0.2 * cut_scale, y_max
        slope = 0.16 * cut_scale
        # Three zig-zags across the width.
        n_zigs = 3
        step = (xr - xl) / n_zigs
        amp = 0.07 * cut_scale

        def zigzag_points(y_left):
            pts = []
            for i in range(n_zigs):
                x0 = xl + i * step
                x1 = x0 + step / 2.0
                x2 = x0 + step
                y0 = y_left + slope * ((x0 - xl) / (xr - xl))
                y1 = y_left + slope * ((x1 - xl) / (xr - xl)) + amp
                y2 = y_left + slope * ((x2 - xl) / (xr - xl))
                if i == 0:
                    pts.append((x0, y0))
                pts.append((x1, y1))
                pts.append((x2, y2))
            return pts

        # Polygon: bottom zig-zag left->right, then top zig-zag right->left.
        cut_patch = plt.Polygon(
            zigzag_points(y_bottom_left) + list(reversed(zigzag_points(y_top_left))), closed=True,
            facecolor="white", edgecolor="none", zorder=5, clip_on=True,
        )
        cut_patch.set_clip_path(bar)
        ax.add_patch(cut_patch)
        label = f"{true_v:.0f}" if float(true_v).is_integer() else f"{true_v:.1f}"
        ax.text(xi, y_max + 0.10 * cut_scale, label, ha="center", va="bottom", rotation=90,
                fontsize=10, clip_on=False)

if __name__ == "__main__":
    main()
