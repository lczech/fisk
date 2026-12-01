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

    if plot_benchmarks is not None:
        df = df[df["benchmark"].isin(plot_benchmarks)]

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


def legend_label(series_name: str, names: dict) -> str:
    platform, compiler = series_name.split(" | ", 1)
    return f"{names[platform]} / {compiler}"


def parse_merge(text: str) -> tuple[str, list[str]]:
    """A --merge argument, LABEL=A+B. A "\\n" in the label breaks the line."""
    label, _, names = text.replace("\\n", "\n").partition("=")
    if not label or len(names.split("+")) < 2:
        raise argparse.ArgumentTypeError(f"not LABEL=A+B: {text!r}")
    return label, names.split("+")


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
    df: pd.DataFrame, filters: list[str], defaults: list[str] | None = None
) -> pd.DataFrame:
    """
    Filter rows by fields parsed out of the "case" column (e.g. "layout=msb;k=17" -> fields
    "layout"="msb", "k"="17"), so a caller can restrict a chart to e.g. one Layout or one k-range
    without the CSV needing a dedicated column for it. Each filter is "key<op>value" with op one of
    =, <=, >=, <, > (e.g. "layout=msb", "k<=29"); comparison operators coerce both sides to numbers,
    "=" compares as strings. Multiple filters are ANDed together.

    Each default is "key=value", used for rows whose case lacks that field, e.g. result files from
    before the field was recorded, so that filtering on it does not drop them.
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
        "--suite",
        default=None,
        help="Suite name to filter (recommended). If omitted, all suites are combined.",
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
        help="Show the --variants A and B, which no run has both of, as one, with the label "
             "(repeatable).",
    )
    ap.add_argument(
        "--fastest", action="append", default=[], type=parse_merge, metavar="LABEL=A+B",
        help="Show the fastest of the --variants A and B in each run as one, with the label "
             "(repeatable).",
    )
    ap.add_argument(
        "--short-labels", action="store_true",
        help="Label the variants with what they differ in, see short_label(), horizontally, in a "
             "figure of a fixed size, whose axes are at the same place in all such figures.",
    )
    ap.add_argument(
        "--width", type=float, default=None,
        help="Width of the figure in inches (default: by the number of variants).",
    )
    ap.add_argument(
        "--print-width", type=float, default=None,
        help="Width of the printed figure in cm, for the size of the labels (default: a page).",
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
    if args.print_width is not None:
        plot_common.PRINT_WIDTH = args.print_width / 2.54
    chosen = args.variants or args.benchmark
    plot_benchmarks = set(chosen) if chosen else benchmarks_for_mode(args.mode)

    files: list[str] = list(args.file)
    for pattern in args.glob:
        files.extend(sorted(glob.glob(pattern)))

    files = [f for f in files if f]
    if not files:
        raise SystemExit("No input files. Provide --file ... or --glob ...")
    require_distinct_runs(files)

    dfs = [load_one(f, plot_benchmarks=plot_benchmarks) for f in files]
    df = pd.concat(dfs, ignore_index=True)

    required_cols = {"suite", "case", "benchmark", "ns_per_op", "platform", "compiler"}
    missing = required_cols - set(df.columns)
    if missing:
        raise SystemExit(f"Missing required columns in input CSV(s): {sorted(missing)}")

    suite = args.suite
    if suite is not None:
        df = df[df["suite"] == suite]
        if df.empty:
            available = sorted(set(pd.concat(dfs)["suite"].astype(str)))
            raise SystemExit(f"No rows for suite='{suite}'. Available suites: {available}")
    suite = single_suite(df, suite)
    # One k-mer per call, except with --variants: figures show one callback form, see
    # callback_form().
    if args.variants is None:
        df = select_callback_form(df, "scalars")
    require_unique_variants(df)

    def case_key(f):
        return re.match(r'^[A-Za-z_][A-Za-z0-9_]*', f).group(0)

    def select(rows, filters, keep):
        """The rows of the bars: at the fixed point, except for the fields in `keep` and those of
        `filters`, which are applied."""
        rows = at_fixed_point(rows, keep=set(keep) | {case_key(f) for f in filters})
        rows = apply_case_filters(rows, filters, args.case_default)
        return require_complete_variants(rows, group=("platform", "compiler"))

    all_rows = df
    df = select(all_rows, args.case_filter, ())
    if df.empty:
        raise SystemExit(f"No rows left at the fixed point and --case-filter {args.case_filter}")
    if args.variants is None:
        require_callback_form(df, "scalars")
    runs = [platform_from_csv_path(f) for f in files]
    check_variants(
        args.variants, {r: set(df.loc[df["raw_label"] == r, "benchmark"]) for r in runs},
        benchmark_label,
    )

    # The variants of --merge under the name of the first of them.
    for text, (first, *others_of) in args.merge:
        both = df[df["benchmark"].isin([first, *others_of])]
        if both.groupby("raw_label")["benchmark"].nunique().gt(1).any():
            raise SystemExit(f"--merge {text}: several of the variants in one run")
        df["benchmark"] = df["benchmark"].replace(dict.fromkeys(others_of, first))
        BENCHMARK_RENAMES[first] = text

    # The fastest of the variants of --fastest, by their mean in each run, likewise.
    for text, members in args.fastest:
        group = df[df["benchmark"].isin(members)]
        means = group.groupby(["raw_label", "benchmark"])["ns_per_op"].mean()
        fastest = set(means.groupby(level="raw_label").idxmin())
        keep = [pair in fastest for pair in zip(group["raw_label"], group["benchmark"])]
        df = df.drop(group.index[~np.array(keep)])
        df["benchmark"] = df["benchmark"].replace(dict.fromkeys(members[1:], members[0]))
        BENCHMARK_RENAMES[members[0]] = text

    # The rows of --mark-other: the same cases as the bars, but with the other value of its field.
    other_df = None
    if args.mark_other:
        field = case_key(args.mark_other)
        filters = [f for f in args.case_filter if case_key(f) != field] + [args.mark_other]
        other_df = select(all_rows, filters, (field,))

    # Aggregate: mean over cases for each (benchmark, platform, compiler), in ns/op space --
    # converting to the display unit happens after, on the aggregated means only. Converting each
    # row to throughput first and then averaging would be a different, non-equivalent statistic
    # (see convert_for_display()'s docstring).
    def aggregate(rows):
        agg = (
            rows.groupby(["benchmark", "platform", "compiler"], as_index=False)["ns_per_op"]
                .mean()
                .rename(columns={"ns_per_op": "mean_ns_per_op"})
        )
        agg["display_value"] = convert_for_display(agg["mean_ns_per_op"], args.unit)
        agg["series"] = agg["platform"] + " | " + agg["compiler"]
        # Pivot for plotting: rows=benchmark, columns=series
        return agg.pivot(index="benchmark", columns="series", values="display_value")

    pivot = aggregate(df)
    # The ends of the --whiskers, where each bar is over several cases.
    ends = None
    if args.whiskers:
        ends = df.groupby(["benchmark", "platform", "compiler"])["ns_per_op"].agg(["min", "max"])
        ends = convert_for_display(ends, args.unit)

    # Stable benchmark order
    order = chosen or BENCHMARK_ORDER
    benchmark_order = [b for b in dict.fromkeys(order) if b in pivot.index]
    benchmark_order += [b for b in pivot.index if b not in benchmark_order]
    pivot = pivot.reindex(benchmark_order)
    benchmarks = pivot.index.tolist()

    # Stable series order: platform first, then compiler
    series = sorted(list(pivot.columns), key=series_sort_key)
    pivot = pivot.reindex(columns=series)
    series = pivot.columns.tolist()
    others = None
    if other_df is not None and len(other_df):
        others = aggregate(other_df).reindex(index=benchmarks, columns=series)

    # --------------------------------------
    #      Generate the plot
    # --------------------------------------

    # Auto-scale from this plot's own data unless explicitly overridden -- --y-max is also what
    # sets a shared ceiling across a family of separate per-CPU/per-suite invocations (driven from
    # the shell wrapper scripts), which is when the truncation ("torn bar") mechanism below can
    # actually fire; by default nothing exceeds its own auto-computed ceiling so it stays dormant.
    values = pivot.values.flatten()
    if ends is not None:
        values = np.concatenate([values, ends.values.flatten()])
    if others is not None:
        values = np.concatenate([values, others.values.flatten()])
    default_y_min, default_y_max = compute_axis_limits(values, args.scale)
    YMIN = args.y_min if args.y_min is not None else default_y_min
    if args.y_max is not None:
        YLIM = args.y_max
        # Reserve headroom above YMAX for the truncated-bar annotation text (see below); tuned
        # originally for the ns/op scale (an explicit YLIM ~10) and kept proportional to YLIM so
        # it degrades gracefully at other scales/units. Only reserved for an explicit --y-max: the
        # auto-computed default already includes its own headroom (compute_axis_limits()) and
        # nothing in the data exceeds it, so shrinking YMAX further here would truncate the
        # tallest bar even though no ceiling was actually requested.
        YMAX = 0.88 * YLIM if YLIM <= 20 else YLIM
    else:
        YLIM = default_y_max
        YMAX = YLIM

    # The group of each variant has a bar for each of the series that have the variant, so that its
    # width depends on their number; the axis is in bars, with a gap between the groups.
    bar_w = 1.0
    gap = 1.75
    present = pivot.notna().values
    counts = present.sum(axis=1)
    starts = np.concatenate([[0.0], np.cumsum(counts[:-1] + gap)])
    x = starts + (counts - 1) / 2

    # The axes are at least 4 inches high above the rotated labels of the benchmarks.
    labels = [short_label(b) if args.short_labels else benchmark_label(b) for b in benchmarks]
    label_lines = [line for label in labels for line in label.split("\n")]
    fig_height = 5 if args.short_labels else 4.6 + 0.095 * max(map(len, label_lines))
    fig_width = args.width or (12 if args.short_labels else max(10, 0.9 * len(benchmarks) + 4))
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    # for j, s in enumerate(series):
    #     vals = pivot[s].values
    #     platform, compiler = s.split(" | ", 1)

    #     ax.bar(
    #         x + (j - (len(series) - 1) / 2.0) * bar_w,
    #         vals,
    #         width=bar_w,
    #         label=legend_label(s),
    #         color=color_for_platform(platform),
    #         hatch=hatch_for_compiler(compiler),
    #         edgecolor="black",
    #         linewidth=0.8,
    #     )

    # Plot all bars, manually for full control
    names = platform_names(s.split(" | ", 1)[0] for s in series)
    for j, s in enumerate(series):
        vals = pivot[s].values
        platform, compiler = s.split(" | ", 1)

        rows = np.flatnonzero(present[:, j])
        vals = vals[rows]
        xpos = starts[rows] + present[rows, :j].sum(axis=1) * bar_w
        plot_vals = [min(v, YMAX) for v in vals]

        bars = ax.bar(
            xpos,
            plot_vals,
            width=bar_w,
            label=legend_label(s, names),
            color=color_for_platform(platform),
            hatch=hatch_for_compiler(compiler),
            edgecolor="white",
            linewidth=0.0,
        )
        if others is not None:
            ax.hlines(
                [min(v, YMAX) for v in others[s].values[rows]], xpos - 0.45 * bar_w, xpos + 0.45 * bar_w,
                color="black", linewidth=1.6, zorder=6,
            )

        # Mark truncated bars and annotate true values. The cut geometry below (depth, slope,
        # amplitude) is expressed as a fraction of YMAX rather than fixed absolute numbers, so it
        # keeps the same proportions it was originally tuned at (YMAX ~= 10, in ns/op) at whatever
        # scale/unit the axis ends up at.
        cut_scale = YMAX / 10.0
        for xi, row, v in zip(xpos, rows, vals):
            top = v
            if ends is not None:
                low, high = sorted(ends.loc[(benchmarks[row], platform, compiler)])
                ax.errorbar(
                    xi, v, yerr=[[v - low], [high - v]], fmt="none", ecolor="black",
                    elinewidth=0.8, capsize=2, zorder=4,
                )
                top = high
            if pd.notna(v) and v <= YMAX:
                label_bar(ax, xi, top, v, bar_w, offset=4 if ends is not None else 2)
        for xi, shown_v, true_v, bar in zip(xpos, plot_vals, vals, bars):
            if pd.notna(true_v) and true_v > YMAX:
                x_left = bar.get_x()
                x_right = x_left + bar.get_width()
                width = x_right - x_left

                # Place the cut near the top of the visible bar
                # y_bottom_left = YMAX - 0.92 * cut_scale
                # y_top_left    = YMAX - 0.62 * cut_scale
                y_bottom_left = YMAX - 0.2 * cut_scale
                y_top_left    = YMAX
                slope = 0.16 * cut_scale

                # Make the white patch slightly wider so it visually reaches the bar outline
                overhang = width * 0.01
                xl = x_left - overhang
                xr = x_right + overhang

                # Three zig-zags across the width
                n_zigs = 3
                step = (xr - xl) / n_zigs
                amp = 0.07 * cut_scale  # zig-zag amplitude in y-direction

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

                bottom_edge = zigzag_points(y_bottom_left)
                top_edge = zigzag_points(y_top_left)

                # Polygon: bottom zig-zag left->right, then top zig-zag right->left
                cut_poly_pts = bottom_edge + list(reversed(top_edge))

                cut_patch = plt.Polygon(
                    cut_poly_pts,
                    closed=True,
                    facecolor="white",
                    edgecolor="none",
                    zorder=5,
                    clip_on=True,
                )
                cut_patch.set_clip_path(bar)
                ax.add_patch(cut_patch)

                # # Draw the zig-zag boundaries on top
                # line_bottom, = ax.plot(
                #     [p[0] for p in bottom_edge],
                #     [p[1] for p in bottom_edge],
                #     color="black",
                #     linewidth=0.8,
                #     zorder=6,
                # )
                # line_top, = ax.plot(
                #     [p[0] for p in top_edge],
                #     [p[1] for p in top_edge],
                #     color="black",
                #     linewidth=0.8,
                #     zorder=6,
                # )
                # line_bottom.set_clip_path(bar)
                # line_top.set_clip_path(bar)

                # Smaller label with the true value
                label = f"{true_v:.0f}" if float(true_v).is_integer() else f"{true_v:.1f}"
                ax.text(
                    xi,
                    YMAX + 0.10 * cut_scale,
                    label,
                    ha="center",
                    va="bottom",
                    rotation=90,
                    fontsize=10,
                    clip_on=False,
                )

    # --------------------------------------
    #      Axes and finalization
    # --------------------------------------

    title = args.title or suite_title(suite, files, form=form)
    if args.panel:
        title = f"({args.panel}) {title}"

    title = wrap_title(title, fig.get_figwidth() - 1.6)
    ax.set_title(title)
    ax.set_ylabel(ylabel_for_unit(args.unit, suite))
    ax.set_xticks(x)
    if args.short_labels:
        ax.set_xticklabels(labels)
    else:
        ax.set_xticklabels(labels, rotation=45, ha="right")

    apply_yscale(ax, args.scale)
    ax.set_ylim(YMIN, YLIM)

    ax.grid(axis="y", linestyle="--", alpha=0.3)

    # A column per CPU, with its compilers below each other.
    legend = legend_by_cpu([
        (*s.split(" | ", 1), handle, label)
        for s, handle, label in zip(series, *ax.get_legend_handles_labels())
    ])
    if others is not None:
        # In a column of its own.
        rows = len(legend["labels"]) // legend["ncol"]
        legend["handles"] += [Line2D([], [], color="black", linewidth=1.6)]
        legend["labels"] += [args.mark_label or args.mark_other]
        legend["handles"] += [mpl.patches.Patch(visible=False)] * (rows - 1)
        legend["labels"] += [""] * (rows - 1)
        legend["ncol"] += 1
    if ends is not None:
        # In a column of its own.
        rows = len(legend["labels"]) // legend["ncol"]
        legend["handles"] += [Line2D([], [], color="black", linewidth=0.8)]
        legend["labels"] += ["min/max"]
        legend["handles"] += [mpl.patches.Patch(visible=False)] * (rows - 1)
        legend["labels"] += [""] * (rows - 1)
        legend["ncol"] += 1
    if not args.no_legend:
        placement = {"loc": "upper right"}
        if args.legend_outside:
            # Above the axes, with the figure taller by the legend, so that the axes keep their
            # height.
            rows = len(legend["labels"]) // legend["ncol"]
            fig.set_size_inches(fig.get_figwidth(), fig.get_figheight() + 0.35 * rows)
            placement = {"loc": "lower center", "bbox_to_anchor": (0.5, 1.0), "frameon": False}
            ax.set_title(title, pad=14 + 19 * rows)
        ax.legend(**legend, **placement)

    # ax.margins(x=0)
    if len(labels) > 0:
        ax.set_xlim(-0.5 - gap / 2, starts[-1] + counts[-1] - 0.5 + gap / 2)

    def lay_out():
        if args.short_labels:
            # Margins in inches, the same for all figures.
            w, h = fig.get_size_inches()
            fig.subplots_adjust(left=0.9 / w, right=1 - 0.1 / w, bottom=0.45 / h, top=1 - 1.15 / h)
        elif args.untight:
            fig.subplots_adjust(left=0.07, right=0.99, bottom=0.28, top=0.94)
        else:
            fig.tight_layout(pad=0.3)

    lay_out()
    fit_bar_labels(fig, y_max=args.y_max)
    top = YMAX if args.y_max is not None else ax.get_ylim()[1]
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


if __name__ == "__main__":
    main()
