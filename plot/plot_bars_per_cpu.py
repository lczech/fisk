#!/usr/bin/env python3
"""
Cross-platform benchmark summary plot.

Reads multiple benchmark CSV files (same schema: suite,case,benchmark,ns_per_op),
computes per-(benchmark, platform, compiler) mean over cases, and plots a grouped
bar chart. The cases are those at the fixed point of plot_common.py (k = 31, ACGT, MSB), for the
case fields that a suite has and that no --case-filter sets, so that the means are only over the
remaining fields, such as the masks of a set; each variant needs all the cases of the others, see
drop_incomplete_variants(). With --mark-other, a short line on each bar shows the mean at another
value of one field, such as the LSB layout.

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

  # Bars of the mask sets up to span 32, and a marker on each bar for the sets above:
  python plot_bars_per_cpu.py \
      --glob "results/*/*/sum/spaced_kmer_extract_packed_checked_multi.csv" \
      --marker-case "span>32" --marker-label "span 45 (2 pieces)"

  # Bars at the fixed point, with a line on each bar at the LSB layout:
  python plot_bars_per_cpu.py --glob "results/*/*/barrier/kmer_extract_ascii_checked.csv" \
      --mark-other "layout=lsb" --mark-label "LSB layout"

  # Restrict to rows whose "case" column (e.g. "layout=msb;k=17") matches given fields:
  python plot_bars_per_cpu.py --glob "results/*/*/sum/kmer_extract_packed_unchecked.csv" \
      --case-filter "layout=msb" --case-filter "k<=29" --mode main \
      --out kmer_extract_packed_msb_narrow_width.png

If --out is omitted, shows interactively.
"""

from __future__ import annotations

import argparse
import csv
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
from plot_common import *

TITLE_FROM_FILENAME = {
    "bit_extract_weights.csv": "Bit extract with different mask weights",
    "bit_extract_blocks.csv":  "Bit extract with different block sizes in the mask",
    "char_encoder.csv":        "Character encoding to two-bit codes",
    # The checked and unchecked extraction from ASCII are plotted together, see plot_summaries.sh.
    "kmer_extract_ascii_checked.csv":
        "Extraction from sequence to two-bit coded k-mers",
    "kmer_extract_ascii_unchecked.csv":
        "Extraction from sequence to two-bit coded k-mers",
    "kmer_extract_packed_unchecked.csv":
        "Extraction from a packed two-bit sequence to k-mers",
    "spaced_kmer_extract_ascii_checked_multi.csv":
        "Extraction from sequence to spaced k-mers with multiple masks",
    "spaced_kmer_extract_ascii_checked_single.csv":
        "Extraction from sequence to spaced k-mers with a single mask",
    "spaced_kmer_extract_packed_unchecked_multi.csv":
        "Extraction from a packed two-bit sequence to spaced k-mers with multiple masks",
    "spaced_kmer_extract_packed_unchecked_single.csv":
        "Extraction from a packed two-bit sequence to spaced k-mers with a single mask",
    "spaced_kmer_extract_packed_checked_multi.csv":
        "Extraction from a packed two-bit sequence with validity to valid spaced k-mers with "
        "multiple masks",
    "spaced_kmer_extract_packed_checked_single.csv":
        "Extraction from a packed two-bit sequence with validity to valid spaced k-mers with a "
        "single mask",
    "kmer_clark.csv":          "K-mer Clark test",
}


def load_one(
    csv_path: str,
    raw_label: str | None = None,
    plot_benchmarks: set[str] | None = None,
) -> pd.DataFrame:
    # Both layouts of the spaced suites, unlike normalize_spaced_layout(): the fixed point and
    # --mark-other pick them below.
    df = pd.read_csv(csv_path)

    if raw_label is None:
        raw_label = platform_from_csv_path(csv_path)

    platform = infer_platform(raw_label)
    compiler = infer_compiler(raw_label)

    df["raw_label"] = raw_label
    df["platform"] = platform
    df["compiler"] = compiler
    df["source"] = str(csv_path)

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


def legend_label(series_name: str) -> str:
    platform, compiler = series_name.split(" | ", 1)
    return f"{platform} / {compiler}"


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
        help="Include and order a benchmark (repeatable); overrides the default variant sets.",
    )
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
        "--marker-case", default=None,
        help="Show the rows whose 'case' matches this filter, e.g. 'span>32', as a marker on each "
             "bar instead of in its mean. Files without the field have no markers.",
    )
    ap.add_argument(
        "--marker-label", default=None,
        help="Legend label of the markers (default: the --marker-case filter).",
    )
    ap.add_argument(
        "--mark-other", default=None,
        help="Show the mean at another value of one case field, e.g. 'layout=lsb', as a short line "
             "on each bar, with the cases of the bar otherwise.",
    )
    ap.add_argument(
        "--mark-pick", action="store_true",
        help="Mark the variant that for_each_kmer() or for_each_spaced_kmer() runs on each CPU and "
             "compiler, with a callback of one k-mer at a time, with a star; see for_each_picks() "
             "in plot_common.py.",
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
        help="Plot title override.",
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

    plot_benchmarks = set(args.benchmark) if args.benchmark else benchmarks_for_mode(args.mode)

    files: list[str] = list(args.file)
    for pattern in args.glob:
        files.extend(sorted(glob.glob(pattern)))

    files = [f for f in files if f]
    if not files:
        raise SystemExit("No input files. Provide --file ... or --glob ...")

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
    require_unique_variants(df)
    # One CPU per series: two CPUs of one platform label (or both "Other") would be averaged.
    cpus = df.groupby(["platform", "compiler"])["raw_label"].nunique()
    if (cpus > 1).any():
        raise SystemExit(f"Several CPUs share a platform label: {sorted(cpus[cpus > 1].index)}; "
                         "add them to PLATFORM_ORDER in plot_common.py")

    def case_key(f):
        return re.match(r'^[A-Za-z_][A-Za-z0-9_]*', f).group(0)

    def select(rows, filters, keep):
        """The rows of the bars: at the fixed point, except for the fields in `keep` and those of
        `filters`, which are applied; then the rows of --marker-case taken out, as (bars, marker
        rows). Rows without the field of --marker-case, such as those of older result files, stay
        in the bars."""
        rows = at_fixed_point(rows, keep=set(keep) | {case_key(f) for f in filters})
        rows = apply_case_filters(rows, filters, args.case_default)
        marker_rows = rows.iloc[0:0]
        if args.marker_case and not rows.empty:
            fields = parse_case_fields(rows)
            key = case_key(args.marker_case)
            if key in fields.columns:
                marked = apply_case_filters(rows[fields[key].notna()], [args.marker_case]).index
                marker_rows = rows.loc[marked]
                rows = rows.drop(index=marked)
        return drop_incomplete_variants(rows, group=("platform", "compiler")), marker_rows

    all_rows = df
    df, marker_df = select(all_rows, args.case_filter, ())
    if df.empty:
        raise SystemExit(f"No rows left at the fixed point and --case-filter {args.case_filter}")

    # The rows of --mark-other: the same cases as the bars, but with the other value of its field.
    other_df = None
    if args.mark_other:
        field = case_key(args.mark_other)
        filters = [f for f in args.case_filter if case_key(f) != field] + [args.mark_other]
        other_df, _ = select(all_rows, filters, (field,))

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
    # The result file of each series, for the choice of for_each() on its CPU and compiler.
    sources = (df.assign(series=df["platform"] + " | " + df["compiler"])
                 .groupby("series")[["source", "suite"]].first())

    # Stable benchmark order
    order = args.benchmark or BENCHMARK_ORDER
    benchmark_order = [b for b in dict.fromkeys(order) if b in pivot.index]
    benchmark_order += [b for b in pivot.index if b not in benchmark_order]
    pivot = pivot.reindex(benchmark_order)
    benchmarks = pivot.index.tolist()

    # Stable series order: platform first, then compiler
    series = sorted(list(pivot.columns), key=series_sort_key)
    pivot = pivot.reindex(columns=series)
    series = pivot.columns.tolist()
    markers = None
    if len(marker_df):
        markers = aggregate(marker_df).reindex(index=benchmarks, columns=series)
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
    if markers is not None:
        values = np.concatenate([values, markers.values.flatten()])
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

    x = np.arange(len(benchmarks))
    group_width = 0.8
    bar_w = group_width / max(1, len(series))

    fig, ax = plt.subplots(figsize=(max(10, 0.9 * len(benchmarks) + 4), 6))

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

    # We want to print the best (fastest) implementation per platform: lowest time for --unit ns,
    # highest throughput for --unit ops (inverting time flips which end of the range is "best").
    best_impl = []
    best_idx_fn = np.nanargmax if args.unit == "ops" else np.nanargmin

    # Plot all bars, manually for full control
    for j, s in enumerate(series):
        vals = pivot[s].values
        platform, compiler = s.split(" | ", 1)

        # print(legend_label(s), str(vals))
        best_idx = best_idx_fn(vals)
        best_impl.append([legend_label(s), best_idx, vals[best_idx]])

        xpos = x + (j - (len(series) - 1) / 2.0) * bar_w
        plot_vals = [min(v, YMAX) for v in vals]

        bars = ax.bar(
            xpos,
            plot_vals,
            width=bar_w,
            label=legend_label(s),
            color=color_for_platform(platform),
            hatch=hatch_for_compiler(compiler),
            edgecolor="white",
            linewidth=0.0,
        )
        if markers is not None:
            ax.scatter(
                xpos, [min(v, YMAX) for v in markers[s].values], marker="D", s=18,
                color=color_for_platform(platform), edgecolor="black", linewidth=0.6, zorder=6,
            )
        if args.mark_pick and s in sources.index:
            # Only the pick with one k-mer per call: the one with vectors is for power users, and
            # stays out of the figures.
            picks = for_each_picks(sources.loc[s, "source"], sources.loc[s, "suite"])
            pick = picks[0] if picks else None
            if pick in benchmarks and pd.notna(vals[benchmarks.index(pick)]):
                i = benchmarks.index(pick)
                ax.scatter(
                    [xpos[i]], [min(vals[i], YMAX)], marker="*", s=90,
                    color=color_for_platform(platform), edgecolor="black", linewidth=0.6,
                    zorder=7, clip_on=False,
                    transform=mpl.transforms.offset_copy(ax.transData, fig=fig, y=7, units="points"),
                )
        if others is not None:
            ax.hlines(
                [min(v, YMAX) for v in others[s].values], xpos - 0.45 * bar_w, xpos + 0.45 * bar_w,
                color="black", linewidth=1.6, zorder=6,
            )

        # Mark truncated bars and annotate true values. The cut geometry below (depth, slope,
        # amplitude) is expressed as a fraction of YMAX rather than fixed absolute numbers, so it
        # keeps the same proportions it was originally tuned at (YMAX ~= 10, in ns/op) at whatever
        # scale/unit the axis ends up at.
        cut_scale = YMAX / 10.0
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

    title = args.title
    if title is None:
        first_file = Path(files[0]).name
        title = TITLE_FROM_FILENAME.get(
            first_file,
            f"{suite} cross-platform summary" if suite else "Cross-platform summary",
        )

    ax.set_title(title)
    ax.set_ylabel(ylabel_for_unit(args.unit, suite))
    ax.set_xticks(x)
    labels = [label_for_mode(b, args.mode) for b in benchmarks]

    ax.set_xticklabels(labels, rotation=45, ha="right")

    apply_yscale(ax, args.scale)
    ax.set_ylim(YMIN, YLIM)
    if args.scale == "linear" and YLIM <= 20:
        step = nice_tick_step(YMAX)
        ax.set_yticks(np.arange(0, YMAX + step / 2, step))

    ax.grid(axis="y", linestyle="--", alpha=0.3)

    handles, leg_labels = ax.get_legend_handles_labels()
    if markers is not None:
        handles.append(Line2D(
            [], [], linestyle="none", marker="D", markersize=5, color="0.7",
            markeredgecolor="black", markeredgewidth=0.6,
        ))
        leg_labels.append(args.marker_label or args.marker_case)
    if args.mark_pick:
        handles.append(Line2D([], [], linestyle="none", marker="*", markersize=10,
                              color="0.7", markeredgecolor="black", markeredgewidth=0.6))
        leg_labels.append("for_each()")
    if others is not None:
        handles.append(Line2D([], [], color="black", linewidth=1.6))
        leg_labels.append(args.mark_label or args.mark_other)
    if not args.no_legend:
        columns = 2 if len(leg_labels) > 5 else 3
        placement = {"loc": "upper right"}
        if args.legend_outside:
            # Above the axes, in up to five columns, with the figure taller by the legend, so that
            # the axes keep their height.
            columns = min(len(leg_labels), 5)
            rows = math.ceil(len(leg_labels) / columns)
            fig.set_size_inches(fig.get_figwidth(), fig.get_figheight() + 0.45 * rows + 0.6)
            placement = {"loc": "lower center", "bbox_to_anchor": (0.5, 1.02)}
            ax.set_title(title, pad=56 + 20 * rows)
        ax.legend(
            handles,
            leg_labels,
            title="CPU / Compiler",
            ncol=columns,
            **placement,
        )

    # ax.margins(x=0)
    if len(labels) > 0:
        ax.set_xlim(-0.5, len(benchmarks) - 0.5)

    if args.untight:
        fig.subplots_adjust(left=0.07, right=0.99, bottom=0.28, top=0.94)
    else:
        fig.tight_layout(pad=0.1, w_pad=0.1, h_pad=0.1)

    if args.out:
        out = apply_unit_scale_suffix(args.out, args.unit, args.scale, args.sink)

        # print best implementation for each arch
        # print(title)
        root, ext = os.path.splitext(out)
        with open(f"{root}.csv", 'w', newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["platform", "best_impl", f"best_{args.unit}"])
            for impl in best_impl:
                writer.writerow([impl[0], labels[impl[1]], impl[2]])
                # name = impl[0]
                # min_val = impl[1]
                # min_idx = impl[2]
                # print(name, min_idx, labels[min_idx], min_val)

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
