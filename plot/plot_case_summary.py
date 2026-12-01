#!/usr/bin/env python3
"""
Per-variant bars of one result table, with min/max whiskers: one bar per variant, the mean over the
cases of the table, and the whiskers at the fastest and slowest case. Given the tables of several
CPUs and compilers (one suite), one panel per CPU instead, with a bar per variant and compiler
family: Clang plain, GCC hatched; the panels share their x-axis. Bars of a single case each, such as
those of one mask set, have no whiskers there.

The variants are compared at the FIXED_POINT of plot_common.py (k = 31, ACGT, LSB, the mask set
W22L31, for the fields the table has), so the cases left to average over are those that do not
change the work, such as the masks of the single-mask suites, and the weights or blocks of the bit
extract suites. Variants without all of these cases are left out with a warning, so that every bar
is the mean over the same cases. Tables of several suites with shared variant names are refused, as
their rows would be averaged together.
"""
import argparse
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from typing import Dict, List, Optional
import os, sys

# Such a cheat to import stuff in python...
# See https://stackoverflow.com/a/22956038
sys.path.insert(0, '.')
from plot_common import *


def _apply_order(grouped: pd.DataFrame, order: Optional[List[str]]) -> pd.DataFrame:
    if not order:
        return grouped

    present = grouped["benchmark"].tolist()
    order_present = [b for b in order if b in present]
    remaining = [b for b in present if b not in set(order_present)]
    final = order_present + remaining

    idx = pd.Index(final, name="benchmark")
    return grouped.set_index("benchmark").reindex(idx).reset_index()


def _colors_for_benchmarks(benchmarks: List[str], color_map: Dict[str, str]) -> List[str]:
    # Deterministic: use provided colors; for the rest, use Matplotlib's default cycle in order.
    cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
    if not cycle:
        cycle = ["C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9"]

    colors: List[str] = []
    cycle_i = 0
    for b in benchmarks:
        if b in color_map:
            colors.append(color_map[b])
        else:
            colors.append(cycle[cycle_i % len(cycle)])
            cycle_i += 1
    return colors


def make_impl_summary_plot(
    df: pd.DataFrame,
    suite: Optional[str],
    title: str,
    outpath: Optional[str],
    benchmarks_keep: Optional[List[str]] = None,
    benchmark_order: Optional[List[str]] = None,
    benchmark_colors: Optional[Dict[str, str]] = None,
    unit: str = "ops",
    scale: str = "linear",
    y_min: Optional[float] = None,
    y_max: Optional[float] = None,
    show_range: bool = True,
):
    # Filter for this suite (if given)
    if suite is not None:
        df = df[df["suite"] == suite]
    label_suite = single_suite(df, suite)

    # Filter benchmarks (if given)
    if benchmarks_keep is not None:
        df = df[df["benchmark"].isin(benchmarks_keep)]
        if df.empty:
            raise SystemExit(f"No variant of the mode in {label_suite}")
    require_callback_form(df, "scalars")

    # Every bar over the same cases, see the docstring of this file.
    df = require_complete_variants(df)

    # Aggregate per benchmark across all cases, in ns/op space -- converting to the display unit
    # happens below, on the aggregated scalars only. Converting each row to throughput first and
    # then averaging would be a different, non-equivalent statistic (see convert_for_display()'s
    # docstring).
    grouped = (
        df.groupby("benchmark")["ns_per_op"]
          .agg(["mean", "min", "max"])
          .reset_index()
    )

    # Reorder bars (if requested)
    grouped = _apply_order(grouped, benchmark_order)

    import numpy as np

    impls = grouped["benchmark"].tolist()
    means_ns = grouped["mean"].values
    mins_ns  = grouped["min"].values
    maxs_ns  = grouped["max"].values

    means = convert_for_display(means_ns, unit)
    # Throughput inverts the ordering: the fastest (min-time) measurement becomes the *highest*
    # throughput, and vice versa -- so which raw bound feeds the lower/upper whisker has to swap
    # along with the unit.
    lo_ns, hi_ns = (mins_ns, maxs_ns) if unit == "ns" else (maxs_ns, mins_ns)
    lo_disp = convert_for_display(lo_ns, unit)
    hi_disp = convert_for_display(hi_ns, unit)

    # Asymmetric error bars: mean - lower bound, upper bound - mean
    lower_err = means - lo_disp
    upper_err = hi_disp - means

    x = np.arange(len(impls))
    width = 0.6

    fig, ax = plt.subplots(figsize=(12, 8))
    apply_yscale(ax, scale)

    cmap = benchmark_colors or {}
    bar_colors = _colors_for_benchmarks(impls, cmap)

    ax.bar(x, means, width=width, label="mean", color=bar_colors)

    if show_range:
        ax.errorbar(
            x,
            means,
            yerr=[lower_err, upper_err],
            fmt="none",
            ecolor="black",
            elinewidth=1,
            capsize=4,
            label="min/max",
        )

    axis_y_min, axis_y_max = compute_axis_limits(
        np.concatenate([means, lo_disp, hi_disp]), scale
    )
    # Extra top headroom beyond compute_axis_limits()'s default, reserved for the rotated
    # value-label text drawn above every bar below -- on a compressed "log" axis a fixed 5%
    # doesn't leave enough room for the label's full glyph height, so it needs proportionally
    # more than the plain axis padding used by scripts that don't draw a label per bar.
    axis_y_max *= 1.3 if scale == "log" else 1.1
    if y_min is not None:
        axis_y_min = y_min
    if y_max is not None:
        axis_y_max = y_max

    # Add slanted mean labels, shifted right to avoid whiskers. Multiplicative headroom on "log"
    # (an additive offset would be disproportionately large next to a small bar on a log axis);
    # additive on "linear", sized off the axis span.
    x_offset = width * 0.18

    for xi, yi in zip(x, means):
        label_y = yi * 1.02 if scale == "log" else yi + (axis_y_max - axis_y_min) * 0.015
        ax.text(
            xi + x_offset,
            label_y,
            f"{yi:.2f}",
            ha="left",
            va="bottom",
            rotation=45,     # slight clockwise tilt
            fontsize=12,
        )

    ax.set_title(title)
    # ax.set_xlabel("Implementation")
    ax.set_ylabel(ylabel_for_unit(unit, label_suite))
    ax.set_xticks(x)
    # ax.set_xticklabels(impls, rotation=45, ha="right")
    labels = [benchmark_label(name) for name in impls]
    ax.set_xticklabels(labels, rotation=45, ha="right")

    # y-limit chosen to cover all values in this plot consistently; see compute_axis_limits().
    ax.set_ylim(axis_y_min, axis_y_max)

    ax.grid(axis="y", linestyle="--", alpha=0.3)
    if show_range:
        ax.legend(loc="upper right")

    # Fix layout such that white space does not differ if we have inputs here
    # with different benchmarks. Tight layout would otherwise cause the bottom axis
    # label to take up a different amount (tight) of whitespace across plots,
    # making them misaligned when put next to each other in the manusript.
    # fig.tight_layout()
    #
    # left=0.06 was tuned for "ns" tick labels (short, e.g. "10", "50"); "ops" throughput values
    # are typically sub-1 decimals (e.g. "0.05", "0.2"), whose wider tick labels need more room or
    # the y-axis label gets clipped off the left edge of the figure.
    left = 0.085 if unit == "ops" else 0.06
    top = 0.90 if "\n" in title else 0.96
    fig.subplots_adjust(left=left, right=0.99, bottom=0.30, top=top)

    if outpath:
        fig.savefig(outpath, dpi=200)
        print(f"Wrote {outpath}")
    else:
        plt.show()


def make_per_cpu_plot(
    frames: List[pd.DataFrame],
    title: str,
    outpath: Optional[str],
    benchmarks_keep: Optional[List[str]],
    variants: Optional[List[str]] = None,
    unit: str = "ops",
    scale: str = "linear",
    y_min: Optional[float] = None,
    y_max: Optional[float] = None,
):
    """One panel per CPU of `frames` (one table per CPU and compiler, with columns "cpu" and
    "compiler" added), with one bar per variant and compiler family, as in
    make_impl_summary_plot(): the mean over the cases, with whiskers at the fastest and slowest.
    The variants share one x-axis across the panels, so that a variant has the same place in each;
    those that a CPU does not run leave a gap. With `variants`, see --variants, those in their
    order, instead of `benchmarks_keep`."""
    import numpy as np

    df = pd.concat(frames, ignore_index=True)
    if variants is not None:
        benchmarks_keep = variants
    if benchmarks_keep is not None:
        df = df[df["benchmark"].isin(benchmarks_keep)]
        if df.empty:
            raise SystemExit("No variant of the mode in the tables")
    # Every bar of a CPU and compiler over the same cases, see the docstring of this file.
    df = require_complete_variants(df, group=("cpu", "compiler"))
    if variants is None:
        require_callback_form(df, "scalars")
    runs = [tuple(f[["cpu", "compiler"]].iloc[0]) for f in frames]
    check_variants(
        variants,
        {f"{cpu}, {compiler}": set(
            df.loc[(df["cpu"] == cpu) & (df["compiler"] == compiler), "benchmark"]
        ) for cpu, compiler in runs},
        benchmark_label,
    )
    label_suite = single_suite(df)

    stats = df.groupby(["cpu", "compiler", "benchmark"])["ns_per_op"].agg(["mean", "min", "max"])
    impls = _apply_order(
        pd.DataFrame({"benchmark": df["benchmark"].unique()}), variants or BENCHMARK_ORDER
    )["benchmark"].tolist()
    colors = dict(zip(impls, _colors_for_benchmarks(impls, BENCHMARK_COLORS)))
    cpus = sorted(df["cpu"].unique(), key=platform_compiler_sort_key)

    # Throughput inverts the ordering, so the slowest case gives the lower whisker there.
    def display(column):
        return convert_for_display(stats[column], unit)
    means = display("mean")
    lo, hi = (display("min"), display("max")) if unit == "ns" else (display("max"), display("min"))
    whiskers = (df.groupby(["cpu", "compiler", "benchmark"]).size() > 1).any()

    # The panels stacked, at full width, so that a variant lines up across the CPUs and its label
    # is written once; two columns only for a few variants, where the labels stay short.
    ncols = 2 if len(cpus) > 1 and len(impls) <= 6 else 1
    nrows = -(-len(cpus) // ncols)
    width = 16 if ncols == 2 else max(12, 0.45 * len(impls) + 3)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(width, 3.4 * nrows + 3.2), sharex=True, squeeze=False,
        layout="constrained",
    )
    x = np.arange(len(impls))
    # The bars of all panels are of the same width, also where a CPU has fewer compilers.
    bar_w = 0.8 / stats.index.get_level_values("compiler").nunique()
    for ax, cpu in zip(axes.flat, cpus):
        compilers = sorted(
            stats.loc[cpu].index.get_level_values("compiler").unique(),
            key=lambda c: COMPILER_ORDER.index(c) if c in COMPILER_ORDER else len(COMPILER_ORDER),
        )
        for j, compiler in enumerate(compilers):
            rows = pd.DataFrame({
                "mean": means.loc[(cpu, compiler)], "lo": lo.loc[(cpu, compiler)],
                "hi": hi.loc[(cpu, compiler)],
            }).reindex(impls)
            xpos = x + (j - (len(compilers) - 1) / 2) * bar_w
            ax.bar(
                xpos, rows["mean"], width=bar_w, color=[colors[b] for b in impls],
                hatch=hatch_for_compiler(compiler), edgecolor="white", linewidth=0, zorder=3,
            )
            if whiskers:
                ax.errorbar(
                    xpos, rows["mean"], yerr=[rows["mean"] - rows["lo"], rows["hi"] - rows["mean"]],
                    fmt="none", ecolor="black", elinewidth=0.8, capsize=2, zorder=4,
                )
            for xi, row in zip(xpos, rows.itertuples()):
                if pd.notna(row.mean):
                    label_bar(ax, xi, row.hi, row.mean, bar_w, offset=4 if whiskers else 2)
        apply_yscale(ax, scale)
        axis_y_min, axis_y_max = compute_axis_limits(
            np.concatenate([lo.loc[cpu].values, hi.loc[cpu].values]), scale
        )
        ax.set_ylim(
            y_min if y_min is not None else axis_y_min, y_max if y_max is not None else axis_y_max
        )
        ax.set_title(cpu)
        ax.grid(axis="y", linestyle="--", alpha=0.3, zorder=0)
    for ax in axes.flat[len(cpus):]:
        ax.set_visible(False)

    ylabel = fig.supylabel(ylabel_for_unit(unit, label_suite))
    # The labels of the variants under the lowest panel of each column only (shared x-axis).
    for col in range(ncols):
        visible = [axes[r][col] for r in range(nrows) if axes[r][col].get_visible()]
        visible[-1].set_xticks(x)
        visible[-1].set_xticklabels([benchmark_label(b) for b in impls], rotation=45, ha="right")
        visible[-1].tick_params(axis="x", labelbottom=True)

    handles = [
        mpl.patches.Patch(facecolor="#979797", hatch=hatch_for_compiler(c), edgecolor="white",
                          linewidth=0, label=c)
        for c in COMPILER_ORDER if c in df["compiler"].unique()
    ]
    if whiskers:
        handles.append(mpl.lines.Line2D([], [], color="black", linewidth=0.8, label="min/max"))
    title_and_legend(fig, title, handles, [h.get_label() for h in handles], len(handles))
    fit_bar_labels(fig, y_max=y_max)
    # The label of the y-axes at the middle of the panels.
    fig.draw_without_rendering()
    boxes = [ax.get_position() for ax in axes.flat[:len(cpus)]]
    ylabel.set_y((min(b.y0 for b in boxes) + max(b.y1 for b in boxes)) / 2)

    if outpath:
        fig.savefig(outpath, dpi=200)
        print(f"Wrote {outpath}")
    else:
        plt.show()


def main():
    ap = argparse.ArgumentParser(
        description="Per-implementation bar plot with min/max whiskers."
    )
    ap.add_argument(
        "csv", nargs="*",
        help="Input results CSV (suite,case,benchmark,ns_per_op); several make one panel per CPU",
    )
    ap.add_argument(
        "--file", action="append", default=[],
        help="Input results CSV, as the positional ones (repeatable)",
    )
    ap.add_argument(
        "--suite",
        default=None,
        help="Suite name to select (if omitted, use all suites together)",
    )
    ap.add_argument(
        "--out",
        default=None,
        help="Output image path (if omitted, show interactively)",
    )
    ap.add_argument(
        "--title",
        default=None,
        help="Plot title override (default: the title of the suite, see suite_title(), after the "
             "CPU and compiler of a single CSV)",
    )
    add_mode_arg(ap)
    add_variants_arg(ap)
    add_unit_scale_args(ap)
    args = ap.parse_args()

    files = args.csv + args.file
    if not files:
        ap.error("Provide a CSV")
    if args.variants and len(files) == 1:
        ap.error("--variants is for the panels of several CSVs")
    form = variants_form(args.variants)
    require_distinct_runs(files)

    def load(path):
        df = read_results_csv(path)
        if args.suite is not None:
            df = df[df["suite"] == args.suite]
        # One k-mer per call, except with --variants: figures show one callback form, see
        # callback_form().
        if args.variants is None:
            df = select_callback_form(df, "scalars")
        require_unique_variants(df)
        # Tables without case fields, such as kmer_clark ("n/a"), have nothing to fix.
        if df["case"].astype(str).str.contains("=").all():
            df = at_fixed_point(df)
        return df

    outpath = apply_unit_scale_suffix(args.out, args.unit, args.scale, args.sink)
    benchmarks_keep = benchmarks_for_mode(args.mode)
    if len(files) > 1:
        frames = []
        for path in files:
            cpu, _, compiler = platform_from_csv_path(path).rpartition(", ")
            frames.append(load(path).assign(cpu=cpu, compiler=infer_compiler(compiler)))
        suites = {s for f in frames for s in f["suite"].unique()}
        if len(suites) > 1:
            ap.error(f"Tables of several suites: {sorted(suites)}")
        make_per_cpu_plot(
            frames, args.title or suite_title(suites.pop(), files, form=form), outpath,
            benchmarks_keep, args.variants, unit=args.unit, scale=args.scale, y_min=args.y_min,
            y_max=args.y_max,
        )
        return

    df = load(files[0])
    cpu = platform_from_csv_path(files[0]).replace("_", " ")
    suite = args.suite
    title = args.title or f"{cpu}\n{suite_title(single_suite(df, suite), files)}"

    make_impl_summary_plot(
        df=df,
        suite=suite,
        title=title,
        outpath=outpath,
        benchmarks_keep=benchmarks_keep,
        benchmark_order=BENCHMARK_ORDER,
        benchmark_colors=BENCHMARK_COLORS,
        unit=args.unit,
        scale=args.scale,
        y_min=args.y_min,
        y_max=args.y_max,
    )


if __name__ == "__main__":
    main()
