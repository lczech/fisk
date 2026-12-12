#!/usr/bin/env python3
"""Plot the for_each scaling: the throughput of for_each_kmer() and for_each_spaced_kmer() over the
length of the input, one panel for the callback of one k-mer at a time, and one for the callback
that also takes the vectors of the SIMD algorithms.

With one CSV, the plot of one run: a line per series (k-mers and spaced k-mers, checked and
unchecked), and dotted lines at the sizes of the data caches, from the sys_info.txt next to the CSV.
The input is ASCII, so its length in nucleotides is its size in bytes. With several CSVs, the plot
of one series across CPUs and compilers, see --series, with a line per CSV.

With --grid, several CSVs give one figure of several series instead, a panel per series: the four
series as 2x2 (--grid all), or the checked ones side by side (--grid checked). Each panel has a
line per CPU and compiler, colored by CPU, solid for Clang and dashed for GCC; the callback of one
k-mer at a time is drawn bold with markers, the one with SIMD vectors thin and light. With
--callback, only the lines of that callback are drawn, bold. The bold lines have crosses at the
sizes of the data caches of their CPU.

With --canonical, the series are those of for_each_kmer_canonical() and
for_each_spaced_kmer_canonical() instead, which are checked only; otherwise their rows are left out.

Usage examples:
  python plot/figures/plot_scaling.py --file results/Intel_Core_7_240H/GCC_15/sum/for_each_scaling.csv \\
      --sink sum --out for_each_scaling.png

  python plot/figures/plot_scaling.py --glob "results/*/*/sum/for_each_scaling.csv" \\
      --series kmer_checked --sink sum --out for_each_scaling_kmer_checked_per_cpu.png

  python plot/figures/plot_scaling.py --glob "results/*/*/barrier/for_each_scaling.csv" \\
      --grid all --min-length 64 --sink barrier --out for_each_scaling_grid_per_cpu.png

If --out is omitted, shows interactively.
"""

import argparse
import glob
import math
import re
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import patheffects
import numpy as np
import pandas as pd

sys.path.insert(0, '.')
from plot_common import (
    platform_names,
    add_unit_scale_args,
    apply_unit_scale_suffix,
    apply_yscale,
    callback_forms,
    COMPILER_ORDER,
    color_for_platform,
    compute_axis_limits,
    convert_for_display,
    figure_title,
    infer_compiler,
    infer_platform,
    legend_by_cpu_and_compiler,
    platform_compiler_sort_key,
    platform_from_csv_path,
    read_results_csv,
    require_distinct_runs,
    suite_title,
    title_and_legend,
    warn,
    ylabel_for_unit,
)

# The series, by the start of the names of their algorithms, as their label, color and line style:
# k-mers and spaced k-mers by color, checked and unchecked by line style.
SERIES = {
    "kmer_checked"          : ("k-mers, checked",          "tab:blue", "-"),
    "kmer_unchecked"        : ("k-mers, unchecked",        "tab:blue", "--"),
    "spaced_kmer_checked"   : ("spaced k-mers, checked",   "tab:red",  "-"),
    "spaced_kmer_unchecked" : ("spaced k-mers, unchecked", "tab:red",  "--"),
}
# The unit of each series, for the axis label.
SERIES_NOUNS = {key: "spaced k-mers" if key.startswith("spaced") else "k-mers" for key in SERIES}
CALLBACKS = {
    "scalars" : "One k-mer at a time",
    "vectors" : "With SIMD vectors",
}


def load(csv_path: str, canonical: bool = False) -> pd.DataFrame:
    """The rows of one CSV, with the series, algorithm, callback, and length of each; without the
    rows of the canonical k-mers and spaced k-mers, or with `canonical` only those, in the series
    of the forward ones."""
    df = read_results_csv(csv_path)
    df = df[df["benchmark"].str.contains("_canonical_") == canonical].copy()
    names = df["benchmark"].str.extract(
        r"^for_each_(spaced_kmer|kmer)(?:_canonical)?_ascii_(checked|unchecked)_(.*)$"
    )
    unknown = sorted(df.loc[names[0].isna(), "benchmark"].unique())
    if unknown:
        raise SystemExit(f"{csv_path}: benchmarks of no series: {unknown}")
    df["series"] = names[0] + "_" + names[1]
    df["algorithm"] = names[2]
    # The callback form, which stops on an unknown one, see callback_form() in plot_common.py.
    df["callback"] = callback_forms(df)
    # One line per series and callback, of one algorithm.
    several = df.groupby(["series", "callback"])["algorithm"].nunique()
    if (several > 1).any():
        raise SystemExit(f"{csv_path}: several algorithms in one series and callback: "
                         f"{sorted(several[several > 1].index)}")
    df["length"] = df["case"].str.extract(r"length=(\d+)")[0].astype("int64")
    df["platform"] = platform_from_csv_path(csv_path)
    return df


def cache_sizes(csv_path: str) -> dict:
    """The data cache sizes in bytes, from the sys_info.txt next to the CSV, by level ("L1", "L2",
    "L3"); those that are not known there are left out."""
    sizes = {}
    info = Path(csv_path).parent / "sys_info.txt"
    if not info.is_file():
        return sizes
    for line in info.read_text().splitlines():
        m = re.match(r"\s+(L1d|L2|L3)\s*:\s*(\d+) KiB", line)
        if m:
            sizes[m.group(1)[:2]] = int(m.group(2)) * 1024
    return sizes


def length_label(length: int) -> str:
    """64, 1 Ki, 16 Ki, ..., 4 Gi."""
    for shift, unit in ((30, "Gi"), (20, "Mi"), (10, "Ki")):
        if length >= (1 << shift):
            return f"{length >> shift} {unit}"
    return str(length)


def cache_marks(rows, sizes) -> list:
    """The cache sizes on the line of `rows`, where it has that length, as (level, size, value)."""
    lengths, values = np.log2(rows["length"].to_numpy()), rows["display_value"].to_numpy()
    return [
        (level, size, float(np.interp(math.log2(size), lengths, values)))
        for level, size in sizes.items() if lengths[0] <= math.log2(size) <= lengths[-1]
    ]


def label_caches(ax, marks) -> None:
    """Write the levels of the caches next to their marks, as (level, size, value, color): above the
    line, or below it where a mark of a higher line is close above."""
    top = ax.get_ylim()[1]
    for level, size, value, color in marks:
        below = any(
            0 < v - value < 0.12 * top and abs(math.log2(s / size)) < 2 for _, s, v, _ in marks
        )
        ax.annotate(level, (size, value), xytext=(0, -7 if below else 7),
                    textcoords="offset points", ha="center", va="top" if below else "bottom",
                    fontsize=11, color=color, zorder=6,
                    path_effects=[patheffects.withStroke(linewidth=2.5, foreground="white")])


def plot_grid(df, keys, args, files):
    """One panel per series of `keys`, with a line per CPU and compiler and callback, see --grid,
    and the cache sizes of each CPU on its lines."""
    ncols = 2
    nrows = (len(keys) + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(14, 5 * nrows), sharex=True, squeeze=False,
        layout="constrained",
    )
    platforms = sorted(df["platform"].unique(), key=platform_compiler_sort_key)
    names = platform_names(infer_platform(p) for p in platforms)
    caches = {platform_from_csv_path(f): cache_sizes(f) for f in files}
    callbacks = [args.callback] if args.callback else list(CALLBACKS)
    labeled = {}
    for ax, key in zip(axes.flat, keys):
        part = df[df["series"] == key]
        marks = []
        for platform in platforms:
            cpu, compiler = infer_platform(platform), infer_compiler(platform)
            for callback in callbacks:
                rows = part[(part["platform"] == platform) & (part["callback"] == callback)]
                if rows.empty:
                    continue
                rows = rows.sort_values("length")
                bold = callback == callbacks[0]
                ax.plot(
                    rows["length"], rows["display_value"], color=color_for_platform(cpu),
                    linestyle="--" if compiler == "GCC" else "-", linewidth=2 if bold else 1,
                    alpha=1.0 if bold else 0.45, marker="." if bold else None,
                )
                if not bold:
                    continue
                for level, size, value in cache_marks(rows, caches[platform]):
                    ax.plot([size], [value], marker="X", markersize=9, markeredgecolor="white",
                            color=color_for_platform(cpu), linestyle="none", zorder=5)
                    # The level once per CPU, as its lines are close to each other.
                    if compiler == "Clang":
                        marks.append((level, size, value, color_for_platform(cpu)))
        labeled[ax] = marks
        ax.set_xscale("log", base=2)
        ticks = [
            1 << s for s in range(6, 33, 2)
            if df["length"].min() <= (1 << s) <= df["length"].max()
        ][::2]
        ax.set_xticks(ticks, [length_label(t) for t in ticks])
        ax.set_title(("canonical " if args.canonical else "") + SERIES[key][0])
        ax.grid(True, which="major", linestyle="--", alpha=0.5)
    for ax in axes.flat[len(keys):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("Input length [nucleotides]")
    for ax, key in zip(axes.flat, keys):
        ax.set_ylabel(ylabel_for_unit(args.unit, noun=SERIES_NOUNS[key]))
    # The panels of the k-mers have one range, and those of the spaced k-mers.
    for ax, key in zip(axes.flat, keys):
        same = [k for k in keys if SERIES_NOUNS[k] == SERIES_NOUNS[key]]
        plotted = df[df["series"].isin(same) & df["callback"].isin(callbacks)]
        # With room for the labels of the caches.
        y_min, y_max = compute_axis_limits(plotted["display_value"], args.scale, headroom=1.1)
        apply_yscale(ax, args.scale)
        ax.set_ylim(args.y_min if args.y_min is not None else y_min,
                    args.y_max if args.y_max is not None else y_max)
        label_caches(ax, labeled[ax])

    # The CPUs by color and the compilers by line style, in black, and the two callbacks if there
    # are both, in one legend above the panels.
    cpus = list(dict.fromkeys(infer_platform(p) for p in platforms))
    compilers = [c for c in [*COMPILER_ORDER, "Other"]
                 if any(infer_compiler(p) == c for p in platforms)]
    legend = legend_by_cpu_and_compiler(
        [plt.Line2D([], [], color=color_for_platform(c), linewidth=2, marker=".") for c in cpus],
        [names[c] for c in cpus],
        [plt.Line2D([], [], color="black", linewidth=2, linestyle="--" if c == "GCC" else "-")
         for c in compilers],
        compilers,
    )
    if any(labeled.values()):
        # In a column of its own.
        rows = len(legend["labels"]) // legend["ncol"]
        legend["handles"] += [plt.Line2D([], [], color="0.3", marker="X", linestyle="none",
                                         markersize=9, markeredgecolor="white")]
        legend["labels"] += ["cache sizes"]
        legend["handles"] += [mpl.patches.Patch(visible=False)] * (rows - 1)
        legend["labels"] += [""] * (rows - 1)
        legend["ncol"] += 1
    if len(callbacks) > 1:
        # In a column of their own.
        rows = len(legend["labels"]) // legend["ncol"]
        legend["handles"] += [
            plt.Line2D([], [], color="0.3", linewidth=2, marker="."),
            plt.Line2D([], [], color="0.3", linewidth=1, alpha=0.45),
        ]
        legend["labels"] += ["one k-mer at a time", "with SIMD vectors"]
        legend["ncol"] += math.ceil(2 / rows)
    title = suite_title("for_each_scaling", form=args.callback)
    if args.canonical:
        title = f"Canonical {title}"
    title_and_legend(fig, title, **legend, handlelength=3)
    return fig


def main():
    parser = argparse.ArgumentParser(
        description="Plot the for_each scaling over the input length"
    )
    parser.add_argument(
        "--file", action="append", default=[], help="for_each_scaling.csv (repeatable)"
    )
    parser.add_argument(
        "--glob", action="append", default=[], help="Glob pattern of CSVs (repeatable)"
    )
    parser.add_argument(
        "--series", choices=list(SERIES), default=None,
        help="The series to plot across several CSVs (required for several)",
    )
    parser.add_argument(
        "--grid", choices=["all", "checked"], default=None,
        help="With several CSVs: one figure with a panel per series, all four (2x2), or the checked "
             "ones (1x2), see above",
    )
    parser.add_argument(
        "--callback", choices=list(CALLBACKS), default=None,
        help="With --grid: the callback to show (default: both)",
    )
    parser.add_argument(
        "--canonical", action="store_true",
        help="Draw the canonical functions instead of the forward ones, in the checked series "
             "(with --series, kmer_checked or spaced_kmer_checked; with --grid, checked)",
    )
    parser.add_argument(
        "--min-length", type=int, default=1024,
        help="Shortest input length to show (default: 1024); shorter ones show mostly the fixed "
             "cost per call",
    )
    parser.add_argument(
        "--out", default=None, help="Output image file; if omitted, show interactively"
    )
    add_unit_scale_args(parser)
    args = parser.parse_args()

    files = list(args.file)
    for pattern in args.glob:
        files.extend(sorted(glob.glob(pattern)))
    if not files:
        warn("No CSV files given, nothing to plot")
        return
    require_distinct_runs(files)
    across = len(files) > 1
    if across and args.series is None and args.grid is None:
        parser.error("--series or --grid is required for several CSVs")
    if args.callback is not None and args.grid is None:
        parser.error("--callback is for --grid")
    if args.canonical and (args.grid == "all" or "unchecked" in (args.series or "")):
        parser.error("--canonical: the canonical functions are checked only")

    df = pd.concat([load(f, args.canonical) for f in files], ignore_index=True)
    if args.series is not None:
        df = df[df["series"] == args.series]
    shortest = df["length"].min()
    df = df[df["length"] >= args.min_length]
    if df.empty:
        warn(f"Nothing to plot in {files}")
        return
    df["display_value"] = convert_for_display(df["ns_per_op"], args.unit)

    if args.grid is not None:
        keys = [k for k in SERIES if args.grid == "all" or k.endswith("_checked")]
        fig = plot_grid(df, keys, args, files)
        out = apply_unit_scale_suffix(args.out, args.unit, args.scale, args.sink)
        if out:
            fig.savefig(out, dpi=300)
            print(f"Wrote {out}")
        else:
            plt.show()
        return

    fig, axes = plt.subplots(1, len(CALLBACKS), figsize=(14, 5.5), sharey=True)
    platforms = sorted(df["platform"].unique(), key=platform_compiler_sort_key)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for ax, (callback, title) in zip(axes, CALLBACKS.items()):
        part = df[df["callback"] == callback]
        if across:
            lines = [
                (platform, part[part["platform"] == platform], colors[i % len(colors)], "-")
                for i, platform in enumerate(platforms)
            ]
        else:
            lines = [
                (label, part[part["series"] == key], color, style)
                for key, (label, color, style) in SERIES.items()
            ]
        for label, rows, color, style in lines:
            if rows.empty:
                continue
            rows = rows.sort_values("length")
            ax.plot(
                rows["length"], rows["display_value"], marker=".", color=color, linestyle=style,
                linewidth=2, label=f"{label} ({rows['algorithm'].iloc[0]})",
            )

        # The cache sizes of the CPU of a single run.
        if not across:
            for level, size in cache_sizes(files[0]).items():
                ax.axvline(size, color="gray", linestyle=":", linewidth=1.5)
                ax.text(size, 1.0, f" {level}", transform=ax.get_xaxis_transform(),
                        va="top", ha="left", fontsize=11, color="gray")

        ax.set_xscale("log", base=2)
        ticks = [
            1 << s for s in range(6, 33, 2)
            if df["length"].min() <= (1 << s) <= df["length"].max()
        ][::2]
        ax.set_xticks(ticks, [length_label(t) for t in ticks])
        ax.set_xlabel("Input length [nucleotides]")
        ax.set_title(title)
        ax.grid(True, which="major", linestyle="--", alpha=0.5)
        ax.legend(fontsize=9, loc="best")

    apply_yscale(axes[0], args.scale)
    y_min, y_max = compute_axis_limits(df["display_value"], args.scale)
    axes[0].set_ylim(args.y_min if args.y_min is not None else y_min,
                     args.y_max if args.y_max is not None else y_max)
    nouns = {SERIES_NOUNS[key] for key in df["series"].unique()}
    axes[0].set_ylabel(ylabel_for_unit(
        args.unit, noun=nouns.pop() if len(nouns) == 1 else "k-mers and spaced k-mers"
    ))
    canonical = "canonical " if args.canonical else ""
    figure_title(fig, canonical + SERIES[args.series][0] if across else platforms[0])
    if shortest < args.min_length:
        fig.text(
            0.5, 0.01, f"From {length_label(args.min_length)} nucleotides on; for shorter inputs, "
            "the fixed cost per call lowers the throughput.", ha="center", va="bottom", fontsize=11,
            color="gray",
        )
    fig.tight_layout(rect=(0, 0.04, 1, 1))

    out = apply_unit_scale_suffix(args.out, args.unit, args.scale, args.sink)
    if out:
        fig.savefig(out, dpi=300)
        print(f"Wrote {out}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
