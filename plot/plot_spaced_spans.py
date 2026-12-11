#!/usr/bin/env python3
"""
Spaced k-mer extraction over the span of the mask: one line per variant and compiler, one panel per
CPU.

Reads the span sweep suites, spaced_kmer_extract_<input>_<check>_spans.csv, with one mask per span
from 1 to 128, see spaced_mask_for_span() (benchmarks/spaced_masks.hpp), at the layout of the
FIXED_POINT of plot_common.py (LSB). Light vertical lines mark where the number of pieces of a mask
grows, see SpacedKmerMask (include/fisk/core/types.hpp): from one piece up to span 32 to five pieces
up to span 128. One CSV gives a single panel, several give a grid of the CPUs, each with its own
y-range, with solid lines for Clang and dashed ones for GCC.

The panel label is the CPU of each CSV, e.g. "AMD EPYC 9684X" for
results/AMD_EPYC_9684X/Clang_17/sum/, see platform_from_csv_path() in plot_common.py; that of a
single CSV has the compiler as well.

With --across-cpus, all CSVs go into one panel instead, with one line per CPU and compiler (colored
by CPU, solid for Clang and dashed for GCC), of the variant that for_each_spaced_kmer() runs there,
see for_each_algorithm() in plot_common.py. The line of the choice is its variant with one k-mer per
call, see variant_for(); a run without a recorded choice stops the script. With --bars, a panel
above it has the bars of the same variant in another suite of each run, such as all masks of W22L31
at once, per position; with --one-at-a-time, a black line through each bar marks the throughput of
one pass per mask of a one-mask suite, per position.

Usage example:
  python plot/plot_spaced_spans.py \
      --file results/AMD_EPYC_9684X/Clang_17/sum/spaced_kmer_extract_packed_checked_spans.csv \
      --file results/AMD_Ryzen_7_Pro_4750U/GCC_14/sum/spaced_kmer_extract_packed_checked_spans.csv \
      --out results/Summaries/spaced_kmer_extract_packed_checked_spans_per_cpu.png

  python plot/plot_spaced_spans.py --across-cpus \
      --file results/AMD_EPYC_9655/Clang_21/barrier/spaced_kmer_extract_ascii_checked_spans.csv \
      --file results/Apple_M5/Apple_Clang_21/barrier/spaced_kmer_extract_ascii_checked_spans.csv \
      --sink barrier --out spans_across_cpus.png

If --out is omitted, shows interactively.
"""

import argparse
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.legend_handler
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Such a cheat to import stuff in python...
# See https://stackoverflow.com/a/22956038
sys.path.insert(0, '.')
import plot_common
from plot_common import *

mpl.rcParams["hatch.linewidth"] = 0.7


# The largest span with one to four pieces: a span of up to 32 is one piece; a longer one has
# leading pieces of 28 positions and a tail of up to 29, see SpacedKmerMask.
PIECE_BOUNDARIES = [32, 57, 85, 113]

# The ticks of the span: multiples of the 32 positions of one word of two-bit codes, up to the
# largest span of the benchmarks.
SPAN_TICKS = range(32, 129, 32)

SIMD_ARCHS = ["scalar", "sse2", "avx2", "avx512", "neon"]

# The line styles of the compilers, for the variants and for the SIMD PEXT ones.
LINESTYLES = {"Clang": ("solid", "dotted"), "GCC": ("dashed", "dashdot")}


def line_style(name, compiler=None):
    """
    The color and line style of a variant, with the style of the compiler, if given.
    BENCHMARK_COLORS gives the butterfly variants of all archs one color, as the bar plots name
    the arch on the x-axis; here, they have that of their arch, see ARCH_COLORS. The SIMD PEXT
    variants have a line style of their own.
    """
    styles = LINESTYLES[compiler] if compiler else ("solid", "dashed")
    if name.endswith("_scalar_butterfly"):
        return ARCH_COLORS["scalar"], styles[0]
    for arch in SIMD_ARCHS:
        for form in CALLBACK_FORMS:
            if name.endswith(f"_simd_butterfly_{arch}_{form}"):
                return BENCHMARK_COLORS[f"chunked_simd_{arch}_{form}"], styles[0]
    pext = any(name.endswith(f"_simd_pext_{form}") for form in CALLBACK_FORMS)
    return BENCHMARK_COLORS.get(name, "black"), styles[pext]


def load_table(csv_path, mode, variants, unit):
    """Load one CSV, at the fixed point (LSB) and with the variants of `mode` or the given
    `variants`, see select_variants(), and return (suite, rows with an integer "span" and the
    "display_value" in the display unit)."""
    df = at_fixed_point(read_results_csv(csv_path), keep=("span",))
    suites = df["suite"].unique()
    if len(suites) != 1:
        raise ValueError(f"Expected exactly one suite in {csv_path}, found {list(suites)}")
    df = select_variants(df, mode, variants)
    df = parse_case_fields(df)
    df["span"] = df["span"].astype(int)
    df["display_value"] = convert_for_display(df["ns_per_op"], unit)
    return suites[0], df


def default_variant(path, suite, present):
    """The variant of `suite` that for_each_spaced_kmer() runs in the run of the table `path`, with
    one k-mer per call, of the variants `present`."""
    algorithm = for_each_algorithm(path, suite)
    if algorithm is None:
        raise SystemExit(f"No for_each choice for {suite} of {platform_from_csv_path(path)}")
    return variant_for(algorithm, "scalars", present)


def bar_values(entries, suite, unit, passes=False):
    """
    The value of the default algorithm, see default_variant(), in the table of `suite` next to each
    span sweep of `entries`, in the display `unit`: its mean time over the cases at the fixed point,
    such as all masks of W22L31 at once, per position; or with `passes`, of a one-mask suite, the
    sum of the times of the masks of W22L31, the time per position of one pass per mask, which
    stops unless the suite has as many masks as W22L31; by (CPU, compiler), the parts of the label
    of the run, see platform_from_csv_path().
    """
    values = {}
    for path, label in entries:
        table = str(Path(path).parent / f"{suite}.csv")
        df = at_fixed_point(read_results_csv(table))
        rows = df[df["benchmark"] == default_variant(table, suite, set(df["benchmark"]))]
        if passes:
            masks = masks_per_position([table], FIXED_POINT["mask_set"])
            if len(rows) != masks:
                raise SystemExit(f"{table}: {len(rows)} masks, expected the {masks} of W22L31")
        ns = np.array([rows["ns_per_op"].sum() if passes else rows["ns_per_op"].mean()])
        cpu, _, compiler = label.rpartition(", ")
        values[cpu, infer_compiler(compiler)] = convert_for_display(ns, unit)[0]
    return values


def suite_detail(suite, paths):
    """What the title of `suite` adds to that of its kind, see suite_title(), such as "9 masks per
    position", capitalized."""
    detail = suite_title(suite, paths).removeprefix(SUITE_TITLES[suite]).removeprefix(", ")
    return detail[:1].upper() + detail[1:]


def draw_bars(ax, entries, args):
    """The bars of the default algorithm of each run in the suite of --bars, see bar_values(), in
    the color of the CPU, with the CPUs and compilers of `entries`, titled by --bars-title, or by the
    suite; with --one-at-a-time, a black line through each bar at the throughput of one pass per
    mask, see bar_values()."""
    paths = [path for path, _ in entries]
    values = bar_values(entries, args.bars, args.unit)
    cpus = list(dict.fromkeys(label.rpartition(", ")[0] for _, label in entries))
    compilers = [c for c in COMPILER_ORDER if any(infer_compiler(l) == c for _, l in entries)]
    draw_cpu_bars(
        ax, cpus, compilers, lambda cpu, c: [values[cpu, c]] if (cpu, c) in values else None
    )
    lines = {}
    if args.one_at_a_time:
        lines = bar_values(entries, args.one_at_a_time, args.unit, passes=True)
        # At the places of the bars of draw_cpu_bars(), a bit wider than the bars.
        width = 0.8 / len(compilers)
        for i, cpu in enumerate(cpus):
            runs = [c for c in compilers if (cpu, c) in values]
            for j, c in enumerate(runs):
                x = i + (j - (len(runs) - 1) / 2) * width
                ax.hlines(lines[cpu, c], x - 0.6 * width, x + 0.6 * width, color="black",
                          linewidth=1.6, zorder=4)
    ax.set_ylabel(ylabel_for_unit(args.unit, args.bars))
    y_min, y_max = compute_axis_limits(
        np.array([*values.values(), *lines.values()]), args.scale
    )
    apply_yscale(ax, args.scale)
    ax.set_ylim(y_min, y_max)
    ax.grid(True, axis="y", which="major", linestyle="--", alpha=0.5, zorder=0)
    ax.set_title(args.bars_title or suite_detail(args.bars, paths))
    if args.one_at_a_time:
        # The bars in gray, as the CPUs have the colors, and the line.
        masks = masks_per_position(paths, FIXED_POINT["mask_set"])
        ax.legend(handles=[
            mpl.patches.Patch(facecolor=COMPILER_GRAY, label=f"{masks} masks all at once"),
            plt.Line2D([], [], color="black", linewidth=1.6,
                       label=f"{masks} masks one at a time"),
        ], loc="upper right", frameon=False, **COLUMN_LEGEND)


def plot_across_cpus(entries, loaded, suite, args):
    """One panel with one line per CPU and compiler, see the --across-cpus help, below that of the
    bars of --bars, if given, in a figure for one column of a page."""
    plot_common.PRINT_WIDTH = COLUMN_PRINT_WIDTH
    if args.bars:
        fig, (bars, ax) = plt.subplots(
            2, 1, figsize=(COLUMN_FIGURE_WIDTH, 7.4), height_ratios=(3.2, 4.2),
            layout="constrained",
        )
        draw_bars(bars, entries, args)
        ax.set_title(suite_detail(suite, [path for path, _ in entries]))
    else:
        fig, ax = plt.subplots(figsize=(COLUMN_FIGURE_WIDTH, 4.2), layout="constrained")
    for boundary in PIECE_BOUNDARIES:
        ax.axvline(boundary + 0.5, color="0.8", linewidth=1, zorder=0)
    values, legend = [], []
    names = platform_names(infer_platform(label) for _, label in entries)
    for (path, label), (_, _, df) in zip(entries, loaded):
        choice = default_variant(path, suite, set(df["benchmark"]))
        g = df[df["benchmark"] == choice].sort_values("span")
        platform, compiler = infer_platform(label), infer_compiler(label)
        line, = ax.plot(
            g["span"], g["display_value"], color=color_for_platform(platform),
            linestyle="dashed" if compiler == "GCC" else "solid", linewidth=1.8,
            label=f"{names[platform]} / {compiler}",
        )
        legend.append((platform, compiler, line, line.get_label()))
        values.extend(g["display_value"])
    y_min, y_max = compute_axis_limits(np.array(values), args.scale)
    ax.set_xlabel("Span of the mask")
    ax.set_ylabel(ylabel_for_unit(args.unit, suite))
    ax.set_xlim(1, max(df["span"].max() for _, _, df in loaded))
    ax.set_xticks(SPAN_TICKS)
    apply_yscale(ax, args.scale)
    ax.set_ylim(args.y_min if args.y_min is not None else y_min,
                args.y_max if args.y_max is not None else y_max)
    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    title = args.title or f"{suite_title(suite)}: default algorithm"
    title = f"({args.panel}) {title}" if args.panel else title
    # The CPUs by color, and the compilers by line style, in black, as the CPUs have the colors.
    cpus = list(dict.fromkeys(entry[0] for entry in legend))
    compilers = [c for c in COMPILER_ORDER if any(entry[1] == c for entry in legend)]
    handles = [plt.Line2D([], [], color=color_for_platform(c), linewidth=1.8) for c in cpus]
    if args.bars:
        # With bars, the CPUs by the color of their bars as well, as the compilers below.
        handles = [(mpl.patches.Patch(facecolor=line.get_color(), linewidth=0), line)
                   for line in handles]
    compiler_handles = []
    for c in compilers:
        line = plt.Line2D([], [], color="black", linewidth=1.8,
                          linestyle="dashed" if c == "GCC" else "solid")
        # With bars, the compilers by the hatch of their bars as well, in gray.
        compiler_handles.append(line if not args.bars else (
            mpl.patches.Patch(facecolor=COMPILER_GRAY, hatch=hatch_for_compiler(c),
                              edgecolor="white", linewidth=0), line
        ))
    cpu_legend = legend_by_cpu_and_compiler(handles, [names[c] for c in cpus], compiler_handles,
                                            compilers)
    title_and_legend(fig, title, **cpu_legend, **{**COLUMN_LEGEND, "handlelength": 2.4},
                     handler_map={tuple: mpl.legend_handler.HandlerTuple(ndivide=None, pad=0.3)})
    if args.bars:
        # Half a line of the title more space between the panels, as else the lower title sits close
        # to the tick labels of the bars; hspace is a share of the height of the figure.
        engine = fig.get_layout_engine()
        engine.set(hspace=engine.get()["hspace"]
                   + 0.5 * ax.title.get_fontsize() / 72 / fig.get_figheight())
        fit_bar_labels(fig)
        fit_ylabels(fig)
    return fig


def main():
    ap = argparse.ArgumentParser(
        description="Spaced k-mer extraction over the span, one panel per CPU."
    )
    ap.add_argument(
        "--file", action="append", default=[],
        help="Span sweep CSV of one CPU/compiler (repeatable).",
    )
    ap.add_argument(
        "--out", default=None,
        help="Output image path (if omitted, show interactively).",
    )
    ap.add_argument(
        "--title", default=None,
        help="Figure title override (default: the title of the suite, see suite_title()).",
    )
    ap.add_argument(
        "--across-cpus", action="store_true",
        help="One panel with one line per CPU and compiler, instead of one panel per CPU.",
    )
    ap.add_argument(
        "--bars", default=None, metavar="SUITE",
        help="With --across-cpus: a panel above the lines, with the bars of the default algorithm "
             "of each run in the table of SUITE next to its span sweep, such as "
             "spaced_kmer_extract_ascii_checked_multi, at the fixed point.",
    )
    ap.add_argument(
        "--one-at-a-time", default=None, metavar="SUITE",
        help="With --bars: a black line through each bar at the throughput of one pass per mask "
             "of W22L31, with the default algorithm of each run in the table of SUITE, a one-mask "
             "suite such as spaced_kmer_extract_ascii_checked_single: 1 / the sum of the times of "
             "its masks, per position.",
    )
    ap.add_argument(
        "--bars-title", default=None,
        help="Title of the panel of --bars (default: that of the suite)",
    )
    ap.add_argument(
        "--panel", default=None,
        help="With --across-cpus: the letter of the plot as a panel of a figure, such as a, before "
             "the title.",
    )
    add_mode_arg(ap)
    add_variants_arg(ap)
    add_unit_scale_args(ap)
    args = ap.parse_args()
    if not args.file:
        raise SystemExit("No input files. Provide --file ...")
    require_distinct_runs(args.file)
    if args.variants and args.across_cpus:
        ap.error("--across-cpus has the variants of for_each_spaced_kmer(), without --variants")
    if (args.panel or args.bars) and not args.across_cpus:
        ap.error("--panel and --bars are for --across-cpus")
    if args.one_at_a_time and not args.bars:
        ap.error("--one-at-a-time is for --bars")
    form = variants_form(args.variants)

    entries = [(p, platform_from_csv_path(p)) for p in args.file]
    entries.sort(key=lambda e: platform_compiler_sort_key(e[1]))
    loaded = [
        (label, *load_table(path, args.mode, args.variants, args.unit)) for path, label in entries
    ]
    suites = {suite for _, suite, _ in loaded}
    if len(suites) != 1:
        raise ValueError(f"All input files must be from the same suite, found {sorted(suites)}")
    suite = suites.pop()
    if args.across_cpus:
        fig = plot_across_cpus(entries, loaded, suite, args)
        out = apply_unit_scale_suffix(args.out, args.unit, args.scale, args.sink)
        if out:
            fig.savefig(out, dpi=300)
            print(f"Wrote {out}")
        else:
            plt.show()
        return

    check_variants(
        args.variants, {label: set(df["benchmark"]) for label, _, df in loaded},
        benchmark_label,
    )

    # The runs of a CPU share its panel, as (compiler, rows), by the label of the panel. A single
    # run has its compiler in that label, and no line style for it.
    panels = {}
    for label, _, df in loaded:
        cpu, _, compiler = label.rpartition(", ")
        compiler = infer_compiler(compiler)
        if len(loaded) == 1:
            panels[label.replace("_", " ")] = [(None, df)]
        elif compiler in LINESTYLES:
            panels.setdefault(cpu, []).append((compiler, df))
        else:
            raise SystemExit(f"No line style for the compiler of {label}, see LINESTYLES")

    n = len(panels)
    ncols = 1 if n == 1 else 2
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(8 * ncols, 5 * nrows), squeeze=False, layout="constrained",
    )

    # The variants in the order of --variants or BENCHMARK_ORDER, then any others in their order of
    # appearance.
    present = list(dict.fromkeys(b for _, _, df in loaded for b in df["benchmark"]))
    order = args.variants or BENCHMARK_ORDER
    names = [b for b in order if b in present] + [b for b in present if b not in order]
    for idx, (label, runs) in enumerate(panels.items()):
        ax = axes[idx // ncols][idx % ncols]
        for boundary in PIECE_BOUNDARIES:
            ax.axvline(boundary + 0.5, color="0.8", linewidth=1, zorder=0)
        for name in names:
            for compiler, df in runs:
                g = df[df["benchmark"] == name].sort_values("span")
                if g.empty:
                    continue
                color, linestyle = line_style(name, compiler)
                ax.plot(
                    g["span"], g["display_value"], color=color, linestyle=linestyle, linewidth=1.5,
                )
        ax.set_title(label)
        ax.set_ylabel(ylabel_for_unit(args.unit, suite))
        ax.set_xlim(1, max(df["span"].max() for _, df in runs))
        ax.set_xticks(SPAN_TICKS)
        apply_yscale(ax, args.scale)
        y_min, y_max = compute_axis_limits(
            np.concatenate([df["display_value"].values for _, df in runs]), args.scale
        )
        ax.set_ylim(args.y_min if args.y_min is not None else y_min,
                    args.y_max if args.y_max is not None else y_max)
        ax.grid(True, which="both", linestyle="--", alpha=0.5)
    for idx in range(n, nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)
    # The x-axis, which all panels share, is labeled under the lowest panel of each column.
    for column in axes.T:
        [ax for ax in column if ax.get_visible()][-1].set_xlabel("Span of the mask")

    # One legend for all panels, as they share their variants and colors: the variants, then the
    # compilers.
    shown = [c for c in LINESTYLES if any(c == r[0] for runs in panels.values() for r in runs)]
    handles, labels = [], []
    for name, text in legend_entries(names):
        # The variants in the line style of Clang where the panels have several compilers, but the
        # SIMD PEXT ones in theirs.
        color, linestyle = line_style(name, "Clang" if shown else None)
        handles.append(plt.Line2D([], [], color=color, linestyle=linestyle, linewidth=1.5))
        labels.append(text)
    compiler_handles = [
        plt.Line2D([], [], color="black", linestyle=LINESTYLES[c][0], linewidth=1.5) for c in shown
    ]
    title_and_legend(
        fig, args.title or suite_title(suite, form=form),
        **legend_with_compilers(handles, labels, compiler_handles, shown, 2 * ncols),
        handlelength=3,
    )

    out = apply_unit_scale_suffix(args.out, args.unit, args.scale, args.sink)
    if out:
        fig.savefig(out, dpi=300)
        print(f"Wrote {out}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
