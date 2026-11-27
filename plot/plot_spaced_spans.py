#!/usr/bin/env python3
"""
Spaced k-mer extraction over the span of the mask: one line per variant, one panel per
CPU/compiler.

Reads the span sweep suites, spaced_kmer_extract_<input>_<check>_spans.csv, with one mask per span
from 1 to 128, see spaced_mask_for_span() (benchmarks/spaced_masks.hpp). The spaced suites are
restricted to MSB, see normalize_spaced_layout(). Light vertical lines mark where the number of
pieces of a mask grows, see SpacedKmerMask (include/fisk/core/types.hpp): from one piece up to
span 32 to five pieces up to span 128. One CSV gives a single panel, several give a grid, with one
shared y-range.

The panel label is the CPU and compiler of each CSV, e.g. "AMD EPYC 9684X, Clang 17" for
results/AMD_EPYC_9684X/Clang_17/sum/, see platform_from_csv_path() in plot_common.py.

With --across-cpus, all CSVs go into one panel instead, with one line per CPU and compiler (colored
by CPU, solid for Clang and dashed for GCC): of the variant that for_each_spaced_kmer() runs there
(--pick for_each), which is named in the for_each_scaling.csv next to the CSV, or of the fastest
variant at each span (--pick best). The SIMD variants of the span suites hand out vectors, so the
line of a SIMD choice is that of its `_vectors` form. The suites without a for_each_scaling
counterpart (packed input) fall back to the fastest variant, with a warning.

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

import os
import re

import argparse
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Such a cheat to import stuff in python...
# See https://stackoverflow.com/a/22956038
sys.path.insert(0, '.')
from plot_common import *


# The largest span with one to four pieces: a first piece of up to 32 positions, then leading
# pieces of 28 positions and a tail of up to 29, see SpacedKmerMask.
PIECE_BOUNDARIES = [32, 57, 85, 113]

SIMD_ARCHS = ["scalar", "sse2", "avx2", "avx512", "neon"]


def line_style(name):
    """
    The color and line style of a variant. BENCHMARK_COLORS gives the SIMD butterfly variants of
    all archs one color, as the bar plots name the arch on the x-axis; here, they take the color of
    their arch instead, that of the chunked k-mer variants of BENCHMARK_COLORS. The SIMD PEXT
    variant is dashed, in the color of scalar PEXT.
    """
    for arch in SIMD_ARCHS:
        if name.endswith(f"_simd_butterfly_{arch}_vectors"):
            return BENCHMARK_COLORS[f"chunked_simd_{arch}_vectors"], "solid"
    if name.endswith("_simd_pext_vectors"):
        return BENCHMARK_COLORS.get(name, "black"), "dashed"
    return BENCHMARK_COLORS.get(name, "black"), "solid"


def load_table(csv_path, mode, unit):
    """Load one CSV, restricted to MSB and to the variants of `mode`, and return (suite, rows with
    an integer "span" and the "display_value" in the display unit)."""
    df = normalize_spaced_layout(pd.read_csv(csv_path))
    suites = df["suite"].unique()
    if len(suites) != 1:
        raise ValueError(f"Expected exactly one suite in {csv_path}, found {list(suites)}")
    df = filter_mode(df, mode)
    df = parse_case_fields(df)
    df["span"] = df["span"].astype(int)
    df["display_value"] = convert_for_display(df["ns_per_op"], unit)
    return suites[0], df


def for_each_choice(csv_path, suite, present):
    """
    The variant of the span suite `suite` that for_each_spaced_kmer() runs on the CPU of
    `csv_path`, from the names in the for_each_scaling.csv next to it, such as
    for_each_spaced_kmer_ascii_checked_chunked_scalar_pext; its `_vectors` form if only that is in
    `present`. None if the scaling suite has no such name, or its variant is not in `present`.
    """
    m = re.match(r"spaced_kmer_extract_(\w+?)_(checked|unchecked)_spans$", suite)
    path = os.path.join(os.path.dirname(csv_path), "for_each_scaling.csv")
    if not m or not os.path.isfile(path):
        return None
    prefix = f"for_each_spaced_kmer_{m.group(1)}_{m.group(2)}_"
    names = [b for b in pd.read_csv(path)["benchmark"].unique() if b.startswith(prefix)]
    if not names:
        return None
    choice = names[0].removeprefix(prefix)
    for name in (choice, choice + "_vectors"):
        if name in present:
            return name
    return None


def plot_across_cpus(entries, loaded, suite, args):
    """One panel with one line per CPU and compiler, see the --across-cpus help."""
    fig, ax = plt.subplots(figsize=(11, 6), layout="constrained")
    for boundary in PIECE_BOUNDARIES:
        ax.axvline(boundary + 0.5, color="0.8", linewidth=1, zorder=0)
    values = []
    for (path, label), (_, _, df) in zip(entries, loaded):
        choice = None
        if args.pick == "for_each":
            choice = for_each_choice(path, suite, set(df["benchmark"]))
            if choice is None:
                warn(f"No for_each choice for {suite} of {label}, plotting the fastest variant")
        if choice is not None:
            g = df[df["benchmark"] == choice].sort_values("span")
            what = benchmark_label(choice)
        else:
            # The fastest variant of each span: the minimum time, the maximum throughput.
            g = df.loc[df.groupby("span")["ns_per_op"].idxmin()].sort_values("span")
            what = "fastest at each span"
        platform, compiler = infer_platform(label), infer_compiler(label)
        ax.plot(
            g["span"], g["display_value"], color=color_for_platform(platform),
            linestyle="dashed" if compiler == "GCC" else "solid", linewidth=1.8,
            label=f"{platform} / {compiler}: {what}",
        )
        values.extend(g["display_value"])
    y_min, y_max = compute_axis_limits(np.array(values), args.scale)
    ax.set_xlabel("Span of the mask")
    ax.set_ylabel(ylabel_for_unit(args.unit, suite))
    ax.set_xlim(1, max(df["span"].max() for _, _, df in loaded))
    apply_yscale(ax, args.scale)
    ax.set_ylim(args.y_min if args.y_min is not None else y_min,
                args.y_max if args.y_max is not None else y_max)
    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    fig.legend(loc="outside lower center", ncol=2, fontsize=11)
    pick = "the variant of for_each_spaced_kmer()" if args.pick == "for_each" else \
        "the fastest variant"
    fig.suptitle(args.title or f"{suite}: {pick} per CPU and compiler")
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
        "--title", default=None, help="Figure title override (default: the suite name).",
    )
    ap.add_argument(
        "--across-cpus", action="store_true",
        help="One panel with one line per CPU and compiler, instead of one panel per CSV.",
    )
    ap.add_argument(
        "--pick", choices=["for_each", "best"], default="for_each",
        help="With --across-cpus: the variant that for_each_spaced_kmer() runs on each CPU "
             "(default), or the fastest one at each span.",
    )
    add_mode_arg(ap)
    add_unit_scale_args(ap)
    args = ap.parse_args()
    if not args.file:
        raise SystemExit("No input files. Provide --file ...")

    entries = [(p, platform_from_csv_path(p)) for p in args.file]
    entries.sort(key=lambda e: platform_compiler_sort_key(e[1]))
    loaded = [(label, *load_table(path, args.mode, args.unit)) for path, label in entries]
    suites = {suite for _, suite, _ in loaded}
    if len(suites) != 1:
        raise ValueError(f"All input files must be from the same suite, found {sorted(suites)}")
    suite = suites.pop()
    if args.across_cpus:
        fig = plot_across_cpus(entries, loaded, suite, args)
        out = apply_unit_scale_suffix(args.out, args.unit, args.scale, args.sink)
        if out:
            fig.savefig(out, dpi=300, bbox_inches="tight")
            print(f"Wrote {out}")
        else:
            plt.show()
        return

    # One shared y-range across all panels, so they are directly comparable.
    all_values = np.concatenate([df["display_value"].values for _, _, df in loaded])
    y_min, y_max = compute_axis_limits(all_values, args.scale)
    if args.y_min is not None:
        y_min = args.y_min
    if args.y_max is not None:
        y_max = args.y_max

    n = len(loaded)
    ncols = 1 if n == 1 else 2
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(8 * ncols, 5 * nrows), squeeze=False, layout="constrained",
    )

    # The variants in the order of BENCHMARK_ORDER, then any others in their order of appearance.
    present = list(dict.fromkeys(b for _, _, df in loaded for b in df["benchmark"]))
    names = [b for b in BENCHMARK_ORDER if b in present] + [
        b for b in present if b not in BENCHMARK_ORDER
    ]
    for idx, (label, _, df) in enumerate(loaded):
        ax = axes[idx // ncols][idx % ncols]
        for boundary in PIECE_BOUNDARIES:
            ax.axvline(boundary + 0.5, color="0.8", linewidth=1, zorder=0)
        for name in names:
            g = df[df["benchmark"] == name].sort_values("span")
            if g.empty:
                continue
            color, linestyle = line_style(name)
            ax.plot(
                g["span"], g["display_value"],
                label=label_for_mode(name, args.mode),
                color=color, linestyle=linestyle, linewidth=1.5,
            )
        ax.set_title(label.replace("_", " "))
        ax.set_xlabel("Span of the mask")
        ax.set_ylabel(ylabel_for_unit(args.unit, suite))
        ax.set_xlim(1, df["span"].max())
        apply_yscale(ax, args.scale)
        ax.set_ylim(y_min, y_max)
        ax.grid(True, which="both", linestyle="--", alpha=0.5)
    for idx in range(n, nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    # One legend for all panels, as they share their variants and colors.
    handles = {}
    for row in axes:
        for ax in row:
            for h, l in zip(*ax.get_legend_handles_labels()):
                handles.setdefault(l, h)
    fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncol=2 * ncols)
    fig.suptitle(args.title or suite)

    out = apply_unit_scale_suffix(args.out, args.unit, args.scale, args.sink)
    if out:
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"Wrote {out}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
