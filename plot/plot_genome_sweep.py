#!/usr/bin/env python3
"""Plot the genome sweep across CPUs and compilers: the throughput of for_each_kmer() and
for_each_spaced_kmer() with one k-mer per call, on a whole genome. One panel per extraction and
input (k-mers and spaced k-mers, from ASCII and from packed input), with the CPUs on the x-axis,
colored by CPU, as in plot_human_genome.py, and a bar per compiler (hatched for GCC).

Reads the genome_sweep.csv of each CPU and compiler, in its sink folder. Compilers are told apart by
family only (Clang, GCC), so that versions such as GCC 14 and 15 share a bar position. With --csv,
also writes the plotted rows as one table.

Usage example:
  python plot/plot_genome_sweep.py \\
      --file results/AMD_EPYC_9655/Clang_21/barrier/genome_sweep.csv \\
      --file results/AMD_EPYC_9655/GCC_15/barrier/genome_sweep.csv \\
      --sink barrier --out genome_sweep_per_cpu.png

If neither --out nor --csv is given, shows interactively.
"""

import argparse
import glob
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, '.')
import plot_common
from plot_common import (
    COMPILER_GRAY,
    platform_names,
    COMPILER_ORDER,
    PLATFORM_ORDER,
    add_unit_scale_args,
    apply_unit_scale_suffix,
    apply_yscale,
    color_for_platform,
    compute_axis_limits,
    convert_for_display,
    fit_bar_labels,
    hatch_for_compiler,
    infer_compiler,
    infer_platform,
    label_bar,
    parse_case_fields,
    platform_from_csv_path,
    read_results_csv,
    require_distinct_runs,
    suite_title,
    title_and_legend,
    warn,
    ylabel_for_unit,
)

mpl.rcParams["hatch.linewidth"] = 0.7

# The panels, as (kind, input) of the case, with their titles.
PANELS = {
    ("kmers", "ascii")         : "k-mers from ASCII",
    ("kmers", "packed")        : "k-mers from packed input",
    ("spaced_kmers", "ascii")  : "Spaced k-mers from ASCII",
    ("spaced_kmers", "packed") : "Spaced k-mers from packed input",
}

# The rows of for_each_kmer() and for_each_spaced_kmer() with one k-mer per call, of each kind.
FOR_EACH = {
    "kmers"        : "for_each_kmer_scalars",
    "spaced_kmers" : "for_each_spaced_kmer_scalars",
}


def load(csv_path: str) -> pd.DataFrame:
    """The row of FOR_EACH for each panel of one CSV, with the algorithm that it runs (the estimate
    of the case), and the CPU and compiler."""
    df = parse_case_fields(read_results_csv(csv_path))
    cpu, _, compiler = platform_from_csv_path(csv_path).rpartition(", ")
    rows = []
    for (kind, inp) in PANELS:
        part = df[(df["kind"] == kind) & (df["input"] == inp)
                  & (df["benchmark"] == FOR_EACH[kind])]
        if len(part) != 1:
            raise SystemExit(
                f"{csv_path}: expected one {FOR_EACH[kind]} row of {kind} from {inp}, "
                f"got {len(part)}"
            )
        row = part.iloc[0]
        rows.append({"cpu": cpu, "compiler": compiler, "sink": row["sink"], "input": inp,
                     "kind": kind, "benchmark": row["benchmark"], "estimate": row["estimate"],
                     "ns_per_op": row["ns_per_op"]})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Plot the genome sweep across CPUs and compilers"
    )
    parser.add_argument(
        "--file", action="append", default=[], help="genome_sweep.csv (repeatable)"
    )
    parser.add_argument(
        "--glob", action="append", default=[], help="Glob pattern of CSVs (repeatable)"
    )
    parser.add_argument(
        "--input", choices=["ascii", "packed"], default=None,
        help="Only the panels of this input (default: both)",
    )
    parser.add_argument(
        "--arrange", choices=["grid", "row", "column"], default="grid",
        help="The panels in a grid of one row per extraction (default), in a row, or in a column",
    )
    parser.add_argument(
        "--title", default=None, help="Figure title (default: that of the suite, see suite_title())"
    )
    parser.add_argument(
        "--print-width", type=float, default=None,
        help="Width of the printed figure in cm, for the size of the labels (default: a page)",
    )
    parser.add_argument(
        "--csv", default=None, help="Output CSV file of the plotted rows (optional)"
    )
    parser.add_argument(
        "--out", default=None, help="Output image file; if omitted, shows interactively, unless "
        "--csv is given"
    )
    add_unit_scale_args(parser)
    args = parser.parse_args()

    if args.print_width is not None:
        plot_common.PRINT_WIDTH = args.print_width / 2.54
    files = list(args.file)
    for pattern in args.glob:
        files.extend(sorted(glob.glob(pattern)))
    if not files:
        warn("No CSV files given, nothing to plot")
        return
    require_distinct_runs(files)

    df = pd.concat([load(f) for f in files], ignore_index=True)
    if args.csv:
        df.to_csv(args.csv, index=False)
        print(f"Wrote {args.csv}")
        if args.out is None:
            return
    df["family"] = df["compiler"].map(infer_compiler)

    # The CPUs and compilers in the order of all other plots across CPUs, see plot_common.py.
    def order(names, known):
        return sorted(names, key=lambda n: (known.index(n) if n in known else len(known), n))
    cpus = sorted(df["cpu"].unique(), key=lambda c: (
        PLATFORM_ORDER.index(infer_platform(c)) if infer_platform(c) in PLATFORM_ORDER
        else len(PLATFORM_ORDER), c))
    families = order(df["family"].unique(), COMPILER_ORDER)

    panels = {key: title for key, title in PANELS.items()
              if args.input in (None, key[1])}
    nrows, ncols = {"grid": (2, len(panels) // 2), "row": (1, len(panels)),
                    "column": (len(panels), 1)}[args.arrange]
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(max(6.5, 1.6 * len(cpus)) * ncols, 4.5 * nrows), squeeze=False,
        layout="constrained",
    )
    names = platform_names(infer_platform(c) for c in cpus)
    width = 0.8 / len(families)
    values = convert_for_display(df["ns_per_op"], args.unit)
    for ax, ((kind, inp), title) in zip(axes.flat, panels.items()):
        part = df[(df["kind"] == kind) & (df["input"] == inp)]
        for i, cpu in enumerate(cpus):
            # The bars of the compilers that the CPU has, centered on its tick.
            present = [f for f in families if f in set(part.loc[part["cpu"] == cpu, "family"])]
            for j, family in enumerate(present):
                rows = part[(part["cpu"] == cpu) & (part["family"] == family)]
                x = i + width * (j - (len(present) - 1) / 2)
                ax.bar(
                    x, values[rows.index[0]], width=width,
                    color=color_for_platform(infer_platform(cpu)),
                    hatch=hatch_for_compiler(family), edgecolor="white", linewidth=0, zorder=3,
                )
                value = values[rows.index[0]]
                label_bar(ax, x, value, value, width)
        ax.set_xticks(range(len(cpus)), [
            names[infer_platform(c)] if infer_platform(c) != "Other" else c for c in cpus
        ])
        ax.set_xlim(-0.6, len(cpus) - 0.4)
        ax.set_title(title)
        ax.grid(True, axis="y", which="major", linestyle="--", alpha=0.5, zorder=0)
        apply_yscale(ax, args.scale)
        # The rows, of the k-mers and of the spaced k-mers, have one range each.
        y_min, y_max = compute_axis_limits(values[df["kind"] == kind], args.scale)
        ax.set_ylim(args.y_min if args.y_min is not None else y_min,
                    args.y_max if args.y_max is not None else y_max)
        if ax in axes[:, 0] or args.arrange == "row":
            noun = {"kmers": "k-mers", "spaced_kmers": "spaced k-mers"}[kind]
            ax.set_ylabel(ylabel_for_unit(args.unit, noun=noun))
    handles = [
        mpl.patches.Patch(facecolor=COMPILER_GRAY, hatch=hatch_for_compiler(f), edgecolor="white",
                          linewidth=0, label=f) for f in families
    ]
    labels = [h.get_label() for h in handles]
    title_and_legend(fig, args.title or suite_title("genome_sweep"), handles, labels, len(handles))
    fit_bar_labels(
        fig, [list(row) for row in axes] if args.arrange == "grid" else None, args.y_max
    )

    out = apply_unit_scale_suffix(args.out, args.unit, args.scale, args.sink)
    if out:
        fig.savefig(out, dpi=300)
        print(f"Wrote {out}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
