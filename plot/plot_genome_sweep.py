#!/usr/bin/env python3
"""Plot the genome sweep across CPUs and compilers: the throughput of for_each_kmer() and
for_each_spaced_kmer() on a whole genome. One row of panels per extraction (k-mers and spaced
k-mers), and one column per input and callback form (by default from ASCII and from packed input,
with one k-mer per call), with the CPUs on the x-axis, colored by CPU, as in plot_human_genome.py,
and a bar per compiler (hatched for GCC).

Reads the genome_sweep.csv of each CPU and compiler, in its sink folder. Compilers are told apart by
family only (Clang, GCC), so that versions such as GCC 14 and 15 share a bar position. With --csv,
also writes the rows of the panels as one table.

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
    COLUMN_FIGURE_WIDTH,
    COLUMN_PRINT_WIDTH,
    COMPILER_GRAY,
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
    platform_names,
    platform_from_csv_path,
    read_results_csv,
    require_distinct_runs,
    suite_title,
    title_and_legend,
    warn,
    ylabel_for_unit,
)

mpl.rcParams["hatch.linewidth"] = 0.7

# The kinds of extraction, which are the rows of the grid, and the inputs, with their titles.
KINDS = {"kmers": "k-mers", "spaced_kmers": "Spaced k-mers"}
INPUTS = {"ascii": "from ASCII", "packed": "from packed input"}
COLUMN_INPUTS = {"ascii": "ASCII", "packed": "Packed"}

# The callback forms, by their suffix in the names of the rows of for_each_kmer() and
# for_each_spaced_kmer(), with their titles.
FORMS = {"scalars": "one k-mer per call", "vectors": "SIMD vectors"}

# The columns of the grid by default, as (input, form).
COLUMNS = [("ascii", "scalars"), ("packed", "scalars")]


def for_each_name(kind, form):
    """The row of for_each_kmer() or for_each_spaced_kmer() of a kind and callback form."""
    return f"for_each_{kind.removesuffix('s')}_{form}"


def load(csv_path: str) -> pd.DataFrame:
    """The row of for_each_kmer() and for_each_spaced_kmer() for each kind, input and callback
    form of one CSV, with the algorithm that it runs (the estimate of the case), and the CPU and
    compiler."""
    df = parse_case_fields(read_results_csv(csv_path))
    cpu, _, compiler = platform_from_csv_path(csv_path).rpartition(", ")
    rows = []
    for kind in KINDS:
        for inp in INPUTS:
            for form in FORMS:
                name = for_each_name(kind, form)
                part = df[(df["kind"] == kind) & (df["input"] == inp) & (df["benchmark"] == name)]
                if len(part) != 1:
                    raise SystemExit(
                        f"{csv_path}: expected one {name} row of {kind} from {inp}, "
                        f"got {len(part)}"
                    )
                row = part.iloc[0]
                rows.append({"cpu": cpu, "compiler": compiler, "sink": row["sink"], "input": inp,
                             "kind": kind, "form": form, "benchmark": row["benchmark"],
                             "estimate": row["estimate"], "ns_per_op": row["ns_per_op"]})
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
        "--column", action="append", default=[], metavar="INPUT:FORM",
        help="A column of the grid, such as ascii:scalars, ascii:vectors, packed:vectors "
             "(repeatable; default: ascii:scalars and packed:scalars)",
    )
    parser.add_argument(
        "--arrange", choices=["grid", "column"], default="grid",
        help="The panels in a grid of one row per extraction (default), or below each other in a "
             "figure for one column of a page, for one --column only",
    )
    parser.add_argument(
        "--title", default=None, help="Figure title (default: that of the suite, see suite_title())"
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

    if args.arrange == "column":
        plot_common.PRINT_WIDTH = COLUMN_PRINT_WIDTH
    files = list(args.file)
    for pattern in args.glob:
        files.extend(sorted(glob.glob(pattern)))
    if not files:
        warn("No CSV files given, nothing to plot")
        return
    require_distinct_runs(files)

    columns = [tuple(c.split(":")) for c in args.column] or COLUMNS
    if any(len(c) != 2 or c[0] not in INPUTS or c[1] not in FORMS for c in columns):
        parser.error(f"--column: INPUT:FORM of {list(INPUTS)} and {list(FORMS)}")
    if args.arrange == "column" and len(columns) != 1:
        parser.error("--arrange column is for one --column")

    df = pd.concat([load(f) for f in files], ignore_index=True)
    # The rows of the panels.
    df = df[[(i, f) in columns for i, f in zip(df["input"], df["form"])]].reset_index(drop=True)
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

    # The forms are named where the figure has more than one.
    several = len({form for _, form in columns}) > 1
    # With several forms, the columns are titled once, by their input and form, and the rows by
    # their extraction, on the left.
    panels = {
        (kind, inp, form): (
            (f"{COLUMN_INPUTS[inp]}, {FORMS[form]}" if kind == next(iter(KINDS)) else None)
            if several else f"{KINDS[kind]} {INPUTS[inp]}"
        )
        for kind in KINDS for inp, form in columns
    }
    nrows, ncols = (len(panels), 1) if args.arrange == "column" else (len(KINDS), len(columns))
    panel_width = (
        COLUMN_FIGURE_WIDTH if args.arrange == "column"
        else max(5 if ncols > 2 else 6.5, 1.25 * len(cpus))
    )
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(panel_width * ncols, 4 * nrows if ncols == 1 else 4.5 * nrows),
        squeeze=False, layout="constrained",
    )
    names = platform_names(infer_platform(c) for c in cpus)
    width = 0.8 / len(families)
    values = convert_for_display(df["ns_per_op"], args.unit)
    if args.arrange == "column":
        # Some space between the title of a panel and the labels of the one above.
        fig.get_layout_engine().set(h_pad=0.15)
    for ax, ((kind, inp, form), title) in zip(axes.flat, panels.items()):
        part = df[(df["kind"] == kind) & (df["input"] == inp) & (df["form"] == form)]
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
                label_bar(ax, x, values[rows.index[0]], width)
        ax.set_xticks(range(len(cpus)), [
            names[infer_platform(c)] if infer_platform(c) != "Other" else c for c in cpus
        ])
        ax.set_xlim(-0.6, len(cpus) - 0.4)
        if title:
            ax.set_title(title)
        if several and ax in axes[:, 0]:
            ax.annotate(
                KINDS[kind], (0, 0.5), xycoords="axes fraction", xytext=(-68, 0),
                textcoords="offset points", rotation=90, ha="right", va="center",
                fontweight="bold", fontsize=mpl.rcParams["axes.labelsize"],
            )
        ax.grid(True, axis="y", which="major", linestyle="--", alpha=0.5, zorder=0)
        apply_yscale(ax, args.scale)
        # The rows, of the k-mers and of the spaced k-mers, have one range each.
        y_min, y_max = compute_axis_limits(values[df["kind"] == kind], args.scale)
        ax.set_ylim(args.y_min if args.y_min is not None else y_min,
                    args.y_max if args.y_max is not None else y_max)
        if ax in axes[:, 0]:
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
