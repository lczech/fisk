#!/usr/bin/env python3
"""Plot the throughput of for_each_kmer() and for_each_spaced_kmer() across CPUs and compilers,
checked, at k = 31 and with one mask at a time of W22L31. One row of panels per extraction (k-mers
and spaced k-mers), and one column per input and callback form (by default from ASCII and from
packed input, each with one k-mer per call and with SIMD vectors), with the CPUs on the x-axis,
colored by CPU, as in plot_human_genome.py, and a bar per compiler (hatched for GCC).

Reads, in the sink folder of each CPU and compiler, either the suites of the wrappers on the random
input of the suites, for_each_kmer.csv and for_each_spaced_kmer_single.csv (M-fe), with the mean
over the masks for one mask at a time, as the other figures of one mask at a time; or those of the
canonical functions, for_each_kmer_canonical.csv and for_each_spaced_kmer_canonical.csv, of
for_each_kmer_canonical() and for_each_spaced_kmer_canonical(), with --forward next to the forward
ones of the same folder, lighter (S-rc); or the genome sweep, genome_sweep.csv (S-ge), with the
first mask. Their rows of all masks at once are not drawn.
Compilers are told apart by family only (Clang, GCC), so that versions such as GCC 14 and 15 share a
bar position. With --csv, also writes the rows of the panels as one table.

Usage example:
  python plot/figures/plot_genome_sweep.py \\
      --file results/AMD_EPYC_9655/Clang_21/barrier/for_each_kmer.csv \\
      --file results/AMD_EPYC_9655/Clang_21/barrier/for_each_spaced_kmer_single.csv \\
      --file results/AMD_EPYC_9655/GCC_15/barrier/for_each_kmer.csv \\
      --file results/AMD_EPYC_9655/GCC_15/barrier/for_each_spaced_kmer_single.csv \\
      --sink barrier --out for_each_per_cpu.png

  python plot/figures/plot_genome_sweep.py \\
      --file results/AMD_EPYC_9655/Clang_21/barrier/genome_sweep.csv \\
      --file results/AMD_EPYC_9655/GCC_15/barrier/genome_sweep.csv \\
      --sink barrier --out genome_sweep_per_cpu.png

If neither --out nor --csv is given, shows interactively.
"""

import argparse
import glob
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, '.')
from plot_common import (
    COMPILER_GRAY,
    COMPILER_ORDER,
    LIGHTER,
    PLATFORM_ORDER,
    add_unit_scale_args,
    apply_unit_scale_suffix,
    apply_yscale,
    compute_axis_limits,
    convert_for_display,
    draw_cpu_bars,
    for_each_time,
    fit_bar_labels,
    fit_ylabels,
    hatch_for_compiler,
    infer_compiler,
    infer_platform,
    lighter,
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

# The kinds of extraction, which are the rows of the grid, and the inputs, with their titles.
KINDS = {"kmers": "k-mers", "spaced_kmers": "Spaced k-mers"}
INPUTS = {"ascii": "from ASCII", "packed": "from packed input"}
COLUMN_INPUTS = {"ascii": "ASCII", "packed": "Packed"}

# The callback forms, by their suffix in the names of the rows of for_each_kmer() and
# for_each_spaced_kmer(), with their titles.
FORMS = {"scalars": "one k-mer per call", "vectors": "SIMD vectors"}

# The columns of the grid by default, as (input, form).
COLUMNS = [("ascii", "scalars"), ("ascii", "vectors"), ("packed", "scalars"), ("packed", "vectors")]

# The suites of the wrappers on the random input, by the kind that each has, and the title of their
# figure.
FOR_EACH_SUITES = {"kmers": "for_each_kmer", "spaced_kmers": "for_each_spaced_kmer_single"}
FOR_EACH_TITLE = (
    "k-mers and spaced k-mers through for_each_kmer() and for_each_spaced_kmer(), checked, k = 31 "
    "and the masks of W22L31 one at a time"
)

# The suites of the canonical functions on the random input, as FOR_EACH_SUITES, and their title.
CANONICAL_SUITES = {
    "kmers": "for_each_kmer_canonical", "spaced_kmers": "for_each_spaced_kmer_canonical"
}
CANONICAL_TITLE = (
    "Canonical k-mers and spaced k-mers through for_each_kmer_canonical() and "
    "for_each_spaced_kmer_canonical(), checked, k = 31 and the masks of W22L31 one at a time"
)


def for_each_name(kind, form):
    """The row of for_each_kmer() or for_each_spaced_kmer() of a kind and callback form in the
    genome sweep."""
    return f"for_each_{kind.removesuffix('s')}_{form}"


def check_estimate(csv_path, kind: str, inp: str, estimate) -> None:
    """Stop unless the estimate of a row of the genome sweep, the default algorithm that it runs,
    names the wrapper of the kind, from the input of the case, checked."""
    wrapper = "spaced_kmer" if kind.startswith("spaced") else "kmer"
    prefix = f"for_each_{wrapper}_{inp}_checked_"
    if not str(estimate).startswith(prefix):
        raise SystemExit(
            f"{csv_path}: the estimate {estimate} of {kind} from {inp} is no {prefix}* algorithm"
        )


def load(csv_path: str) -> pd.DataFrame:
    """The row of for_each_kmer() and for_each_spaced_kmer() for each kind, input and callback
    form of one genome_sweep.csv, with the algorithm that it runs (the estimate of the case), and
    the CPU and compiler."""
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
                check_estimate(csv_path, kind, inp, row["estimate"])
                rows.append({"cpu": cpu, "compiler": compiler, "sink": row["sink"], "input": inp,
                             "kind": kind, "form": form, "benchmark": row["benchmark"],
                             "estimate": row["estimate"], "ns_per_op": row["ns_per_op"]})
    return pd.DataFrame(rows)


def load_for_each(folder: str, canonical: bool = False) -> pd.DataFrame:
    """The rows of load() from the suites of the wrappers of one run folder, see FOR_EACH_SUITES,
    or with `canonical` CANONICAL_SUITES: the checked row of each kind, input and callback form at
    the fixed point (k = 31), the mean over the masks for the spaced k-mers, see for_each_time(),
    with the algorithm that it runs (the name of the row) as the estimate."""
    cpu, _, compiler = platform_from_csv_path(str(Path(folder) / "x.csv")).rpartition(", ")
    rows = []
    for kind, suite in (CANONICAL_SUITES if canonical else FOR_EACH_SUITES).items():
        df = read_results_csv(Path(folder) / f"{suite}.csv")
        for inp in INPUTS:
            for form in FORMS:
                function = kind.removesuffix("s") + ("_canonical" if canonical else "")
                prefix = f"for_each_{function}_{inp}_checked_"
                name, ns = for_each_time(df, prefix, form)
                rows.append({"cpu": cpu, "compiler": compiler, "sink": df["sink"].iloc[0],
                             "input": inp, "kind": kind, "form": form, "benchmark": name,
                             "estimate": name, "ns_per_op": ns})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Plot for_each_kmer() and for_each_spaced_kmer() across CPUs and compilers"
    )
    parser.add_argument(
        "--file", action="append", default=[],
        help="for_each_kmer.csv and for_each_spaced_kmer_single.csv of each run, or "
             "for_each_kmer_canonical.csv and for_each_spaced_kmer_canonical.csv, or "
             "genome_sweep.csv (repeatable)",
    )
    parser.add_argument(
        "--glob", action="append", default=[], help="Glob pattern of CSVs (repeatable)"
    )
    parser.add_argument(
        "--column", action="append", default=[], metavar="INPUT:FORM",
        help="A column of the grid, such as ascii:scalars, ascii:vectors, packed:vectors "
             "(repeatable; default: all four)",
    )
    parser.add_argument(
        "--forward", action="store_true",
        help="With the suites of the canonical functions: also the forward functions, from "
             "for_each_kmer.csv and for_each_spaced_kmer_single.csv of the same folder, each bar "
             "lighter before that of the canonical function",
    )
    parser.add_argument(
        "--title", default=None,
        help="Figure title (default: FOR_EACH_TITLE, CANONICAL_TITLE, or that of the genome "
             "sweep, see suite_title())",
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

    files = list(args.file)
    for pattern in args.glob:
        files.extend(sorted(glob.glob(pattern)))
    if not files:
        warn("No CSV files given, nothing to plot")
        return

    columns = [tuple(c.split(":")) for c in args.column] or COLUMNS
    if any(len(c) != 2 or c[0] not in INPUTS or c[1] not in FORMS for c in columns):
        parser.error(f"--column: INPUT:FORM of {list(INPUTS)} and {list(FORMS)}")

    # Either the genome sweep of each run, or the suites of the wrappers or of the canonical
    # functions, each of them once per run.
    suites = {Path(f).stem for f in files}
    canonical = suites == set(CANONICAL_SUITES.values())
    if args.forward and not canonical:
        parser.error(f"--forward: give {sorted(CANONICAL_SUITES.values())} as .csv")
    if suites == {"genome_sweep"}:
        require_distinct_runs(files)
        df = pd.concat([load(f) for f in files], ignore_index=True)
        default_title = suite_title("genome_sweep")
    elif suites == set(FOR_EACH_SUITES.values()) or canonical:
        runs = {}
        for f in files:
            runs.setdefault(str(Path(f).parent), []).append(f)
        for folder, paths in runs.items():
            if sorted(Path(p).stem for p in paths) != sorted(suites):
                parser.error(f"{folder}: give each of {sorted(suites)} once, as .csv")
        require_distinct_runs(list(runs))
        df = pd.concat([load_for_each(folder, canonical) for folder in runs], ignore_index=True)
        if args.forward:
            keys = ["cpu", "compiler", "input", "kind", "form"]
            forward = pd.concat([load_for_each(folder) for folder in runs], ignore_index=True)
            df = df.merge(
                forward[[*keys, "ns_per_op"]].rename(columns={"ns_per_op": "forward_ns_per_op"}),
                on=keys, validate="one_to_one",
            )
        default_title = CANONICAL_TITLE if canonical else FOR_EACH_TITLE
    else:
        parser.error(f"--file: genome_sweep.csv, or {sorted(FOR_EACH_SUITES.values())} or "
                     f"{sorted(CANONICAL_SUITES.values())} as .csv, got {sorted(suites)}")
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
    nrows, ncols = len(KINDS), len(columns)
    panel_width = max(5 if ncols > 2 else 6.5, 1.25 * len(cpus))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(panel_width * ncols, 4.5 * nrows), squeeze=False,
        layout="constrained",
    )
    # The values of each bar, and with --forward that of the forward function before it, lighter.
    columns = ["forward_ns_per_op", "ns_per_op"] if args.forward else ["ns_per_op"]
    amounts = [LIGHTER, 0] if args.forward else [0]
    values = pd.concat([convert_for_display(df[c], args.unit) for c in columns], axis=1)
    for ax, ((kind, inp, form), title) in zip(axes.flat, panels.items()):
        part = df[(df["kind"] == kind) & (df["input"] == inp) & (df["form"] == form)]

        def run_values(cpu, family):
            rows = part[(part["cpu"] == cpu) & (part["family"] == family)]
            return list(values.loc[rows.index[0]]) if len(rows) else None

        draw_cpu_bars(ax, cpus, families, run_values, amounts)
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
        y_min, y_max = compute_axis_limits(values[df["kind"] == kind].values.ravel(), args.scale)
        ax.set_ylim(args.y_min if args.y_min is not None else y_min,
                    args.y_max if args.y_max is not None else y_max)
        if ax in axes[:, 0]:
            noun = {"kmers": "k-mers", "spaced_kmers": "spaced k-mers"}[kind]
            ax.set_ylabel(ylabel_for_unit(args.unit, noun=noun))
    handles = [
        mpl.patches.Patch(facecolor=COMPILER_GRAY, hatch=hatch_for_compiler(f), edgecolor="white",
                          linewidth=0, label=f) for f in families
    ]
    if args.forward:
        # The functions by their shade, in gray, as the CPUs have the colors.
        handles += [
            mpl.patches.Patch(facecolor=lighter(COMPILER_GRAY, amount) if amount else COMPILER_GRAY,
                              label=text)
            for amount, text in zip(amounts, ["Forward", "Canonical"])
        ]
    labels = [h.get_label() for h in handles]
    title_and_legend(fig, args.title or default_title, handles, labels, len(handles))
    fit_bar_labels(fig, [list(row) for row in axes], args.y_max)
    fit_ylabels(fig)

    out = apply_unit_scale_suffix(args.out, args.unit, args.scale, args.sink)
    if out:
        fig.savefig(out, dpi=300)
        print(f"Wrote {out}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
