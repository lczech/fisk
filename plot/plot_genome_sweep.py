#!/usr/bin/env python3
"""Plot the genome sweep across CPUs and compilers: how close for_each_kmer() and
for_each_spaced_kmer() get to the best algorithm called directly, on a whole genome. One panel per
extraction and input (k-mers and spaced k-mers, from ASCII and from packed input), with the CPUs on
the x-axis, colored by CPU, as in plot_human_genome.py.

Two plots, by --plot:
 - ratio: the time of the estimate over that of the best direct algorithm of the same callback
   kind, on a log scale with a line at 1; marker by compiler (circle Clang, triangle GCC), for the
   callback of one k-mer at a time, and with --vectors also hollow for the one that also takes
   vectors. Points above 1.1 are labeled with the best direct algorithm.
 - absolute: the throughput of the estimate with the single-k-mer callback, a bar per compiler
   (hatched for GCC), and a short black line on each bar at that of the best direct algorithm.

The callback kinds: one k-mer at a time takes the scalar algorithms and the SIMD ones that hand out
their k-mers one by one (`_scalars`); the callback that also takes vectors takes the SIMD ones that
hand out whole vectors (`_vectors`), as well as the scalar ones, which then call it with single
k-mers.

Reads the genome_sweep.csv of each CPU and compiler, in its sink folder. Compilers are told apart by
family only (Clang, GCC), so that versions such as GCC 14 and 15 share a bar position. With --csv,
also writes all estimate/best pairs as one table, including the packing (estimate vs butterfly).

Usage example:
  python plot/plot_genome_sweep.py \\
      --file results/AMD_EPYC_9655/Clang_21/barrier/genome_sweep.csv \\
      --file results/AMD_EPYC_9655/GCC_15/barrier/genome_sweep.csv \\
      --plot ratio --sink barrier --out genome_sweep_ratio_per_cpu.png

If neither --out nor --csv is given, shows interactively.
"""

import argparse
import glob
import re
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, '.')
from plot_common import (
    CALLBACK_FORMS,
    COMPILER_ORDER,
    PLATFORM_ORDER,
    add_unit_scale_args,
    apply_unit_scale_suffix,
    apply_yscale,
    benchmark_label,
    callback_form,
    color_for_platform,
    compute_axis_limits,
    convert_for_display,
    hatch_for_compiler,
    infer_compiler,
    infer_platform,
    platform_from_csv_path,
    read_results_csv,
    require_distinct_runs,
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

# The estimate of each kind and callback, by its variant name.
ESTIMATES = {
    ("kmers", "scalars")        : "for_each_kmer_scalars",
    ("kmers", "vectors")        : "for_each_kmer_vectors",
    ("spaced_kmers", "scalars") : "for_each_spaced_kmer_scalars",
    ("spaced_kmers", "vectors") : "for_each_spaced_kmer_vectors",
}

COMPILER_MARKERS = {"Clang": "o", "GCC": "^"}


def load(csv_path: str) -> pd.DataFrame:
    """One row per estimate and callback kind of one CSV: the estimate and the best direct
    algorithm of the same callback kind, with their times, and the CPU and compiler. The packing
    compares its estimate with the butterfly encoder."""
    df = read_results_csv(csv_path)
    cpu, _, compiler = platform_from_csv_path(csv_path).rpartition(", ")
    rows = []
    for case, part in df.groupby("case"):
        fields = dict(f.split("=", 1) for f in case.split(";"))
        times = dict(zip(part["benchmark"], part["ns_per_op"]))
        base = {"cpu": cpu, "compiler": compiler, "sink": part["sink"].iloc[0],
                "input": fields["input"], "kind": fields["kind"]}
        if fields["kind"] == "pack":
            est, best = "pack_sequence_checked_estimate", "pack_sequence_checked_butterfly"
            rows.append({**base, "callback": "", "estimate": est, "estimate_ns": times[est],
                         "best": best, "best_ns": times[best]})
            continue
        direct = {b: t for b, t in times.items() if not b.startswith("for_each")}
        forms = {b: callback_form("genome_sweep", b, case) for b in direct}
        for callback in CALLBACK_FORMS:
            est = ESTIMATES[(fields["kind"], callback)]
            if callback == "scalars":
                cand = {b: t for b, t in direct.items() if forms[b] == "scalars"}
            else:
                # The scalar loops serve a callback that takes vectors too, one k-mer at a time.
                cand = {b: t for b, t in direct.items()
                        if forms[b] == "vectors" or "simd" not in b.split("_")}
            if est not in times or not cand:
                warn(f"No {callback} estimate or candidates for {case} in {csv_path}")
                continue
            best = min(cand, key=cand.get)
            rows.append({**base, "callback": callback,
                         "estimate": fields.get("estimate", est), "estimate_ns": times[est],
                         "best": best, "best_ns": cand[best]})
    out = pd.DataFrame(rows)
    out["ratio"] = out["estimate_ns"] / out["best_ns"]
    return out


def short_label(name: str) -> str:
    """The label of a direct algorithm without its callback form, which the marker shows."""
    return re.sub(r" \((scalars|vectors)\)$", "", benchmark_label(name))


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
        "--plot", choices=["ratio", "absolute"], default="ratio",
        help="The estimate over the best direct algorithm (default), or the throughput of both"
    )
    parser.add_argument(
        "--csv", default=None, help="Output CSV file of all estimate/best pairs (optional)"
    )
    parser.add_argument(
        "--out", default=None, help="Output image file; if omitted, shows interactively, unless "
        "--csv is given"
    )
    parser.add_argument(
        "--vectors", action="store_true",
        help="With --plot ratio: also show the callback that takes vectors, as hollow markers."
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

    df = pd.concat([load(f) for f in files], ignore_index=True)
    if args.csv:
        df.to_csv(args.csv, index=False)
        print(f"Wrote {args.csv}")
        if args.out is None:
            return
    df = df[df["kind"] != "pack"].copy()
    df["platform"] = df["cpu"].map(infer_platform)
    df["family"] = df["compiler"].map(infer_compiler)

    # The CPUs and compilers in the order of all other plots across CPUs, see plot_common.py.
    def order(names, known):
        return sorted(names, key=lambda n: (known.index(n) if n in known else len(known), n))
    cpus = sorted(df["cpu"].unique(), key=lambda c: (
        PLATFORM_ORDER.index(infer_platform(c)) if infer_platform(c) in PLATFORM_ORDER
        else len(PLATFORM_ORDER), c))
    families = order(df["family"].unique(), COMPILER_ORDER)

    fig, axes = plt.subplots(2, 2, figsize=(max(10, 1.6 * len(cpus) * 2 + 2), 9), sharey=True)
    width = 0.8 / len(families)
    marks = []
    for ax, ((kind, inp), title) in zip(axes.flat, PANELS.items()):
        part = df[(df["kind"] == kind) & (df["input"] == inp)]
        for i, cpu in enumerate(cpus):
            for j, family in enumerate(families):
                x = i - 0.4 + width * (j + 0.5)
                rows = part[(part["cpu"] == cpu) & (part["family"] == family)]
                color = color_for_platform(infer_platform(cpu))
                for callback in CALLBACK_FORMS if args.vectors else ("scalars",):
                    row = rows[rows["callback"] == callback]
                    if row.empty:
                        continue
                    row = row.iloc[0]
                    if args.plot == "ratio":
                        # Both callback forms side by side within the compiler's slot.
                        xc = x + ((-0.12 if callback == "scalars" else 0.12) * width * len(families)
                                  if args.vectors else 0)
                        ax.scatter(
                            xc, row["ratio"], s=60, marker=COMPILER_MARKERS.get(family, "s"),
                            color=color if callback == "scalars" else "white",
                            edgecolor=color, linewidth=1.6, zorder=4,
                        )
                        if row["ratio"] > 1.1:
                            ax.annotate(
                                short_label(row["best"]), (xc, row["ratio"]),
                                xytext=(4, 0), textcoords="offset points", rotation=90,
                                ha="left", va="bottom", fontsize=8, zorder=5,
                            )
                    elif callback == "scalars":
                        est = convert_for_display(row["estimate_ns"], args.unit)
                        best = convert_for_display(row["best_ns"], args.unit)
                        ax.bar(
                            x, est, width=width, color=color, hatch=hatch_for_compiler(family),
                            edgecolor="white", linewidth=0, zorder=3,
                        )
                        ax.hlines(best, x - 0.45 * width, x + 0.45 * width, color="black",
                                  linewidth=2, zorder=4)
                        marks.extend([est, best])
        ax.set_xticks(range(len(cpus)), [
            infer_platform(c) if infer_platform(c) != "Other" else c for c in cpus
        ])
        ax.set_xlim(-0.6, len(cpus) - 0.4)
        ax.set_title(title)
        ax.grid(True, axis="y", which="major", linestyle="--", alpha=0.5, zorder=0)

    if args.plot == "ratio":
        values = df["ratio"]
        for ax in axes.flat:
            ax.axhline(1.0, color="black", linewidth=0.8, zorder=2)
        apply_yscale(axes[0, 0], "log")
        y_min, y_max = compute_axis_limits(values, "log", headroom=1.1)
        # Room above the highest point for its label, on the log scale.
        axes[0, 0].set_ylim(min(y_min, 0.8), max(y_max * 2.6, 1.25))
        for ax in axes[:, 0]:
            ax.set_ylabel("Estimate / best direct")
        handles = [
            mpl.lines.Line2D([], [], linestyle="none", marker=COMPILER_MARKERS.get(f, "s"),
                             color="#979797", markersize=8, label=f) for f in families
        ] + ([
            mpl.lines.Line2D([], [], linestyle="none", marker="o", color="#979797",
                             markersize=8, label="one k-mer per call"),
            mpl.lines.Line2D([], [], linestyle="none", marker="o", color="white",
                             markeredgecolor="#979797", markeredgewidth=1.6, markersize=8,
                             label="vectors"),
        ] if args.vectors else [])
        fig.suptitle("Genome sweep: for_each() vs. the best algorithm called directly")
    else:
        apply_yscale(axes[0, 0], args.scale)
        y_min, y_max = compute_axis_limits(marks, args.scale, headroom=1.15)
        axes[0, 0].set_ylim(args.y_min if args.y_min is not None else y_min,
                            args.y_max if args.y_max is not None else y_max)
        for ax in axes[:, 0]:
            ax.set_ylabel(ylabel_for_unit(args.unit, "for_each_scaling"))
        handles = [
            mpl.patches.Patch(facecolor="#979797", hatch=hatch_for_compiler(f), edgecolor="white",
                              linewidth=0, label=f) for f in families
        ] + [
            mpl.lines.Line2D([], [], color="black", linewidth=2, label="best direct algorithm"),
        ]
        fig.suptitle("Genome sweep: for_each(), one k-mer per call")

    # Below the title, so that it covers no data.
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.955),
               ncol=len(handles), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))

    out = apply_unit_scale_suffix(
        args.out, "ratio" if args.plot == "ratio" else args.unit,
        "log" if args.plot == "ratio" else args.scale, args.sink
    )
    if out:
        fig.savefig(out, dpi=300)
        print(f"Wrote {out}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
