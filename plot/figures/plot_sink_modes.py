#!/usr/bin/env python3
"""Plot how the sink modes compare: for each suite and each CPU and compiler, the time with the Sum
and with the Write mode relative to the Barrier mode, the main one, as the geometric mean over the
rows that all three modes have, at the fixed point of plot_common.py (k = 31, ACGT, LSB, the mask
set W22L31, where a suite has these fields). Two panels, Sum / Barrier and Write / Barrier, with the
suites on the y-axis and the ratio on a log x-axis, colored by CPU, a circle for Clang and a
triangle for GCC. Below 1, the mode is faster than Barrier: Sum lets the compiler combine the
results, such as in a vectorized sum, and Write stores them.

Reads results/<CPU>/<Compiler>/{sum,barrier,write}/<suite>.csv of each --dir. With --csv, also
writes the ratios as one table.

Usage example:
  python plot/figures/plot_sink_modes.py --dir results/AMD_EPYC_9655/Clang_21 \\
      --dir results/Apple_M5/Apple_Clang_21 --csv sink_modes.csv --out sink_modes.png

If neither --out nor --csv is given, shows interactively.
"""

import argparse
import os
import sys

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

sys.path.insert(0, '.')
from plot_common import (
    COMPILER_ORDER,
    apply_unit_scale_suffix,
    at_fixed_point,
    color_for_platform,
    infer_compiler,
    infer_platform,
    platform_compiler_sort_key,
    platform_from_csv_path,
    read_results_csv,
    require_distinct_runs,
    warn,
)

# The suites, top to bottom: the extraction suites, then their building blocks.
SUITES = [
    "kmer_extract_ascii_checked",
    "kmer_extract_ascii_unchecked",
    "kmer_extract_packed_checked",
    "kmer_extract_packed_unchecked",
    "spaced_kmer_extract_ascii_checked_single",
    "spaced_kmer_extract_ascii_checked_multi",
    "spaced_kmer_extract_ascii_unchecked_single",
    "spaced_kmer_extract_ascii_unchecked_multi",
    "spaced_kmer_extract_packed_checked_single",
    "spaced_kmer_extract_packed_checked_multi",
    "spaced_kmer_extract_packed_unchecked_single",
    "spaced_kmer_extract_packed_unchecked_multi",
    "sequence_pack_checked",
    "sequence_pack_unchecked",
    "bit_extract_weights",
    "bit_extract_blocks",
    "char_encoder",
]
MODES = {"sum": "Sum / Barrier", "write": "Write / Barrier"}
MARKERS = {"Clang": "o", "GCC": "^"}


def ratios(directory: str) -> list[dict]:
    """The geometric mean ratios of the modes to Barrier of each suite of one CPU and compiler."""
    rows = []
    for suite in SUITES:
        paths = {m: os.path.join(directory, m, f"{suite}.csv") for m in ("barrier", *MODES)}
        if not all(os.path.isfile(p) for p in paths.values()):
            warn(f"{suite} missing in a mode of {directory}, leaving it out")
            continue
        tables = {
            m: at_fixed_point(read_results_csv(p)).set_index(["case", "benchmark"])["ns_per_op"]
            for m, p in paths.items()
        }
        row = {"cpu": platform_from_csv_path(paths["barrier"]), "suite": suite}
        for mode in MODES:
            # The rows that both modes have; the variants are the same in all modes.
            both = pd.concat([tables[mode], tables["barrier"]], axis=1, join="inner").dropna()
            row[mode] = float(np.exp(np.log(both.iloc[:, 0] / both.iloc[:, 1]).mean()))
            row["rows"] = len(both)
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description="Plot the sink modes relative to Barrier")
    parser.add_argument(
        "--dir", action="append", default=[],
        help="Folder of one CPU and compiler, with its sum, barrier and write folders (repeatable)",
    )
    parser.add_argument("--csv", default=None, help="Output CSV of the ratios (optional)")
    parser.add_argument(
        "--out", default=None, help="Output image file; if omitted, shows interactively, unless "
        "--csv is given"
    )
    args = parser.parse_args()
    if not args.dir:
        parser.error("Provide --dir")
    require_distinct_runs(args.dir)

    df = pd.DataFrame([r for d in args.dir for r in ratios(d)])
    if df.empty:
        warn("Nothing to plot")
        return
    if args.csv:
        df.to_csv(args.csv, index=False)
        print(f"Wrote {args.csv}")
        if args.out is None:
            return

    cpus = sorted(df["cpu"].unique(), key=platform_compiler_sort_key)
    suites = [s for s in SUITES if s in set(df["suite"])]
    fig, axes = plt.subplots(
        1, len(MODES), figsize=(14, 0.42 * len(suites) + 2.2), sharex=True, sharey=True
    )
    # Each CPU and compiler a little apart within the row of a suite, so that equal values stay
    # visible.
    offsets = np.linspace(-0.3, 0.3, len(cpus)) if len(cpus) > 1 else [0.0]
    for ax, (mode, title) in zip(axes, MODES.items()):
        ax.axvline(1.0, color="black", linewidth=1)
        for cpu, offset in zip(cpus, offsets):
            part = df[df["cpu"] == cpu].set_index("suite").reindex(suites)
            compiler = infer_compiler(cpu)
            ax.scatter(
                part[mode], np.arange(len(suites)) + offset, s=36, zorder=3,
                color=color_for_platform(infer_platform(cpu)),
                marker=MARKERS.get(compiler, "s"), edgecolor="black", linewidth=0.4,
                label=f"{infer_platform(cpu)} / {compiler}",
            )
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.xaxis.set_major_locator(mticker.LogLocator(subs=(1, 2, 5)))
        ax.set_title(title)
        ax.grid(True, axis="x", which="both", linestyle="--", alpha=0.4)
        for y in np.arange(len(suites) - 1) + 0.5:
            ax.axhline(y, color="0.9", linewidth=0.8, zorder=0)
    axes[0].set_yticks(range(len(suites)), suites, fontsize=11)
    axes[0].set_ylim(len(suites) - 0.5, -0.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 7), fontsize=10)
    fig.suptitle("Sink modes: time relative to the Barrier mode")
    fig.supxlabel("Time relative to Barrier (geometric mean over the cases)", y=0.09, fontsize=13)
    fig.tight_layout(rect=(0, 0.1, 1, 1))

    out = apply_unit_scale_suffix(args.out, "ratio", "log") if args.out else None
    if out:
        fig.savefig(out, dpi=300)
        print(f"Wrote {out}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
