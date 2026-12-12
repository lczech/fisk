#!/usr/bin/env python3

import argparse
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import os, sys
from pathlib import Path
from typing import List, Optional

# Such a cheat to import stuff in python...
# See https://stackoverflow.com/a/22956038
sys.path.insert(0, '.')
from plot_common import *


def main():
    parser = argparse.ArgumentParser(description="Plot PEXT benchmark results")
    parser.add_argument("csv", help="CSV file produced by bench_pext")
    parser.add_argument("--title", default="PEXT performance vs mask weight",
                        help="Plot title")
    parser.add_argument("--out", default=None,
                        help="Output image file (e.g. pext.png). If omitted, show interactively.")
    add_mode_arg(parser)
    add_unit_scale_args(parser)
    args = parser.parse_args()

    # -------------------------------------------------------------------------
    # Load CSV
    # -------------------------------------------------------------------------

    df = read_results_csv(args.csv)
    cpu = platform_from_csv_path(args.csv)
    suite = df["suite"].iloc[0] if not df.empty else None

    # Subset to the benchmarks of the mode
    df = filter_mode(df, args.mode)

    # Expect columns:
    #   suite, case, benchmark, ns_per_op
    #
    # Extract mask weight from "case" column, which looks like "popcount=17"
    df["weight"] = df["case"].str.split("=").str[1].astype(int)

    # Convert to the requested display unit once, up front -- no aggregation happens in this
    # script (each row is already one (benchmark, block-count) point), so there's no ordering
    # concern between conversion and aggregation here.
    df["display_value"] = convert_for_display(df["ns_per_op"], args.unit)

    # -------------------------------------------------------------------------
    # Plot
    # -------------------------------------------------------------------------

    fig, ax = plt.subplots(figsize=(8, 5))

    # for name, g in df.groupby("benchmark"):
    #     g = g.sort_values("weight")
    #     plt.plot(g["weight"], g["ns_per_op"], marker="", label=name, linewidth=2)

    # The variants in the order of BENCHMARK_ORDER, then any others in their order of appearance.
    names = [b for b in BENCHMARK_ORDER if b in set(df["benchmark"])]
    names += [b for b in df["benchmark"].drop_duplicates() if b not in names]
    for name in names:
        g = df[df["benchmark"] == name]
        g = g.sort_values("weight")
        color = BENCHMARK_COLORS.get(name, "black")
        ax.plot(
            g["weight"],
            g["display_value"],
            marker=".",
            label=benchmark_label(name),
            color=color,
            linewidth=2,
        )

    # If pext is missing, insert an invisible placeholder at the front
    # so the 2-column legend keeps the same visual grouping.
    handles, labels = ax.get_legend_handles_labels()
    if "pext" not in set(df["benchmark"]):
        handles = [Line2D([], [], linestyle="none", marker=None, alpha=0)] + handles
        labels = [""] + labels

    ax.set_xlabel("Number of blocks (runs of 1s)")
    ax.set_ylabel(ylabel_for_unit(args.unit, suite))
    ax.set_title(cpu.replace("_", " "))
    # ax.set_title(args.title)

    ax.set_xlim(0, 32)
    apply_yscale(ax, args.scale)
    y_min, y_max = compute_axis_limits(df["display_value"], args.scale)
    if args.y_min is not None:
        y_min = args.y_min
    if args.y_max is not None:
        y_max = args.y_max
    ax.set_ylim(y_min, y_max)
    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    # ax.legend(title="Implementation")
    # ax.legend(ncol=2)
    # ax.legend()
    ax.legend(handles, labels, ncol=2, loc="upper right")

    fig.tight_layout()

    out = apply_unit_scale_suffix(args.out, args.unit, args.scale, args.sink)
    if out:
        fig.savefig(out, dpi=300)
        print(f"Wrote {out}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
