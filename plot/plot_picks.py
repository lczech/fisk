#!/usr/bin/env python3
"""
The default algorithm, which for_each_kmer() and for_each_spaced_kmer() run, and the fastest
production variant, per CPU and compiler, as two bars next to each other, one panel per block: the
k-mers, and the spaced k-mers with one mask and with several (W22L31). The fastest bar names its
variant where it is another one than the default. This is the data of the tables S-tp and
S-tp-vectors, see manuscript_numbers.py, also for the variants to choose from.

Usage example:
  python plot/plot_picks.py --dir results/AMD_EPYC_9655/Clang_21/barrier \\
      --dir results/AMD_EPYC_9655/GCC_15/barrier --sink barrier --out S-pf.png

If --out is omitted, shows interactively.
"""

import argparse
import sys

import pandas as pd

sys.path.insert(0, '.')
from plot_common import (
    CALLBACK_FORMS,
    add_unit_scale_args,
    apply_unit_scale_suffix,
    convert_for_display,
    draw_axis_grid,
    require_distinct_runs,
    significant,
)
from manuscript_numbers import BLOCKS, block_titles, note_missing, picks, variant_text

# The bars of a panel, by the column of picks().
BARS = {"pick": "default algorithm", "fastest": "fastest production variant"}
BAR_COLORS = {"pick": "#4C72B0", "fastest": "#DD8452"}


def short_name(variant):
    """The label of a production variant, all of which are chunked ones, without that word."""
    return variant_text(variant).removeprefix("Chunked ")


def main():
    parser = argparse.ArgumentParser(
        description="The default algorithm and the fastest production variant"
    )
    parser.add_argument(
        "--dir", action="append", default=[],
        help="Run folder of the barrier mode of one CPU and compiler (repeatable)",
    )
    parser.add_argument(
        "--callback", choices=list(CALLBACK_FORMS), default="scalars",
        help="The callback: one k-mer per call (default), or one SIMD vector of k-mers per call",
    )
    parser.add_argument("--out", default=None, help="Output image; if omitted, shows interactively")
    add_unit_scale_args(parser)
    args = parser.parse_args()
    if not args.dir:
        parser.error("Provide --dir")
    require_distinct_runs(args.dir)

    df = picks(args.dir, args.callback)
    note_missing(args.dir, args.callback)
    titles = block_titles(args.dir)
    loaded, names = [], {}
    for block, suite in BLOCKS.items():
        part = df[df["block"] == block]
        runs = [f"{r.cpu} / {r.compiler}" for r in part.itertuples()]
        pivot = pd.DataFrame(
            {bar: convert_for_display(part[f"{bar}_ns"], args.unit).values for bar in BARS},
            index=runs,
        )
        title = titles[block].replace("spaced", "Spaced", 1)
        loaded.append((title, suite, pivot))
        for run, r in zip(runs, part.itertuples()):
            names[title, run] = None if r.fastest == r.pick else short_name(r.fastest)

    def value_text(title, run, bar, value):
        name = names[title, run] if bar == "fastest" else None
        return significant(value, 2) + (f" {name}" if name else "")

    title = "Default algorithm and fastest production variant, from ASCII, checked, " + (
        "SIMD vectors" if args.callback == "vectors" else "one k-mer per call"
    )
    draw_axis_grid(
        loaded, BARS, BAR_COLORS, title,
        apply_unit_scale_suffix(args.out, args.unit, args.scale, args.sink),
        args.unit, args.scale, args.y_min, args.y_max, ncols=1, value_text=value_text,
    )


if __name__ == "__main__":
    main()
