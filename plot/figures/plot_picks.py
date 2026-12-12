#!/usr/bin/env python3
"""
The default algorithm, which for_each_kmer() and for_each_spaced_kmer() run, measured through these
functions, and the fastest variant, measured as a direct call of its loop, as two bars next to each
other for each CPU and compiler, with the CPUs on the x-axis, from ASCII (S-pf) or, with --input
packed, from packed input (S-pp), checked. The variants include SIMD widths that the wrappers do
not use, and the fastest one can be the default algorithm itself. One panel per block: the k-mers,
and the spaced k-mers with one mask and with several (W22L31), in a row for each callback form.
This is the data of the tables S-tp, S-tp-vectors, S-tp-packed, and S-tp-packed-vectors, which name
the variants, see manuscript_numbers.py, also for the variants to choose from. With --modes, the
panels are the k-mers from ASCII in each sink mode (S-pm), in a row per k of MODE_KS.

Usage example:
  python plot/figures/plot_picks.py --dir results/AMD_EPYC_9655/Clang_21/barrier \\
      --dir results/AMD_EPYC_9655/GCC_15/barrier --sink barrier --out S-pf.png

If --out is omitted, shows interactively.
"""

import argparse
import sys

import pandas as pd

sys.path.insert(0, '.')
from plot_common import (
    CALLBACK_FORMS,
    FIXED_POINT,
    add_unit_scale_args,
    apply_unit_scale_suffix,
    convert_for_display,
    draw_cpu_grid,
    infer_compiler,
    require_distinct_runs,
)
from manuscript_numbers import (
    BLOCKS, MODES, PACKED_BLOCKS, block_titles, in_mode, note_missing, pick_and_fastest, run_label,
    sorted_runs,
)

# The bars of a panel, by the key of pick_and_fastest().
BARS = {
    "pick_ns": "default algorithm (through for_each_*())",
    "fastest_ns": "fastest variant (direct call)",
}

# The inputs, by --input, with their blocks and as the title names them.
INPUTS = {"ascii": (BLOCKS, "from ASCII"), "packed": (PACKED_BLOCKS, "from packed input")}

# The callback forms, as the title or (capitalized) the rows of the figure name them.
FORM_TEXTS = {"scalars": "one k-mer per call", "vectors": "SIMD vectors"}

# The k of the panels of --modes: one for the loops of a k-mer within one word, and that of the
# fixed point.
MODE_KS = ["21", FIXED_POINT["k"]]


def main():
    parser = argparse.ArgumentParser(
        description="The default algorithm and the fastest variant"
    )
    parser.add_argument(
        "--dir", action="append", default=[],
        help="Run folder of the barrier mode of one CPU and compiler (repeatable)",
    )
    parser.add_argument(
        "--callback", choices=[*CALLBACK_FORMS, "both"], default="both",
        help="The callback: one k-mer per call, one SIMD vector of k-mers per call, or both, in a "
             "row each (default); --modes has one k-mer per call",
    )
    parser.add_argument(
        "--input", choices=list(INPUTS), default="ascii",
        help="The input of the extraction (default: ascii); --modes has ASCII",
    )
    parser.add_argument(
        "--modes", action="store_true",
        help="The k-mers in each sink mode, whose folders are next to each --dir",
    )
    parser.add_argument("--out", default=None, help="Output image; if omitted, shows interactively")
    add_unit_scale_args(parser)
    args = parser.parse_args()
    if not args.dir:
        parser.error("Provide --dir")
    if args.modes and args.input != "ascii":
        parser.error("--modes has the k-mers from ASCII only")
    require_distinct_runs(args.dir)
    blocks, what = INPUTS[args.input]

    def values(suite, mode, fixed, form):
        """The bars of a panel, by the run."""
        out = {}
        for directory in sorted_runs(args.dir):
            label = run_label(directory)
            picks = pick_and_fastest(
                in_mode(directory, mode) if mode else directory, suite, form, fixed
            )
            run = f"{label.rpartition(', ')[0]}, {infer_compiler(label)}"
            out[run] = convert_for_display(pd.Series({b: picks[b] for b in BARS}), args.unit)
        return out

    forms = list(CALLBACK_FORMS) if args.callback == "both" else [args.callback]
    if args.modes:
        forms = ["scalars"]
    for form in forms:
        note_missing(args.dir, form, blocks)
    row_labels = None
    if args.modes:
        suite = blocks["kmers"]
        panels = {
            f"k = {k}, {mode} mode": (
                suite, values(suite, mode, {**FIXED_POINT, "k": k}, "scalars")
            )
            for k in MODE_KS for mode in MODES
        }
        what = "k-mers " + what
    else:
        # The panels of the forms have the same titles, in rows of their own; the keys tell them
        # apart.
        titles = block_titles(args.dir)
        panels = {}
        for form in forms:
            for block, suite in blocks.items():
                text = titles[block].replace("spaced", "Spaced", 1)
                key = text + " " * forms.index(form)
                panels[key] = (suite, values(suite, None, FIXED_POINT, form))
        if len(forms) > 1:
            row_labels = [FORM_TEXTS[form][:1].upper() + FORM_TEXTS[form][1:] for form in forms]

    title = f"Default algorithm and fastest variant, {what}, checked"
    if len(forms) == 1:
        title += f", {FORM_TEXTS[forms[0]]}"
    draw_cpu_grid(
        panels, BARS, title, apply_unit_scale_suffix(args.out, args.unit, args.scale, args.sink),
        args.unit, args.scale, args.y_min, args.y_max, row_labels=row_labels,
    )


if __name__ == "__main__":
    main()
