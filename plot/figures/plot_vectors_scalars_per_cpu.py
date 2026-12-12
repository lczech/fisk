#!/usr/bin/env python3
"""
SIMD extraction: the vectors that a technique hands out vs. its single k-mers, taken out of the
vectors one at a time, side by side, one panel per CPU/compiler.

Reads one or more CSV files of one suite (one per CPU/compiler directory), such as
spaced_kmer_extract_ascii_checked_single.csv or kmer_extract_packed_checked.csv, keeps the SIMD rows
that come in both forms, at the FIXED_POINT of plot_common.py (k = 31, ACGT, LSB, the mask set
W22L31, for the fields the suite has), averages over the masks left, each variant over the same
cases (the others are left out with a warning), and draws a grid of grouped bar charts: x-axis =
technique, two bars per technique = its two forms, see callback_form() in plot_common.py. Techniques
with only one of the two forms are dropped.

The panel label is the CPU and compiler of each CSV, e.g.
"results/AMD_EPYC_9684X/Clang_17/sum/spaced_kmer_extract_ascii_checked_multi.csv" ->
"AMD EPYC 9684X, Clang 17", see platform_from_csv_path() in plot_common.py.

Usage examples:
  python plot/figures/plot_vectors_scalars_per_cpu.py \
      --glob "results/*/*/sum/spaced_kmer_extract_ascii_checked_multi.csv" \
      --out \
        results/Summaries/spaced_kmer_extract_ascii_checked_multi_vectors_scalars_per_cpu.png

  python plot/figures/plot_vectors_scalars_per_cpu.py \
      --file results/AMD_Ryzen_7_Pro_4750U/GCC_14/sum/spaced_kmer_extract_ascii_checked_single.csv \
      --unit ns

If --out is omitted, shows interactively.
"""

import argparse
import glob
import sys

import pandas as pd

# Such a cheat to import stuff in python...
# See https://stackoverflow.com/a/22956038
sys.path.insert(0, '.')
from plot_common import *


FORMS = ["scalars", "vectors"]

FORM_LABELS = {
    "scalars": "one k-mer per call",
    "vectors": "SIMD vectors",
}

FORM_COLORS = dict(zip(FORMS, PAIR_COLORS))


def _technique_forms(df, scalars=()):
    """
    Map each variant of `df` whose technique comes in both callback forms to its (technique, form),
    see callback_form() in plot_common.py; the technique is the name without its form. Variants of
    one form only are left out, except those of `scalars`, without a form in their names.
    """
    # The form of each variant, from all of its rows, which must agree.
    rows = pd.DataFrame({"benchmark": df["benchmark"], "form": callback_forms(df)})
    rows = rows.drop_duplicates()
    if rows["benchmark"].duplicated().any():
        raise SystemExit(f"Variants with rows of several callback forms: "
                         f"{sorted(rows.loc[rows['benchmark'].duplicated(), 'benchmark'])}")
    named = {}
    for name, form in zip(rows["benchmark"], rows["form"]):
        if form is not None and name.endswith("_" + form):
            named[name] = (name.removesuffix("_" + form), form)
    pairs = set(named.values())
    out = {
        name: (technique, form) for name, (technique, form) in named.items()
        if all((technique, f) in pairs for f in CALLBACK_FORMS)
    }
    return out | {name: (name, "scalars") for name in scalars if name in set(df["benchmark"])}


def load_csv(csv_path, mode, variants):
    """Load one CSV, with the variants of `mode`, or the given `variants`, of both forms."""
    df = read_results_csv(csv_path)
    return filter_mode(df, mode) if variants is None else df[df["benchmark"].isin(variants)]


def has_form_rows(csv_path, mode, variants):
    """Whether a CSV has any technique in both forms; older result files do not."""
    return bool(_technique_forms(load_csv(csv_path, mode, variants)))


def load_technique_form_pivot(csv_path, unit, mode, variants, scalars):
    """
    Load one CSV and return (suite, pivot), with pivot index = technique, columns = FORMS, values
    in the display unit. The mean over cases is taken in ns/op space, and only then converted, see
    convert_for_display().
    """
    df = load_csv(csv_path, mode, variants)
    forms = _technique_forms(df, scalars)
    df = df[df["benchmark"].isin(forms.keys())]
    df = parse_case_fields(at_fixed_point(df))
    df = require_complete_variants(df).copy()
    if df.empty:
        raise ValueError(f"No techniques with both vectors and scalars in {csv_path}")

    suites = df["suite"].unique()
    if len(suites) != 1:
        raise ValueError(f"Expected exactly one suite in {csv_path}, found {list(suites)}")

    df["technique"] = df["benchmark"].map(lambda b: forms[b][0])
    df["form"] = df["benchmark"].map(lambda b: forms[b][1])

    pivot = df.pivot_table(index="technique", columns="form", values="ns_per_op", aggfunc="mean")
    pivot = convert_for_display(pivot, unit)

    # The order of --variants, or of the vectors in BENCHMARK_ORDER, then any others alphabetically.
    order = list(dict.fromkeys(b.removesuffix("_vectors").removesuffix("_scalars") for b in (
        variants or [b for b in BENCHMARK_ORDER if b.endswith("_vectors")]
    )))
    ordered = [t for t in order if t in pivot.index]
    ordered += sorted(t for t in pivot.index if t not in ordered)
    pivot = pivot.reindex(index=ordered, columns=[f for f in FORMS if f in pivot.columns])
    return suites[0], pivot


def main():
    ap = argparse.ArgumentParser(
        description="SIMD extraction, vectors vs. single k-mers, one panel per CPU."
    )
    ap.add_argument(
        "--file", action="append", default=[],
        help="Input CSV (repeatable), one per CPU/compiler directory.",
    )
    ap.add_argument(
        "--glob", action="append", default=[],
        help=(
            'Glob pattern for input CSVs (repeatable), e.g. '
            '"results/*/*/sum/spaced_kmer_extract_ascii_checked_multi.csv".'
        ),
    )
    ap.add_argument(
        "--out", default=None,
        help="Output image path (if omitted, show interactively).",
    )
    ap.add_argument(
        "--title", default=None,
        help="Figure title override (default: derived from the suite name).",
    )
    add_mode_arg(ap)
    add_variants_arg(ap)
    ap.add_argument(
        "--short-labels", action="store_true",
        help="Label the techniques with what they differ in, see short_label(), and add what they "
             "have in common to the title: --common.",
    )
    ap.add_argument(
        "--common", default=None, help="The text to add to the title, such as chunked butterfly"
    )
    ap.add_argument(
        "--per", choices=["run", "technique"], default="run",
        help="One panel per CPU and compiler (default), or one per technique, with the CPUs on the "
             "x-axis.",
    )
    ap.add_argument(
        "--scalar", action="append", default=[],
        help="A scalar one of the --variants to show next to them, with its one form (repeatable).",
    )
    ap.add_argument(
        "--share-y", action="store_true",
        help="With --per technique: the same y-range for all panels.",
    )
    add_unit_scale_args(ap)
    args = ap.parse_args()

    files = list(args.file)
    for pattern in args.glob:
        files.extend(sorted(glob.glob(pattern)))
    if not files:
        raise SystemExit("No input files. Provide --file ... or --glob ...")
    require_distinct_runs(files)

    usable = []
    for path in files:
        if has_form_rows(path, args.mode, args.variants):
            usable.append(path)
        else:
            warn(f"Skipping {path}: no techniques with both vectors and scalars")
    # Not an error: expected for result files from before both forms were recorded.
    if not usable:
        warn("Nothing to plot: no input file has techniques with both vectors and scalars")
        return

    def load(path, unit):
        return load_technique_form_pivot(path, unit, args.mode, args.variants, args.scalar)

    # The two forms of a technique share its tick, so there is no label per variant to check.
    check_variants(
        args.variants,
        {platform_from_csv_path(p): set(
            _technique_forms(load_csv(p, args.mode, args.variants), args.scalar)
        ) if p in usable else set() for p in files},
        lambda b: b,
    )

    out = apply_unit_scale_suffix(args.out, args.unit, args.scale, args.sink)
    plot_axis_grid(
        usable, load,
        FORM_LABELS, FORM_COLORS, args.common,
        out, args.unit, args.scale, args.y_min, args.y_max, args.title,
        xtick_label=short_label if args.short_labels else benchmark_label, title_form="both",
        per=args.per, share_y=args.share_y,
    )


if __name__ == "__main__":
    main()
