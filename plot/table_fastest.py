#!/usr/bin/env python3
"""Table of the fastest algorithm of each CPU and compiler: for the k-mers from ASCII (k = 31), and
the spaced k-mers from ASCII with one mask and with several, all checked, at the fixed point of
plot_common.py (ACGT, MSB), the variant with the shortest mean time, its time per (spaced) k-mer,
and its throughput. The spaced k-mers are the mean over the masks of W22L31, and over the mask sets
up to span 32, whose time per position (all masks of a set together) is given as well, as in Table
S2 of the preprint. The last columns are the algorithms that for_each_kmer() and
for_each_spaced_kmer() run, from the names in for_each_scaling.csv.

Reads the folder of one mode of each CPU and compiler, results/<CPU>/<Compiler>/<mode>/, given as
repeatable --dir, and writes the table as CSV (--csv), Markdown (--md), and LaTeX (--tex); without
any of them, prints the Markdown.

Usage example:
  python plot/table_fastest.py --dir results/AMD_EPYC_9655/Clang_21/barrier \\
      --dir results/Apple_M5/Apple_Clang_21/barrier --csv fastest.csv --md fastest.md
"""

import argparse
import os
import re
import sys

import pandas as pd

sys.path.insert(0, '.')
from plot_common import (
    at_fixed_point,
    benchmark_label,
    drop_incomplete_variants,
    infer_compiler,
    infer_platform,
    parse_case_fields,
    platform_compiler_sort_key,
    platform_from_csv_path,
    warn,
)

# The suites of the table, as (column prefix, suite).
SUITES = [
    ("kmers", "kmer_extract_ascii_checked"),
    ("single", "spaced_kmer_extract_ascii_checked_single"),
    ("multi", "spaced_kmer_extract_ascii_checked_multi"),
]


def fastest(path):
    """The fastest variant of one suite at the fixed point, as (variant, mean ns, masks per set or
    None): the mean over its cases, the multi-mask sets up to span 32."""
    df = at_fixed_point(pd.read_csv(path))
    fields = parse_case_fields(df)
    if "span" in fields.columns:
        df = df[pd.to_numeric(fields["span"]) <= 32]
    df = drop_incomplete_variants(df)
    means = df.groupby("benchmark")["ns_per_op"].mean()
    return means.idxmin(), means.min()


def for_each_choices(directory):
    """The algorithms of for_each_kmer() and for_each_spaced_kmer() from ASCII, checked."""
    path = os.path.join(directory, "for_each_scaling.csv")
    if not os.path.isfile(path):
        return {}
    choices = {}
    for name in pd.read_csv(path)["benchmark"].unique():
        m = re.match(r"for_each_(spaced_kmer|kmer)_ascii_checked_(.+)$", name)
        if m:
            choices[m.group(1)] = m.group(2)
    return choices


def masks_per_set(directory):
    """The number of masks of each multi-mask set, from the log of the run ("Using 6 multi mask
    sets with { 9 9 9 9 9 9 } masks"), if they all have the same."""
    log = os.path.join(directory, "log.txt")
    if os.path.isfile(log):
        m = re.search(r"multi mask sets with \{([\d ]+)\} masks", open(log).read())
        if m and len(set(m.group(1).split())) == 1:
            return int(m.group(1).split()[0])
    return None


def main():
    parser = argparse.ArgumentParser(description="Table of the fastest algorithm per CPU")
    parser.add_argument(
        "--dir", action="append", default=[],
        help="Folder of one mode of one CPU and compiler (repeatable)",
    )
    parser.add_argument("--csv", default=None, help="Output CSV")
    parser.add_argument("--md", default=None, help="Output Markdown")
    parser.add_argument("--tex", default=None, help="Output LaTeX (tabular)")
    args = parser.parse_args()
    if not args.dir:
        parser.error("Provide --dir")

    rows = []
    for directory in sorted(args.dir, key=lambda d: platform_compiler_sort_key(
            platform_from_csv_path(os.path.join(d, "x.csv")))):
        label = platform_from_csv_path(os.path.join(directory, "x.csv"))
        row = {"cpu": infer_platform(label), "compiler": infer_compiler(label)}
        for prefix, suite in SUITES:
            path = os.path.join(directory, f"{suite}.csv")
            if not os.path.isfile(path):
                warn(f"{suite} missing in {directory}")
                continue
            variant, ns = fastest(path)
            row[f"{prefix}_fastest"] = benchmark_label(variant)
            row[f"{prefix}_ns"] = round(ns, 3)
            row[f"{prefix}_g_per_s"] = round(1.0 / ns, 2)
        masks = masks_per_set(directory)
        if masks and "multi_ns" in row:
            row["multi_ns_per_position"] = round(row["multi_ns"] * masks, 3)
        choices = for_each_choices(directory)
        row["for_each_kmer"] = benchmark_label(choices["kmer"]) if "kmer" in choices else ""
        row["for_each_spaced_kmer"] = (
            benchmark_label(choices["spaced_kmer"]) if "spaced_kmer" in choices else ""
        )
        rows.append(row)
    df = pd.DataFrame(rows)

    if args.csv:
        df.to_csv(args.csv, index=False)
        print(f"Wrote {args.csv}")

    header = {
        "cpu": "CPU", "compiler": "Compiler",
        "kmers_fastest": "k-mers: fastest", "kmers_ns": "ns", "kmers_g_per_s": "G/s",
        "single_fastest": "Spaced, one mask: fastest", "single_ns": "ns", "single_g_per_s": "G/s",
        "multi_fastest": "Spaced, 9 masks: fastest", "multi_ns": "ns", "multi_g_per_s": "G/s",
        "multi_ns_per_position": "ns per position",
        "for_each_kmer": "for_each_kmer()", "for_each_spaced_kmer": "for_each_spaced_kmer()",
    }
    columns = [c for c in header if c in df.columns]
    cells = df[columns].astype(str).values.tolist()
    md = "\n".join(
        ["| " + " | ".join(header[c] for c in columns) + " |",
         "|" + "|".join("---" for _ in columns) + "|"]
        + ["| " + " | ".join(r) + " |" for r in cells]
    ) + "\n"
    if args.md:
        with open(args.md, "w") as f:
            f.write(md)
        print(f"Wrote {args.md}")
    if args.tex:
        def tex(s):
            return s.replace("_", r"\_").replace("&", r"\&")
        with open(args.tex, "w") as f:
            f.write("\\begin{tabular}{" + "l" * 2 + "lrr" * 3 + "r" * ("multi_ns_per_position" in
                    columns) + "l" * 2 + "}\n")
            f.write(" & ".join(tex(header[c]) for c in columns) + " \\\\\n\\hline\n")
            for r in cells:
                f.write(" & ".join(tex(v) for v in r) + " \\\\\n")
            f.write("\\end{tabular}\n")
        print(f"Wrote {args.tex}")
    if not (args.csv or args.md or args.tex):
        print(md, end="")


if __name__ == "__main__":
    main()
