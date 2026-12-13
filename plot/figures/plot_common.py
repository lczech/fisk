#!/usr/bin/env python3

import argparse
import math
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as patheffects
import matplotlib.ticker as mticker
import numpy as np
import os
import re
import sys
from pathlib import Path
import matplotlib as mpl


# Hard coded font sizes across plots
mpl.rcParams.update({
    "font.size": 16, # base font
    "axes.labelsize": 16,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 12,
    "legend.title_fontsize": 15,
    # Titles of panels at the size of the axis labels, below that of the figure title ("large").
    "axes.titlesize": 16,
    # TrueType fonts in PDFs, with text that can be selected and searched, instead of Type 3 fonts.
    "pdf.fonttype": 42,
})


# The benchmark sink modes, which are the names of the result folders of each CPU and compiler, see
# scripts/run_benchmarks.sh.
SINKS = ("sum", "barrier", "write")


def platform_from_csv_path(csv_path: str) -> str:
    """The CPU and compiler of a result CSV, as a label, e.g. "Intel Core 7 240H, GCC 15" for
    results/Intel_Core_7_240H/GCC_15/sum/<suite>.csv, as scripts/run_benchmarks.sh writes them, and
    for results/Intel_Core_7_240H/GCC_15/DuoHash/best_of_3.csv, next to the sink folders. For
    other paths, such as the flat folders of the CI, it is the name of the folder of the CSV."""
    d = Path(csv_path).resolve().parent
    if d.name in SINKS or d.name == DUOHASH_FOLDER:
        d = d.parent
    elif not any((d / sink).is_dir() for sink in SINKS):
        return d.name
    return f"{d.parent.name}, {d.name}".replace("_", " ")


def require_distinct_runs(paths) -> None:
    """
    Stop unless the result files or folders `paths` of one plot are one run each, so that the plot
    merges none: no path twice; and with several, each in a results/<CPU>/<Compiler> folder (see
    platform_from_csv_path()) of a CPU of CPU_PLATFORMS and a compiler of COMPILER_ORDER, which give
    its name, color and position, one compiler folder per CPU and compiler family, one CPU per
    platform, and one sink mode among those in a sink folder. A single path can be of any CPU, such
    as a run of the CI, shown as "Other".
    """
    resolved = [Path(path).resolve() for path in paths]
    twice = sorted({str(p) for p in resolved if resolved.count(p) > 1})
    if twice:
        raise SystemExit(f"Given more than once: {twice}")
    if len(resolved) < 2:
        return
    folders, cpus, modes = {}, {}, set()
    for path in paths:
        folder = Path(path) if Path(path).is_dir() else Path(path).parent
        label = platform_from_csv_path(str(folder / "table.csv"))
        cpu, _, compiler = label.rpartition(", ")
        if not cpu or not compiler:
            raise SystemExit(f"{path} is not in a results/<CPU>/<Compiler> folder: unknown CPU")
        if infer_platform(label) == "Other":
            raise SystemExit(f"{path}: the CPU {cpu} is not in CPU_PLATFORMS of plot_common.py")
        if infer_compiler(label) == "Other":
            raise SystemExit(f"{path}: the compiler {compiler} is not in COMPILER_ORDER of "
                             "plot_common.py")
        folders.setdefault((infer_platform(label), infer_compiler(label)), set()).add(label)
        cpus.setdefault(infer_platform(label), set()).add(cpu)
        if folder.resolve().name in SINKS:
            modes.add(folder.resolve().name)
    for platform, names in cpus.items():
        if len(names) > 1:
            raise SystemExit(f"Several CPUs are the platform {platform}: {sorted(names)}; add them "
                             "to CPU_PLATFORMS and PLATFORM_ORDER in plot_common.py")
    for (platform, family), labels in folders.items():
        if len(labels) > 1:
            raise SystemExit(f"Several runs of {platform} with {family}: {sorted(labels)}")
    if len(modes) > 1:
        raise SystemExit(f"Results of several sink modes: {sorted(modes)}")


# Canonical CPU / compiler orderings, shared by every cross-CPU plot script, so that platforms and
# compilers appear in the same relative order across every chart in the project regardless of which
# script produced it. The platforms are CPU models where a family has several, and families
# otherwise, see CPU_PLATFORMS.
PLATFORM_ORDER = [
    "EPYC 9684X",
    "EPYC 9655",
    "Ryzen",
    "Xeon",
    "Core 7",
    "M1 Pro",
    "M1",
    "M2",
    "M3",
    "M5",
]

COMPILER_ORDER = [
    "Clang",
    "GCC",
]

# The colors of the platforms, by brand: green for AMD EPYC, orange for AMD Ryzen, blue for Intel,
# gray for Apple. Of the models of a family, the one in the summary plots has the brand color, and
# the others darker shades of it.
PLATFORM_COLORS = {
    "EPYC 9684X": "#05704b",  # dark green
    "EPYC 9655":  "#08aa72",  # green
    "Ryzen":      "#fb6516",  # orange
    "Xeon":       "#0874d1",  # blue
    "Core 7":     "#013364",  # dark blue
    "M1 Pro":     "#5f5f5f",  # dark gray
    "M1":         "#5f5f5f",  # dark gray
    "M2":         "#5f5f5f",  # dark gray
    "M3":         "#5f5f5f",  # dark gray
    "M5":         "#979797",  # gray
}

# The hatches of the compilers.
COMPILER_HATCHES = {
    "Clang": "",
    "GCC":   "///",
}

# The color of the compilers in the legends, where the colors are those of the CPUs: a gray of
# about their mean lightness, as no hue stands for a compiler.
COMPILER_GRAY = "#8C8C8C"


def color_for_platform(platform: str) -> str:
    """The color of a platform of PLATFORM_ORDER, gray for others."""
    return PLATFORM_COLORS.get(platform, "#b0b0b0")


def hatch_for_compiler(compiler: str) -> str:
    """The hatch of a compiler of COMPILER_ORDER, crosses for others."""
    return COMPILER_HATCHES.get(compiler, "xx")


# The platform of each CPU of results/, by the CPU in its label (see platform_from_csv_path()), one
# of PLATFORM_ORDER; any other CPU, such as that of a CI run, is "Other".
CPU_PLATFORMS = {
    "AMD EPYC 9684X": "EPYC 9684X",
    "AMD EPYC 9655": "EPYC 9655",
    "AMD Ryzen 7 Pro 4750U": "Ryzen",
    "Intel Xeon Platinum 8568Y": "Xeon",
    "Intel Core 7 240H": "Core 7",
    "Apple M1 Pro": "M1 Pro",
    "Apple M1": "M1",
    "Apple M2": "M2",
    "Apple M3": "M3",
    "Apple M5": "M5",
}


def infer_platform(raw_label: str) -> str:
    """The platform of a label of platform_from_csv_path(), such as "AMD EPYC 9684X, Clang 17":
    that of its CPU in CPU_PLATFORMS, or "Other"."""
    cpu = raw_label.rpartition(", ")[0] or raw_label
    return CPU_PLATFORMS.get(cpu, "Other")


def infer_compiler(raw_label: str) -> str:
    """Case-insensitive substring match of `raw_label` against COMPILER_ORDER, returning "Other"
    if none match. See infer_platform() for the label format."""
    s = raw_label.casefold()
    for comp in COMPILER_ORDER:
        if comp.casefold() in s:
            return comp
    return "Other"


def platform_compiler_sort_key(raw_label: str) -> tuple[int, int, str]:
    """Sort key for a raw platform/compiler label (e.g. of platform_from_csv_path()), ordering by
    PLATFORM_ORDER first, then COMPILER_ORDER, falling back to alphabetical for anything neither
    list recognizes. Used to keep platform axes in the same order across every cross-CPU chart,
    even in plots (like the packed k-mer comparison) that keep platform+compiler as one combined
    label rather than splitting them into separate color/hatch dimensions the way
    plot_bars_per_cpu.py does.
    """
    platform = infer_platform(raw_label)
    compiler = infer_compiler(raw_label)
    p_idx = PLATFORM_ORDER.index(platform) if platform in PLATFORM_ORDER else len(PLATFORM_ORDER)
    c_idx = COMPILER_ORDER.index(compiler) if compiler in COMPILER_ORDER else len(COMPILER_ORDER)
    return (p_idx, c_idx, raw_label)


# Messages on stderr, as in plot/helpers/log.sh for the shell scripts: warn() for something that is
# left out of a plot, such as a result table without the rows that the plot needs. The prefix is
# colored when stderr is a terminal, and plain in logs.
_WARN_PREFIX = "\033[1;33mWARNING:\033[0m" if sys.stderr.isatty() else "WARNING:"


def warn(message: str) -> None:
    print(f"{_WARN_PREFIX} {message}", file=sys.stderr)


def note(message: str) -> None:
    print(f"NOTE: {message}", file=sys.stderr)


def parse_case_fields(df: pd.DataFrame, column: str = "case") -> pd.DataFrame:
    """
    Split a "case" column of "key1=val1;key2=val2;..." into one new string column
    per key (e.g. "layout=msb;k=17" -> columns "layout"="msb", "k"="17").

    Values are left as strings; callers should convert the specific fields they
    need (e.g. `df["k"] = df["k"].astype(int)`), the same way the single-key
    "k=17"/"popcount=17"-style CSVs already do inline. A plain single-field case
    (no ";") still works, yielding just that one key's column.
    """
    df = df.copy()
    parsed = df[column].apply(
        lambda s: dict(part.split("=", 1) for part in s.split(";"))
    )
    keys = sorted({key for entry in parsed for key in entry})
    for key in keys:
        df[key] = parsed.apply(lambda entry: entry.get(key))
    return df


# -------------------------------------------------------------------------------------------------
#     Fixed Point and Coverage
# -------------------------------------------------------------------------------------------------

# The case at which the plots that average over cases compare their variants, for the fields that a
# suite has: k = 31, the ACGT encoding, the LSB layout, and the mask set W22L31 of the multi-mask
# suites, the fourth of their sets (benchmarks/main.cpp), whose masks are also those of the
# single-mask suites. All variants of fisk run in both layouts. The plots average only over the
# remaining fields, such as the masks of the single-mask suites, or the weights of the bit extract
# masks.
FIXED_POINT = {"k": "31", "encoding": "acgt", "layout": "lsb", "mask_set": "3"}

# The variants, by suite and name prefix, that have no rows at the fixed point by design, and that
# at_fixed_point() leaves out: the narrow-width helpers of the extraction from packed sequences,
# which run for k up to 29 only, and the external packers (EXTERNAL_PREFIXES), which run in the
# ACTG encoding only.
NOT_AT_FIXED_POINT = {
    "kmer_extract_packed_checked": ("bytewise_simd_narrow_width_",),
    "kmer_extract_packed_unchecked": ("bytewise_simd_narrow_width_",),
    "sequence_pack_unchecked": ("fastdna_", "cute_"),
}


def at_fixed_point(df: pd.DataFrame, keep=(), fixed: dict | None = None) -> pd.DataFrame:
    """
    The rows of `df` at the FIXED_POINT (or `fixed`), for each of its fields that the case of `df`
    has, except those in `keep`, such as a field that the plot shows on an axis or filters itself.
    Every case has all fields of its suite (see read_results_csv()); the fields that a suite does
    not have, and the "n/a" of kmer_clark, keep their rows. Stops if a variant has rows, but none
    at the fixed point, as it would vanish from the plot, per CPU and compiler, for the columns of
    `df` that tell them apart; except the NOT_AT_FIXED_POINT.
    """
    fixed = FIXED_POINT if fixed is None else fixed
    fields = df["case"].fillna("").astype(str).apply(
        lambda case: dict(part.split("=", 1) for part in case.split(";") if "=" in part)
    )
    matches = {
        field: fields.apply(lambda f: f.get(field, value) == value)
        for field, value in fixed.items() if field not in keep
    }
    keep_rows = pd.Series(True, index=df.index)
    for match in matches.values():
        keep_rows &= match
    by_design = pd.Series([
        str(benchmark).startswith(NOT_AT_FIXED_POINT.get(suite, ()))
        for suite, benchmark in zip(df["suite"], df["benchmark"])
    ], index=df.index)
    variant = [
        c for c in ("suite", "benchmark", "raw_label", "cpu", "platform", "compiler")
        if c in df.columns
    ]
    lost = set(map(tuple, df.loc[~by_design, variant].values)) - set(
        map(tuple, df.loc[keep_rows, variant].values)
    )
    if lost:
        raise SystemExit(f"No rows at the fixed point {fixed} for {sorted(lost)}")
    return df[keep_rows]


def case_without(case: str, fields=()) -> str:
    """The case string `case` without the `fields`, such as "encoding=actg" of
    "encoding=actg;layout=msb" without "layout"; unchanged without `fields`."""
    if not fields:
        return str(case)
    return ";".join(f"{k}={v}" for k, v in parse_case(str(case)).items() if k not in fields)


def require_complete_variants(df: pd.DataFrame, group=(), ignore=()) -> pd.DataFrame:
    """
    Stop if a variant lacks some of the cases of the others, so that the mean of each variant is
    over the same cases: within each group of the `group` columns (such as the CPU and compiler),
    every variant needs a row for each case that any variant there has. The case fields in `ignore`
    are left out of the comparison, such as the one that prefer_case() chose per variant. Returns
    `df`.
    """
    groups = df.groupby(list(group), dropna=False) if group else [((), df)]
    for key, rows in groups:
        cases = set(rows["case"].map(lambda c: case_without(c, ignore)))
        for benchmark, b_rows in rows.groupby("benchmark"):
            missing = cases - set(b_rows["case"].map(lambda c: case_without(c, ignore)))
            if missing:
                where = f" ({', '.join(map(str, key))})" if group else ""
                raise SystemExit(
                    f"{benchmark}{where} lacks {len(missing)} of the {len(cases)} cases of the "
                    f"others, such as {sorted(missing)[0]!r}, so its mean would be over other cases"
                )
    return df


def prefer_case(df: pd.DataFrame, preference: str, group=()) -> pd.DataFrame:
    """
    The rows of each variant at one value of a case field, `preference` such as "layout=lsb", where
    the variant has it, and otherwise at the one other value of that field that it has, within each
    group of the `group` columns (such as the CPU and compiler). This is for variants that exist in
    one value of the field only, such as the external packers, which have one layout each; no rows
    of different values are averaged, and none are dropped without notice. Stops if a variant lacks
    the field, has several other values and not the preferred one, as the choice among them would
    be arbitrary, or has cases of the other fields that the chosen value does not cover.
    """
    field, sep, value = preference.partition("=")
    if not sep or not field or not value:
        raise SystemExit(f"Invalid case preference {preference!r}, expected e.g. 'layout=lsb'")
    values = df["case"].map(lambda c: parse_case(str(c)).get(field))
    others = df["case"].map(lambda c: case_without(c, (field,)))
    keep = pd.Series(False, index=df.index)
    for key, rows in df.groupby([*group, "benchmark"], dropna=False):
        have = set(values[rows.index])
        if None in have:
            raise SystemExit(f"{key}: rows without the case field {field!r} of {preference!r}")
        chosen = value if value in have else (have.pop() if len(have) == 1 else None)
        if chosen is None:
            raise SystemExit(
                f"{key}: no rows with {preference!r}, and several other values of {field!r}: "
                f"{sorted(have)}"
            )
        kept = rows.index[values[rows.index] == chosen]
        if set(others[kept]) != set(others[rows.index]):
            raise SystemExit(
                f"{key}: {field}={chosen} does not cover all cases of the other fields, such as "
                f"{sorted(set(others[rows.index]) - set(others[kept]))[0]!r}"
            )
        keep[kept] = True
    return df[keep]


# -------------------------------------------------------------------------------------------------
#     DuoHash
# -------------------------------------------------------------------------------------------------

# The folder of the results of the external DuoHash benchmark in each CPU/compiler folder, next to
# the sink folders; the plots read its best_of_3.csv (results/README.md).
DUOHASH_FOLDER = "DuoHash"

# The mask sets of the DuoHash results, in the order of the multi-mask sets of fisk's benchmarks
# (benchmarks/main.cpp), whose index is the `mask_set` field of their cases.
DUOHASH_MASK_SETS = ["W10L15", "W14L31", "W18L31", "W22L31", "W26L31", "W32L45"]

# The suites of the DuoHash results, one mask of each set and all masks of each set, by their
# names here.
DUOHASH_SUITES = {"single": "duohash_single", "multi": "duohash_multi"}

# The length of the reads of the DuoHash benchmark, which are all of the same length (the benchmark
# program of our fork, example/benchmark.cpp, generates them).
DUOHASH_READ_LENGTH = 150


def duohash_runs(path) -> list:
    """The run folders of fisk next to the DuoHash table `path`, of each sink mode that the CPU and
    compiler have, whose logs have the numbers of masks of the mask sets, as DuoHash has no log of
    its own; stops without any."""
    runs = [Path(path).parent.parent / sink for sink in SINKS]
    runs = [run for run in runs if run.is_dir()]
    if not runs:
        raise SystemExit(f"{path}: no run of fisk next to it, whose log has the numbers of masks")
    return runs


def read_duohash_csv(path, runs=False) -> pd.DataFrame:
    """
    The rows of a DuoHash best_of_3.csv in the shape of the suites: its suites as in
    DUOHASH_SUITES, and the mask set of its case, such as "W22L31", as "mask_set=3;span=31", with
    the index of DUOHASH_MASK_SETS. The times are per spaced k-mer with one mask, and per position
    with all masks of the set, as in read_results_csv(), see below. The file has none of the other
    columns of the suites. Stops on an unknown suite or mask set, and on a file that is not a
    best_of_3.csv with the columns of scripts/duohash_best_of_3.py, each (suite, case, benchmark)
    once and positive times. With `runs`, also one of its runs, run1.csv to run3.csv, which have
    the same columns.

    The benchmark program of our fork divides its time by the number of input bases (and seeds),
    but a read of L bases has only L - span + 1 spaced k-mers per seed, which is what the suites of
    fisk count. With its short reads, the two units differ by L / (L - span + 1), which is 1.25 for
    span 31 and 1.42 for span 45: without the conversion, DuoHash would look faster than it is,
    and the figures and tables would compare times per different things. The conversion is exact,
    without a rerun, as all reads have the same length and all masks of a set the same span. The
    times of all masks of a set are then multiplied by the number of its masks, from the logs of
    the runs of fisk next to it, see duohash_runs(), which have the same mask sets. The unit is
    ours, not that of the DuoHash program, which reports total times only. All else in the time
    stays: the reads are 150 bases, and the methods allocate and store all results per read.
    """
    if Path(path).name != "best_of_3.csv" and not (
        runs and re.fullmatch(r"run[123]\.csv", Path(path).name)
    ):
        raise SystemExit(f"{path}: the DuoHash results to plot are best_of_3.csv, not the runs")
    df = pd.read_csv(path)
    if list(df.columns) != ["suite", "case", "benchmark", "ns_per_op"]:
        raise SystemExit(f"{path}: columns {list(df.columns)}, expected those of the runs")
    if df.duplicated(["suite", "case", "benchmark"]).any() or not (df["ns_per_op"] > 0).all():
        raise SystemExit(f"{path}: rows given more than once, or times that are not positive")
    unknown = sorted(set(df["suite"]) - set(DUOHASH_SUITES)) + sorted(
        set(df["case"]) - set(DUOHASH_MASK_SETS)
    )
    if unknown:
        raise SystemExit(f"Unknown DuoHash suites or mask sets in {path}: {unknown}")
    df["suite"] = df["suite"].map(DUOHASH_SUITES)
    spans = df["case"].str.split("L").str[1].astype(int)
    df["ns_per_op"] *= DUOHASH_READ_LENGTH / (DUOHASH_READ_LENGTH - spans + 1)
    multi = df["suite"] == DUOHASH_SUITES["multi"]
    counts = {name: masks_per_position(duohash_runs(path), str(DUOHASH_MASK_SETS.index(name)))
              for name in df.loc[multi, "case"].unique()}
    df.loc[multi, "ns_per_op"] *= df.loc[multi, "case"].map(counts)
    df["case"] = df["case"].map(
        lambda name: f"mask_set={DUOHASH_MASK_SETS.index(name)};span={name.split('L')[1]}"
    )
    return df


# -------------------------------------------------------------------------------------------------
#     Callback Forms
# -------------------------------------------------------------------------------------------------

# The forms in which the k-mer variants hand their k-mers to the callback: "scalars", one k-mer per
# call, and "vectors", one SIMD vector of k-mers per call. Figures never mix them.
CALLBACK_FORMS = ("scalars", "vectors")

# The suites whose variants hand k-mers to a callback, by prefix or name, see callback_form().
CALLBACK_SUITE_PREFIXES = ("kmer_extract_", "spaced_kmer_extract_")
CALLBACK_SUITES = {
    "kmer_clark", "genome_sweep", "for_each_scaling", "for_each_kmer",
    "for_each_spaced_kmer_single", "for_each_spaced_kmer_multi", "for_each_kmer_canonical",
    "for_each_spaced_kmer_canonical",
}

# The suites without a callback: the bit extraction, the character encoders, the packing, and the
# DuoHash suites, see read_duohash_csv().
NO_CALLBACK_SUITES = {
    "bit_extract_weights", "bit_extract_blocks", "char_encoder",
    "sequence_pack_checked", "sequence_pack_unchecked", "duohash_single", "duohash_multi",
}


def callback_form(suite: str, benchmark: str, case: str) -> str | None:
    """
    The callback form of one row, one of CALLBACK_FORMS, or None for a suite without a callback;
    the only place that reads the form. In the suites of the wrappers with a `callback` field in
    their case, such as for_each_scaling and for_each_kmer, it is that field. Elsewhere, it is the
    suffix of the variant name: the SIMD variants end in `_scalars` or `_vectors`, and the scalar
    ones, without a suffix, call back with one k-mer at a time. The for_each rows are classified by
    their callback, also on CPUs where for_each picks a scalar loop, which then calls a vector
    callback with one k-mer at a time. The packing rows of genome_sweep have no callback. Stops on a
    SIMD name without a form, or on a suite without a rule.
    """
    if suite in NO_CALLBACK_SUITES:
        return None
    fields = dict(part.split("=", 1) for part in str(case).split(";") if "=" in part)
    if "callback" in CASE_FIELDS.get(suite, {}):
        form = fields.get("callback")
        if form not in CALLBACK_FORMS:
            raise SystemExit(
                f"Unknown callback form {form!r} of {benchmark} in {suite}, expected one of "
                f"{CALLBACK_FORMS}"
            )
        return form
    if suite == "genome_sweep" and fields.get("kind") == "pack":
        return None
    if suite in CALLBACK_SUITES or suite.startswith(CALLBACK_SUITE_PREFIXES):
        for form in CALLBACK_FORMS:
            if benchmark.endswith("_" + form):
                return form
        if "simd" in benchmark.split("_"):
            raise SystemExit(f"SIMD variant without a callback form: {benchmark} in {suite}")
        return "scalars"
    raise SystemExit(f"No callback form rule for the suite {suite!r} (variant {benchmark})")


def callback_forms(df: pd.DataFrame) -> pd.Series:
    """The callback_form() of each row of `df`, which needs the columns suite, benchmark, case."""
    return pd.Series(
        [callback_form(s, b, c) for s, b, c in zip(df["suite"], df["benchmark"], df["case"])],
        index=df.index, dtype=object,
    )


def select_callback_form(df: pd.DataFrame, form: str) -> pd.DataFrame:
    """The rows of `df` with the callback form `form`, and those of suites without a callback."""
    if form not in CALLBACK_FORMS:
        raise ValueError(f"Unknown callback form {form!r}, expected one of {CALLBACK_FORMS}")
    forms = callback_forms(df)
    return df[(forms == form) | forms.isna()]


def require_callback_form(df: pd.DataFrame, form: str) -> None:
    """Stop if a row of `df` has a callback form other than `form`: figures never mix them."""
    forms = callback_forms(df)
    other = df[forms.notna() & (forms != form)]
    if not other.empty:
        raise SystemExit(
            f"Rows of another callback form than {form!r}, such as {other['benchmark'].iloc[0]} "
            f"in {other['suite'].iloc[0]}: figures show one form only"
        )


def for_each_suite(suite: str) -> tuple[str, str] | None:
    """
    The suite of the wrapper that runs the loops of `suite`, a suite of the direct calls such as
    kmer_extract_packed_unchecked, and the prefix of its rows of the input and check of `suite`, such
    as ("for_each_kmer", "for_each_kmer_packed_unchecked_"), or None for other suites:
    for_each_kmer for the k-mers, for_each_spaced_kmer_multi for all masks at once, and
    for_each_spaced_kmer_single for one mask at a time, also for the span sweeps.
    """
    match = re.fullmatch(r"(spaced_)?kmer_extract_(ascii|packed)_((?:un)?checked)(_[a-z]+)?", suite)
    if not match:
        return None
    spaced, inp, check, masks = match.groups()
    if not spaced:
        kind, wrapper = "kmer", "for_each_kmer"
    else:
        kind = "spaced_kmer"
        wrapper = "for_each_spaced_kmer_" + ("multi" if masks == "_multi" else "single")
    return wrapper, f"for_each_{kind}_{inp}_{check}_"


def for_each_algorithm(csv_path: str, suite: str) -> str | None:
    """
    The algorithm that for_each_kmer() or for_each_spaced_kmer() runs for `suite`, a suite of the
    direct calls such as kmer_extract_packed_unchecked, on the CPU and compiler of `csv_path`, such
    as "chunked_simd_avx2" or "bytewise_scalar_pext", or None if the run does not record it. It is
    in the variant names of the suite of the wrapper next to it, see for_each_suite(). The choice is
    the same for all k, masks, and callback forms. Stops if the run names more than one algorithm.
    """
    wrapper = for_each_suite(suite)
    if wrapper is None:
        return None
    path = Path(csv_path).parent / f"{wrapper[0]}.csv"
    if not path.is_file():
        return None
    pattern = rf"^{wrapper[1]}([a-z0-9_]+)$"
    found = set(read_results_csv(path)["benchmark"].astype(str).str.extract(pattern)[0].dropna())
    if len(found) > 1:
        raise SystemExit(f"More than one for_each algorithm for {suite} in {path}: {sorted(found)}")
    return found.pop() if found else None


def for_each_time(
    df: pd.DataFrame, prefix: str, form: str, fixed: dict | None = None
) -> tuple[str, float]:
    """
    The row of a wrapper in `df`, a table of a suite of the wrappers such as for_each_kmer.csv, of
    the rows whose name starts with `prefix` (see for_each_suite()) and with the callback `form`,
    as (its name, its mean time in ns over its cases at the FIXED_POINT, or `fixed`): one mask at a
    time, the mean over the masks, or with "mask" in `fixed`, that mask only. The scalars and
    vectors rows share one name; only the `callback` field of their cases tells them apart. Stops
    unless the rows are of one name, over the same cases as the other rows of `df` with `form`;
    the baselines of the suites of the canonical functions have one k-mer per call only.
    """
    suite = df["suite"].iloc[0]
    df = at_fixed_point(df, fixed=fixed)
    df = require_complete_variants(df[callback_forms(df) == form])
    df = df[df["benchmark"].str.startswith(prefix)]
    if df["benchmark"].nunique() != 1:
        raise SystemExit(
            f"{suite}.csv: expected the rows of one {prefix}* with {form}, got "
            f"{sorted(df['benchmark'].unique())}"
        )
    return df["benchmark"].iloc[0], df["ns_per_op"].mean()


def variant_for(algorithm: str, form: str, present) -> str:
    """
    The variant name of `algorithm`, see for_each_algorithm(), with the callback form `form`, which
    must be in `present`: the SIMD algorithms carry the form as a suffix; the scalar ones have one
    name, which calls back with one k-mer at a time. Stops if there is no such variant.
    """
    if form not in CALLBACK_FORMS:
        raise ValueError(f"Unknown callback form {form!r}, expected one of {CALLBACK_FORMS}")
    if "simd" in algorithm.split("_"):
        name = f"{algorithm}_{form}"
    elif form == "scalars":
        name = algorithm
    else:
        raise SystemExit(f"The scalar algorithm {algorithm} has no variant with the form {form!r}")
    if name not in present:
        raise SystemExit(f"No variant {name} for the for_each algorithm {algorithm}")
    return name


def require_unique_variants(df: pd.DataFrame) -> None:
    """
    Stop if a variant name is in more than one suite of `df`, such as the chunked SIMD variants of
    the checked and the unchecked suite of a pair: plotting them under one name would average them.
    """
    suites = df.groupby("benchmark")["suite"].nunique()
    shared = sorted(suites[suites > 1].index)
    if shared:
        raise SystemExit(
            f"Variants in more than one suite, which would be averaged: {', '.join(shared)}. "
            "Plot the suites separately."
        )


# -------------------------------------------------------------------------------------------------
#     Result Tables
# -------------------------------------------------------------------------------------------------

# The columns of the table of a suite, as benchmarks/microbench.hpp writes them.
RESULT_COLUMNS = [
    "suite", "case", "benchmark", "sink", "ns_per_op", "ns_per_op_median", "ns_per_op_mean",
    "rounds", "repeats",
]

# The suites that use none of the sink strategies of benchmarks/sink.hpp, whose sink column is
# "none" in every sink mode (kNoSinkName in benchmarks/microbench.hpp).
NO_SINK_SUITES = {"sequence_pack_checked", "sequence_pack_unchecked", "kmer_clark"}

# The repeats of each timing (benchmarks/main.cpp): 5, and 3 for the genome sweep.
SUITE_REPEATS = {"genome_sweep": 3}
DEFAULT_REPEATS = 5

# The case fields of each suite, with their values: a set of them, int for whole numbers, or str
# for any text. Every case of a suite has exactly these fields, except that the packing rows of the
# genome sweep (kind=pack) have no estimate; kmer_clark has none, its case is "n/a".
_ENCODINGS = {"acgt", "actg"}
_LAYOUTS = {"lsb", "msb"}
CASE_FIELDS = {
    "bit_extract_blocks": {"runs": int},
    "bit_extract_weights": {"popcount": int},
    "char_encoder": {"encoding": _ENCODINGS},
    "for_each_kmer": {"callback": set(CALLBACK_FORMS), "k": int},
    "for_each_spaced_kmer_single": {"callback": set(CALLBACK_FORMS), "mask": int},
    "for_each_spaced_kmer_multi": {"callback": set(CALLBACK_FORMS), "mask_set": int},
    "for_each_kmer_canonical": {"callback": set(CALLBACK_FORMS), "k": int},
    "for_each_spaced_kmer_canonical": {"callback": set(CALLBACK_FORMS), "mask": int},
    "for_each_scaling": {"callback": set(CALLBACK_FORMS), "length": int},
    "genome_sweep": {
        "input": {"ascii", "packed"},
        "kind": {"kmers", "spaced_kmers", "spaced_kmers_multi", "pack"},
        "estimate": str,
    },
    "kmer_clark": {},
}
for _check in ("checked", "unchecked"):
    CASE_FIELDS[f"kmer_extract_ascii_{_check}"] = {
        "encoding": _ENCODINGS, "layout": _LAYOUTS, "k": int,
    }
    CASE_FIELDS[f"kmer_extract_packed_{_check}"] = {"layout": _LAYOUTS, "k": int}
    CASE_FIELDS[f"sequence_pack_{_check}"] = {"encoding": _ENCODINGS, "layout": _LAYOUTS}
    for _input in ("ascii", "packed"):
        _prefix = f"spaced_kmer_extract_{_input}_{_check}"
        CASE_FIELDS[f"{_prefix}_single"] = {"layout": _LAYOUTS, "mask": int}
        CASE_FIELDS[f"{_prefix}_multi"] = {"layout": _LAYOUTS, "mask_set": int, "span": int}
        CASE_FIELDS[f"{_prefix}_spans"] = {"layout": _LAYOUTS, "span": int}


def parse_case(case: str) -> dict:
    """The fields of a case such as "encoding=acgt;layout=lsb;k=31", as a dict; raises a ValueError
    on a part without "=", an empty name, or a field given twice."""
    fields = {}
    for part in case.split(";"):
        key, sep, value = part.partition("=")
        if not sep or not key or key in fields:
            raise ValueError(f"malformed or repeated field {part!r} in the case {case!r}")
        fields[key] = value
    return fields


def read_results_csv(path) -> pd.DataFrame:
    """
    The table of one suite, as pd.read_csv() reads it, after checking that it is one that the
    benchmarks wrote, and stopping otherwise: the RESULT_COLUMNS; the one suite of its file name;
    each (case, benchmark) once; every case with exactly the CASE_FIELDS of the suite, with valid
    values; the sink of the folder of the file (sum, barrier, or write), or one of them for the
    whole file in another folder, such as those of the CI, and "none" for the NO_SINK_SUITES; the
    repeats of the suite; and positive times.

    The rows of all masks of a set at once, which the benchmarks time per spaced k-mer, that is,
    per mask and position, are per position here: their times are multiplied by the number of
    masks of their set, from the log of the run, see masks_per_position(). These are the suites
    with a mask_set field, and the rows of the genome sweep with kind=spaced_kmers_multi, which run
    the single masks, the mask set of the FIXED_POINT.
    """
    path = Path(path)
    df = pd.read_csv(path)

    def fail(message):
        raise SystemExit(f"{path}: {message}")

    if list(df.columns) != RESULT_COLUMNS:
        fail(f"columns {list(df.columns)}, expected {RESULT_COLUMNS}")
    if df.empty:
        fail("no rows")
    suites = list(df["suite"].unique())
    if suites != [path.stem]:
        fail(f"suites {suites}, expected only {path.stem!r}, its file name")
    suite = path.stem
    if suite not in CASE_FIELDS:
        fail(f"unknown suite {suite!r}; add its case fields to CASE_FIELDS in plot_common.py")
    duplicates = df[df.duplicated(["case", "benchmark"], keep=False)]
    if not duplicates.empty:
        fail(f"rows given more than once: {duplicates[['case', 'benchmark']].values[:3].tolist()}")

    expected = CASE_FIELDS[suite]
    for case in df["case"].unique():
        # pandas reads the "n/a" of the suites without case fields as missing.
        if not expected:
            if not pd.isna(case):
                fail(f"case {case!r}, expected n/a")
            continue
        try:
            fields = parse_case(str(case))
        except ValueError as error:
            fail(error)
        required = set(expected)
        if suite == "genome_sweep" and fields.get("kind") == "pack":
            required.discard("estimate")
        if set(fields) != required:
            fail(f"case {case!r} has the fields {sorted(fields)}, expected {sorted(required)}")
        for field, value in fields.items():
            allowed = expected[field]
            valid = (
                value.isdigit() if allowed is int else bool(value) if allowed is str
                else value in allowed
            )
            if not valid:
                fail(f"case {case!r} has an unexpected {field} {value!r}")

    sinks = set(df["sink"])
    if suite in NO_SINK_SUITES:
        if sinks != {"none"}:
            fail(f"sinks {sorted(sinks)}, expected none for a suite without a sink")
    elif path.parent.name in SINKS:
        if sinks != {path.parent.name}:
            fail(f"sinks {sorted(sinks)}, expected {path.parent.name}, its folder")
    elif len(sinks) != 1 or not sinks <= set(SINKS):
        fail(f"sinks {sorted(sinks)}, expected one of {list(SINKS)}")
    repeats = SUITE_REPEATS.get(suite, DEFAULT_REPEATS)
    if set(df["repeats"]) != {repeats}:
        fail(f"repeats {sorted(set(df['repeats']))}, expected {repeats}")
    times = df[["ns_per_op", "ns_per_op_median", "ns_per_op_mean"]]
    if not (times > 0).all().all() or not (df["rounds"] > 0).all():
        fail("times or rounds that are not positive")

    # The mask set of each row of all masks at once, see above, and None for the other rows.
    if "mask_set" in expected:
        sets = df["case"].map(lambda case: parse_case(case)["mask_set"])
    elif suite == "genome_sweep":
        sets = df["case"].map(lambda case: FIXED_POINT["mask_set"]
                              if parse_case(case)["kind"] == "spaced_kmers_multi" else None)
    else:
        return df
    multi = sets.notna()
    counts = {s: masks_per_position([path], s) for s in sets[multi].unique()}
    df.loc[multi, times.columns] = times[multi].mul(sets[multi].map(counts), axis=0)
    return df


# -------------------------------------------------------------------------------------------------
#     Plot Modes
# -------------------------------------------------------------------------------------------------

# Each plot comes in up to three modes, from the hand-picked variants of the manuscript to all of
# them. The lists are across all suites, so not all of their variants are in every table.
#  - "main": the few recommended algorithms and approaches, for the main manuscript;
#  - "supp": the variants for the supplement, with more algorithms for comparison and more detail;
#  - "full": every variant of the tables, unfiltered, to see what there is.
# The plot scripts take --mode, see add_mode_arg(), and the plot-all scripts name their outputs
# after it, as <name>_<mode>.
PLOT_MODES = ["main", "supp", "full"]

# The variants of the supplement.
BENCHMARKS_SUPP = [
    # Bit extract implementations
    "naive",
    "pext",
    "rolling_scalar_pext",
    "bytewise_scalar_pext",
    "pext_scalar",
    "bit_loop",
    "rolling_scalar_bit_loop",
    "bytewise_scalar_bit_loop",
    # "split32",
    "byte_lookup",
    "rolling_scalar_byte_lookup",
    "bytewise_scalar_byte_lookup",
    "block_shift",
    "rolling_scalar_block_shift",
    "bytewise_scalar_block_shift",
    "block_shift_unrolled2",
    "rolling_scalar_block_shift_unrolled2",
    "bytewise_scalar_block_shift_unrolled2",
    "block_shift_unrolled4",
    "rolling_scalar_block_shift_unrolled4",
    "bytewise_scalar_block_shift_unrolled4",
    "block_shift_unrolled8",
    "rolling_scalar_block_shift_unrolled8",
    "bytewise_scalar_block_shift_unrolled8",
    "butterfly",
    "rolling_scalar_butterfly",
    "bytewise_scalar_butterfly",
    # "instlatx",
    # "zp7",

    # simd implementations
    "compute_spaced_kmer_hash_simd_nt_sse2",
    "compute_spaced_kmer_hash_simd_bt_sse2",
    "compute_spaced_kmer_hash_simd_nt_avx2",
    "compute_spaced_kmer_hash_simd_bt_avx2",
    "compute_spaced_kmer_hash_simd_nt_scalar",
    "compute_spaced_kmer_hash_simd_bt_scalar",

    # Extract / seq enc
    "reextract_scalar_ascii",
    "rolling_scalar_ascii",
    "reextract_scalar_ifs",
    "rolling_scalar_ifs",
    "reextract_scalar_switch",
    "rolling_scalar_switch",
    "reextract_scalar_table",
    "rolling_scalar_table",
    "pack_then_bytewise_scalar",
    "rolling_simd_scalar_scalars",
    "rolling_simd_sse2_scalars",
    "rolling_simd_avx2_scalars",
    "rolling_simd_avx512_scalars",
    "rolling_simd_neon_scalars",
    "chunked_scalar_threadlocal",
    "chunked_scalar",
    "chunked_simd_scalar_vectors",
    "chunked_simd_scalar_scalars",
    "chunked_simd_sse2_vectors",
    "chunked_simd_sse2_scalars",
    "chunked_simd_avx2_vectors",
    "chunked_simd_avx2_scalars",
    "chunked_simd_avx512_vectors",
    "chunked_simd_avx512_scalars",
    "chunked_simd_neon_vectors",
    "chunked_simd_neon_scalars",

    # Kmer spaced, from text and from packed sequences
    "rolling_simd_butterfly_sse2_vectors",
    "bytewise_simd_butterfly_sse2_vectors",
    "rolling_simd_butterfly_sse2_scalars",
    "bytewise_simd_butterfly_sse2_scalars",
    "rolling_simd_block_shift_sse2_vectors",
    "bytewise_simd_block_shift_sse2_vectors",
    "rolling_simd_block_shift_sse2_scalars",
    "bytewise_simd_block_shift_sse2_scalars",
    "rolling_simd_butterfly_avx2_vectors",
    "bytewise_simd_butterfly_avx2_vectors",
    "rolling_simd_butterfly_avx2_scalars",
    "bytewise_simd_butterfly_avx2_scalars",
    "rolling_simd_block_shift_avx2_vectors",
    "bytewise_simd_block_shift_avx2_vectors",
    "rolling_simd_block_shift_avx2_scalars",
    "bytewise_simd_block_shift_avx2_scalars",
    "rolling_simd_butterfly_avx512_vectors",
    "bytewise_simd_butterfly_avx512_vectors",
    "rolling_simd_butterfly_avx512_scalars",
    "bytewise_simd_butterfly_avx512_scalars",
    "rolling_simd_block_shift_avx512_vectors",
    "bytewise_simd_block_shift_avx512_vectors",
    "rolling_simd_block_shift_avx512_scalars",
    "bytewise_simd_block_shift_avx512_scalars",
    "rolling_simd_butterfly_neon_vectors",
    "bytewise_simd_butterfly_neon_vectors",
    "rolling_simd_butterfly_neon_scalars",
    "bytewise_simd_butterfly_neon_scalars",
    "rolling_simd_block_shift_neon_vectors",
    "bytewise_simd_block_shift_neon_vectors",
    "rolling_simd_block_shift_neon_scalars",
    "bytewise_simd_block_shift_neon_scalars",
    "rolling_simd_pext_vectors",
    "bytewise_simd_pext_vectors",
    "rolling_simd_pext_scalars",
    "bytewise_simd_pext_scalars",
    "rolling_simd_butterfly_scalar_vectors",
    "bytewise_simd_butterfly_scalar_vectors",
    "rolling_simd_butterfly_scalar_scalars",
    "bytewise_simd_butterfly_scalar_scalars",
    "rolling_simd_block_shift_scalar_vectors",
    "bytewise_simd_block_shift_scalar_vectors",
    "rolling_simd_block_shift_scalar_scalars",
    "bytewise_simd_block_shift_scalar_scalars",
    "chunked_scalar_pext",
    "chunked_scalar_butterfly",
    "chunked_simd_butterfly_sse2_scalars",
    "chunked_simd_butterfly_avx2_scalars",
    "chunked_simd_butterfly_avx512_scalars",
    "chunked_simd_butterfly_neon_scalars",
    "chunked_simd_butterfly_scalar_scalars",
    "chunked_simd_butterfly_sse2_vectors",
    "chunked_simd_butterfly_avx2_vectors",
    "chunked_simd_butterfly_avx512_vectors",
    "chunked_simd_butterfly_neon_vectors",
    "chunked_simd_butterfly_scalar_vectors",
    "pack_then_bytewise_scalar_butterfly",

    # DuoHash, with its naive as above
    "FSH",
    "ISSH",
    "FSH_multi",
    "MISSH_v1",
    "MISSH_col",
    "MISSH_col_parallel",
    "MISSH_row",

]

# The variants of the main manuscript, a subset of those of the supplement.
BENCHMARKS_MAIN = [
    # Bit extract implementations
    "naive",
    "pext",
    "chunked_scalar_pext",
    "bytewise_scalar_pext",
    "pext_scalar",
    # "bit_loop",
    # "rolling_scalar_bit_loop",
    # "bytewise_scalar_bit_loop",
    # "split32",
    # "byte_lookup",
    # "rolling_scalar_byte_lookup",
    # "bytewise_scalar_byte_lookup",
    # "block_shift",
    # "rolling_scalar_block_shift",
    # "bytewise_scalar_block_shift",
    # "block_shift_unrolled2",
    # "rolling_scalar_block_shift_unrolled2",
    # "bytewise_scalar_block_shift_unrolled2",
    # "block_shift_unrolled4",
    # "rolling_scalar_block_shift_unrolled4",
    # "bytewise_scalar_block_shift_unrolled4",
    # "block_shift_unrolled8",
    # "rolling_scalar_block_shift_unrolled8",
    # "bytewise_scalar_block_shift_unrolled8",
    "butterfly",
    "chunked_scalar_butterfly",
    "bytewise_scalar_butterfly",
    # "instlatx",
    # "zp7",


    # Extract / seq enc
    # k-mers from ASCII: the textbook loops (with the table encoder), and the chunked loops, which
    # for_each_kmer() runs
    "reextract_scalar_table",
    "rolling_scalar_table",
    "chunked_scalar",
    "chunked_simd_sse2_scalars",
    "chunked_simd_sse2_vectors",
    "chunked_simd_avx2_scalars",
    "chunked_simd_avx2_vectors",
    "chunked_simd_avx512_scalars",
    "chunked_simd_avx512_vectors",
    "chunked_simd_neon_scalars",
    "chunked_simd_neon_vectors",
    # "pack_then_bytewise_scalar",

    # Kmer spaced. Both forms: the vectors, and their single spaced k-mers, as the scalar
    # techniques hand them out.
    "chunked_simd_butterfly_sse2_vectors",
    "bytewise_simd_butterfly_sse2_vectors",
    "chunked_simd_butterfly_sse2_scalars",
    "bytewise_simd_butterfly_sse2_scalars",
    "chunked_simd_butterfly_avx2_vectors",
    "bytewise_simd_butterfly_avx2_vectors",
    "chunked_simd_butterfly_avx2_scalars",
    "bytewise_simd_butterfly_avx2_scalars",
    "chunked_simd_butterfly_avx512_vectors",
    "bytewise_simd_butterfly_avx512_vectors",
    "chunked_simd_butterfly_avx512_scalars",
    "bytewise_simd_butterfly_avx512_scalars",
    "chunked_simd_butterfly_neon_vectors",
    "bytewise_simd_butterfly_neon_vectors",
    "chunked_simd_butterfly_neon_scalars",
    "bytewise_simd_butterfly_neon_scalars",
]

# The labels of the variants whose name is not made of the parts of VARIANT_PARTS, such as
# benchmark-local and external code; more of them in the Sequence Packing section. All others are
# labeled by variant_label(), see benchmark_label().
BENCHMARK_RENAMES = {
    "naive"                     : "Naive",
    "missh"                     : "MISSH (our re-implementation)",
    "clark_original"            : "CLARK-S original",
    "clark_improved"            : "CLARK-S improved",
    "pack_then_bytewise_scalar" : "Pack, then bytewise scalar",
    "pack_then_bytewise_scalar_butterfly" : "Pack, then bytewise butterfly",
    "FSH_multi"                 : "FSH multi",
    "MISSH_v1"                  : "MISSH v1",
    "MISSH_col"                 : "MISSH col",
    "MISSH_col_parallel"        : "MISSH col parallel",
    "MISSH_row"                 : "MISSH row",
    # The ways to get the canonical k-mers and spaced k-mers without the canonical functions, see
    # benchmarks/rc_baselines.hpp.
    "rolling_both_strands"      : "Rolling,\nboth strands",
    "rc_per_kmer"               : "RC of each\nk-mer",
    "by_hand"                   : "RC of each\nspaced k-mer",
    "two_passes"                : "Two passes",
}

# The words of the parts of the variant names, per slot of the naming scheme, in the order of the
# slots in a name: algorithm, technique, encoder or extractor, internal helper, arch, and the form
# of the callback or other detail. A name uses any of the slots, each at most once.
VARIANT_PARTS = {
    "algorithm": {
        "rolling"   : "rolling",
        "reextract" : "re-extract",
        "bytewise"  : "bytewise",
        "chunked"   : "chunked",
    },
    "technique": {
        "scalar" : "scalar",
        "simd"   : "SIMD",
    },
    "encoder": {
        # Character encoders
        "ascii"           : "ASCII bit trick",
        "ascii_checked"   : "ASCII bit trick, checked",
        "ascii_unchecked" : "ASCII bit trick, unchecked",
        "ifs"             : "if",
        "switch"          : "switch",
        "table"           : "lookup table",
        # Word encoders
        "butterfly"     : "butterfly",
        "direct"    : "Direct",
        "direct_x1" : "Direct ×1",
        "direct_x2" : "Direct ×2",
        "direct_x4" : "Direct ×4",
        "fold"          : "fold",
        # Bit extraction
        "pext"                  : "PEXT",
        "bit_loop"              : "bit loop",
        "split32"               : "split32",
        "byte_lookup"           : "byte lookup",
        "block_shift"           : "block shift",
        "block_shift_unrolled1" : "block shift (1x unrolled)",
        "block_shift_unrolled2" : "block shift (2x unrolled)",
        "block_shift_unrolled4" : "block shift (4x unrolled)",
        "block_shift_unrolled8" : "block shift (8x unrolled)",
        "instlatx"              : "InstLatX",
        "zp7"                   : "ZP7",
    },
    "helper": {
        "narrow_width" : "narrow width",
        "full_width"   : "full width",
    },
    "arch": {
        "scalar" : "scalar",
        "sse2"   : "SSE2",
        "avx2"   : "AVX2",
        "avx512" : "AVX-512",
        "neon"   : "Neon",
    },
    "form": {
        "vectors"     : "",
        "scalars"     : "",
        "scratch"     : "scratch buffer",
        "threadlocal" : "thread-local buffer",
    },
}


def variant_label(name: str) -> str | None:
    """
    The label of a variant from the parts of its name, see VARIANT_PARTS, or None if the name is not
    made of them: the algorithm, the encoder or extractor, and the arch, such as "Rolling lookup
    table", "Chunked PEXT" or "Chunked butterfly AVX2", and then the helper and other details, such
    as in "Bytewise SSE2, full width". The technique is only named where nothing else says it: a
    variant with an encoder or extractor is scalar, and one with an arch is SIMD, so that "scalar"
    is in "Chunked scalar" only, and "SIMD" in "Rolling SIMD PEXT" and in "Chunked SIMD, scalar
    backend". The callback form is not part of the label, as a figure or table has one, and says
    which. Without an algorithm, the name is that of an encoder or extractor, such as "Fold scalar".
    """
    words = {}
    rest = name
    for slot, parts in VARIANT_PARTS.items():
        # The longest part that the rest starts with, as parts can be prefixes of others.
        matches = [p for p in parts if rest == p or rest.startswith(p + "_")]
        if matches:
            part = max(matches, key=len)
            words[slot] = parts[part]
            rest = rest[len(part) + 1:]
    if rest or not words:
        return None

    details = [words["helper"]] if "helper" in words else []
    if words.get("technique") == "scalar" and "encoder" in words:
        del words["technique"]
    elif words.get("technique") == "SIMD" and words.get("arch") == "scalar":
        details.append("scalar backend")
        del words["arch"]
    elif words.get("technique") == "SIMD" and "arch" in words:
        del words["technique"]
    label = " ".join(words[s] for s in ["algorithm", "technique", "encoder", "arch"] if s in words)
    label = ", ".join([label[0].upper() + label[1:]] + details)
    if words.get("form"):
        label += f" ({words['form']})"
    return label


# The colors of the scalar and the SIMD variants in the line plots, by arch, from light to dark with
# the width of the vectors (viridis, at equal steps); Neon has that of SSE2, as both are 128 bits
# wide, and no CPU has both.
ARCH_COLORS = {
    "scalar" : "#5EC962",
    "sse2"   : "#21918C",
    "neon"   : "#21918C",
    "avx2"   : "#3B528B",
    "avx512" : "#440154",
}

# The archs of the SIMD variants, without the scalar backend.
SIMD_ARCH_NAMES = ("sse2", "avx2", "avx512", "neon")

# The color of a baseline next to variants in ARCH_COLORS.
BASELINE_GRAY = "#7F7F7F"


def arch_color(name: str) -> str:
    """The color of a variant in a figure that compares the archs: that of its arch, see
    ARCH_COLORS, with PEXT and the rolling loops in their grays, as baselines."""
    parts = name.split("_")
    for arch in SIMD_ARCH_NAMES:
        if "simd" in parts and arch in parts:
            return ARCH_COLORS[arch]
    if "pext" in parts:
        return BENCHMARK_COLORS["pext"]
    return ARCH_COLORS["scalar"] if name.startswith(("chunked_", "bytewise_")) else BASELINE_GRAY


# The colors of two forms of one variant side by side, such as two layouts: the standard form first.
PAIR_COLORS = ("#9B2335", "#DA8087")

# Stable colors for each implementation / benchmark
BENCHMARK_COLORS = {
    # Bit extract implementations
    "naive"                                 : "#23628f",
    "pext"                                  : "#5F5F5F",
    "rolling_scalar_pext"                   : "#5F5F5F",
    "bytewise_scalar_pext"                  : "#5F5F5F",
    "pext_scalar"                           : "#5F5F5F",
    "bit_loop"                              : "#47a1e2",
    "rolling_scalar_bit_loop"               : "#47a1e2",
    "bytewise_scalar_bit_loop"              : "#47a1e2",
    "split32"                               : "#ff7f0e",
    "byte_lookup"                           : "#904ce9",
    "rolling_scalar_byte_lookup"            : "#904ce9",
    "bytewise_scalar_byte_lookup"           : "#904ce9",
    "block_shift"                           : "#a1d99b",
    "rolling_scalar_block_shift"            : "#a1d99b",
    "bytewise_scalar_block_shift"           : "#a1d99b",
    "block_shift_unrolled1"                 : "#c7e9c0",
    "block_shift_unrolled2"                 : "#74c476",
    "rolling_scalar_block_shift_unrolled2"  : "#74c476",
    "bytewise_scalar_block_shift_unrolled2" : "#74c476",
    "block_shift_unrolled4"                 : "#31a354",
    "rolling_scalar_block_shift_unrolled4"  : "#31a354",
    "bytewise_scalar_block_shift_unrolled4" : "#31a354",
    "block_shift_unrolled8"                 : "#006d2c",
    "rolling_scalar_block_shift_unrolled8"  : "#006d2c",
    "bytewise_scalar_block_shift_unrolled8" : "#006d2c",
    "butterfly"                             : "#BB2F98",
    "rolling_scalar_butterfly"              : "#BB2F98",
    "bytewise_scalar_butterfly"             : "#BB2F98",
    "instlatx"                              : "#000000",
    "zp7"                                   : "#000000",

    "reextract_scalar_ascii"      : "#3C5BBE",
    "rolling_scalar_ascii"        : "#3C5BBE",
    "ascii_checked"               : "#3C5BBE",
    "ascii_unchecked"             : "#3C5BBE",
    "reextract_scalar_ifs"        : "#E08E0B",
    "rolling_scalar_ifs"          : "#E08E0B",
    "reextract_scalar_switch"     : "#C53939",
    "rolling_scalar_switch"       : "#C53939",
    "reextract_scalar_table"      : "#6AC459",
    "rolling_scalar_table"        : "#6AC459",
    "ifs"                         : "#E08E0B",
    "switch"                      : "#C53939",
    "table"                       : "#6AC459",
    "pack_then_bytewise_scalar"   : "#7F7F7F",
    "rolling_simd_avx2_scalars"   : "#207542",
    "rolling_simd_scalar_scalars" : "#9467BD",
    "clark_original"              : "#7F7F7F",
    "clark_improved"              : "#3C5BBE",

    # The chunked and the rolling SIMD variants of the k-mers are below, by arch, see ARCH_COLORS.
    "chunked_scalar"              : "#107D84",
    "chunked_simd_scalar_vectors" : "#bf812d",
    "chunked_simd_scalar_scalars" : "#967855",
    "chunked_scalar_threadlocal": "#000000",


    # Kmer spaced, from text and from packed sequences: one color per extractor, as the bar plots
    # name the arch on the x-axis; the line plots have the ARCH_COLORS instead.
    "chunked_scalar_butterfly"                     : "#BB2F98",
    "chunked_scalar_pext"                          : "#5F5F5F",
    "pack_then_bytewise_scalar_butterfly"          : "#BB2F98",
    "chunked_simd_butterfly_sse2_vectors"          : "#BB2F98",
    "chunked_simd_butterfly_sse2_scalars"          : "#BB2F98",
    "chunked_simd_butterfly_avx2_vectors"          : "#BB2F98",
    "chunked_simd_butterfly_avx2_scalars"          : "#BB2F98",
    "chunked_simd_butterfly_avx512_vectors"        : "#BB2F98",
    "chunked_simd_butterfly_avx512_scalars"        : "#BB2F98",
    "chunked_simd_butterfly_neon_vectors"          : "#BB2F98",
    "chunked_simd_butterfly_neon_scalars"          : "#BB2F98",
    "chunked_simd_butterfly_scalar_vectors"        : "#BB2F98",
    "chunked_simd_butterfly_scalar_scalars"        : "#BB2F98",
    "rolling_simd_butterfly_sse2_vectors"          : "#BB2F98",
    "bytewise_simd_butterfly_sse2_vectors"         : "#BB2F98",
    "rolling_simd_butterfly_sse2_scalars"          : "#BB2F98",
    "bytewise_simd_butterfly_sse2_scalars"         : "#BB2F98",
    "rolling_simd_block_shift_sse2_vectors"        : "#006d2c",
    "bytewise_simd_block_shift_sse2_vectors"       : "#006d2c",
    "rolling_simd_block_shift_sse2_scalars"        : "#006d2c",
    "bytewise_simd_block_shift_sse2_scalars"       : "#006d2c",
    "rolling_simd_butterfly_avx2_vectors"          : "#BB2F98",
    "bytewise_simd_butterfly_avx2_vectors"         : "#BB2F98",
    "rolling_simd_butterfly_avx2_scalars"          : "#BB2F98",
    "bytewise_simd_butterfly_avx2_scalars"         : "#BB2F98",
    "rolling_simd_block_shift_avx2_vectors"        : "#006d2c",
    "bytewise_simd_block_shift_avx2_vectors"       : "#006d2c",
    "rolling_simd_block_shift_avx2_scalars"        : "#006d2c",
    "bytewise_simd_block_shift_avx2_scalars"       : "#006d2c",
    "rolling_simd_butterfly_avx512_vectors"        : "#BB2F98",
    "bytewise_simd_butterfly_avx512_vectors"       : "#BB2F98",
    "rolling_simd_butterfly_avx512_scalars"        : "#BB2F98",
    "bytewise_simd_butterfly_avx512_scalars"       : "#BB2F98",
    "rolling_simd_block_shift_avx512_vectors"      : "#006d2c",
    "bytewise_simd_block_shift_avx512_vectors"     : "#006d2c",
    "rolling_simd_block_shift_avx512_scalars"      : "#006d2c",
    "bytewise_simd_block_shift_avx512_scalars"     : "#006d2c",
    "rolling_simd_butterfly_neon_vectors"          : "#BB2F98",
    "bytewise_simd_butterfly_neon_vectors"         : "#BB2F98",
    "rolling_simd_butterfly_neon_scalars"          : "#BB2F98",
    "bytewise_simd_butterfly_neon_scalars"         : "#BB2F98",
    "rolling_simd_block_shift_neon_vectors"        : "#006d2c",
    "bytewise_simd_block_shift_neon_vectors"       : "#006d2c",
    "rolling_simd_block_shift_neon_scalars"        : "#006d2c",
    "bytewise_simd_block_shift_neon_scalars"       : "#006d2c",
    "rolling_simd_pext_vectors"                    : "#5F5F5F",
    "bytewise_simd_pext_vectors"                   : "#5F5F5F",
    "rolling_simd_pext_scalars"                    : "#5F5F5F",
    "bytewise_simd_pext_scalars"                   : "#5F5F5F",
    "rolling_simd_butterfly_scalar_vectors"        : "#BB2F98",
    "bytewise_simd_butterfly_scalar_vectors"       : "#BB2F98",
    "rolling_simd_butterfly_scalar_scalars"        : "#BB2F98",
    "bytewise_simd_butterfly_scalar_scalars"       : "#BB2F98",
    "rolling_simd_block_shift_scalar_vectors"      : "#006d2c",
    "bytewise_simd_block_shift_scalar_vectors"     : "#006d2c",
    "rolling_simd_block_shift_scalar_scalars"      : "#006d2c",
    "bytewise_simd_block_shift_scalar_scalars"     : "#006d2c",
}

BENCHMARK_LINESTYLES = {
    # Extract / seq enc
    "reextract_scalar_ascii"    : "dashed",
    "rolling_scalar_ascii"      : "solid",
    "ascii_checked"             : "dashed",
    "ascii_unchecked"           : "solid",
    "reextract_scalar_ifs"      : "dashed",
    "rolling_scalar_ifs"        : "solid",
    "reextract_scalar_switch"   : "dashed",
    "rolling_scalar_switch"     : "solid",
    "reextract_scalar_table"    : "dashed",
    "rolling_scalar_table"      : "solid",
    "pack_then_bytewise_scalar" : "dashed",
    "chunked_scalar_threadlocal": "dashed",
}

# Stable line order for plot consistency
BENCHMARK_ORDER = [

    # Extract / seq enc
    "reextract_scalar_ifs",
    "rolling_scalar_ifs",
    "reextract_scalar_switch",
    "rolling_scalar_switch",
    "reextract_scalar_ascii",
    "rolling_scalar_ascii",
    "reextract_scalar_table",
    "rolling_scalar_table",
    "pack_then_bytewise_scalar",
    "rolling_simd_scalar_scalars",
    "rolling_simd_sse2_scalars",
    "rolling_simd_avx2_scalars",
    "rolling_simd_avx512_scalars",
    "rolling_simd_neon_scalars",
    "chunked_scalar_threadlocal",
    "chunked_scalar",
    "chunked_simd_scalar_vectors",
    "chunked_simd_scalar_scalars",
    "chunked_simd_sse2_vectors",
    "chunked_simd_sse2_scalars",
    "chunked_simd_avx2_vectors",
    "chunked_simd_avx2_scalars",
    "chunked_simd_avx512_vectors",
    "chunked_simd_avx512_scalars",
    "chunked_simd_neon_vectors",
    "chunked_simd_neon_scalars",
    # The baselines of the spaced k-mers first, also of the bit extraction
    "naive",
    "missh",
    "chunked_scalar_pext",
    "chunked_scalar_butterfly",
    "chunked_simd_butterfly_sse2_scalars",
    "chunked_simd_butterfly_avx2_scalars",
    "chunked_simd_butterfly_avx512_scalars",
    "chunked_simd_butterfly_neon_scalars",
    "chunked_simd_butterfly_scalar_scalars",
    "chunked_simd_butterfly_sse2_vectors",
    "chunked_simd_butterfly_avx2_vectors",
    "chunked_simd_butterfly_avx512_vectors",
    "chunked_simd_butterfly_neon_vectors",
    "chunked_simd_butterfly_scalar_vectors",
    "pack_then_bytewise_scalar_butterfly",
    "ifs",
    "switch",
    "ascii_checked",
    "ascii_unchecked",
    "table",

    # Kmer spaced, also used for bit extract order
    "pext",
    "rolling_scalar_pext",
    "bytewise_scalar_pext",
    "pext_scalar",
    "bit_loop",
    "rolling_scalar_bit_loop",
    "bytewise_scalar_bit_loop",
    # "split32",
    "byte_lookup",
    "rolling_scalar_byte_lookup",
    "bytewise_scalar_byte_lookup",
    "butterfly",
    "rolling_scalar_butterfly",
    "bytewise_scalar_butterfly",
    "block_shift",
    "rolling_scalar_block_shift",
    "bytewise_scalar_block_shift",
    "block_shift_unrolled1",
    "block_shift_unrolled2",
    "rolling_scalar_block_shift_unrolled2",
    "bytewise_scalar_block_shift_unrolled2",
    "block_shift_unrolled4",
    "rolling_scalar_block_shift_unrolled4",
    "bytewise_scalar_block_shift_unrolled4",
    "block_shift_unrolled8",
    "rolling_scalar_block_shift_unrolled8",
    "bytewise_scalar_block_shift_unrolled8",
    # "instlatx",
    # "zp7",

    # Kmer spaced, from text and from packed sequences
    "rolling_simd_pext_vectors",
    "bytewise_simd_pext_vectors",
    "rolling_simd_pext_scalars",
    "bytewise_simd_pext_scalars",
    "rolling_simd_butterfly_scalar_vectors",
    "bytewise_simd_butterfly_scalar_vectors",
    "rolling_simd_butterfly_scalar_scalars",
    "bytewise_simd_butterfly_scalar_scalars",
    "rolling_simd_block_shift_scalar_vectors",
    "bytewise_simd_block_shift_scalar_vectors",
    "rolling_simd_block_shift_scalar_scalars",
    "bytewise_simd_block_shift_scalar_scalars",
    "rolling_simd_butterfly_sse2_vectors",
    "bytewise_simd_butterfly_sse2_vectors",
    "rolling_simd_butterfly_sse2_scalars",
    "bytewise_simd_butterfly_sse2_scalars",
    "rolling_simd_block_shift_sse2_vectors",
    "bytewise_simd_block_shift_sse2_vectors",
    "rolling_simd_block_shift_sse2_scalars",
    "bytewise_simd_block_shift_sse2_scalars",
    "rolling_simd_butterfly_avx2_vectors",
    "bytewise_simd_butterfly_avx2_vectors",
    "rolling_simd_butterfly_avx2_scalars",
    "bytewise_simd_butterfly_avx2_scalars",
    "rolling_simd_block_shift_avx2_vectors",
    "bytewise_simd_block_shift_avx2_vectors",
    "rolling_simd_block_shift_avx2_scalars",
    "bytewise_simd_block_shift_avx2_scalars",
    "rolling_simd_butterfly_avx512_vectors",
    "bytewise_simd_butterfly_avx512_vectors",
    "rolling_simd_butterfly_avx512_scalars",
    "bytewise_simd_butterfly_avx512_scalars",
    "rolling_simd_block_shift_avx512_vectors",
    "bytewise_simd_block_shift_avx512_vectors",
    "rolling_simd_block_shift_avx512_scalars",
    "bytewise_simd_block_shift_avx512_scalars",
    "rolling_simd_butterfly_neon_vectors",
    "bytewise_simd_butterfly_neon_vectors",
    "rolling_simd_butterfly_neon_scalars",
    "bytewise_simd_butterfly_neon_scalars",
    "rolling_simd_block_shift_neon_vectors",
    "bytewise_simd_block_shift_neon_vectors",
    "rolling_simd_block_shift_neon_scalars",
    "bytewise_simd_block_shift_neon_scalars",
]

# Stable order and colors for the kmer_extract_packed_* benchmark family (packed_*.hpp), kept as its
# own dict rather than folded into BENCHMARK_COLORS/BENCHMARK_ORDER above since it's a distinct
# naming scheme. The rows of direct calls of the internal narrow-width and full-width loops are kept
# for code-generation comparisons; the dispatchers are the user-facing entry points.
PACKED_KMER_VARIANT_ORDER = [
    "bytewise_scalar",
    "bytewise_simd_narrow_width_sse2_vectors",
    "bytewise_simd_full_width_sse2_vectors",
    "bytewise_simd_sse2_vectors",
    "bytewise_simd_sse2_scalars",
    "bytewise_simd_narrow_width_avx2_vectors",
    "bytewise_simd_full_width_avx2_vectors",
    "bytewise_simd_avx2_vectors",
    "bytewise_simd_avx2_scalars",
    "bytewise_simd_narrow_width_avx512_vectors",
    "bytewise_simd_full_width_avx512_vectors",
    "bytewise_simd_avx512_vectors",
    "bytewise_simd_avx512_scalars",
    "bytewise_simd_narrow_width_neon_vectors",
    "bytewise_simd_full_width_neon_vectors",
    "bytewise_simd_neon_vectors",
    "bytewise_simd_neon_scalars",
    "bytewise_simd_narrow_width_scalar_vectors",
    "bytewise_simd_full_width_scalar_vectors",
    "bytewise_simd_scalar_vectors",
    "bytewise_simd_scalar_scalars",
    "rolling_scalar",
]

PACKED_KMER_VARIANT_COLORS = {
    "bytewise_scalar" : "#107D84",
    "rolling_scalar" : BENCHMARK_COLORS["rolling_scalar_table"],
    # The narrow-width and full-width helpers, by arch; the variants that choose between them have
    # the ARCH_COLORS.
    "bytewise_simd_narrow_width_sse2_vectors" : "#c5b0d5",
    "bytewise_simd_full_width_sse2_vectors" : "#9467bd",
    "bytewise_simd_narrow_width_avx2_vectors" : "#78c679",
    "bytewise_simd_full_width_avx2_vectors" : "#2ca02c",
    "bytewise_simd_narrow_width_avx512_vectors" : "#fb6a4a",
    "bytewise_simd_full_width_avx512_vectors" : "#d62728",
    "bytewise_simd_narrow_width_neon_vectors" : "#9ecae1",
    "bytewise_simd_full_width_neon_vectors" : "#6baed6",
    # The SIMD loops with the scalar backend, in brown.
    "bytewise_simd_narrow_width_scalar_vectors" : "#dfc27d",
    "bytewise_simd_full_width_scalar_vectors" : "#bf812d",
    "bytewise_simd_scalar_vectors" : "#8c510a",
    "bytewise_simd_scalar_scalars" : "#967855",
}

# Headline subset of PACKED_KMER_VARIANT_ORDER: the scalar baseline plus each ISA's public
# dispatcher only -- no narrow-width/full-width/rolling implementation detail. Each dispatcher
# already picks narrow-width or full-width internally depending on k, so a chart already split by
# k-tier (e.g. one figure per narrow-width/full-width range) loses nothing by showing only the
# dispatcher row: it *is* whichever of the two applies at that k. Used as the main view.
PACKED_KMER_VARIANT_ORDER_MAIN = [
    "bytewise_scalar",
    "bytewise_simd_sse2_scalars",
    "bytewise_simd_avx2_scalars",
    "bytewise_simd_avx512_scalars",
    "bytewise_simd_neon_scalars",
]

# Fold the packed k-mer variant names into the generic lists of the modes and BENCHMARK_ORDER too,
# so plot_bars_per_cpu.py's cross-CPU summary shows them instead of filtering every row out.
# Appended rather than merged in above since BENCHMARK_ORDER and the lists of the modes are defined
# earlier in this file, before PACKED_KMER_VARIANT_ORDER exists.
BENCHMARK_ORDER += PACKED_KMER_VARIANT_ORDER
BENCHMARKS_SUPP += PACKED_KMER_VARIANT_ORDER
BENCHMARKS_MAIN += PACKED_KMER_VARIANT_ORDER_MAIN


def add_mode_arg(parser: argparse.ArgumentParser) -> None:
    """Add the --mode flag of every plotting script, see PLOT_MODES."""
    parser.add_argument(
        "--mode", choices=PLOT_MODES, default="full",
        help="Which variants to plot: the hand-picked ones of the main manuscript or of the "
             "supplement, or all of them (default: full).",
    )


def benchmarks_for_mode(mode: str, main=None, supp=None) -> set[str] | None:
    """The variants to plot in `mode`, or None for all of them (full). A script with a selection of
    its own passes it as `main` or `supp`; without one, those of BENCHMARKS_MAIN and
    BENCHMARKS_SUPP apply."""
    if mode == "full":
        return None
    if mode == "main":
        return set(BENCHMARKS_MAIN if main is None else main)
    if mode == "supp":
        return set(BENCHMARKS_SUPP if supp is None else supp)
    raise ValueError(f"Unknown mode {mode!r}, expected one of {PLOT_MODES}")


def filter_mode(df: pd.DataFrame, mode: str, main=None, supp=None) -> pd.DataFrame:
    """The rows of `df` with the variants of `mode`, see benchmarks_for_mode()."""
    keep = benchmarks_for_mode(mode, main, supp)
    return df if keep is None else df[df["benchmark"].isin(keep)]


def parse_variants(text: str) -> list[str]:
    """The names of a comma-separated list of variants, for --variants."""
    names = text.split(",")
    if not all(names) or len(set(names)) < len(names):
        raise argparse.ArgumentTypeError(f"empty or repeated names in {text!r}")
    return names


def rename_variant(text: str) -> str:
    """A --rename argument, NAME=LABEL: gives the variant that label, see benchmark_label(). A "\\n"
    in it breaks the line."""
    name, _, label = text.replace("\\n", "\n").partition("=")
    if not name or not label:
        raise argparse.ArgumentTypeError(f"not NAME=LABEL: {text!r}")
    BENCHMARK_RENAMES[name] = label
    return text


def add_variants_arg(parser: argparse.ArgumentParser) -> None:
    """Add the --variants flag of the scripts that make figures with variants of their own, see
    select_variants() and check_variants()."""
    parser.add_argument(
        "--variants", type=parse_variants, default=None, metavar="A,B,...",
        help="Plot exactly these variants, in this order, instead of those of --mode. Their SIMD "
             "variants are of one callback form, which can also be the vectors.",
    )
    parser.add_argument(
        "--rename", action="append", default=[], type=rename_variant, metavar="NAME=LABEL",
        help="The label of a variant in the figure, where the parts of its name that the label "
             "leaves out are the same for all variants (repeatable).",
    )


def select_variants(df: pd.DataFrame, mode: str, variants: list[str] | None) -> pd.DataFrame:
    """The rows of `df` with the given `variants`, see --variants, or without them those of `mode`
    with one k-mer per call, as figures show one callback form, see callback_form()."""
    if variants is not None:
        return df[df["benchmark"].isin(variants)]
    df = select_callback_form(filter_mode(df, mode), "scalars")
    require_callback_form(df, "scalars")
    return df


def variants_form(variants: list[str] | None) -> str:
    """
    The callback form of the SIMD variants among `variants`, "scalars" without any. Stops if they
    have both forms: figures never mix them. The scalar variants can be in figures of either form,
    as they also call a callback that takes vectors with one k-mer at a time.
    """
    forms = {f for v in variants or () for f in CALLBACK_FORMS if v.endswith("_" + f)}
    if len(forms) > 1:
        raise SystemExit(f"SIMD variants of both callback forms in one figure: {variants}")
    return forms.pop() if forms else "scalars"


def check_variants(variants: list[str] | None, shown: dict, label) -> None:
    """
    Check a figure of `variants`, see --variants, without which there is nothing to check. `shown`
    has the variants in the figure of each run, by the label of the run, and `label` gives the label
    of a variant in the figure. Stops if two variants have the same label; names the variants that
    are missing in some or all of the runs in a note, such as those of the Neon arch on x86.
    """
    if variants is None:
        return
    labels = {}
    for name in variants:
        labels.setdefault(label(name), []).append(name)
    for text, names in labels.items():
        if len(names) > 1:
            raise SystemExit(f"Several variants with the label {text!r}: {names}")
    for name in variants:
        missing = [run for run, present in shown.items() if name not in present]
        if missing:
            where = "all runs" if len(missing) == len(shown) else "; ".join(missing)
            note(f"No variant {name} in {where}")


def benchmark_label(name: str) -> str:
    """The label of a variant, the same in every figure and table: that of BENCHMARK_RENAMES, else
    variant_label(), else its name. A row of the suites of the wrappers, such as
    for_each_kmer_canonical_ascii_checked_chunked_simd_avx2, has the label of its algorithm, with
    the input and the check."""
    if name in BENCHMARK_RENAMES:
        return BENCHMARK_RENAMES[name]
    wrapper = re.match(
        r"for_each_(?:spaced_)?kmer(?:_canonical)?_(ascii|packed)_(checked|unchecked)_(.+)$", name
    )
    if wrapper:
        inp, check, algorithm = wrapper.groups()
        return f"{benchmark_label(algorithm)} {_INPUT_TITLES[inp]}, {check}"
    return variant_label(name) or name


def short_label(name: str) -> str:
    """The label of a variant in a figure whose variants only differ in what it keeps: "PEXT", the
    arch, or "Scalar"; that of benchmark_label() for the baselines."""
    parts = name.split("_")
    for arch, text in VARIANT_PARTS["arch"].items():
        if arch != "scalar" and arch in parts and {"simd", "direct"} & set(parts):
            return text
    if "pext" in parts:
        return VARIANT_PARTS["encoder"]["pext"]
    if name.startswith(("chunked_scalar", "bytewise_scalar")) or name == "butterfly_scalar":
        return "Scalar"
    return benchmark_label(name)


def legend_entries(names) -> list:
    """The variants of a legend, as (variant, label), where those at one place of the x-axis, see
    arch_slot(), which have one color, share an entry."""
    labels = slot_labels(names)
    first = {}
    for name in names:
        first.setdefault(arch_slot(name), name)
    return [(first[slot], label) for slot, label in labels.items()]


# -------------------------------------------------------------------------------------------------
#     Sequence Packing
# -------------------------------------------------------------------------------------------------

# Benchmark name prefixes of the external reference implementations, see benchmarks/external.
EXTERNAL_PREFIXES = ("fastdna_", "cute_")

# The variants of DefaultWordEncoder, the packer of pack_sequence() and of the for_each loops, as
# <DEFAULT_PACKER>_<arch>: four vectors per step, of the widest SIMD arch of the build.
# plot_manuscript.sh names it as well.
DEFAULT_PACKER = "direct_x4"

SEQUENCE_PACK_ORDER = [
    "fastdna_lut",
    "fastdna_pext_ordered",
    "fastdna_pext_unordered",
    "fastdna_pext_unordered_unroll2",
    "fastdna_pext_unordered_unroll4",
    "cute_mul",
    "cute_movemask",
    "pext_scalar", "pext_sse2", "pext_avx2", "pext_avx512",
    "butterfly_scalar", "butterfly_sse2", "butterfly_avx2", "butterfly_avx512", "butterfly_neon",
    "fold_scalar", "fold_sse2", "fold_avx2", "fold_avx512", "fold_neon",
    "direct_scalar", "direct_x1_sse2", "direct_x2_sse2", "direct_x4_sse2",
    "direct_x1_avx2", "direct_x2_avx2", "direct_x4_avx2",
    "direct_x1_avx512", "direct_x2_avx512", "direct_x4_avx512",
    "direct_x1_neon", "direct_x2_neon", "direct_x4_neon",
]

# Explicit focused selection, easy to trim after collecting measurements.
SEQUENCE_PACK_FOCUSED = [
    "fastdna_lut",
    "fastdna_pext_ordered",
    "fastdna_pext_unordered",
    "fastdna_pext_unordered_unroll2",
    "fastdna_pext_unordered_unroll4",
    "cute_mul",
    "cute_movemask",
    "direct_scalar",
    "pext_scalar",
    "direct_x1_sse2", "direct_x2_sse2", "direct_x4_sse2",
    "direct_x1_avx2", "direct_x2_avx2", "direct_x4_avx2",
    "direct_x1_avx512", "direct_x2_avx512", "direct_x4_avx512",
    "direct_x1_neon", "direct_x2_neon", "direct_x4_neon",
]

BENCHMARK_RENAMES.update({
    "fastdna_lut": "FastDNA\nLUT",
    "fastdna_pext_ordered": "FastDNA\nordered PEXT",
    "fastdna_pext_unordered": "FastDNA\nunordered PEXT",
    "fastdna_pext_unordered_unroll2": "FastDNA\nunordered PEXT (2x)",
    "fastdna_pext_unordered_unroll4": "FastDNA\nunordered PEXT (4x)",
    "cute_mul": "cute-nucleotides\nmul",
    "cute_movemask": "cute-nucleotides\nmovemask",
})

SEQUENCE_PACK_COLORS = {
    "fastdna_lut": "#D9A066",
    "fastdna_pext_ordered": "#A65D23",
    "fastdna_pext_unordered": "#FFBB78",
    "fastdna_pext_unordered_unroll2": "#FF7F0E",
    "fastdna_pext_unordered_unroll4": "#B55B0B",
    "cute_mul": "#9E9AC8",
    "cute_movemask": "#6A51A3",
    "pext_scalar": BENCHMARK_COLORS["pext"],
    "pext_sse2": BENCHMARK_COLORS["pext"],
    "pext_avx2": BENCHMARK_COLORS["pext"],
    "pext_avx512": BENCHMARK_COLORS["pext"],
    "butterfly": "#BB2F98",
}


def _register_sequence_pack_colors():
    """One color per word encoder, for all of its archs, and per number of vectors of Direct."""
    for family, color in [("butterfly", "#BB2F98"), ("fold", "#74C476")]:
        for arch in ["scalar", "sse2", "avx2", "avx512", "neon"]:
            SEQUENCE_PACK_COLORS[f"{family}_{arch}"] = color
    SEQUENCE_PACK_COLORS["direct_scalar"] = "#3182BD"
    for arch in ["sse2", "avx2", "avx512", "neon"]:
        SEQUENCE_PACK_COLORS[f"direct_x1_{arch}"] = "#3182BD"
        SEQUENCE_PACK_COLORS[f"direct_x2_{arch}"] = "#08519C"
        SEQUENCE_PACK_COLORS[f"direct_x4_{arch}"] = "#08306B"


_register_sequence_pack_colors()
BENCHMARK_COLORS.update(SEQUENCE_PACK_COLORS)


# -----------------------------------------------------------------------------
#     Display unit: throughput (default) vs legacy ns/op
# -----------------------------------------------------------------------------

# The unit of each suite: what one ns_per_op is per (see the .units_fn() of each suite in
# benchmarks/*/bench.cpp), as the noun of its throughput, for the axis labels; the checked and
# unchecked suite of a pair share theirs. The multi-mask suites, which the benchmarks time per
# spaced k-mer, that is, per mask and position, are per position, for all masks of the set at once,
# as read_results_csv() converts them, as are the DuoHash ones, see read_duohash_csv().
SUITE_UNIT_NOUN = {
    "bit_extract_blocks" : "bit extractions",
    "bit_extract_weights": "bit extractions",
    "char_encoder"       : "nucleotides",
    "for_each_kmer"      : "k-mers",
    "for_each_spaced_kmer_single": "spaced k-mers",
    "for_each_spaced_kmer_multi" : "positions",
    "for_each_kmer_canonical"    : "k-mers",
    "for_each_spaced_kmer_canonical": "spaced k-mers",
    "for_each_scaling"   : "k-mers",
    "kmer_clark"         : "positions",
    "duohash_single"     : "spaced k-mers",
    "duohash_multi"      : "positions",
}
for _check in ("checked", "unchecked"):
    SUITE_UNIT_NOUN[f"kmer_extract_ascii_{_check}"] = "k-mers"
    SUITE_UNIT_NOUN[f"kmer_extract_packed_{_check}"] = "k-mers"
    SUITE_UNIT_NOUN[f"sequence_pack_{_check}"] = "nucleotides"
    for _input in ("ascii", "packed"):
        for _masks in ("single", "multi", "spans"):
            SUITE_UNIT_NOUN[f"spaced_kmer_extract_{_input}_{_check}_{_masks}"] = (
                "positions" if _masks == "multi" else "spaced k-mers"
            )

# The singular of each noun, for the time per unit: "Time per k-mer [ns]".
UNIT_NOUN_SINGULAR = {
    "k-mers"               : "k-mer",
    "spaced k-mers"        : "spaced k-mer",
    "nucleotides"          : "nucleotide",
    "bit extractions"      : "bit extraction",
    "positions"            : "position",
    "k-mers and spaced k-mers": "k-mer or spaced k-mer",
}

# Fixed divisor for throughput display: always giga-<unit>/s, even for the couple of suites whose
# peak throughput doesn't quite reach 1e9, so every plot in the paper reads on the same scale.
THROUGHPUT_SCALE = 1e9
THROUGHPUT_PREFIX = "G"


def unit_noun_for_suite(suite: str | None) -> str:
    """The throughput noun of a suite, such as "k-mers", see SUITE_UNIT_NOUN, also of the name of a
    pair of suites without the check, see single_suite(); stops on any other name."""
    if suite in SUITE_UNIT_NOUN:
        return SUITE_UNIT_NOUN[suite]
    nouns = {n for s, n in SUITE_UNIT_NOUN.items() if without_check(s) == suite}
    if len(nouns) != 1:
        raise SystemExit(f"No unit for the suite {suite!r}, see SUITE_UNIT_NOUN in plot_common.py")
    return nouns.pop()


def ns_per_op_to_throughput(ns_per_op):
    """Convert ns/op (scalar, Series, or ndarray) to throughput in THROUGHPUT_PREFIX-units/s."""
    return (1e9 / ns_per_op) / THROUGHPUT_SCALE


def convert_for_display(ns_per_op, unit: str):
    """Convert a ns_per_op scalar/Series/ndarray to the requested --unit ("ns": identity, "ops":
    throughput via ns_per_op_to_throughput()). Aggregation (mean/min/max) must already be done in
    ns/op space before calling this -- inverting first and aggregating after is a different,
    non-equivalent statistic (harmonic- vs. arithmetic-mean-like behavior)."""
    if unit == "ns":
        return ns_per_op
    return ns_per_op_to_throughput(ns_per_op)


def single_suite(df, suite: str | None = None) -> str | None:
    """Return the suite of a plot, for its labels: `suite` if given, else the only suite in the
    rows of `df`, else None, as for plots of a single result file without --suite. The checked and
    unchecked suite of a pair, read together, count as one, under the name of both without the
    check, such as "kmer_extract_ascii"."""
    if suite is not None:
        return suite
    suites = {str(s) for s in df["suite"].dropna().unique()}
    if len(suites) == 1:
        return suites.pop()
    shared = {without_check(s) for s in suites}
    return shared.pop() if len(shared) == 1 else None


def without_check(suite: str) -> str:
    """The name of a suite without its check, which its checked and unchecked form share."""
    return re.sub(r"_(un)?checked(?=_|$)", "", suite)


# What the axis label of a suite says in addition to its unit.
SUITE_AXIS_NOTES = {"kmer_clark": "3 masks per position"}


def ylabel_for_unit(unit: str, suite: str | None = None, noun: str | None = None) -> str:
    """Y-axis label for the selected --unit, both with the noun of the suite, or the given `noun`:
    "Time per <noun> [ns]" for "ns", such as "Time per k-mer [ns]", or "Throughput [G <noun>/s]"
    for "ops"; with the note of the suite in SUITE_AXIS_NOTES, if any, in a second line."""
    noun = noun or unit_noun_for_suite(suite)
    note = f"\n{SUITE_AXIS_NOTES[suite]}" if suite in SUITE_AXIS_NOTES else ""
    if unit == "ns":
        return f"Time per {UNIT_NOUN_SINGULAR[noun]} [ns]{note}"
    return f"Throughput [{THROUGHPUT_PREFIX} {noun}/s]{note}"


# The title of each suite: what it extracts, from which input, with which check. suite_title()
# adds the parameters of a figure: k, the masks, the values on the x-axis, and the callback form.
SUITE_TITLES = {
    "bit_extract_blocks" : "Bit extraction",
    "bit_extract_weights": "Bit extraction",
    "char_encoder"       : "Encoding characters to two-bit codes",
    "for_each_kmer"      : "k-mers through for_each_kmer()",
    "for_each_spaced_kmer_single": "Spaced k-mers through for_each_spaced_kmer()",
    "for_each_spaced_kmer_multi" : "Spaced k-mers through for_each_spaced_kmer()",
    "for_each_kmer_canonical"    : "Canonical k-mers through for_each_kmer_canonical()",
    "for_each_spaced_kmer_canonical": "Canonical spaced k-mers through "
                                      "for_each_spaced_kmer_canonical()",
    "for_each_scaling"   : "k-mers and spaced k-mers from ASCII over the input length, k = 31 and "
                           "one mask of W22L31",
    "genome_sweep"       : "k-mers and spaced k-mers of the human genome, checked, k = 31 and "
                           "one mask of W22L31",
    "kmer_clark"         : "Spaced k-mers from ASCII with 3 masks: CLARK, original and improved",
    "duohash_single"     : "Spaced k-mers with DuoHash, one mask",
    "duohash_multi"      : "Spaced k-mers with DuoHash",
}
# The field of the bit extraction suites, with what the title says where it is the x-axis of a
# figure, and where the figure shows the mean over it.
BIT_EXTRACT_FIELDS = {
    "bit_extract_blocks" : ("runs", " over the number of blocks",
                            ", mean over the numbers of blocks"),
    "bit_extract_weights": ("popcount", " over the mask weight", ", mean over the mask weights"),
}
_INPUT_TITLES = {"ascii": "from ASCII", "packed": "from packed input"}
for _check in ("checked", "unchecked", "checked and unchecked"):
    _key = "" if _check == "checked and unchecked" else f"_{_check}"
    for _input, _from in _INPUT_TITLES.items():
        SUITE_TITLES[f"kmer_extract_{_input}{_key}"] = f"k-mers {_from}, {_check}"
        for _masks in ("single", "multi", "spans"):
            SUITE_TITLES[f"spaced_kmer_extract_{_input}{_key}_{_masks}"] = (
                f"Spaced k-mers {_from}, {_check}"
            )
    SUITE_TITLES[f"sequence_pack{_key}"] = f"Packing ASCII into two-bit codes, {_check}"

# The log of a run, next to its tables, with the numbers of masks.
RUN_LOG = "log.txt"


def masks_per_position(paths, mask_set: str | None) -> int:
    """
    The number of masks per position of the multi-mask suites, from the log of each run of the
    tables or run folders `paths`: of the mask set `mask_set`, or of every set, if None. Stops
    unless all runs, all sets, and all runs logged in one log (a rerun appends its log) agree.
    """
    counts = set()
    for path in paths:
        folder = Path(path) if Path(path).is_dir() else Path(path).parent
        log = folder / RUN_LOG
        sets = re.findall(r"Using \d+ multi mask sets with \{ ([\d ]+) \} masks",
                          log.read_text() if log.is_file() else "")
        if not sets:
            raise SystemExit(f"{log}: no numbers of masks of the multi-mask sets")
        for line in sets:
            numbers = [int(n) for n in line.split()]
            counts.update(numbers if mask_set is None else [numbers[int(mask_set)]])
    if len(counts) != 1:
        raise SystemExit(f"Several numbers of masks per position, {sorted(counts)}, in the logs of "
                         f"{list(map(str, paths))}")
    return counts.pop()


def suite_title(suite: str, paths=(), vary=(), form: str | None = None) -> str:
    """
    The title of a figure of `suite` (or of a pair of suites, see single_suite()), see
    SUITE_TITLES, with its parameters: k = 31 at the fixed point for the suites with k, one mask at
    a time for the single-mask suites, the span for the span sweeps, the number of masks per
    position for the multi-mask ones (from the logs of the runs of `paths`, at the mask set of the
    fixed point, or of every set if the figure shows them), the number of masks of the set for
    DuoHash, the field of the bit extraction, and ", SIMD vectors" for the callback with vectors, or
    both forms. `vary` are the case fields that the figure shows, which are not fixed, such as k on
    the x-axis.
    """
    if suite not in SUITE_TITLES:
        raise SystemExit(f"No title for the suite {suite!r}, see SUITE_TITLES in plot_common.py")
    title = SUITE_TITLES[suite]
    fields = set().union(
        *(f for s, f in CASE_FIELDS.items() if suite in (s, without_check(s)))
    )
    if "k" in fields and "k" not in vary:
        title += f", k = {FIXED_POINT['k']}"
    elif tuple(vary) == ("k",):  # The x-axis.
        title += ", over k"
    if suite in BIT_EXTRACT_FIELDS:
        field, over, mean = BIT_EXTRACT_FIELDS[suite]
        title += over if field in vary else mean
    if suite == "duohash_multi":
        runs = [run for p in paths for run in duohash_runs(p)]
        mask_set = FIXED_POINT["mask_set"]
        title += (f", {masks_per_position(runs, mask_set)} masks of "
                  f"{DUOHASH_MASK_SETS[int(mask_set)]}")
    elif suite == "duohash_single":
        pass  # Its title names the mask, see SUITE_TITLES.
    elif suite.endswith("_single"):
        title += ", one mask at a time"
    elif suite.endswith("_spans"):
        title += ", over the span of the mask"
    elif suite.endswith("_multi"):
        mask_set = None if "mask_set" in vary else FIXED_POINT["mask_set"]
        title += f", {masks_per_position(paths, mask_set)} masks per position"
    if form == "vectors":
        title += ", SIMD vectors"
    elif form == "both":
        title += ", one k-mer per call and SIMD vectors"
    elif form not in (None, "scalars"):
        raise ValueError(f"Unknown callback form {form!r}")
    return title


def compute_axis_limits(values, scale: str, headroom: float = 1.05) -> tuple[float, float]:
    """
    Data-driven (y_min, y_max) for an axis showing `values` (already converted to display units)
    on the given `scale` ("linear" or "log"):
    - linear: floor at 0, ceiling at max(values) * headroom.
    - log: from the tick below the (positive) min to the tick above the max, see apply_yscale(), so
      that the lowest and highest values are between labeled ticks, with a margin of 5% of the
      height on each side where the values would be closer to the edge than that.
    Non-finite values are dropped (and non-positive ones too, for "log", since they're undefined
    on a log axis); an empty plot stops the script.
    """
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if scale == "log":
        arr = arr[arr > 0]

    if arr.size == 0:
        raise SystemExit("No values to plot")

    vmax = float(arr.max())
    if scale == "linear":
        return 0.0, vmax * headroom

    def tick(value, above):
        """The tick next to `value`: the smallest one at or above it, or the largest at or below."""
        decade = 10.0 ** math.floor(math.log10(value))
        steps = [decade * step for step in (1, 2, 5, 10)]
        if above:
            return next(s for s in steps if s >= value * (1 - 1e-9))
        return next(s for s in reversed(steps) if s <= value * (1 + 1e-9))

    vmin = float(arr.min())
    low, high = tick(vmin, above=False), tick(vmax, above=True)
    if low == high:
        low /= 2
    margin = (high / low) ** 0.05
    return (low if vmin >= low * margin else low / margin,
            high if vmax <= high / margin else high * margin)


def _log_tick_formatter(value: float, _pos=None) -> str:
    """Render a log-axis tick as a plain decimal (e.g. "0.1", "10") instead of Matplotlib's
    default scientific "10^-1" style -- values here are already pre-scaled by THROUGHPUT_SCALE, so
    the natural range is small, easy-to-read decimals/integers rather than large exponents."""
    if value == 0:
        return "0"
    return f"{value:g}"


def apply_yscale(ax, scale: str) -> None:
    """Apply the requested y-axis scale ("linear" or "log") to `ax`. For "log", major ticks land
    at 1/2/5 times each power of ten (not just bare decades) with a plain-decimal formatter (e.g.
    "0.2", "1", "5" rather than "10^-1"/only "1","10") -- most plots here span less than 2 decades,
    where a bare-decade locator would often produce only zero or one labeled tick."""
    if scale == "log":
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(mticker.LogLocator(base=10.0, subs=(1.0, 2.0, 5.0)))
        ax.yaxis.set_minor_locator(mticker.LogLocator(base=10.0, subs=(3, 4, 6, 7, 8, 9)))
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(_log_tick_formatter))
        ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    else:
        ax.set_yscale("linear")


def significant(value, digits=3):
    """A positive number with the given number of significant digits, without an exponent."""
    decimals = max(0, digits - 1 - math.floor(math.log10(value)))
    # The rounding can carry over to one digit more, such as 9.996 to 10.00.
    if round(value, decimals) >= 10 ** (math.floor(math.log10(value)) + 1):
        decimals = max(0, decimals - 1)
    return f"{value:.{decimals}f}"


# The width of the printed figures in inches, and the font sizes there, in points: of the values of
# the bars, where they are as wide as that, of the legends, and of the titles of the figures.
PRINT_WIDTH = 6.7
PRINT_LABEL_SIZE = 6
PRINT_LEGEND_SIZE = 6.5
PRINT_TITLE_SIZE = 8

# The width of the figures for one column of a page, in inches, and that of the column in print, so
# that all of them have the same font sizes there.
COLUMN_FIGURE_WIDTH = 6.5
COLUMN_PRINT_WIDTH = 8.5 / 2.54

# The spacing of a legend of the CPUs and compilers in such a figure, within its width.
COLUMN_LEGEND = {"handlelength": 1.3, "handletextpad": 0.4, "columnspacing": 0.9}


def print_size(fig, points: float) -> float:
    """The font size in a figure that has `points` when the figure is printed at PRINT_WIDTH."""
    return points * fig.get_figwidth() / PRINT_WIDTH


def label_bar(ax, x, value, width, whisker=None, outline=False) -> None:
    """Write the value of a bar of the given `width`, with two significant digits, upright, above
    its end, or that of its `whisker`, if given; with a white `outline`, where it is over a whisker.
    fit_bar_labels() sets its size."""
    end = value if whisker is None else whisker
    label = ax.annotate(
        significant(value, 2), (x, end), xytext=(0, 2 if whisker is None else 4),
        textcoords="offset points",
        ha="center", va="bottom", rotation=90, zorder=5, annotation_clip=False,
    )
    label.bar_width = width
    if outline:
        label.set_path_effects([patheffects.withStroke(linewidth=4, foreground="white")])


def fit_bar_labels(fig, groups=None, y_max=None) -> None:
    """
    Set the size of the labels of label_bar() of a figure, once it has its layout: that of
    PRINT_LABEL_SIZE, or smaller where the bars are narrower, the same in the whole figure; and
    raise the upper limits of the y-axes until the labels fit in, unless `y_max` fixes them. The
    axes of each of the `groups`, lists of axes, have one range; by default, each has its own.
    """
    labels = {
        ax: [t for t in ax.texts if hasattr(t, "bar_width")] for ax in fig.axes if ax.get_visible()
    }
    fig.draw_without_rendering()
    size = print_size(fig, PRINT_LABEL_SIZE)
    for ax, texts in labels.items():
        for t in texts:
            (x0, _), (x1, _) = ax.transData.transform([(0, 0.1), (t.bar_width, 0.1)])
            # The digits, of about 0.73 of the font size, with some space between the bars.
            size = min(size, (x1 - x0) / fig.dpi * 72 / 0.95)
    for texts in labels.values():
        for t in texts:
            t.set_fontsize(size)
    if y_max is not None:
        return
    fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    for group in groups if groups is not None else [[ax] for ax in labels]:
        top = max(ax.get_ylim()[1] for ax in group)
        for ax in group:
            box = ax.get_window_extent(renderer)
            to_scale = ax.transScale.transform  # The y values on the scale of the axis.
            low = to_scale((1, ax.get_ylim()[0]))[1]
            for t in labels[ax]:
                end = to_scale((1, t.xy[1]))[1]
                # The part of the height of the axes that the end of the label is above the bar.
                part = (t.get_window_extent(renderer).y1 - ax.transData.transform(t.xy)[1])
                part = min(part / box.height + 0.01, 0.8)
                needed = low + (end - low) / (1 - part)
                top = max(top, ax.transScale.inverted().transform((1, needed))[1])
        for ax in group:
            ax.set_ylim(top=top)


def fit_ylabels(fig) -> None:
    """Make the labels of the y-axes of a figure smaller, all alike, until each is within the height
    of its panel, once the figure has its layout; and align them in each column of panels, whatever
    the widths of their tick labels."""
    fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    shrink = 1.0
    axes = [ax for ax in fig.axes if ax.axison and ax.get_ylabel()]
    for ax in axes:
        height = ax.yaxis.label.get_window_extent(renderer).height
        shrink = min(shrink, ax.get_window_extent(renderer).height / height)
    for ax in axes:
        ax.yaxis.label.set_fontsize(ax.yaxis.label.get_fontsize() * shrink)
    fig.align_ylabels(axes)


def wrap_title(title: str, width: float, size=None) -> str:
    """The title of a figure in two lines if it is wider than `width` inches at `size` points (by
    default that of figure.titlesize), broken at the comma or colon nearest to its middle."""
    if size is None:
        size = mpl.font_manager.FontProperties(size=mpl.rcParams["figure.titlesize"])
        size = size.get_size_in_points()
    path = mpl.textpath.TextPath((0, 0), title, size=size)
    breaks = [m.end() for m in re.finditer(r"[,:] ", title)]
    if path.get_extents().width / 72 <= width or not breaks:
        return title
    at = min(breaks, key=lambda i: abs(i - len(title) / 2))
    return f"{title[:at].rstrip()}\n{title[at:]}"


def figure_title(fig, title: str, **kwargs):
    """Set the title of a figure, wrapped to its width, see wrap_title(), at the size of
    PRINT_TITLE_SIZE, but at least that of figure.titlesize, as with the legends, see
    title_and_legend()."""
    base = mpl.font_manager.FontProperties(size=mpl.rcParams["figure.titlesize"])
    size = max(base.get_size_in_points(), print_size(fig, PRINT_TITLE_SIZE))
    return fig.suptitle(wrap_title(title, fig.get_figwidth() - 0.4, size), fontsize=size, **kwargs)


def title_and_legend(fig, title: str, handles, labels, ncol: int, **kwargs) -> None:
    """Add the title and, below it, the legend to a figure with constrained layout, above its
    panels, which keep their size, as the figure grows by the height of both. (The legend places
    "outside" of constrained layout overlap with the title.) The legend has the size of
    PRINT_LEGEND_SIZE, but at least that of the other plots, or smaller where it does not fit."""
    text = figure_title(fig, title, va="top")
    renderer = fig.canvas.get_renderer()
    size = max(mpl.rcParams["legend.fontsize"], print_size(fig, PRINT_LEGEND_SIZE))
    while True:
        legend = fig.legend(handles, labels, ncol=ncol, loc="upper center", frameon=False,
                            borderaxespad=0, fontsize=size, **kwargs)
        if legend.get_window_extent(renderer).width <= fig.bbox.width or size <= 8:
            break
        legend.remove()
        size -= 0.5
    text_height, legend_height = (
        artist.get_window_extent(renderer).height / fig.dpi for artist in (text, legend)
    )
    pad = 0.1
    total = text_height + legend_height + 3 * pad
    height = fig.get_figheight() + total
    fig.set_figheight(height)
    text.set_y(1 - pad / height)
    legend.set_bbox_to_anchor((0.5, 1 - (2 * pad + text_height) / height))
    for artist in (text, legend):
        artist.set_in_layout(False)
    fig.get_layout_engine().set(rect=(0, 0, 1, 1 - total / height))


def legend_by_cpu_and_compiler(cpu_handles, cpu_labels, compiler_handles, compilers,
                               rows=2) -> dict:
    """
    The handles, labels and number of columns of a legend of the CPUs, by their colors, and of the
    compilers, by their hatches or line styles, in `rows` rows: the CPUs first, then the compilers
    in a column of their own, with empty places after the CPUs where needed.
    """
    blank = -(len(cpu_handles) + len(compiler_handles)) % rows
    handles = [*cpu_handles, *[mpl.patches.Patch(visible=False)] * blank, *compiler_handles]
    labels = [*cpu_labels, *[""] * blank, *compilers]
    return {"handles": handles, "labels": labels, "ncol": len(handles) // rows}


def legend_with_compilers(handles, labels, compiler_handles, compilers, columns=4) -> dict:
    """The handles, labels and number of columns of a legend of variants, in up to `columns`
    columns, and of compilers, which are below each other in a column of their own."""
    rows = max(len(compilers), math.ceil(len(labels) / columns))
    empty = mpl.patches.Patch(visible=False)
    out = {"handles": [], "labels": [], "ncol": 0}
    for part_handles, part_labels in ((handles, labels), (compiler_handles, compilers)):
        missing = -len(part_labels) % rows
        out["handles"] += [*part_handles, *[empty] * missing]
        out["labels"] += [*part_labels, *[""] * missing]
    out["ncol"] = len(out["labels"]) // rows
    return out


def add_unit_scale_args(parser: argparse.ArgumentParser) -> None:
    """Add the --unit/--scale/--y-max/--y-min flags shared by every ns_per_op plotting script, so
    names/defaults/help text can't drift between scripts."""
    parser.add_argument(
        "--unit", choices=["ops", "ns"], default="ops",
        help='Display unit: "ops" for throughput (default), "ns" for legacy time-per-operation.',
    )
    parser.add_argument(
        "--scale", choices=["log", "linear"], default="linear",
        help="Y-axis scale (default: linear).",
    )
    parser.add_argument(
        "--y-max", type=float, default=None,
        help="Fixed y-axis upper limit, in the selected --unit (default: auto-scaled from the data).",
    )
    parser.add_argument(
        "--y-min", type=float, default=None,
        help="Fixed y-axis lower limit, in the selected --unit (default: 0 for --scale linear, "
             "auto-scaled from the data for --scale log).",
    )
    parser.add_argument(
        "--sink", choices=SINKS, default=None,
        help="Benchmark sink mode of the results, added to the output file name before the unit "
             "and scale (default: none).",
    )


def apply_unit_scale_suffix(
    path: str | None, unit: str, scale: str, sink: str | None = None
) -> str | None:
    """Insert an unconditional "_<unit>_<scale>" suffix before a path's extension, preceded by the
    sink if given (e.g. "foo.png" -> "foo_sum_ops_log.png"), so runs with different --unit/--scale
    or sinks never silently overwrite each other's output. No-op for path=None (interactive
    display)."""
    if path is None:
        return None
    root, ext = os.path.splitext(path)
    sink_part = f"_{sink}" if sink else ""
    return f"{root}{sink_part}_{unit}_{scale}{ext}"


BENCHMARK_COLORS.update(PACKED_KMER_VARIANT_COLORS)
for _arch in SIMD_ARCH_NAMES:
    for _loop in ("chunked", "rolling", "bytewise"):
        for _form in CALLBACK_FORMS:
            BENCHMARK_COLORS[f"{_loop}_simd_{_arch}_{_form}"] = ARCH_COLORS[_arch]


# -------------------------------------------------------------------------------------------------
#     Shared x-axes
# -------------------------------------------------------------------------------------------------

def arch_slot(name: str) -> str:
    """The place of a variant on the x-axis that the panels of several CPUs share: the variant
    itself, except that the Neon variants have the place of their SSE2 ones, as both are 128 bits
    wide, and no CPU has both."""
    return re.sub(r"_neon(?=_|$)", "_sse2", name)


def slot_labels(names, label=benchmark_label) -> dict:
    """The places of the variants `names` (see arch_slot()) in their order, with the label of each:
    that of its variant, or with "SSE2 / Neon" where there are both."""
    slots = {}
    for name in names:
        slots.setdefault(arch_slot(name), []).append(name)
    out = {}
    for slot, members in slots.items():
        texts = list(dict.fromkeys(label(n) for n in members))
        if len(texts) == 2 and texts[0].replace("SSE2", "Neon") == texts[1].replace("SSE2", "Neon"):
            texts = [next(t for t in texts if "SSE2" in t).replace("SSE2", "SSE2 / Neon")]
        if len(texts) != 1:
            raise SystemExit(f"Several variants at one place of the x-axis: {members}")
        out[slot] = texts[0]
    return out


def label_columns(axes, shown, ticks, labels, rotation=45) -> None:
    """Label the x-axis of the lowest panel of each column only, out of the axes `shown`, for panels
    that share their x-axis. Where a panel is above an empty place of the grid, its labels are over
    that place, without room of their own in the layout."""
    placement = {"rotation": rotation, "ha": "right" if rotation else "center",
                 "rotation_mode": "anchor" if rotation else "default"}
    for col in range(axes.shape[1]):
        column = [ax for ax in axes[:, col] if ax in shown]
        for ax in column[:-1]:
            ax.set_xticks(ticks, [""] * len(labels))
        if not column:
            continue
        lowest = column[-1]
        if lowest is axes[-1, col]:
            lowest.set_xticks(ticks, labels, **placement)
            continue
        lowest.set_xticks(ticks, [""] * len(labels))
        lowest.set_zorder(1)  # Above the panels next to the empty place.
        for tick, label in zip(ticks, labels):
            text = lowest.annotate(
                label, (tick, 0), xycoords=("data", "axes fraction"), xytext=(0, -7),
                textcoords="offset points", va="top" if not rotation else "center",
                fontsize=mpl.rcParams["xtick.labelsize"], annotation_clip=False, **placement,
            )
            text.set_in_layout(False)


# How much lighter one form of a variant, or one value of a run, is drawn next to the other by
# default, see lighter(): unchecked next to checked, or the forward function next to the canonical
# one (S-rc).
LIGHTER = 0.55


def lighter(color, amount: float = LIGHTER) -> tuple:
    """`color` mixed with white by `amount`, for the lighter one of two forms or values, see
    LIGHTER."""
    rgb = np.array(mpl.colors.to_rgb(color))
    return tuple(rgb + (1.0 - rgb) * amount)


def platform_names(platforms) -> dict:
    """The names of the platforms of one figure: the model of a family, such as "EPYC 9655", is
    left out where the figure has only one of it."""
    platforms = list(dict.fromkeys(platforms))
    families = [p.split()[0] for p in platforms]
    return {
        p: family if family == "EPYC" and families.count(family) == 1 else p
        for p, family in zip(platforms, families)
    }


def draw_cpu_bars(ax, cpus, compilers, values, amounts=(0,)) -> None:
    """
    Bars of runs on `ax`, with one tick per CPU of `cpus` (labels that infer_platform() knows, in
    plot order), and the bars of its compilers of `compilers` side by side, in the color of the CPU
    and the hatch of the compiler, each with its value, see label_bar(). `values(cpu, compiler)`
    gives the values of the bars of a run, one per entry of `amounts`, side by side, in the color of
    the CPU mixed with white by that amount, see lighter(); or None, if there is no such run.
    """
    names = platform_names(infer_platform(c) for c in cpus)
    width = 0.8 / (len(compilers) * len(amounts))
    for i, cpu in enumerate(cpus):
        color = color_for_platform(infer_platform(cpu))
        bars = [
            (compiler, amount, value) for compiler in compilers
            if (run := values(cpu, compiler)) is not None
            for amount, value in zip(amounts, run, strict=True)
        ]
        # Centered on the tick of the CPU.
        for j, (compiler, amount, value) in enumerate(bars):
            x = i + width * (j - (len(bars) - 1) / 2)
            ax.bar(
                x, value, width=width, color=lighter(color, amount) if amount else color,
                hatch=hatch_for_compiler(compiler), edgecolor="white", linewidth=0, zorder=3,
            )
            label_bar(ax, x, value, width)
    ax.set_xticks(range(len(cpus)), [
        names[infer_platform(c)] if infer_platform(c) != "Other" else c for c in cpus
    ])
    ax.set_xlim(-0.6, len(cpus) - 0.4)


# -------------------------------------------------------------------------------------------------
#     Axis grid plot
# -------------------------------------------------------------------------------------------------

def plot_axis_grid(
    csv_paths, load_pivot, axis_labels, axis_colors, default_title,
    outpath, unit, scale, y_min, y_max, title=None, xtick_label=lambda t: t,
    noun=None, title_vary=(), title_form=None, per="run", share_y=False,
):
    """
    Grid of grouped bar charts, one panel per CPU/compiler (one CSV each, or a list of the CSVs of
    one directory, which are read together): techniques on the x-axis, one bar per "axis" value
    within each technique, e.g. the vectors and single k-mers of a SIMD extraction, or several
    (encoding, layout) combinations. With `per` "technique", one panel per technique instead, with
    the CPUs on the x-axis, see draw_cpu_grid(), and the same y-range for all with `share_y`.

    `load_pivot(csv_path, unit)` returns (suite, pivot), for one entry of `csv_paths`, with pivot
    index = technique, columns = axis values in display order, values in the display unit. The title
    is `title`, or that of the suite, see suite_title() with `title_vary` and `title_form`, and
    `default_title`, if any, after it. See draw_axis_grid() for the rest.
    """
    entries = [(p, platform_from_csv_path(p if isinstance(p, str) else p[0])) for p in csv_paths]
    entries.sort(key=lambda e: platform_compiler_sort_key(e[1]))
    # The compilers without their version and vendor; folders without one, such as the CI's, as they
    # are.
    entries = [
        (p, f"{run.rpartition(', ')[0]}, {infer_compiler(run)}" if ", " in run else run)
        for p, run in entries
    ]

    loaded = []
    for csv_path, label in entries:
        suite, pivot = load_pivot(csv_path, unit)
        loaded.append((label, suite, pivot))

    suites = {suite for _, suite, _ in loaded}
    if len(suites) != 1:
        raise ValueError(f"All input files must be from the same suite, found {sorted(suites)}")
    suite = suites.pop()
    if title is None:
        paths = [p if isinstance(p, str) else p[0] for p in csv_paths]
        title = suite_title(suite, paths, title_vary, title_form)
        title += f": {default_title}" if default_title else ""
    if per == "technique":
        # One panel per technique, at its arch_slot().
        panels = {}
        for slot, text in grid_slots(loaded, xtick_label).items():
            panels[text] = (suite, {
                label: pivot[[arch_slot(t) == slot for t in pivot.index]].iloc[0]
                for label, _, pivot in loaded if slot in map(arch_slot, pivot.index)
            })
        draw_cpu_grid(
            panels, axis_labels, title, outpath, unit, scale, y_min, y_max, noun, share_y=share_y
        )
        return
    draw_axis_grid(
        loaded, axis_labels, axis_colors, title, outpath, unit, scale, y_min, y_max,
        xtick_label=xtick_label, noun=noun, range_of=lambda label: label.rpartition(", ")[0],
    )


def grid_slots(loaded, label) -> dict:
    """The places of the techniques of all panels of `loaded`, with their labels, see
    slot_labels(): in the order of the panel with the most techniques, and then those of the
    others."""
    names = []
    for _, _, pivot in sorted(loaded, key=lambda panel: -len(panel[2].index)):
        names += [t for t in pivot.index if t not in names]
    return slot_labels(names, label)


def finish_grid(fig, axes, shown, groups, title, handles, outpath, y_max) -> None:
    """Hide the empty places of a grid of bar charts, and add the title, legend, and the labels of
    the bars (see fit_bar_labels() for `groups`); then save or show the figure."""
    for ax in axes.flat:
        if ax not in shown:
            ax.axis("off")
    # One legend for all panels, below the title, where it covers no bar.
    title_and_legend(fig, title, handles, [h.get_label() for h in handles], len(handles))
    fit_bar_labels(fig, groups, y_max)
    fit_ylabels(fig)
    if outpath:
        fig.savefig(outpath, dpi=300)
        print(f"Wrote {outpath}")
    else:
        plt.show()
    plt.close(fig)


def draw_axis_grid(
    loaded, axis_labels, axis_colors, title, outpath, unit, scale, y_min, y_max,
    xtick_label=lambda t: t, noun=None, ncols=2, range_of=lambda label: label,
):
    """
    The figure of plot_axis_grid(), of the panels `loaded`, as (panel title, suite, pivot), in at
    most `ncols` columns. `axis_labels`/`axis_colors` map each axis value to its legend label and
    bar color; `xtick_label` maps a technique to its tick label; the unit of the axis is that of the
    suite, or `noun`, see ylabel_for_unit(). The panels share their x-axis, whose labels are written
    once, see label_columns(), with the techniques at their arch_slot(). The panels with the same
    `range_of(panel title)`, such as those of one CPU, share their y-range. The value of each bar is
    written above it.
    """
    n = len(loaded)
    ncols = min(n, ncols)
    nrows = (n + ncols - 1) // ncols
    slots = grid_slots(loaded, xtick_label)
    positions = {slot: i for i, slot in enumerate(slots)}
    n_bars = max(pivot.shape[1] for _, _, pivot in loaded) * len(slots)
    panel_width = max(8, 0.35 * len(slots) + 0.12 * n_bars)
    label_height = 0.1 * max(len(line) for text in slots.values() for line in text.split("\n"))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(max(panel_width * ncols, 12), 3.4 * nrows + label_height),
        squeeze=False, layout="constrained",
    )
    shown = list(axes.flat)[:n]
    for ax, (label, suite, pivot) in zip(shown, loaded):
        apply_yscale(ax, scale)
        x = np.array([positions[arch_slot(t)] for t in pivot.index])
        axis_names = list(pivot.columns)
        bar_width = 0.8 / max(1, len(axis_names))
        for j, axis_name in enumerate(axis_names):
            vals = pivot[axis_name].values
            xpos = x + (j - (len(axis_names) - 1) / 2.0) * bar_width
            ax.bar(
                xpos, np.nan_to_num(vals, nan=0.0), width=bar_width,
                label=axis_labels[axis_name], color=axis_colors[axis_name],
            )
            for xi, val in zip(xpos, vals):
                if pd.notna(val):
                    label_bar(ax, xi, val, bar_width)
        ax.set_title(label)
        if ax in axes[:, 0]:
            ax.set_ylabel(ylabel_for_unit(unit, suite, noun))
        ax.set_xlim(-0.6, len(slots) - 0.4)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
    label_columns(axes, shown, range(len(slots)), list(slots.values()))

    groups = {}
    for ax, (label, _, pivot) in zip(shown, loaded):
        groups.setdefault(range_of(label), []).append((ax, pivot))
    for group in groups.values():
        axis_y_min, axis_y_max = compute_axis_limits(
            np.concatenate([pivot.values.ravel() for _, pivot in group]), scale
        )
        for ax, _ in group:
            ax.set_ylim(y_min if y_min is not None else axis_y_min,
                        y_max if y_max is not None else axis_y_max)
    finish_grid(
        fig, axes, shown, [[ax for ax, _ in group] for group in groups.values()], title,
        axes[0][0].get_legend_handles_labels()[0], outpath, y_max,
    )


def draw_cpu_grid(
    panels, axis_labels, title, outpath, unit, scale, y_min, y_max, noun=None, share_y=False,
    row_labels=None,
):
    """
    A grid of bar charts with the CPUs on the x-axis, in their colors: the first axis value in the
    color of the CPU, the second one lighter, and the compilers by hatch. `panels` maps each panel
    title to its suite, whose unit is that of the axis (or that of the `noun`), and to the values of
    its bars, as a series by axis value for each run, "<CPU>, <Compiler>", that has them. The value
    of each bar is written above it. The panels have the same y-range with `share_y`. The
    `row_labels`, if given, name the rows of panels, on the left of them.
    """
    runs = list(dict.fromkeys(run for _, values in panels.values() for run in values))
    cpus = list(dict.fromkeys(run.rpartition(", ")[0] for run in runs))
    # "Other" for a compiler not in COMPILER_ORDER, such as MSVC of a CI run.
    compilers = [
        c for c in [*COMPILER_ORDER, "Other"] if any(run.endswith(f", {c}") for run in runs)
    ]
    ncols = 2 if len(panels) == 4 else min(3, len(panels))
    nrows = -(-len(panels) // ncols)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=((7.5 if ncols < 3 else 5.8) * ncols, 3.6 * nrows + 0.6),
        squeeze=False, layout="constrained",
    )
    shown = list(axes.flat)[:len(panels)]
    width = 0.8 / (len(axis_labels) * len(compilers))
    limits, previous = [], None
    for ax, (panel, (suite, values)) in zip(shown, panels.items()):
        apply_yscale(ax, scale)
        plotted = []
        for i, cpu in enumerate(cpus):
            color = color_for_platform(infer_platform(cpu))
            bars = [
                (run.rpartition(", ")[2], j, value) for run, series in values.items()
                if run.rpartition(", ")[0] == cpu
                for j, value in enumerate(series[list(axis_labels)]) if pd.notna(value)
            ]
            for b, (compiler, j, value) in enumerate(bars):
                x = i + (b - (len(bars) - 1) / 2) * width
                ax.bar(
                    x, value, width=width, color=lighter(color) if j else color,
                    hatch=hatch_for_compiler(compiler), edgecolor="white", linewidth=0, zorder=3,
                )
                label_bar(ax, x, value, width)
                plotted.append(value)
        limits.append(compute_axis_limits(plotted, scale))
        ax.set_xlim(-0.6, len(cpus) - 0.4)
        ax.set_title(panel)
        # Once per row, if the panels of it have the same unit.
        ylabel = ylabel_for_unit(unit, suite, noun)
        if ax in axes[:, 0] or ylabel != previous:
            ax.set_ylabel(ylabel)
        previous = ylabel
        ax.grid(axis="y", linestyle="--", alpha=0.3, zorder=0)
    for row, text in zip(axes[:, 0], row_labels or []):
        row.annotate(
            text, (0, 0.5), xycoords="axes fraction", xytext=(-68, 0), textcoords="offset points",
            rotation=90, ha="right", va="center", multialignment="center", fontweight="bold",
            fontsize=mpl.rcParams["axes.labelsize"],
        )
    for ax, (low, high) in zip(shown, limits):
        if share_y:
            low, high = min(l for l, _ in limits), max(h for _, h in limits)
        ax.set_ylim(y_min if y_min is not None else low, y_max if y_max is not None else high)
    names = platform_names(infer_platform(c) for c in cpus)
    label_columns(
        axes, shown, range(len(cpus)), [names[infer_platform(c)] for c in cpus], rotation=0
    )
    handles = [
        mpl.patches.Patch(facecolor=lighter(COMPILER_GRAY) if j else COMPILER_GRAY, label=text)
        for j, text in enumerate(axis_labels.values())
    ] + [
        mpl.patches.Patch(facecolor=COMPILER_GRAY, hatch=hatch_for_compiler(c), edgecolor="white",
                          linewidth=0, label=c)
        for c in compilers
    ]
    finish_grid(fig, axes, shown, [shown] if share_y else None, title, handles, outpath, y_max)
