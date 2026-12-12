#!/usr/bin/env python3
"""
The tables of the manuscript and its supplement, and the numbers that its text quotes, from the
result tables of the benchmarks.

All values come from the results with the barrier sink, except where noted, at the fixed point of
plot_common.py (k = 31, ACGT, LSB, the mask set W22L31), with the mean over the cases left, which
are the masks of the single-mask suites. The values of all masks of a set at once are per position,
see read_results_csv(). Values are rounded only where they are written out. The
variants to choose from are declared below: "fastest" is the fastest variant, the fastest of the
loops of for_each_kmer() and for_each_spaced_kmer() with every SIMD arch (these functions themselves
have only one arch, see CandidateSimdArchs), as a direct call of the loop, and nothing else is
picked by its time, except the fastest DuoHash method of each run in S-dr. The "pick" of a run, the
default algorithm in the tables, is the variant that for_each_kmer() or for_each_spaced_kmer() runs
there; where it stands for these functions, its time is that of the function itself, from the
suites of the wrappers (for_each_kmer.csv, for_each_spaced_kmer_single.csv,
for_each_spaced_kmer_multi.csv, see wrapper_time()), and elsewhere that of a direct call of its
loop.

 - S-tp, S-tp-vectors, S-tp-packed, S-tp-packed-vectors: for each CPU and compiler, the default
   algorithm through its wrapper, and the fastest variant as a direct call, for the k-mers and the
   spaced k-mers with one mask and with several, from ASCII and from packed input, with one k-mer
   per call, and with one SIMD vector of k-mers per call;
 - S-tm: how much slower than the better of the two are the SIMD loop that for_each_kmer() runs and
   the scalar loop, in each mode of handling the k-mers (barrier, write, sum), as direct calls;
 - S-ge: for_each_kmer() and for_each_spaced_kmer() on the human genome, in each row of the genome
   sweep, and the packing of the genome;
 - S-dr: for_each_spaced_kmer() against the fastest DuoHash method;
 - S-td-*: all variants of a suite, per CPU and compiler, for each layout (and encoding) and
   callback form;
 - numbers: the quoted numbers, each with its range over the runs, and over those on x86, with the
   run of each end, the figures and tables that show it, and its sources.

Writes each table as CSV (all digits), Markdown, HTML, and LaTeX, and the numbers as CSV, Markdown,
and HTML, into --out-dir, and the CSVs of the tables once more into --csv-dir, if given, with a
README that describes them, for use outside of the manuscript. The numbers are over the runs of the
figures (--dir), or, where the text quotes those of the tables, over the runs of the tables, which
are those and the --extra-dir, all run folders of the barrier mode; some are of one CPU or run.

Usage example:
  python plot/figures/manuscript_numbers.py --dir results/AMD_EPYC_9655/Clang_21/barrier \\
      --extra-dir results/AMD_EPYC_9684X/Clang_21/barrier --out-dir figures/Manuscript
"""

import argparse
import html
import math
import os
import re
import sys
from dataclasses import dataclass, field, replace
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, '.')
from plot_common import (
    BENCHMARK_ORDER,
    CALLBACK_FORMS,
    DEFAULT_PACKER,
    DUOHASH_FOLDER,
    DUOHASH_MASK_SETS,
    FIXED_POINT,
    RUN_LOG,
    SEQUENCE_PACK_ORDER,
    UNIT_NOUN_SINGULAR,
    at_fixed_point,
    benchmark_label,
    case_without,
    prefer_case,
    check_variants,
    for_each_algorithm,
    for_each_suite,
    for_each_time,
    infer_compiler,
    infer_platform,
    masks_per_position,
    note,
    parse_case,
    platform_compiler_sort_key,
    platform_from_csv_path,
    read_duohash_csv,
    read_results_csv,
    require_complete_variants,
    require_distinct_runs,
    significant,
    unit_noun_for_suite,
    variant_label,
)
from plot_genome_sweep import check_estimate
from plot_human_genome import load as load_human_genome

# The SIMD archs of the variants of the wrappers, in order of their width, and Neon.
ARCHS = ["sse2", "avx2", "avx512", "neon"]

# The blocks of the tables: the kinds of extraction, by the checked suite from ASCII; and by that
# from packed input, of S-tp-packed and S-pp.
BLOCKS = {
    "kmers": "kmer_extract_ascii_checked",
    "single": "spaced_kmer_extract_ascii_checked_single",
    "multi": "spaced_kmer_extract_ascii_checked_multi",
}
PACKED_BLOCKS = {block: suite.replace("_ascii_", "_packed_") for block, suite in BLOCKS.items()}

# The ranges of k of S-tm: the loops with shifts of their own start at k = 30, and those below k = 8
# are of little practical use.
MODE_K_RANGES = {"8-29": range(8, 30), "30-32": range(30, 33)}

# The sink modes of S-tm, S-dr and S-pm, in the order of the tables and panels.
MODES = ["barrier", "write", "sum"]

# The external packers, by their name in the numbers, with the variants that their repositories
# have: FastDNA's LUT and ordered PEXT, which exist in the MSB layout only, and its unordered PEXT,
# 1x and 2x unrolled, in LSB (its 4x unrolled PEXT is our addition, see
# benchmarks/external/fastdna.hpp); cute-nucleotides in LSB. See pack_times() for the layouts.
EXTERNAL_PACKERS = {
    "FastDNA": ("fastdna", [
        "fastdna_lut", "fastdna_pext_ordered", "fastdna_pext_unordered",
        "fastdna_pext_unordered_unroll2",
    ]),
    "cute-nucleotides": ("cute", ["cute_mul", "cute_movemask"]),
}

# The methods of the DuoHash benchmark to choose from, which are those of its figure, S-dh.
DUOHASH_METHODS = {
    "single": ["naive", "FSH", "ISSH"],
    "multi": ["naive", "FSH", "ISSH", "FSH_multi", "MISSH_v1", "MISSH_col", "MISSH_row"],
}

# The note on what the callback does, in the captions of the tables with the default algorithms.
CALLBACK_NOTE = (
    "Which variant is the fastest depends on what the callback does with the k-mers: in the "
    "barrier mode shown here, each k-mer has to be in a register of its own, for which the SIMD "
    "loops have to unpack their vectors, so that the scalar loop is faster for many k; with "
    "callbacks that store or add up the k-mers, the SIMD loop mostly is, see S-tm."
)


# -------------------------------------------------------------------------------------------------
#     Results
# -------------------------------------------------------------------------------------------------

def run_label(directory):
    """The CPU and compiler of a run folder, such as "AMD EPYC 9655, Clang 21"."""
    return platform_from_csv_path(str(Path(directory) / "x.csv"))


def run_fields(directory):
    """The CPU and compiler columns of the tables of one run folder."""
    label = run_label(directory)
    return {"cpu": infer_platform(label), "compiler": infer_compiler(label)}


def is_x86(label):
    """Whether the CPU of a run label is an x86 one: all that are not from Apple."""
    return not label.startswith("Apple")


def in_mode(directory, mode):
    """The folder of another sink mode of the same run."""
    return Path(directory).parent / mode


_tables = {}


def table(directory, suite):
    """The checked table of one suite of one run folder."""
    path = Path(directory) / f"{suite}.csv"
    if not path.is_file():
        raise SystemExit(f"{path} is missing")
    if path not in _tables:
        _tables[path] = read_results_csv(path)
    return _tables[path]


def variant_means(directory, suite, variants=None, keep=(), fixed=None):
    """
    The mean time in ns of each of the `variants` (default: all) that the table has, over the cases
    at the fixed point, or `fixed` (except for the fields in `keep`), each over the same cases.
    """
    df = table(directory, suite)
    if variants is not None:
        df = df[df["benchmark"].isin(variants)]
    df = at_fixed_point(df, keep=keep, fixed=fixed)
    if df.empty:
        raise SystemExit(f"{directory}/{suite}.csv: no rows of {variants}")
    df = require_complete_variants(df)
    return df.groupby("benchmark")["ns_per_op"].mean()


def single_value(directory, suite, variant, **kwargs):
    """The mean time of one variant, see variant_means()."""
    means = variant_means(directory, suite, [variant], **kwargs)
    return means[variant]


# -------------------------------------------------------------------------------------------------
#     Wrapper Variants
# -------------------------------------------------------------------------------------------------

def wrapper_variants(suite, form):
    """The variants of `suite` (an extraction from ASCII or from packed input) of the loops of
    for_each_kmer() or for_each_spaced_kmer(), with all archs and the callback `form`, see
    kmer_estimate.hpp and spaced_kmer_estimate.hpp: the chunked loops from ASCII, and the bytewise
    ones from packed input; the scalar ones call back with one k-mer at a time in both forms. The
    fastest variant is the fastest of them."""
    loop = "bytewise" if "_packed_" in suite else "chunked"
    if suite.startswith("spaced_kmer"):
        scalar, simd = [f"{loop}_scalar_pext", f"{loop}_scalar_butterfly"], f"{loop}_simd_butterfly"
    else:
        scalar, simd = [f"{loop}_scalar"], f"{loop}_simd"
    return scalar + [f"{simd}_{arch}_{form}" for arch in ARCHS]


def pick_variant(directory, suite, form):
    """The default algorithm of `suite`, for the callback `form`: the algorithm that the run
    recorded, with the form as the suffix of the SIMD variants; must be a variant of the wrapper."""
    algorithm = for_each_algorithm(str(Path(directory) / "x.csv"), suite)
    if algorithm is None:
        raise SystemExit(f"{directory}: no default algorithm recorded for {suite}")
    name = f"{algorithm}_{form}" if "simd" in algorithm.split("_") else algorithm
    if name not in wrapper_variants(suite, form):
        raise SystemExit(f"{directory}: the default algorithm {name} is no variant of the wrapper")
    return name


def wrapper_time(directory, suite, form, fixed=FIXED_POINT):
    """The time of the default algorithm of `suite`, a suite of the direct calls, through
    for_each_kmer() or for_each_spaced_kmer(), with the callback `form`, at the point `fixed`: the
    row of the wrapper in its suite in the run folder `directory`, see for_each_suite() and
    for_each_time(); one mask at a time, the mean over the masks, or with "mask" in `fixed`, that
    mask only."""
    wrapper, prefix = for_each_suite(suite)
    return for_each_time(table(directory, wrapper), prefix, form, fixed)[1]


def wrapper_source(suite, form, mode="barrier", fixed=FIXED_POINT):
    """The source of the numbers of wrapper_time(), in the sink `mode`: the CSV and the rows that
    it reads."""
    wrapper, prefix = for_each_suite(suite)
    if wrapper == "for_each_kmer":
        which = f"k = {fixed['k']}"
    elif "mask" in fixed:
        which = f"mask {fixed['mask']} of W22L31"
    elif wrapper == "for_each_spaced_kmer_single":
        which = "the mean over the masks of W22L31"
    else:
        which = f"mask_set {fixed['mask_set']} (W22L31)"
    return f"{wrapper}.csv: {prefix}<default algorithm>, callback={form}, {which}, {mode}"


def pick_and_fastest(directory, suite, form, fixed=FIXED_POINT):
    """The default algorithm and its time through its wrapper, see wrapper_time(), and the fastest
    variant and its time as a direct call, at the point `fixed`, as {"pick", "pick_ns", "fastest",
    "fastest_ns"}. The default algorithm must have been measured as a direct call as well, so that
    it can be the fastest variant."""
    means = variant_means(directory, suite, wrapper_variants(suite, form), fixed=fixed)
    pick = pick_variant(directory, suite, form)
    if pick not in means.index:
        raise SystemExit(f"{directory}: {suite} has no variant {pick}, the default algorithm")
    fastest = means.idxmin()
    return {"pick": pick, "pick_ns": wrapper_time(directory, suite, form, fixed),
            "fastest": fastest, "fastest_ns": means[fastest]}


def note_missing(directories, form, blocks=BLOCKS):
    """Note the variants of the wrappers that the tables of some runs lack, such as Neon on x86, in
    the suites of `blocks`."""
    for suite in blocks.values():
        shown = {
            run_label(d): set(table(d, suite)["benchmark"]) for d in directories
        }
        check_variants(wrapper_variants(suite, form), shown, benchmark_label)


def variant_text(name):
    """The label of a variant in the tables, in one line."""
    return benchmark_label(name).replace("\n", " ")


# -------------------------------------------------------------------------------------------------
#     Tables
# -------------------------------------------------------------------------------------------------

@dataclass
class Column:
    """A column of a table: its key in the data, its header, the header of its group, if any, the
    format of its numbers, such as ".2f", or "sig3" for three significant digits, or none for text,
    and whether its largest number is bold. A missing number is a dash."""
    key: str
    header: str
    group: str = ""
    format: str = ""
    bold_max: bool = False


@dataclass
class Table:
    """A table of the manuscript: its name, such as "S-tp", title, caption, columns, and data."""
    name: str
    title: str
    caption: str
    columns: list
    df: pd.DataFrame
    csv: pd.DataFrame = None  # The data of the CSV, if not `df`.

    def cells(self, bold=lambda text: text):
        """The rows as text, rounded, with `bold` applied to the cells of the largest numbers."""
        def cell(row, c):
            if not c.format:
                return str(row[c.key])
            if pd.isna(row[c.key]):
                return "-"
            text = (
                significant(row[c.key]) if c.format == "sig3" else format(row[c.key], c.format)
            )
            return bold(text) if c.bold_max and row[c.key] == self.df[c.key].max() else text
        return [[cell(row, c) for c in self.columns] for _, row in self.df.iterrows()]

    def write(self, out_dir):
        base = os.path.join(out_dir, self.name)
        self.write_csv(out_dir)
        with open(base + ".md", "w") as f:
            f.write(self.markdown())
        with open(base + ".html", "w") as f:
            f.write(self.html())
        with open(base + ".tex", "w") as f:
            f.write(self.latex())
        print(f"Wrote {base}.csv, .md, .html, .tex")

    def write_csv(self, folder):
        (self.df if self.csv is None else self.csv).to_csv(
            os.path.join(folder, f"{self.name}.csv"), index=False
        )

    def markdown(self):
        heads = [f"{c.group}: {c.header}" if c.group else c.header for c in self.columns]
        rows = [heads, ["---"] * len(heads)] + self.cells(lambda text: f"**{text}**")
        lines = ["| " + " | ".join(r) + " |" for r in rows]
        return f"**{self.name}. {self.title}.** {self.caption}\n\n" + "\n".join(lines) + "\n"

    def group_spans(self):
        """The groups of the columns, as (group, number of its columns), in order."""
        spans = []
        for c in self.columns:
            if spans and spans[-1][0] == c.group and c.group:
                spans[-1][1] += 1
            else:
                spans.append([c.group, 1])
        return spans

    def html(self):
        e = html.escape
        out = [f'<table id="{e(self.name)}">',
               f"<caption><strong>{e(self.name)}. {e(self.title)}.</strong> {e(self.caption)}"
               "</caption>", "<thead>"]
        if any(c.group for c in self.columns):
            out.append("<tr>" + "".join(
                f'<th colspan="{n}">{e(group)}</th>' for group, n in self.group_spans()
            ) + "</tr>")
        out.append("<tr>" + "".join(f"<th>{e(c.header)}</th>" for c in self.columns) + "</tr>")
        out.append("</thead>\n<tbody>")
        for row in self.cells(lambda text: "\0" + text):
            out.append("<tr>" + "".join(
                f"<td><strong>{e(cell[1:])}</strong></td>" if cell.startswith("\0")
                else f"<td>{e(cell)}</td>" for cell in row
            ) + "</tr>")
        out.append("</tbody>\n</table>\n")
        return "\n".join(out)

    def latex(self):
        def tex(text):
            for a, b in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("&", r"\&"), ("%", r"\%"),
                         ("#", r"\#")):
                text = text.replace(a, b)
            return re.sub(r"'(\w+)'", r"`\1'", text)  # Opening quotes.
        spec = "".join("r" if c.format else "l" for c in self.columns)
        out = [rf"% {self.name}. {self.title}. {self.caption}", rf"\begin{{tabular}}{{{spec}}}"]
        if any(c.group for c in self.columns):
            out.append(" & ".join(
                rf"\multicolumn{{{n}}}{{l}}{{{tex(group)}}}" for group, n in self.group_spans()
            ) + r" \\")
        out.append(" & ".join(tex(c.header) for c in self.columns) + r" \\")
        out.append(r"\hline")
        out += [
            " & ".join(
                rf"\textbf{{{tex(cell[1:])}}}" if cell.startswith("\0") else tex(cell)
                for cell in row
            ) + r" \\" for row in self.cells(lambda text: "\0" + text)
        ]
        out.append(r"\end{tabular}")
        return "\n".join(out) + "\n"


def sorted_runs(directories):
    """The run folders in the order of all plots: by CPU, then compiler."""
    return sorted(directories, key=lambda d: platform_compiler_sort_key(run_label(d)))


def block_titles(directories):
    """The titles of the BLOCKS; the number of masks is from the logs of the runs."""
    masks = masks_per_position(directories, FIXED_POINT["mask_set"])
    return {
        "kmers": f"k-mers, k = {FIXED_POINT['k']}",
        "single": "spaced k-mers, one mask",
        "multi": f"spaced k-mers, {masks} masks per position",
    }


def picks(directories, form, blocks=BLOCKS):
    """One row per run and block of `blocks`, with the variants of pick_and_fastest()."""
    rows = []
    for directory in sorted_runs(directories):
        for block, suite in blocks.items():
            rows.append({
                **run_fields(directory), "block": block,
                **pick_and_fastest(directory, suite, form),
            })
    return pd.DataFrame(rows)


def picks_table(directories, form, inp="ascii"):
    """S-tp, S-tp-vectors, S-tp-packed, or S-tp-packed-vectors, see the description above."""
    blocks = PACKED_BLOCKS if inp == "packed" else BLOCKS
    df = picks(directories, form, blocks)
    titles = block_titles(directories)
    rows = []
    for (cpu, compiler), group in df.groupby(["cpu", "compiler"], sort=False):
        row = {"cpu": cpu, "compiler": compiler}
        for _, part in group.iterrows():
            b = part["block"]
            row[f"{b}_default"] = variant_text(part["pick"])
            row[f"{b}_default_g_per_s"] = 1.0 / part["pick_ns"]
            row[f"{b}_default_ns"] = part["pick_ns"]
            row[f"{b}_fastest"] = variant_text(part["fastest"])
            row[f"{b}_fastest_g_per_s"] = 1.0 / part["fastest_ns"]
            row[f"{b}_fastest_ns"] = part["fastest_ns"]
        rows.append(row)
    columns = [Column("cpu", "CPU"), Column("compiler", "Compiler")]
    for block in blocks:
        group = titles[block]
        columns += [
            Column(f"{block}_default", "default algorithm (through for_each_*())", group),
            Column(f"{block}_default_g_per_s", "G/s", group, ".2f"),
            Column(f"{block}_fastest", "fastest variant (direct call)", group),
            Column(f"{block}_fastest_g_per_s", "G/s", group, ".2f"),
        ]
    per_call = "one SIMD vector of k-mers" if form == "vectors" else "one k-mer"
    source = "from packed input" if inp == "packed" else "from ASCII"
    caption = (
        f"Throughput in G (spaced) k-mers/s, and in G positions/s for all masks at once, with "
        f"{per_call} per call, {source}, checked, LSB "
        f"layout, barrier mode; {'S-pp' if inp == 'packed' else 'S-pf'} draws those of the CPUs "
        "of the figures. The default algorithm is the one that for_each_kmer() or "
        "for_each_spaced_kmer() runs, which is its estimate of the fastest one: the first one in a "
        "fixed order of preference that suits the CPU and the build, the same for all callbacks; "
        "its throughput is measured through these functions. The fastest variant is the fastest "
        "of the loops of for_each_kmer() and for_each_spaced_kmer() as a direct call, with all "
        "SIMD widths, also those that these functions do not use, as they have one only; it can "
        "be the default algorithm itself. The spaced k-mers are of the mask set W22L31, one mask "
        "at a time (the mean over its masks), or all of its masks at once. Each throughput "
        "is 1 / the time, which is the best of 5 repeats. "
    )
    if form == "vectors":
        scalar = list(dict.fromkeys(variant_text(v) for suite in blocks.values()
                                    for v in wrapper_variants(suite, form)
                                    if "simd" not in v.split("_")))
        caption += (
            f"The scalar loops ({', '.join(scalar[:-1])}, and {scalar[-1]}) call back with one "
            "k-mer at a time also here. The numbers do not include the work of a consumer of the "
            "vectors."
        )
    else:
        caption += CALLBACK_NOTE
    name = "S-tp" + ("-packed" if inp == "packed" else "") + (
        "-vectors" if form == "vectors" else ""
    )
    title = "Default algorithm and fastest variant, " + (
        "from packed input, " if inp == "packed" else ""
    ) + ("SIMD vectors" if form == "vectors" else "one k-mer per call")
    return Table(name, title, caption, columns, pd.DataFrame(rows))


def mode_times(folder, suite):
    """The default algorithm of the k-mers `suite` in the run folder `folder`, which must be a SIMD
    loop, and the times of it and of Chunked scalar, with one k-mer per call, as a table with a
    column per variant and a row per k of MODE_K_RANGES."""
    pick = pick_variant(folder, suite, "scalars")
    if "simd" not in pick.split("_"):
        raise SystemExit(f"{folder}: for_each_kmer() runs {pick}, not a SIMD loop")
    df = table(folder, suite)
    df = at_fixed_point(df[df["benchmark"].isin([pick, "chunked_scalar"])], keep=("k",))
    df = df.assign(k=df["case"].map(lambda c: int(parse_case(str(c))["k"])))
    times = df.pivot(index="k", columns="benchmark", values="ns_per_op")
    for k in (k for ks in MODE_K_RANGES.values() for k in ks):
        if set(times.columns) != {pick, "chunked_scalar"} or k not in times.index \
                or times.loc[k].isna().any():
            raise SystemExit(f"{folder}: not both loops at k = {k} in {suite}")
    return pick, times


def mode_table(directories):
    """S-tm, see the description above."""
    suite = BLOCKS["kmers"]
    rows = []
    for k_name, ks in MODE_K_RANGES.items():
        for mode in MODES:
            losses = {"default": [], "scalar": []}
            default_wins = 0
            for directory in sorted_runs(directories):
                pick, times = mode_times(in_mode(directory, mode), suite)
                for k in ks:
                    best = times.loc[k].min()
                    losses["default"].append(times.loc[k, pick] / best)
                    losses["scalar"].append(times.loc[k, "chunked_scalar"] / best)
                    default_wins += times.loc[k, pick] < times.loc[k, "chunked_scalar"]
            row = {"k": k_name, "mode": mode, "runs": len(directories),
                   "cases": len(losses["default"]), "default_faster": default_wins}
            for name, values in losses.items():
                row[f"{name}_geomean"] = math.exp(sum(map(math.log, values)) / len(values))
                row[f"{name}_worst"] = max(values)
            rows.append(row)
    columns = [
        Column("k", "k"), Column("mode", "Mode"),
        Column("default_geomean", "geometric mean", "default algorithm (SIMD)", ".2f"),
        Column("default_worst", "worst", "default algorithm (SIMD)", ".2f"),
        Column("scalar_geomean", "geometric mean", "Chunked scalar", ".2f"),
        Column("scalar_worst", "worst", "Chunked scalar", ".2f"),
        Column("default_faster", "SIMD faster", "", "d"),
        Column("cases", "of cases", "", "d"),
    ]
    caption = (
        "Slowdown against the better of the two loops (1.00: the better one), over the "
        f"{len(directories)} runs (CPU and compiler) and all k of a row, k-mers from ASCII, "
        "checked, LSB layout, one k-mer per call. k = 30 to 32 have loops of their own; k below 8 "
        "is left out. In the barrier mode each k-mer has to be in a register of its own, which is "
        "the most demanding for the SIMD loop, as it has to unpack its vectors; in the write mode "
        "the k-mers are stored, and in the sum mode they are added up."
    )
    return Table("S-tm", "k-mers: the SIMD loop of for_each_kmer() and the scalar loop, by mode",
                 caption, columns, pd.DataFrame(rows))


# The panels of the genome sweep figure S-ge, see plot_genome_sweep.py, which the genome numbers
# quote.
GENOME_PANELS = {
    ("kmers", "ascii"): ("k-mers", "from ASCII"),
    ("kmers", "packed"): ("k-mers", "from packed input"),
    ("spaced_kmers", "ascii"): ("spaced k-mers", "from ASCII"),
    ("spaced_kmers", "packed"): ("spaced k-mers", "from packed input"),
}


def genome_positions(directory):
    """The number of positions of the k-mers in the genome: n - k + 1 of each of its sequences."""
    path = Path(directory) / "genome_sweep_sys_info.txt"
    match = re.search(r"(\d+) sequences, (\d+) nucleotides", path.read_text())
    if not match:
        raise SystemExit(f"{path}: no number of sequences and nucleotides")
    sequences, nucleotides = map(int, match.groups())
    return nucleotides - sequences * (int(FIXED_POINT["k"]) - 1)


def genome_time(directory, kind, inp, form="scalars"):
    """The time of one row of the genome sweep, by its kind (see CASE_FIELDS), input, and callback
    `form`: of for_each_kmer() or for_each_spaced_kmer() with the default algorithm, per (spaced)
    k-mer, or per position for all masks at once, or of the packing ("pack"), per nucleotide, which
    has no form."""
    df = table(directory, "genome_sweep")
    fields = df["case"].map(lambda c: parse_case(str(c)))
    name = (
        "pack_sequence_checked" if kind == "pack"
        else f"for_each_{kind.replace('kmers', 'kmer')}_{form}"
    )
    rows = df[fields.map(lambda f: f["kind"] == kind and f["input"] == inp)
              & (df["benchmark"] == name)]
    if len(rows) != 1:
        raise SystemExit(f"{directory}/genome_sweep.csv: not one {name} row of {kind} from {inp}")
    if kind != "pack":
        estimate = fields[rows.index[0]]["estimate"]
        check_estimate(f"{directory}/genome_sweep.csv", kind, inp, estimate)
    return rows["ns_per_op"].iloc[0]


def genome_table(directories):
    """S-ge, see the description above."""
    masks = masks_per_position(directories, FIXED_POINT["mask_set"])
    kinds = {"kmers": f"k-mers, k = {FIXED_POINT['k']}", "spaced_kmers": "spaced k-mers, one mask",
             "spaced_kmers_multi": f"spaced k-mers, {masks} masks per position"}
    inputs = {"ascii": "from ASCII", "packed": "from packed input"}
    cells = [(kind, inp, form) for kind in kinds for inp in inputs for form in FORMS]
    rows = []
    for directory in sorted_runs(directories):
        row = run_fields(directory)
        for kind, inp, form in cells:
            ns = genome_time(directory, kind, inp, form)
            row[f"{kind}_{inp}_{form}_g_per_s"], row[f"{kind}_{inp}_{form}_ns"] = 1.0 / ns, ns
        ns = genome_time(directory, "pack", "ascii")
        row["pack_g_per_s"], row["pack_ns"] = 1.0 / ns, ns
        rows.append(row)
    columns = [Column("cpu", "CPU"), Column("compiler", "Compiler")] + [
        Column(f"{kind}_{inp}_{form}_g_per_s", FORMS[form], f"{kinds[kind]}, {inputs[inp]}", ".2f")
        for kind, inp, form in cells
    ] + [Column("pack_g_per_s", "G nucleotides/s", "packing, checked", ".2f")]
    caption = (
        "Throughput of for_each_kmer() and for_each_spaced_kmer() on the human genome in "
        f"G (spaced) k-mers/s, k = {FIXED_POINT['k']}, and the first mask of W22L31, and in "
        f"G positions/s for all of its {masks} masks at once, from ASCII and from packed input, "
        "with one k-mer per call and with SIMD vectors, checked, LSB layout, barrier mode, with "
        "the default algorithm of each run; and of the checked packing of the genome, the packed "
        "input of these functions, in G nucleotides/s. S-ge draws the k-mers and one mask, of the "
        "CPUs of the figures. Each value is the fastest of 3 passes."
    )
    return Table("S-ge", "Human genome, default algorithm", caption, columns, pd.DataFrame(rows))


def duohash_rows(directories):
    """One row per run and number of masks (single, multi): the fastest DuoHash method and its time
    per spaced k-mer, or per position for all masks, and the time of for_each_spaced_kmer() with
    one spaced k-mer per call, see wrapper_time(), in both modes of S-dr; runs without DuoHash
    results are left out, with a note."""
    rows = []
    for directory in sorted_runs(directories):
        path = Path(directory).parent / DUOHASH_FOLDER / "best_of_3.csv"
        if not path.is_file():
            note(f"No DuoHash results of {run_label(directory)}, leaving it out of S-dr")
            continue
        duohash = read_duohash_csv(path)
        for masks, methods in DUOHASH_METHODS.items():
            part = at_fixed_point(duohash[duohash["suite"] == f"duohash_{masks}"])
            times = part[part["benchmark"].isin(methods)].set_index("benchmark")["ns_per_op"]
            if set(times.index) != set(methods) or not times.index.is_unique:
                raise SystemExit(f"{path}: not all methods of {methods} at {masks}, W22L31")
            method = times.idxmin()
            # DuoHash runs its single-mask case with the first mask of the set, so fisk as well.
            suite = f"spaced_kmer_extract_ascii_unchecked_{masks}"
            fixed = {**FIXED_POINT, "mask": "0"} if masks == "single" else FIXED_POINT
            row = {**run_fields(directory), "run": run_label(directory), "masks": masks,
                   "method": method, "duohash_ns": times[method],
                   **{f"{m}_ns": times[m] for m in methods}}
            for mode in ("barrier", "write"):
                folder = in_mode(directory, mode)
                pick = pick_variant(folder, suite, "scalars")
                ns = wrapper_time(folder, suite, "scalars", fixed)
                row.setdefault("pick", pick)
                if row["pick"] != pick:
                    raise SystemExit(f"{directory}: the default algorithms of the modes differ")
                row[f"fisk_{mode}_ns"] = ns
                row[f"ratio_{mode}"] = times[method] / ns
            rows.append(row)
    return pd.DataFrame(rows)


def duohash_ranges(df):
    """The ranges of the speedups of S-dr in its caption, over all runs and over those of x86, with
    the run of each end."""
    texts = []
    for masks, name in (("single", "one mask"), ("multi", "all masks of the set")):
        part = df[df["masks"] == masks]
        for mode in ("barrier", "write"):
            ends = []
            for runs, rows in (("all runs", part), ("x86", part[part["run"].map(is_x86)])):
                ratio = rows.set_index("run")[f"ratio_{mode}"]
                ends.append(f"{ratio.min():.1f}x ({ratio.idxmin()}) to {ratio.max():.1f}x "
                            f"({ratio.idxmax()}) over {runs}")
            texts.append(f"{name}, {mode} mode: " + ", ".join(ends))
    return "Speedup of fisk over DuoHash: " + "; ".join(texts) + "."


def duohash_table(directories):
    """S-dr, see the description above."""
    df = duohash_rows(directories)
    masks = masks_per_position(directories, FIXED_POINT["mask_set"])
    out = []
    for (cpu, compiler), group in df.groupby(["cpu", "compiler"], sort=False):
        for _, part in group.iterrows():
            out.append({
                "cpu": cpu, "compiler": compiler,
                "masks": "one mask" if part["masks"] == "single" else f"{masks} masks",
                "method": benchmark_label(part["method"]),
                "duohash_g_per_s": 1.0 / part["duohash_ns"], "duohash_ns": part["duohash_ns"],
                "default": variant_text(part["pick"]),
                "fisk_barrier_g_per_s": 1.0 / part["fisk_barrier_ns"],
                "fisk_write_g_per_s": 1.0 / part["fisk_write_ns"],
                "fisk_barrier_ns": part["fisk_barrier_ns"], "fisk_write_ns": part["fisk_write_ns"],
                "ratio_barrier": part["ratio_barrier"], "ratio_write": part["ratio_write"],
            })
    fisk = "fisk, default algorithm (through for_each_spaced_kmer())"
    columns = [
        Column("cpu", "CPU"), Column("compiler", "Compiler"), Column("masks", "Masks"),
        Column("method", "method", "DuoHash, fastest"),
        Column("duohash_g_per_s", "G/s", "DuoHash, fastest", ".3f"),
        Column("default", "variant", fisk),
        Column("fisk_barrier_g_per_s", "G/s, barrier", fisk, ".2f"),
        Column("fisk_write_g_per_s", "G/s, write", fisk, ".2f"),
        Column("ratio_barrier", "barrier", "fisk / DuoHash", ".1f"),
        Column("ratio_write", "write", "fisk / DuoHash", ".1f"),
    ]
    caption = (
        "Throughput in G spaced k-mers/s with one mask, and in G positions/s with all masks at "
        "once, mask set W22L31, from ASCII, unchecked, LSB layout. The "
        "DuoHash method is the fastest of those of S-dh in the run, as its "
        "repository has them (built with its flags, -O3 without -march; the best of 3 runs), and "
        "fisk is measured through for_each_spaced_kmer(), which runs its default algorithm, with "
        "one spaced k-mer per call. With one mask, both use the "
        "first mask of the set, not the mean over its masks as in S-pf. The DuoHash benchmark of "
        "our fork uses random reads of 150 bases, and its methods allocate and store all results "
        "per read; its times are converted from input bases to spaced k-mers, and to positions "
        "with all masks. As DuoHash stores "
        "its results, and fisk passes them to a callback, the write mode, where the callback "
        "stores the k-mers, is the closest comparison. All other figures and tables of the "
        "extraction show the barrier mode only, except S-pm and S-tm, which compare the modes. "
        + duohash_ranges(df)
    )
    return Table("S-dr", "fisk and DuoHash", caption, columns, pd.DataFrame(out))


# The suites of the detail tables, by their name in the tables, with their title and the encodings
# and layouts to show, where the suite varies them.
DETAIL_SUITES = {
    "kmers-ascii": ("kmer_extract_ascii_checked", "k-mers from ASCII, checked", ["acgt"]),
    "kmers-packed": ("kmer_extract_packed_checked", "k-mers from packed input, checked", [None]),
    "spaced-ascii-single": (
        "spaced_kmer_extract_ascii_checked_single", "spaced k-mers from ASCII, checked, one mask",
        [None]
    ),
    "spaced-ascii-multi": (
        "spaced_kmer_extract_ascii_checked_multi",
        "spaced k-mers from ASCII, checked, several masks per position", [None]
    ),
    "spaced-packed-single": (
        "spaced_kmer_extract_packed_checked_single",
        "spaced k-mers from packed input, checked, one mask", [None]
    ),
    "spaced-packed-multi": (
        "spaced_kmer_extract_packed_checked_multi",
        "spaced k-mers from packed input, checked, several masks per position", [None]
    ),
    "pack-unchecked": (
        "sequence_pack_unchecked", "packing ASCII, unchecked", ["acgt", "actg"]
    ),
    "pack-checked": ("sequence_pack_checked", "packing ASCII, checked", ["acgt", "actg"]),
}


# The variants that the detail tables leave out: our re-implementation of MISSH, whose speed depends
# on the compiler (its encoder is a switch); S-dh has MISSH itself.
DETAIL_EXCLUDED = ["missh"]


# What the detail tables show of their values, apart from the CSVs.
DETAIL_NOTE = (
    "The largest value of each CPU and compiler, before rounding, is bold; a dash means that the "
    "CPU does not run the variant."
)


def detail_table(directories, name, suite, title, encoding, layout, form):
    """
    One detail table: every variant of `suite` with the callback `form` (and the scalar ones, which
    are the same in both forms), for the runs of `directories`, at the fixed point with `layout`
    (and `encoding`, if any), in G items/s; "form" is None for the packing.
    """
    fixed = {**FIXED_POINT, "layout": layout}
    if encoding:
        fixed["encoding"] = encoding
    masks = masks_per_position(directories, FIXED_POINT["mask_set"])
    order = SEQUENCE_PACK_ORDER if suite.startswith("sequence_pack") else BENCHMARK_ORDER
    means = {}
    for directory in sorted_runs(directories):
        values = variant_means(directory, suite, fixed=fixed).drop(DETAIL_EXCLUDED, errors="ignore")
        if form:
            other = "_vectors" if form == "scalars" else "_scalars"
            values = values[[not v.endswith(other) for v in values.index]]
        means[directory] = values
    variants = set().union(*(m.index for m in means.values()))
    variants = sorted(variants, key=lambda v: (
        order.index(v) if v in order else len(order), v
    ))
    labels = [variant_text(v) for v in variants]
    if len(set(labels)) < len(labels):
        raise SystemExit(f"Several variants with one label in {suite}: {sorted(labels)}")

    columns = [Column("variant", "Variant")]
    data, rows = {"variant": labels}, []
    for directory, values in means.items():
        fields = run_fields(directory)
        key = f"{fields['cpu']}, {fields['compiler']}"
        columns.append(Column(key, fields["compiler"], fields["cpu"], "sig3", bold_max=True))
        data[key] = [1.0 / values[v] if v in values.index else float("nan") for v in variants]
        rows += [
            {"variant": v, "cpu": fields["cpu"], "compiler": fields["compiler"],
             "ns": values[v], "g_per_s": 1.0 / values[v]}
            for v in variants if v in values.index
        ]
    noun = unit_noun_for_suite(suite)
    # The suites without an encoding field in their cases run in ACGT only.
    conditions = [f"{(encoding or 'acgt').upper()} encoding", f"{layout.upper()} layout"]
    if form:
        conditions.append("one k-mer per call" if form == "scalars" else "SIMD vectors")
    parameters = [f"k = {FIXED_POINT['k']}"] if suite.startswith("kmer_extract") else []
    if suite.endswith("_single"):
        parameters.append("one mask at a time, 1 / the mean time over the masks of W22L31")
    elif suite.endswith("_multi"):
        parameters.append(f"all {masks} masks of W22L31 at once")
    parameters += conditions + (["barrier mode"] if form else [])
    caption = (
        f"Throughput in G {noun}/s, {', '.join(parameters)}; the best of 5 repeats. {DETAIL_NOTE}"
    )
    if form == "vectors":
        caption += (
            " The scalar variants, whose names have neither an instruction set nor SIMD, call back "
            "with one k-mer at a time also with a callback that takes SIMD vectors, and have the same "
            "values as in the table of one k-mer per call."
        )
        if suite.startswith("kmer_extract_packed"):
            caption += " The narrow-width helpers run for k up to 29 only."
    if suite == "sequence_pack_unchecked":
        caption += (
            " The external packers run in the ACTG encoding only, each in one layout, and are in "
            "the table of that layout."
        )
    return Table(
        name, f"All variants: {title}, {', '.join(conditions)}", caption, columns,
        pd.DataFrame(data), csv=pd.DataFrame(rows),
    )


def detail_tables(directories):
    """The S-td tables, see the description above, of all suites, layouts, and forms."""
    tables = []
    for name, (suite, title, encodings) in DETAIL_SUITES.items():
        forms = [None] if suite.startswith("sequence_pack") else ["scalars", "vectors"]
        for encoding, layout, form in product(encodings, ["lsb", "msb"], forms):
            parts = [name] + ([encoding] if encoding and len(encodings) > 1 else [])
            parts += [layout] + ([form] if form else [])
            tables.append(detail_table(
                directories, "S-td-" + "-".join(parts), suite, title, encoding, layout, form
            ))
    return tables


# The README of the folder of the CSVs, see write_csv_folder(), before its list of tables.
TABLES_README = """# Tables

Summaries of the benchmark results, one table per CSV file, as `plot/plot_manuscript.sh` makes them from the results of all CPUs and compilers. The values have all their digits.

 - The detail tables, `S-td-*`, have one row per variant, CPU, and compiler, for those that the CPU runs: the `variant` by its name in the results, the time `ns` per item in nanoseconds (per position for all masks of a set at once), the best of the repeats (the mean over the masks for one mask at a time), and the throughput `g_per_s` in G items per second. Their names have the extraction, its input, the masks, the encoding where there are several, the layout, and the callback form: `scalars` for one k-mer per call, and `vectors` for one SIMD vector of k-mers per call, where the scalar variants call back with one k-mer at a time as well; the packing has no callback.
 - The other tables have one row per CPU and compiler (and number of masks), or, `S-tm`, per range of k and mode. Columns that end in `_g_per_s` and `_ns` are throughputs and times, and `default` and `fastest` name the variants by their labels, which are the algorithm, the encoder or extractor, and the instruction set. The times of the `default` algorithm are measured through `for_each_kmer()` or `for_each_spaced_kmer()`, those of the `fastest` variant as a direct call of its loop. In `S-tm`, `geomean` and `worst` are the slowdowns against the better of the two loops.

"""


# -------------------------------------------------------------------------------------------------
#     Quoted Numbers
# -------------------------------------------------------------------------------------------------

# The unit of each kind of Number after its values in the text, which a range has once, at its end.
UNITS = {"ratio": "x", "seconds": " s", "ns": " ns", "cycles": " cycles", "share": "%",
         "GHz": " GHz"}


def run_of(key):
    """The run label of a key of the values of a Number: the key itself, or its part before a detail
    in parentheses, such as "AMD EPYC 9655, Clang 21 (k 15)"."""
    return key.split(" (")[0]


@dataclass
class Number:
    """
    A number that the text quotes: its range over the runs. `values` are per run label, or per run
    label and a detail, see run_of(), in the unit of `kind`: "throughput", times in ns per item,
    quoted as throughput in G items/s and as time, "ratio", "seconds", "ns", "cycles", "share", a
    fraction quoted in percent, "GHz", "KiB", or "count", a number of cases per run, of the `cases`
    of each run. `shown_in` are the figures and tables that show it, and `sources` the tables and
    the filters that it comes from. The text is the range of the values, or with the `summary`
    "high" the highest value, or with "list" each value with its key.
    """
    id: str
    group: str
    what: str
    kind: str
    noun: str
    values: dict
    shown_in: list
    sources: list = field(default_factory=list)
    cases: int = 0
    summary: str = "range"

    def runs(self):
        """The run labels of the values, each once, in their order."""
        return list(dict.fromkeys(map(run_of, self.values)))

    def shown(self, x86=False):
        """The values per key in display terms, throughput in G/s, else as they are; with `x86`, of
        the runs on x86 CPUs only."""
        return {
            key: 1.0 / v if self.kind == "throughput" else v for key, v in self.values.items()
            if is_x86(run_of(key)) or not x86
        }

    def bounds(self, x86=False):
        """((low, key), (high, key)) in display terms, see shown(), or None without values."""
        shown = self.shown(x86)
        if not shown:
            return None
        low, high = min(shown, key=shown.get), max(shown, key=shown.get)
        return (shown[low], low), (shown[high], high)

    def value_text(self, value):
        """One value in display terms."""
        if self.kind == "ratio":
            return f"{value:.{0 if value >= 100 else 1 if value >= 2 else 2}f}x"
        if self.kind in ("ns", "cycles"):
            return f"{significant(value, 2)} {self.kind}"
        if self.kind == "share":
            return f"{100 * value:.{1 if value < 0.1 else 0}f}%"
        if self.kind == "GHz":
            return f"{value:.2f} GHz"
        if self.kind == "KiB":
            return f"{value / 1024:g} MiB" if value >= 1024 else f"{value:g} KiB"
        if self.kind == "count":
            return f"{value:g}"
        if self.kind == "throughput" and value < 0.1:  # Such as PEXT where it is microcoded.
            return significant(value)
        return f"{value:.2f}" + (" s" if self.kind == "seconds" else "")

    def text(self, x86=False):
        """The values in display terms, see `summary`, with `x86` of the runs on x86 CPUs only: a
        range of equal ends is one value, and a count is the sum over the runs, of all their
        cases; "none" without values."""
        shown = self.shown(x86)
        if not shown:
            return "none"
        if self.summary == "list":
            return "; ".join(f"{key}: {self.value_text(v)}" for key, v in shown.items())
        if self.kind == "count":
            return f"{sum(shown.values()):g} of {self.cases * len(shown)}"
        (low, _), (high, _) = self.bounds(x86)
        if self.summary == "high":
            low = high

        def span(a, b, unit=""):
            return b if a == b else f"{a.removesuffix(unit)}-{b}"
        if self.kind == "throughput":
            # Both ends with the digits of the lower one, see value_text().
            values = span(*(significant(v) if low < 0.1 else f"{v:.2f}" for v in (low, high)))
            times = span(significant(1 / high), significant(1 / low))
            return f"{values} G {self.noun}/s ({times} ns per {UNIT_NOUN_SINGULAR[self.noun]})"
        return span(self.value_text(low), self.value_text(high), UNITS.get(self.kind, ""))


def by_cpu(number):
    """The values of `number` split by the CPU of their runs: one Number per CPU, with the CPU in
    its id and description, such as multi_gain_epyc_9655."""
    cpus = {}
    for key, value in number.values.items():
        cpus.setdefault(infer_platform(run_of(key)), {})[key] = value
    return [
        replace(number, id=f"{number.id}_{cpu.lower().replace(' ', '_')}",
                what=f"{number.what}; {cpu}", values=values)
        for cpu, values in cpus.items()
    ]


# The layout of the packing numbers: the LSB layout, except for the variants that exist in MSB only,
# FastDNA's LUT and ordered PEXT, see pack_times(); M-pk and S-pk choose them likewise.
# The variants of the default packer, widest SIMD arch first, as in DefaultWordEncoder: the default
# packer of a run is the first of these that its table has, as the benchmarks have the archs of the
# build.
DEFAULT_PACKERS = [f"{DEFAULT_PACKER}_{arch}" for arch in ("avx512", "avx2", "sse2", "neon")]

PACK_LAYOUT = "layout=lsb"
PACK_LAYOUT_TEXT = "LSB layout, or MSB for the variants that have only that"


def pack_times(directory, suite, encoding="actg", preference=PACK_LAYOUT):
    """The times of the variants of a packing suite, by name, in `encoding`, at the layout of
    `preference` where a variant has it, and else at the one layout that it has, see prefer_case():
    the external packers each have one layout per variant."""
    df = table(directory, suite)
    df = df[df["case"].map(lambda c: case_without(c, ("layout",))) == f"encoding={encoding}"]
    df = prefer_case(df, preference).set_index("benchmark")["ns_per_op"]
    if not df.index.is_unique:
        raise SystemExit(f"{directory}: several rows of one variant in {suite}")
    return df


def numbers(directories, all_directories):
    """The quoted numbers, over the runs of the figures, or of the tables, where the text quotes
    those, such as for DuoHash and S-tm."""
    out = []
    label = run_label
    # The figures of the direct calls of each block.
    titles = {"kmers": "S-ok", "single": "S-os", "multi": "S-om"}
    nouns = {"kmers": "k-mers", "single": "spaced k-mers", "multi": "positions"}
    masks_count = masks_per_position(directories, FIXED_POINT["mask_set"])
    what = {"kmers": f"k-mers, k = {FIXED_POINT['k']}",
            "single": "spaced k-mers, one mask (mean over the masks of W22L31)",
            "multi": f"spaced k-mers, {masks_count} masks of W22L31 per position"}
    conditions = "from ASCII, checked, LSB layout, barrier mode"
    filters = "checked, from ASCII, LSB, barrier"

    # The default algorithm through for_each_kmer() and for_each_spaced_kmer(), as S-tp, S-pf, and
    # M-fe, and from packed input, as S-tp-packed, S-pp, and M-fe.
    for inp, blocks, source in (("ascii", BLOCKS, "from ASCII"),
                                ("packed", PACKED_BLOCKS, "from packed input")):
        packed = "packed_" if inp == "packed" else ""
        for form, per_call, suffix in (("scalars", "one k-mer per call", ""),
                                       ("vectors", "SIMD vectors", "-vectors")):
            for block, suite in blocks.items():
                table_name = "S-tp" + ("-packed" if packed else "") + suffix
                out.append(Number(
                    f"{packed}{block}_{form}", "Default algorithm, through for_each_kmer() or "
                    f"for_each_spaced_kmer(), {source}, checked, LSB layout, barrier mode",
                    f"{what[block]}, {per_call}" + (
                        " (PEXT calls back with one k-mer at a time)"
                        if form == "vectors" and block != "kmers" else ""
                    ), "throughput", nouns[block],
                    {label(d): wrapper_time(d, suite, form) for d in directories},
                    [table_name, "S-pp" if packed else "S-pf"]
                    + (["M-fe"] if block != "multi" else []),
                    [wrapper_source(suite, form)],
                ))

    for block in ("single", "multi"):
        suite = BLOCKS[block]
        values = {}
        for d in directories:
            values[label(d)] = (single_value(d, suite, "naive")
                                / single_value(d, suite, pick_variant(d, suite, "scalars")))
        out.append(Number(
            f"naive_{block}", f"Speedup of the default algorithm over the naive loop, {conditions}",
            f"{what[block]}, one k-mer per call",
            "ratio", "", values, [titles[block]],
            [f"{suite}.csv: naive / default algorithm, one k-mer per call, {filters}"],
        ))

    # The k-mers against the rolling loop with the lookup table.
    values = {
        label(d): single_value(d, BLOCKS["kmers"], "rolling_scalar_table")
        / single_value(d, BLOCKS["kmers"], pick_variant(d, BLOCKS["kmers"], "scalars"))
        for d in directories
    }
    out.append(Number(
        "rolling", f"Speedup of the default algorithm over the rolling loop, {conditions}",
        f"{what['kmers']}, one k-mer per call, over Rolling (lookup table)", "ratio", "", values,
        ["S-ok", "S-ka-scalars"],
        [f"{BLOCKS['kmers']}.csv: rolling_scalar_table / default algorithm, {filters}"],
    ))

    # The time per position, for all masks together.
    values = {
        label(d): single_value(d, BLOCKS["multi"], pick_variant(d, BLOCKS["multi"], "scalars"))
        for d in directories
    }
    out.append(Number(
        "multi_position", f"Default algorithm, {conditions}",
        f"spaced k-mers, {masks_count} masks of W22L31, per position (all of its masks), one k-mer "
        "per call", "throughput", "positions", values, ["text only"],
        [f"{BLOCKS['multi']}.csv: the time of the default algorithm per position, {filters}"],
    ))

    # The weights of the mask sets of span 31, whose index is the field mask_set.
    weights = {int(name[1:3]): str(i) for i, name in enumerate(DUOHASH_MASK_SETS)
               if name.endswith("L31")}
    low, high = min(weights), max(weights)
    for variant, text in ((None, "default algorithm"), ("naive", "Naive")):
        values = {}
        for d in directories:
            name = variant or pick_variant(d, BLOCKS["multi"], "scalars")
            values[label(d)] = (
                single_value(d, BLOCKS["multi"], name, fixed={**FIXED_POINT,
                                                             "mask_set": weights[high]})
                / single_value(d, BLOCKS["multi"], name, fixed={**FIXED_POINT,
                                                               "mask_set": weights[low]})
            )
        out.append(Number(
            f"weight_{variant or 'default'}",
            f"Time with masks of weight {high} over that with weight {low}, span 31, {conditions}",
            f"spaced k-mers, {masks_count} masks per position, one k-mer per call, {text}", "ratio",
            "", values, ["text only"],
            [f"{BLOCKS['multi']}.csv: mask_set {weights[high]} (W{high}L31) / {weights[low]} "
             f"(W{low}L31), {filters}"],
        ))

    values = {}
    for d in directories:
        clark = variant_means(d, "kmer_clark", ["clark_original", "clark_improved"])
        values[label(d)] = clark["clark_original"] / clark["clark_improved"]
    out.append(Number(
        "clark", "CLARK-S", "its loop over spaced k-mers with 3 masks, original / improved by us",
        "ratio", "", values, ["S-cl"],
        ["kmer_clark.csv: clark_original / clark_improved"],
    ))

    duohash = duohash_rows(all_directories)
    for masks in ("single", "multi"):
        part = duohash[duohash["masks"] == masks]
        for mode in ("barrier", "write"):
            values = {
                r.run: getattr(r, f"ratio_{mode}") for r in part.itertuples()
            }
            suite = f"spaced_kmer_extract_ascii_unchecked_{masks}"
            fixed = {**FIXED_POINT, "mask": "0"} if masks == "single" else FIXED_POINT
            out.append(Number(
                f"duohash_{masks}_{mode}",
                "Speedup of the default algorithm, through for_each_spaced_kmer() with one spaced "
                "k-mer per call, over the fastest DuoHash method, W22L31, unchecked, LSB layout",
                f"{'the first mask of the set' if masks == 'single' else f'{masks_count} masks'}, "
                f"{mode} mode",
                "ratio", "", values, ["S-dr"],
                ["DuoHash/best_of_3.csv: fastest of the methods at W22L31, per "
                 f"{'spaced k-mer' if masks == 'single' else 'position'}",
                 wrapper_source(suite, "scalars", mode, fixed)],
            ))

    for (kind, inp), (noun, header) in GENOME_PANELS.items():
        out.append(Number(
            f"genome_{kind}_{inp}", "Human genome, default algorithm, one k-mer per call, checked, "
            "LSB layout, barrier mode",
            f"{noun}, {'k = ' + FIXED_POINT['k'] if kind == 'kmers' else 'one mask of W22L31'}, "
            f"{header}", "throughput",
            noun, {label(d): genome_time(d, kind, inp) for d in directories}, ["S-ge"],
            [f"genome_sweep.csv: for_each_{kind.replace('kmers', 'kmer')}_scalars of kind={kind}, "
             f"input={inp}, barrier"],
        ))
    for (kind, inp), (noun, header) in GENOME_PANELS.items():
        out.append(Number(
            f"genome_seconds_{kind}_{inp}", "Time for the human genome, default algorithm, one "
            "k-mer per call, checked, LSB layout, barrier mode",
            f"{noun}, {header}", "seconds", "",
            {label(d): genome_time(d, kind, inp) * genome_positions(d) / 1e9 for d in directories},
            ["S-ge"],
            [f"genome_sweep.csv: for_each_{kind.replace('kmers', 'kmer')}_scalars of kind={kind}, "
             f"input={inp}, barrier: time per position x the positions of the genome, from "
             "genome_sweep_sys_info.txt"],
        ))

    # The default packer of pack_sequence() and for_each_kmer(), and its speedup over the fastest
    # variant of each external packer, of those in their repositories, for the runs that have them;
    # likewise with AVX2, and checked over the fastest external packer, which are all unchecked.
    # DefaultWordEncoder has the widest SIMD arch of the build, and the benchmarks have the archs of
    # the build, so that its variant is that of the widest arch in a table. Runs whose default packer
    # has placeholder rows only, see PLACEHOLDER_NEON, are left out.
    packers, avx2 = EXTERNAL_PACKERS, f"{DEFAULT_PACKER}_avx2"
    times, checked = {}, {}
    speedups = {name: {} for name in packers}
    speedups_avx2 = {name: {} for name in packers}
    for d in directories:
        rows = {
            suite: without_placeholders(d, pack_times(d, suite))
            for suite in ("sequence_pack_unchecked", "sequence_pack_checked")
        }
        variants = {suite: next((v for v in DEFAULT_PACKERS if v in df.index), None)
                    for suite, df in rows.items()}
        if None in variants.values():
            if (Path(d).parents[1] / PLACEHOLDER_NEON).is_file():
                continue
            raise SystemExit(f"{d}: no variant of {DEFAULT_PACKER} in {sorted(rows)}")
        default = {suite: rows[suite][variants[suite]] for suite in rows}
        df = rows["sequence_pack_unchecked"]
        times[label(d)] = default["sequence_pack_unchecked"]
        fastest = []
        for name, (_, variants) in packers.items():
            external = df[df.index.isin(variants)]
            if len(external):
                fastest.append(external.min())
                speedups[name][label(d)] = external.min() / times[label(d)]
                if avx2 in df.index:
                    speedups_avx2[name][label(d)] = external.min() / df[avx2]
        if fastest:
            checked[label(d)] = min(fastest) / default["sequence_pack_checked"]
    packing = f"Packing ASCII into two-bit codes, unchecked, ACTG, {PACK_LAYOUT_TEXT}"
    with_packer = ("with the default packer of pack_sequence() and for_each_kmer(), in the widest "
                   "SIMD arch of the build")
    source = f"{variant_label(DEFAULT_PACKER)} of the widest arch, ACTG, LSB"
    out.append(Number(
        "pack", packing, with_packer, "throughput", "nucleotides", times, ["M-pk", "S-pk"],
        [f"sequence_pack_unchecked.csv: {source}"],
    ))
    for name, values in speedups.items():
        out.append(Number(
            f"pack_{packers[name][0]}", packing,
            f"{with_packer}, over the fastest variant of {name}", "ratio", "", values,
            ["M-pk", "S-pk"],
            [f"sequence_pack_unchecked.csv: fastest of {', '.join(packers[name][1])} "
             f"({PACK_LAYOUT_TEXT}) / {source}"],
        ))
    for name, values in speedups_avx2.items():
        out.append(Number(
            f"pack_avx2_{packers[name][0]}", packing,
            f"with {variant_label(avx2)}, over the fastest variant of {name}", "ratio", "", values,
            ["M-pk", "S-pk"],
            [f"sequence_pack_unchecked.csv: fastest of {', '.join(packers[name][1])} "
             f"({PACK_LAYOUT_TEXT}) / "
             f"{variant_label(avx2)}, ACTG, LSB"],
        ))
    externals = ", ".join(v for _, variants in packers.values() for v in variants)
    out.append(Number(
        "pack_checked", "Packing ASCII into two-bit codes, checked over unchecked, ACTG, "
        f"{PACK_LAYOUT_TEXT}",
        f"{with_packer}, checked, over the fastest variant of the external packers, unchecked",
        "ratio", "", checked, ["M-pk", "S-pk"],
        [f"sequence_pack_unchecked.csv: fastest of {externals}, ACTG, {PACK_LAYOUT_TEXT}",
         f"sequence_pack_checked.csv: {source}"],
    ))
    # The packers per CPU, for the text on single CPUs.
    quoted = {n.id: n for n in out}
    out += by_cpu(quoted["pack"]) + by_cpu(quoted["pack_fastdna"])

    out += genome_numbers(directories)
    out += for_each_numbers(directories, all_directories)
    out += canonical_numbers(directories)
    out += spaced_numbers(directories, all_directories)
    out += packing_numbers(directories, all_directories)
    out += default_numbers(directories, all_directories)
    out += scaling_numbers(directories)
    out += duohash_numbers(directories, all_directories)
    out += hardware_numbers(all_directories)
    return out


# -------------------------------------------------------------------------------------------------
#     Quoted Numbers of the Figures
# -------------------------------------------------------------------------------------------------

# The file in the folder of a CPU that marks its Direct x4 Neon rows of the packing as placeholders;
# the numbers that compare the packers per SIMD arch leave these rows out.
PLACEHOLDER_NEON = "DUMMY_X4_NEON.txt"


def without_placeholders(directory, times):
    """The `times` of the packers of a run folder, by variant, without its placeholder rows, see
    PLACEHOLDER_NEON."""
    if (Path(directory).parents[1] / PLACEHOLDER_NEON).is_file():
        return times.drop(f"{DEFAULT_PACKER}_neon", errors="ignore")
    return times

# The data caches of sys_info.txt.
CACHE_LEVELS = ["L1d", "L2", "L3"]

# The callback forms, as the numbers name them.
FORMS = {"scalars": "one k-mer per call", "vectors": "SIMD vectors"}


def sys_info(directory):
    """The clock and the data caches of a run folder, from its sys_info.txt: the clock measured
    before and after the run, their mean, and the maximum clock that the OS reports, if any, in GHz,
    and the size of each data cache in KiB, if known."""
    path = Path(directory) / "sys_info.txt"
    text = path.read_text()
    measured = {
        when: float(ghz)
        for when, ghz in re.findall(r"(before|after) +: ([\d.]+) GHz \(measured\)", text)
    }
    if set(measured) != {"before", "after"}:
        raise SystemExit(f"{path}: no clock measured before and after the run")
    maximum = re.search(r"max +: ([\d.]+) MHz", text)
    caches = {level: re.search(rf"{level} +: (\d+) KiB", text) for level in CACHE_LEVELS}
    return {
        "measured": measured, "clock": sum(measured.values()) / len(measured),
        "max": float(maximum[1]) / 1000 if maximum else None,
        "caches": {level: int(match[1]) for level, match in caches.items() if match},
    }


def genome_numbers(directories):
    """The quoted numbers of the human genome, S-ge: the share of N, the SIMD vectors, and packed
    input against ASCII."""
    out, label = [], run_label
    conditions = "checked, LSB layout, barrier mode"
    k = f"k = {FIXED_POINT['k']}"

    values = {}
    for d in directories:
        df = load_human_genome(str(Path(d).parent / "human_genome.csv"))
        kmers = df.loc[df["extraction"] == "kmers", "kmers"].iloc[0]
        values[label(d)] = 1 - kmers / genome_positions(d)
    out.append(Number(
        "genome_n_share", "Human genome", f"share of the positions of the k-mers, {k}, that have "
        "an N, so that they emit no k-mer", "share", "", values, ["S-ge"],
        ["human_genome.csv: the k-mers of for_each_kmer()",
         "genome_sweep_sys_info.txt: the sequences and nucleotides of the genome"],
    ))

    for (kind, inp), (noun, header) in GENOME_PANELS.items():
        out.append(Number(
            f"genome_{kind}_{inp}_vectors", f"Human genome, default algorithm, SIMD vectors, "
            f"{conditions}", f"{noun}, {k if kind == 'kmers' else 'one mask of W22L31'}, {header}",
            "throughput", noun,
            {label(d): genome_time(d, kind, inp, "vectors") for d in directories}, ["S-ge"],
            [f"genome_sweep.csv: for_each_{kind.replace('kmers', 'kmer')}_vectors of kind={kind}, "
             f"input={inp}, barrier"],
        ))
    for kind, name in (("kmers", "kmers"), ("spaced_kmers", "spaced")):
        row = f"for_each_{kind.replace('kmers', 'kmer')}_scalars of kind={kind}"
        out.append(Number(
            f"genome_packed_over_ascii_{name}", f"Human genome, default algorithm, one k-mer per "
            f"call, {conditions}", f"{GENOME_PANELS[(kind, 'ascii')][0]}, speedup from packed "
            "input over ASCII", "ratio", "",
            {label(d): genome_time(d, kind, "ascii") / genome_time(d, kind, "packed")
             for d in directories},
            ["S-ge"],
            [f"genome_sweep.csv: {row}, input=ascii / input=packed, barrier"],
        ))
    return out


def for_each_numbers(directories, all_directories):
    """The quoted numbers of the wrappers on the input of the suites, M-fe: packed input against
    ASCII, and the wrappers against a direct call of the loop that they run."""
    out, label = [], run_label
    titles = block_titles(directories)
    inputs = {"ascii": (BLOCKS, "from ASCII"), "packed": (PACKED_BLOCKS, "from packed input")}

    for block in ("kmers", "single"):
        from_ascii, from_packed = BLOCKS[block], PACKED_BLOCKS[block]
        out.append(Number(
            f"packed_over_ascii_{block}", "Default algorithm, through for_each_kmer() or "
            "for_each_spaced_kmer(), one k-mer per call, checked, LSB layout, barrier mode",
            f"{titles[block]}, speedup from packed input over ASCII", "ratio", "",
            {label(d): wrapper_time(d, from_ascii, "scalars")
             / wrapper_time(d, from_packed, "scalars") for d in directories},
            ["M-fe"],
            [f"{wrapper_source(from_ascii, 'scalars')} / {wrapper_source(from_packed, 'scalars')}"],
        ))

    # for_each_kmer() and for_each_spaced_kmer() against a direct call of the loop that they run,
    # in each panel and callback form of M-fe, over all runs: the ratio of the mean times, over the
    # masks of W22L31 for one mask at a time.
    foreach, direct = {}, {}
    for d in sorted_runs(all_directories):
        for inp, (blocks, source) in inputs.items():
            for block in ("kmers", "single"):
                for form, per_call in FORMS.items():
                    suite = blocks[block]
                    key = f"{label(d)} ({titles[block]}, {source}, {per_call})"
                    foreach[key] = wrapper_time(d, suite, form)
                    direct[key] = single_value(d, suite, pick_variant(d, suite, form))
    ratios = {key: foreach[key] / direct[key] for key in foreach}
    group = ("for_each_kmer() and for_each_spaced_kmer() against a direct call of their loop, on "
             "the input of the suites, checked, LSB layout, barrier mode")
    what = ("time of for_each_kmer() or for_each_spaced_kmer() over that of a direct call of the "
            "loop that it runs, in each panel and callback form of M-fe")
    sources = [
        "for_each_kmer.csv, for_each_spaced_kmer_single.csv: for_each_<kind>_<input>_checked_"
        "<default algorithm>, callback=<form>, k = 31 or the mean over the masks of W22L31, "
        "barrier",
        "kmer_extract_<input>_checked.csv, spaced_kmer_extract_<input>_checked_single.csv: the "
        "default algorithm with <form>, k = 31 or the mean over the masks of W22L31, LSB, barrier",
    ]
    out.append(Number("foreach_vs_direct_random", group, f"{what}, all runs", "ratio", "", ratios,
                      ["numbers table only"], sources))
    # The example: the run of the figures with the largest ratio of the k-mers from ASCII with one
    # k-mer per call.
    panel = f"({titles['kmers']}, {inputs['ascii'][1]}, {FORMS['scalars']})"
    key = max((f"{label(d)} {panel}" for d in directories), key=ratios.get)
    run = run_of(key)
    example = ("k-mers from ASCII, one k-mer per call, in the run of the figures where "
               "foreach_vs_direct_random is the largest there")
    out += [
        Number("foreach_vs_direct_random_example", group, f"{what}; {example}", "ratio", "",
               {run: ratios[key]}, ["numbers table only"], sources),
        Number("foreach_vs_direct_random_example_foreach", group, f"for_each_kmer(); {example}",
               "throughput", "k-mers", {run: foreach[key]}, ["M-fe", "S-tp", "S-pf"],
               sources[:1]),
        Number("foreach_vs_direct_random_example_direct", group,
               f"direct call of its loop; {example}", "throughput", "k-mers", {run: direct[key]},
               ["numbers table only"], sources[1:]),
    ]
    return out


# The suites of the canonical functions, by the block of the forward ones, with the name of the
# kind in the numbers; and the ways to get the canonical k-mers without them, by their name in the
# numbers, with their variant of each block, see benchmarks/rc_baselines.hpp.
CANONICAL_SUITES = {
    "kmers": ("kmer", "for_each_kmer_canonical"),
    "single": ("spaced", "for_each_spaced_kmer_canonical"),
}
CANONICAL_BASELINES = {
    "rolling": {"kmers": "rolling_both_strands", "single": "rolling_both_strands"},
    "rc_each": {"kmers": "rc_per_kmer", "single": "by_hand"},
    "two_passes": {"kmers": "two_passes", "single": "two_passes"},
}


def canonical_numbers(directories):
    """The quoted numbers of the canonical functions on the input of the suites, S-rc and M-rc: the
    speedup of the forward functions over them, as wrapper_time(), from the suites of M-fe of the
    same run; and their speedup over the ways to get the canonical k-mers without them, from
    ASCII, with one k-mer per call. Each with the default algorithm, at k = 31 or the mean over the
    masks of W22L31."""
    out, label = [], run_label
    titles = block_titles(directories)
    inputs = {"ascii": (BLOCKS, "from ASCII"), "packed": (PACKED_BLOCKS, "from packed input")}
    group = ("for_each_kmer_canonical() and for_each_spaced_kmer_canonical(), on the input of the "
             "suites, checked, LSB layout, barrier mode")
    for block, (name, suite) in CANONICAL_SUITES.items():
        kind = "kmer" if block == "kmers" else "spaced_kmer"
        which = "k = 31" if block == "kmers" else "the mean over the masks of W22L31"

        def canonical(d, inp, form):
            return for_each_time(table(d, suite), f"for_each_{kind}_canonical_{inp}_checked_",
                                 form)[1]

        def source(inp, form):
            return (f"{suite}.csv: for_each_{kind}_canonical_{inp}_checked_<default algorithm>, "
                    f"callback={form}, {which}, barrier")

        for inp, (blocks, from_input) in inputs.items():
            for form, per_call in FORMS.items():
                forward = blocks[block]
                out.append(Number(
                    f"forward_over_canonical_{name}_{inp}_{form}", group,
                    f"{titles[block]} {from_input}, {per_call}, speedup of the forward function "
                    "over the canonical one", "ratio", "",
                    {label(d): canonical(d, inp, form) / wrapper_time(d, forward, form)
                     for d in directories},
                    ["S-rc"], [f"{source(inp, form)} / {wrapper_source(forward, form)}"],
                ))
        for baseline, variants in CANONICAL_BASELINES.items():
            variant = variants[block]
            out.append(Number(
                f"canonical_over_{baseline}_{name}", group,
                f"{titles[block]} from ASCII, one k-mer per call, speedup of the canonical "
                f"function over {variant_text(variant)}", "ratio", "",
                {label(d): single_value(d, suite, variant) / canonical(d, "ascii", "scalars")
                 for d in directories},
                ["M-rc"], [f"{suite}.csv: {variant}, {which}, barrier / "
                           f"{source('ascii', 'scalars')}"],
            ))
    return out


def spaced_numbers(directories, all_directories):
    """The quoted numbers of the spaced k-mers and the bit extraction: M-sp, S-os, S-ss, S-om, S-cu,
    and S-bw."""
    out, label = [], run_label
    conditions = "from ASCII, checked, LSB layout, barrier mode"
    filters = "checked, from ASCII, LSB, barrier"
    group = f"Spaced k-mers, default algorithm, one k-mer per call, {conditions}"
    masks = masks_per_position(all_directories, FIXED_POINT["mask_set"])
    titles = {"single": "one mask (mean over the masks of W22L31)",
              "multi": f"{masks} masks of W22L31 per position"}

    # The time of the passes with one mask each, over the masks of W22L31, over that of all of
    # them at once, per position.
    values = {}
    for d in sorted_runs(all_directories):
        single = at_fixed_point(table(d, BLOCKS["single"]))
        single = single[single["benchmark"] == pick_variant(d, BLOCKS["single"], "scalars")]
        if len(single) != masks:
            raise SystemExit(f"{d}: {len(single)} single masks in {BLOCKS['single']}.csv, "
                             f"expected the {masks} masks of W22L31")
        values[label(d)] = single["ns_per_op"].sum() / single_value(
            d, BLOCKS["multi"], pick_variant(d, BLOCKS["multi"], "scalars")
        )
    n = Number(
        "multi_gain", group, f"throughput with {masks} masks at once over {masks} passes with one "
        "mask each (the masks of W22L31)", "ratio", "", values, ["M-sp", "S-os", "S-om"],
        [f"{BLOCKS['single']}.csv: the sum over the masks / {BLOCKS['multi']}.csv: per position, "
         f"the default algorithm, {filters}"],
    )
    out += [n, *by_cpu(n)]

    # The step from span 57 to 58: the masks up to span 57 have loops compiled for their number of
    # pieces, the longer ones one loop over the pieces.
    suite = "spaced_kmer_extract_ascii_checked_spans"
    values = {}
    for d in directories:
        pick = pick_variant(d, suite, "scalars")
        df = at_fixed_point(table(d, suite), keep=("span",))
        df = df[df["benchmark"] == pick]
        times = dict(zip(df["case"].map(lambda c: int(parse_case(str(c))["span"])),
                         df["ns_per_op"]))
        values[f"{label(d)} ({variant_text(pick)})"] = times[57] / times[58]
    n = Number(
        "span_step_57_58", group, "one generated mask per span: throughput at span 58 over that at "
        "span 57", "ratio", "", values, ["M-sp", "S-xa-scalars"],
        [f"{suite}.csv: the default algorithm, span 57 / span 58, {filters}"],
    )
    out += [n, *by_cpu(n)]

    # The spread of the times over the masks of W22L31, max / min, of the bars of S-os and S-ss;
    # those of the block shifts as a ratio, the others as a share above 1.
    butterfly = {form: [f"chunked_simd_butterfly_{arch}_{form}" for arch in ARCHS]
                 for form in FORMS}
    block_shift = [f"rolling_simd_block_shift_{arch}_{form}" for form in FORMS for arch in ARCHS]
    spread_sets = {
        "os": (["naive", "chunked_scalar_butterfly", *butterfly["scalars"], "chunked_scalar_pext"],
               ["S-os"], "the bars of S-os"),
        "blockshift": (["rolling_scalar_block_shift_unrolled8", *block_shift],
                       ["S-ss-scalars", "S-ss-vectors"], "the block shifts of S-ss"),
        "other": (["naive", "chunked_scalar_butterfly", *butterfly["scalars"],
                   *butterfly["vectors"], "chunked_scalar_pext"],
                  ["S-ss-scalars", "S-ss-vectors"], "the bars of S-ss but the block shifts"),
    }
    spreads = {}
    for d in directories:
        df = at_fixed_point(table(d, BLOCKS["single"]), keep=("mask",))
        for name, rows in df.groupby("benchmark"):
            spreads[(label(d), name)] = rows["ns_per_op"].max() / rows["ns_per_op"].min()
    for name, (variants, figures, which) in spread_sets.items():
        ratio = name == "blockshift"
        values = {
            f"{run} ({variant_text(v)}{', SIMD vectors' if v.endswith('_vectors') else ''})":
                spreads[(run, v)] if ratio else spreads[(run, v)] - 1
            for run in map(label, directories) for v in variants if (run, v) in spreads
        }
        out.append(Number(
            f"mask_spread_{name}", f"Spaced k-mers, one mask at a time, {conditions}",
            f"spread of the time over the masks of W22L31, the slowest over the fastest"
            f"{'' if ratio else ', minus 1'}, of {which}", "ratio" if ratio else "share", "",
            values, figures, [f"{BLOCKS['single']}.csv: max / min over the masks, {filters}"],
            summary="range" if ratio else "high",
        ))

    # Bytewise PEXT in cycles per spaced k-mer, the cost of one extraction, also with all masks at
    # once, whose times are per position, from packed input, unchecked.
    for block, per_mask in (("single", 1), ("multi", masks)):
        suite = f"spaced_kmer_extract_packed_unchecked_{block}"
        values = {
            label(d): single_value(d, suite, "bytewise_scalar_pext") * sys_info(d)["clock"]
            / per_mask
            for d in sorted_runs(all_directories)
            if "bytewise_scalar_pext" in set(table(d, suite)["benchmark"])
        }
        out += by_cpu(Number(
            f"pext_cycles_{block}", "Spaced k-mers from packed input, unchecked, LSB layout, "
            "barrier mode", f"cycles per spaced k-mer of Bytewise PEXT, {titles[block]}, at the "
            "clock measured in the run", "cycles", "", values, ["text only"],
            [f"{suite}.csv: bytewise_scalar_pext, unchecked, from packed input, LSB, barrier",
             "sys_info.txt: the mean of the clock measured before and after the run"],
        ))

    # The check of the input with PEXT.
    for inp, variant in (("ascii", "chunked_scalar_pext"), ("packed", "bytewise_scalar_pext")):
        for block in ("single", "multi"):
            checked, unchecked = (f"spaced_kmer_extract_{inp}_{check}_{block}"
                                  for check in ("checked", "unchecked"))
            n = Number(
                f"checked_over_unchecked_pext_{inp}_{block}", "Spaced k-mers, checked over "
                "unchecked, one k-mer per call, LSB layout, barrier mode",
                f"time of {variant_text(variant)} checked over unchecked, from "
                f"{'ASCII' if inp == 'ascii' else 'packed input'}, {titles[block]}", "ratio", "",
                {label(d): single_value(d, checked, variant) / single_value(d, unchecked, variant)
                 for d in sorted_runs(all_directories)
                 if variant in set(table(d, checked)["benchmark"])},
                [f"S-cu-{inp}"],
                [f"{checked}.csv / {unchecked}.csv: {variant}, LSB, barrier"],
            )
            out += [n, *by_cpu(n)]

    # PEXT over the weight of the mask on the Ryzen, where it is microcoded.
    values = {}
    for d in directories:
        if infer_platform(label(d)) == "Ryzen":
            df = table(d, "bit_extract_weights")
            for row in df[df["benchmark"] == "pext"].itertuples():
                values[f"{label(d)} (weight {parse_case(row.case)['popcount']})"] = row.ns_per_op
    if values:
        out.append(Number(
            "bitextract_pext_ryzen", "Bit extraction, barrier mode", "PEXT over the weights of "
            "the mask, on the Ryzen", "throughput", "bit extractions", values, ["S-bw"],
            ["bit_extract_weights.csv: pext, barrier"],
        ))
    return out


def packing_numbers(directories, all_directories):
    """The quoted numbers of the packing: S-pk, S-ce, M-pk, and the tables of all packers."""
    out, label = [], run_label
    group = f"Packing ASCII into two-bit codes, unchecked, ACTG, {PACK_LAYOUT_TEXT}"
    source = "sequence_pack_unchecked.csv"

    def unchecked(d, encoding="actg", check="unchecked", preference=PACK_LAYOUT):
        """The times of the unchecked (or checked) packers of a run, without placeholders."""
        return without_placeholders(
            d, pack_times(d, f"sequence_pack_{check}", encoding, preference)
        )

    # Direct with four vectors per step over Direct with one, per SIMD arch, unchecked and checked.
    for check, suffix in (("unchecked", ""), ("checked", "_checked")):
        for arch in ARCHS:
            x1, x4 = f"direct_x1_{arch}", f"{DEFAULT_PACKER}_{arch}"
            times = {label(d): unchecked(d, check=check) for d in directories}
            values = {run: t[x1] / t[x4] for run, t in times.items() if {x1, x4} <= set(t.index)}
            if values:
                n = Number(
                    f"pack_x4_over_x1{suffix}_{arch}", group.replace("unchecked", check),
                    f"speedup of {variant_text(x4)} over {variant_text(x1)}", "ratio", "", values,
                    [f"S-td-pack-{check}-actg-lsb"],
                    [f"sequence_pack_{check}.csv: {x1} / {x4}, ACTG, LSB"],
                )
                out += [n, *by_cpu(n)]

    out.append(Number(
        "pack_direct_scalar_over_butterfly", group, "speedup of Direct scalar over Butterfly "
        "scalar, the scalar encoder of the builds without SIMD", "ratio", "",
        {label(d): unchecked(d)["butterfly_scalar"] / unchecked(d)["direct_scalar"]
         for d in sorted_runs(all_directories)},
        ["S-pk"], [f"{source}: butterfly_scalar / direct_scalar, ACTG, LSB"],
    ))
    # Direct scalar in the run of the figures where it is the fastest against Direct x4 AVX2.
    avx2 = f"{DEFAULT_PACKER}_avx2"
    runs = {label(d): unchecked(d) for d in directories if avx2 in unchecked(d).index}
    run = max(runs, key=lambda r: runs[r][avx2] / runs[r]["direct_scalar"])
    where = f"in the run of the figures where it is the fastest against {variant_text(avx2)}"
    out.append(Number(
        "pack_direct_scalar", group, f"Direct scalar, {where}", "throughput", "nucleotides",
        {run: runs[run]["direct_scalar"]}, ["S-pk"], [f"{source}: direct_scalar, ACTG, LSB"],
    ))
    for arch in ("avx2", "avx512"):
        x4 = f"{DEFAULT_PACKER}_{arch}"
        if x4 in runs[run].index:
            out.append(Number(
                f"pack_direct_scalar_vs_{arch}_x4", group, f"speedup of Direct scalar over "
                f"{variant_text(x4)}, {where}", "ratio", "",
                {run: runs[run][x4] / runs[run]["direct_scalar"]}, ["S-pk"],
                [f"{source}: {x4} / direct_scalar, ACTG, LSB"],
            ))

    # The faster variant of each external packer per run, where it has several, and the fastest
    # variant of FastDNA; and the default packer in MSB over LSB, as fisk packs in both layouts.
    values, fastdna, fastdna_variant, layouts = {}, {}, {}, {}
    for d in directories:
        times = unchecked(d)
        cute = times[times.index.isin(EXTERNAL_PACKERS["cute-nucleotides"][1])]
        if len(cute) == len(EXTERNAL_PACKERS["cute-nucleotides"][1]):
            values[f"{label(d)} ({variant_text(cute.idxmin())})"] = cute.max() / cute.min()
        external = times[times.index.isin(EXTERNAL_PACKERS["FastDNA"][1])].sort_values()
        if len(external):
            fastdna[label(d)] = external.min()
        if len(external) > 1:
            key = f"{label(d)} ({variant_text(external.index[0])})"
            fastdna_variant[key] = external.iloc[1] / external.iloc[0]
        default = next((v for v in DEFAULT_PACKERS if v in times.index), None)
        if default is not None:
            msb = unchecked(d, preference="layout=msb")
            layouts[f"{label(d)} ({variant_text(default)})"] = msb[default] / times[default]
    out.append(Number(
        "pack_cute_variant", group, "the faster variant of cute-nucleotides, and its speedup over "
        "the other", "ratio", "", values, ["M-pk", "S-pk"],
        [f"{source}: cute_mul, cute_movemask, ACTG, LSB"], summary="list",
    ))
    out.append(Number(
        "pack_fastdna_variant", group, "the fastest variant of FastDNA, and its speedup over the "
        "next fastest, for the runs with several (the Macs run only its LUT)", "ratio", "",
        fastdna_variant, ["M-pk", "S-pk"],
        [f"{source}: {', '.join(EXTERNAL_PACKERS['FastDNA'][1])}, ACTG, {PACK_LAYOUT_TEXT}"],
        summary="list",
    ))
    n = Number(
        "fastdna", group, "the fastest variant of FastDNA", "throughput", "nucleotides", fastdna,
        ["M-pk", "S-pk"], [f"{source}: fastest of {', '.join(EXTERNAL_PACKERS['FastDNA'][1])}, "
                           f"ACTG, {PACK_LAYOUT_TEXT}"],
    )
    out += [n, *by_cpu(n)]
    out.append(Number(
        "pack_default_layouts", "Packing ASCII into two-bit codes, unchecked, ACTG",
        "time of the default packer of pack_sequence() in the MSB layout over that in LSB",
        "ratio", "", layouts, ["M-pk"],
        [f"{source}: {DEFAULT_PACKER} of the widest arch, MSB / LSB, ACTG"],
    ))

    # The encodings of S-ce: Butterfly scalar, and Direct x4 of each SIMD arch.
    shown = ["butterfly_scalar"] + [f"{DEFAULT_PACKER}_{arch}" for arch in ARCHS]
    simd, scalar, fastest = {}, {}, {}
    for d in directories:
        acgt, actg = unchecked(d, "acgt"), unchecked(d, "actg")
        for v in (v for v in shown if v in acgt.index and v in actg.index):
            if v == "butterfly_scalar":
                scalar[label(d)] = acgt[v] / actg[v]
            else:
                simd[f"{label(d)} ({variant_text(v)})"] = acgt[v] / actg[v]
        fastest[label(d)] = min(acgt[acgt.index.isin(shown)].min(),
                                actg[actg.index.isin(shown)].min())
    group = "Packing ASCII into two-bit codes, unchecked, LSB layout"
    for name, values, which in (("simd", simd, "Direct x4 of each SIMD arch"),
                                ("scalar", scalar, "Butterfly scalar")):
        out.append(Number(
            f"encoding_actg_{name}", group, f"speedup of ACTG over ACGT, {which}", "ratio", "",
            values, ["S-ce"], [f"{source}: ACGT / ACTG, LSB"],
        ))
    out.append(Number(
        "pack_max", group, "the fastest bar of S-ce, of either encoding", "throughput",
        "nucleotides", fastest, ["S-ce"], [f"{source}: {', '.join(shown)}, ACGT and ACTG, LSB"],
        summary="high",
    ))
    return out


def default_numbers(directories, all_directories):
    """The quoted numbers of the k-mers and the default algorithms: S-ok, S-ka, S-tm, S-pm, S-pf,
    S-pp, S-ss, and S-la."""
    out, label = [], run_label
    suite = BLOCKS["kmers"]
    k = f"k = {FIXED_POINT['k']}"
    conditions = "from ASCII, checked, LSB layout"
    filters = "checked, from ASCII, LSB"

    out.append(Number(
        "rolling_ns", f"k-mers, {k}, one k-mer per call, {conditions}, barrier mode",
        "Rolling (lookup table), time per k-mer", "ns", "",
        {label(d): single_value(d, suite, "rolling_scalar_table") for d in directories},
        ["S-ok", "S-ka-scalars"], [f"{suite}.csv: rolling_scalar_table, {filters}, barrier"],
    ))

    # The default algorithm (a SIMD loop) against Chunked scalar in each mode, k = 8 to 29, as S-tm.
    ks = MODE_K_RANGES["8-29"]
    for mode in MODES:
        counts, worst = {}, {}
        for d in sorted_runs(all_directories):
            pick, times = mode_times(in_mode(d, mode), suite)
            loss = (times[pick] / times["chunked_scalar"]).loc[list(ks)]
            counts[label(d)] = int((loss > 1).sum())
            worst[f"{label(d)} (k {loss.idxmax()})"] = loss.max()
        group = (f"k-mers, k = {ks[0]} to {ks[-1]}, default algorithm against Chunked scalar, one "
                 f"k-mer per call, {conditions}, {mode} mode")
        sources = [f"{suite}.csv: the default algorithm / chunked_scalar, {filters}, {mode}"]
        out += [
            Number(f"mode_vs_scalar_{mode}", group, "time of the default algorithm over that of "
                   "Chunked scalar, the highest over k, with its k", "ratio", "", worst,
                   ["S-tm"] + (["S-ka-scalars"] if mode == "barrier" else []), sources),
            Number(f"mode_vs_scalar_{mode}_count", group, "values of k where Chunked scalar is "
                   "faster than the default algorithm", "count", "", counts, ["S-tm"], sources,
                   cases=len(ks)),
        ]

    # The default algorithm against the fastest variant in each mode, as S-pm.
    for mode in MODES:
        for k_value in ("21", "31"):
            values = {}
            for d in directories:
                pick = pick_and_fastest(in_mode(d, mode), suite, "scalars",
                                        {**FIXED_POINT, "k": k_value})
                values[f"{label(d)} ({variant_text(pick['fastest'])})"] = (
                    pick["pick_ns"] / pick["fastest_ns"]
                )
            fixed = {**FIXED_POINT, "k": k_value}
            out.append(Number(
                f"spm_{mode}_k{k_value}", f"k-mers, default algorithm through for_each_kmer() "
                f"against the fastest variant as a direct call, one k-mer per call, {conditions}, "
                f"{mode} mode",
                f"k = {k_value}, time of the default algorithm over that of the fastest "
                "variant, which the detail names", "ratio", "", values, ["S-pm"],
                [wrapper_source(suite, "scalars", mode, fixed),
                 f"{suite}.csv: the fastest variant, k = {k_value}, {filters}, {mode}"],
            ))

    # The runs where another variant is faster than the default algorithm, as S-pf, and from packed
    # input, as S-pp.
    titles = block_titles(directories)
    for blocks, packed in ((BLOCKS, ""), (PACKED_BLOCKS, "packed_")):
        source = "from packed input" if packed else "from ASCII"
        for form, suffix in (("scalars", ""), ("vectors", "-vectors")):
            for block, block_suite in blocks.items():
                noun = unit_noun_for_suite(block_suite)
                values = {}
                for d in directories:
                    pick = pick_and_fastest(d, block_suite, form)
                    if pick["fastest"] != pick["pick"]:
                        values[f"{label(d)} ({variant_text(pick['fastest'])}, "
                               f"{1 / pick['fastest_ns']:.2f} against {1 / pick['pick_ns']:.2f} G "
                               f"{noun}/s)"] = pick["pick_ns"] / pick["fastest_ns"]
                out.append(Number(
                    f"pick_vs_fastest_{packed}{form}_{block}", "Default algorithm through "
                    "for_each_kmer() or for_each_spaced_kmer() against the fastest variant as a "
                    f"direct call, {source}, checked, LSB layout, barrier mode",
                    f"{titles[block]}, {FORMS[form]}: the runs where another variant is "
                    "faster, with its throughput against that of the default algorithm, and its "
                    "speedup", "ratio", "", values,
                    ["S-tp" + ("-packed" if packed else "") + suffix, "S-pp" if packed else "S-pf"],
                    [wrapper_source(block_suite, form),
                     f"{block_suite}.csv: the fastest variant, checked, {source}, LSB, barrier"],
                    summary="list",
                ))

    # The rolling butterfly with one mask, and Chunked scalar at k = 29, on the M5.
    for d in directories:
        if infer_platform(label(d)) != "M5":
            continue
        run, single, rolling = label(d), BLOCKS["single"], "rolling_simd_butterfly_neon_scalars"
        group = f"Apple M5, one k-mer per call, {conditions}, barrier mode"
        at_29 = {**FIXED_POINT, "k": "29"}
        out += [
            Number("m5_rolling_butterfly", group, "Rolling butterfly Neon, spaced k-mers, one "
                   "mask (mean over the masks of W22L31)", "throughput", "spaced k-mers",
                   {run: single_value(d, single, rolling)}, ["S-ss-scalars"],
                   [f"{single}.csv: {rolling}, {filters}, barrier"]),
            Number("m5_rolling_butterfly_default", group, "the default algorithm, spaced k-mers, "
                   "one mask (mean over the masks of W22L31)", "throughput", "spaced k-mers",
                   {run: single_value(d, single, pick_variant(d, single, "scalars"))}, ["S-os"],
                   [f"{single}.csv: the default algorithm, {filters}, barrier"]),
            Number("m5_ka_scalar_vs_default_scalar", group, "Chunked scalar, k-mers, k = 29",
                   "throughput", "k-mers", {run: single_value(d, suite, "chunked_scalar",
                                                              fixed=at_29)},
                   ["S-ka-scalars"], [f"{suite}.csv: chunked_scalar, k = 29, {filters}, barrier"]),
            Number("m5_ka_scalar_vs_default_default", group, "the default algorithm, k-mers, "
                   "k = 29", "throughput", "k-mers",
                   {run: single_value(d, suite, pick_variant(d, suite, "scalars"), fixed=at_29)},
                   ["S-ka-scalars"],
                   [f"{suite}.csv: the default algorithm, k = 29, {filters}, barrier"]),
        ]

    # The layouts of S-la.
    variants = ["chunked_scalar"] + [f"chunked_simd_{arch}_scalars" for arch in ARCHS]
    simd, scalar = {}, {}
    for d in directories:
        lsb = variant_means(d, suite, variants)
        msb = variant_means(d, suite, variants, fixed={**FIXED_POINT, "layout": "msb"})
        for v in lsb.index:
            if v == "chunked_scalar":
                scalar[label(d)] = msb[v] / lsb[v]
            else:
                simd[f"{label(d)} ({variant_text(v)})"] = msb[v] / lsb[v]
    for name, values, which in (("simd", simd, "the chunked SIMD loops"),
                                ("scalar", scalar, "Chunked scalar")):
        out.append(Number(
            f"layout_lsb_over_msb_{name}", f"k-mers, {k}, one k-mer per call, from ASCII, "
            "checked, ACGT, barrier mode", f"speedup of the LSB layout over MSB, {which}",
            "ratio", "", values, ["S-la"], [f"{suite}.csv: MSB / LSB, checked, ACGT, barrier"],
        ))
    return out


# The fit of the fixed cost per call of for_each_scaling.csv (S-fl): time per call = a + b n, for
# the n = L - k + 1 k-mers of an input of length L, by least squares of the relative error over the
# lengths up to SCALING_FIT_MAX. The plateau is the shortest time per k-mer at SCALING_PLATEAU,
# whose inputs fit into the L1 or L2 cache; the shares are those of its throughput at
# SCALING_SHARES.
SCALING_FIT_MAX = 8192
SCALING_PLATEAU = [2048, 4096, 8192]
SCALING_SHARES = [64, 128, 256, 1024]


def scaling_times(directory):
    """The rows of for_each_scaling.csv of a run folder, with its callback form and length; without
    the rows of the canonical k-mers and spaced k-mers, which no number quotes."""
    df = table(directory, "for_each_scaling")
    df = df[~df["benchmark"].str.contains("_canonical_")]
    fields = df["case"].map(lambda c: parse_case(str(c)))
    return df.assign(form=fields.map(lambda f: f["callback"]),
                     length=fields.map(lambda f: int(f["length"])))


def scaling_fits(directory):
    """One row per variant and callback form of for_each_scaling.csv of a run folder, see
    SCALING_FIT_MAX: its kind, check, and form, the fixed cost in ns and in cycles at the clock
    measured in the run, and the share of the plateau at each of SCALING_SHARES."""
    rows = []
    clock = sys_info(directory)["clock"]
    for (form, name), series in scaling_times(directory).groupby(["form", "benchmark"]):
        times = series.set_index("length")["ns_per_op"].sort_index()
        lengths, ns = times.index.to_numpy(), times.to_numpy()
        fit = lengths <= SCALING_FIT_MAX
        n = lengths[fit] - int(FIXED_POINT["k"]) + 1
        per_call = ns[fit] * n
        (a, _), *_ = np.linalg.lstsq(
            np.c_[np.ones(fit.sum()), n] / per_call[:, None], np.ones(fit.sum()), rcond=None
        )
        plateau = times[SCALING_PLATEAU].min()
        rows.append({
            "form": form, "kind": "spaced k-mers" if "_spaced_" in name else "k-mers",
            "check": "unchecked" if "_unchecked_" in name else "checked", "ns": a,
            "cycles": a * clock, **{length: plateau / times[length] for length in SCALING_SHARES},
        })
    return rows


def scaling_numbers(directories):
    """The quoted numbers of the input length, S-fl."""
    out, label = [], run_label
    group = ("for_each_kmer() and for_each_spaced_kmer() over the input length, from ASCII, LSB "
             "layout, barrier mode")
    fits = {label(d): scaling_fits(d) for d in directories}

    def values(column, form=None, kind=None):
        """The `column` of the fits of all runs, of the callback `form` and `kind`, if given."""
        return {
            f"{run} ({f['kind']}, {f['check']}, {FORMS[f['form']]})": f[column]
            for run, rows in fits.items() for f in rows
            if form in (None, f["form"]) and kind in (None, f["kind"])
        }

    sources = ["for_each_scaling.csv: each variant and callback form, barrier"]
    fit = (f"of the fit of the time per call to a + b n for the n k-mers of the inputs up to "
           f"{SCALING_FIT_MAX} nucleotides, of each kind, check, and callback form")
    out += [
        Number("scaling_fit_ns", group, f"fixed cost per call, a {fit}", "ns", "", values("ns"),
               ["S-fl-scalars", "S-fl-vectors"], sources),
        Number("scaling_fit_cycles", group, f"fixed cost per call in cycles at the clock measured "
               f"in the run, a {fit}", "cycles", "", values("cycles"),
               ["S-fl-scalars", "S-fl-vectors"],
               sources + ["sys_info.txt: the mean of the clock measured before and after the run"]),
    ]
    plateau = f"the plateau (the fastest of {', '.join(map(str, SCALING_PLATEAU))} nucleotides)"
    for form, per_call in FORMS.items():
        for length in SCALING_SHARES:
            for suffix, kind in (("", None), ("_kmers", "k-mers"), ("_spaced", "spaced k-mers")):
                out.append(Number(
                    f"scaling_fit_share_{length}_{form}{suffix}", group,
                    f"throughput at {length} nucleotides as a share of that of {plateau}, "
                    f"{per_call}{', ' + kind if kind else ', all kinds'}, both checks", "share",
                    "", values(length, form, kind), [f"S-fl-{form}"], sources,
                ))

    # The spaced k-mers with SIMD vectors over those with one k-mer per call, where for_each
    # runs a scalar loop, which calls back with one k-mer at a time in both forms.
    ratios, drops = {}, {}
    for d in directories:
        df = scaling_times(d)
        if "simd" not in pick_variant(d, BLOCKS["single"], "scalars").split("_"):
            rows = df[df["benchmark"].str.startswith("for_each_spaced_kmer_ascii_checked_")]
            times = rows.pivot(index="length", columns="form", values="ns_per_op")
            for length, row in times.iterrows():
                ratios[f"{label(d)} (length {length})"] = row["scalars"] / row["vectors"]
        rows = df[(df["form"] == "scalars") & df["benchmark"].str.contains("_ascii_checked_")]
        for name, series in rows.groupby("benchmark"):
            series = series.sort_values("length")
            kind = "spaced k-mers" if "_spaced_" in name else "k-mers"
            drops[f"{label(d)} ({kind})"] = (series["ns_per_op"].min()
                                             / series["ns_per_op"].iloc[-1])
    out.append(Number(
        "scaling_vectors_over_scalars_spaced", group, "spaced k-mers, checked: throughput with "
        "SIMD vectors over that with one k-mer per call, at each length, in the runs where "
        "for_each_spaced_kmer() runs a scalar loop", "ratio", "", ratios, ["S-fl-vectors"],
        ["for_each_scaling.csv: for_each_spaced_kmer_ascii_checked_*, scalars / vectors"],
    ))
    out += by_cpu(Number(
        "scaling_drop", group, "throughput at the longest input as a share of the highest, "
        "checked, one k-mer per call", "share", "", drops, ["S-fl-scalars"],
        ["for_each_scaling.csv: *_ascii_checked_*, scalars, the longest length / the fastest"],
    ))
    return out


def duohash_numbers(directories, all_directories):
    """The quoted numbers of DuoHash, S-dh: its methods, the spread of ISSH over the runs of its
    benchmark, and the spread over the CPUs against that of the default algorithm."""
    out, label = [], run_label
    duohash = duohash_rows(all_directories)
    masks = masks_per_position(all_directories, FIXED_POINT["mask_set"])
    group = "DuoHash, W22L31, from ASCII, unchecked"
    titles = {"single": "the first mask of the set", "multi": f"{masks} masks"}
    # The unit of each block: per spaced k-mer, or per position for all masks at once.
    nouns = {"single": "spaced k-mers", "multi": "positions"}
    for method in ("ISSH", "naive"):
        for block in ("single", "multi"):
            n = Number(
                f"duohash_method_{method.lower()}_{block}", group,
                f"{benchmark_label(method)}, {titles[block]}", "throughput", nouns[block],
                duohash[duohash["masks"] == block].set_index("run")[f"{method}_ns"].to_dict(),
                ["S-dh"], [f"DuoHash/best_of_3.csv: {method} at W22L31, per "
                           f"{UNIT_NOUN_SINGULAR[nouns[block]]}"],
            )
            out += [n, *by_cpu(n)]

    values = {}
    for d in sorted_runs(all_directories):
        for run in (1, 2, 3):
            path = Path(d).parent / DUOHASH_FOLDER / f"run{run}.csv"
            if path.is_file():
                df = at_fixed_point(read_duohash_csv(path, runs=True))
                df = df[(df["suite"] == "duohash_single") & (df["benchmark"] == "ISSH")]
                if len(df) != 1:
                    raise SystemExit(f"{path}: not one ISSH row of one mask at W22L31")
                values[f"{label(d)} (run {run})"] = df["ns_per_op"].iloc[0]
    out += by_cpu(Number(
        "duohash_runs_issh_single", group, f"ISSH, {titles['single']}, in each of the three runs "
        "of the benchmark", "throughput", "spaced k-mers", values, ["text only"],
        ["DuoHash/run1.csv to run3.csv: ISSH at W22L31, per spaced k-mer"],
    ))

    # The spread over the runs of the figures: the throughput of each over that of the slowest.
    figure_runs = [label(d) for d in directories]
    titles_fisk = block_titles(directories)
    for block in ("single", "multi"):
        fastest = duohash[duohash["masks"] == block].set_index("run")["duohash_ns"]
        default = {label(d): wrapper_time(d, BLOCKS[block], "scalars") for d in directories}
        for suffix, times, which, sources in (
            ("", {run: fastest[run] for run in figure_runs if run in fastest.index},
             f"the fastest DuoHash method, {titles[block]}",
             ["DuoHash/best_of_3.csv: the fastest of the methods at W22L31, per "
              f"{UNIT_NOUN_SINGULAR[nouns[block]]}"]),
            ("_default", default, f"the default algorithm of fisk through "
             f"for_each_spaced_kmer(), {titles_fisk[block]} (from ASCII, checked, LSB layout, "
             "barrier mode)", [wrapper_source(BLOCKS[block], "scalars")]),
        ):
            slowest = max(times.values())
            out.append(Number(
                f"duohash_spread{suffix}_{block}", "Spread over the CPUs, runs of the figures",
                f"throughput of each run over that of the slowest one, the highest: {which}",
                "ratio", "", {run: slowest / t for run, t in times.items()}, ["S-dh", "S-pf"],
                sources, summary="high",
            ))
    return out


def hardware_numbers(directories):
    """The clocks and the data caches of the CPUs of the runs, from their sys_info.txt."""
    clocks, maxima, caches = {}, {}, {level: {} for level in CACHE_LEVELS}
    for d in sorted_runs(directories):
        for mode in MODES:
            for when, ghz in sys_info(in_mode(d, mode))["measured"].items():
                clocks[f"{run_label(d)} ({mode} mode, {when} the run)"] = ghz
        info = sys_info(d)
        if info["max"]:
            maxima[run_label(d)] = info["max"]
        for level, kib in info["caches"].items():
            caches[level][run_label(d)] = kib
    group = "Hardware, from sys_info.txt of the runs"
    out = by_cpu(Number(
        "clock", group, "clock measured before and after each run, in each mode", "GHz", "",
        clocks, ["text only"], ["sys_info.txt of each mode: the clock measured before and after"],
    )) + by_cpu(Number(
        "clock_os_max", group, "maximum clock that the OS reports", "GHz", "", maxima,
        ["text only"], ["sys_info.txt: the maximum clock as reported by the OS"],
    ))
    for level, values in caches.items():
        out += by_cpu(Number(
            f"cache_{level.lower()}", group, f"size of the {level} cache", "KiB", "", values,
            ["S-fl-scalars"], [f"sys_info.txt: {level}"],
        ))
    return out


def write_numbers(items, out_dir):
    """Write the numbers as CSV (all digits; the values per run in the shown unit), and as a table
    in Markdown and HTML, with the run of each end of the ranges, over all runs, and over the x86
    ones."""
    rows = []
    for n in items:
        row = {"id": n.id, "group": n.group, "what": n.what, "kind": n.kind}
        for prefix, x86 in (("", False), ("x86_", True)):
            (low, low_run), (high, high_run) = n.bounds(x86) or ((None, ""), (None, ""))
            row |= {f"{prefix}low": low, f"{prefix}high": high, f"{prefix}low_run": low_run,
                    f"{prefix}high_run": high_run, f"{prefix}text": n.text(x86)}
        rows.append({
            **row, "runs": len(n.runs()), "shown_in": ", ".join(n.shown_in),
            "sources": " | ".join(n.sources),
            "values": "; ".join(f"{r}={float(v)!r}" for r, v in n.shown().items()),
        })
    base = os.path.join(out_dir, "numbers")
    pd.DataFrame(rows).to_csv(base + ".csv", index=False)

    e = html.escape
    intro = (
        "Ranges over the runs (CPU and compiler) of each number, those of the figures, of the "
        "tables, or of some CPUs or runs: "
        + " | ".join(sorted({f"{len(n.runs())} runs: " + "; ".join(n.runs()) for n in items
                             if n.values}))
    )
    heads = ["Number", "Range", "Lowest", "Highest", "Range on x86", "Lowest on x86",
             "Highest on x86", "Shown in"]
    md, page = [intro, ""], ['<div id="numbers">', f"<p>{e(intro)}.</p>"]
    for group in dict.fromkeys(n.group for n in items):
        md += [f"\n**{group}**\n", "| " + " | ".join(heads) + " |",
               "|" + " --- |" * len(heads)]
        page.append(f"<h3>{e(group)}</h3>\n<table><thead><tr>"
                    + "".join(f"<th>{e(h)}</th>" for h in heads) + "</tr></thead><tbody>")
        for n in (n for n in items if n.group == group):
            cells = [n.what]
            for x86 in (False, True):
                bounds = n.bounds(x86) or ((None, "-"), (None, "-"))
                ends = [f"{n.value_text(v)}: {run}" if v is not None else run for v, run in bounds]
                cells += [n.text(x86), *ends]
            cells.append(", ".join(n.shown_in))
            md.append("| " + " | ".join(cells) + " |")
            details = (
                "<details><summary>all runs; sources</summary><ul>"
                + "".join(f"<li>{e(run)}: {e(n.value_text(v))}</li>" for run, v in n.shown().items())
                + "</ul><ul>" + "".join(f"<li>{e(t)}</li>" for t in n.sources) + "</ul></details>"
            )
            page.append("<tr>" + f"<td>{e(cells[0])}{details}</td>" + "".join(
                f"<td><strong>{e(c)}</strong></td>" if i in (0, 3) else f"<td>{e(c)}</td>"
                for i, c in enumerate(cells[1:])
            ) + "</tr>")
        page.append("</tbody></table>")
    page.append("</div>")
    with open(base + ".md", "w") as f:
        f.write("\n".join(md).lstrip() + "\n")
    with open(base + ".html", "w") as f:
        f.write("\n".join(page) + "\n")
    print(f"Wrote {base}.csv, .md, .html")


def write_csv_folder(tables, folder):
    """Write the CSVs of the tables into a folder of their own, with a README that describes
    them."""
    os.makedirs(folder, exist_ok=True)
    for result in tables:
        result.write_csv(folder)
    with open(os.path.join(folder, "README.md"), "w") as f:
        f.write(TABLES_README + "\n" + "\n".join(
            f" - [`{t.name}.csv`]({t.name}.csv): **{t.title}.** {' '.join(t.caption.replace(DETAIL_NOTE, '').split())}"
            for t in tables
        ) + "\n")
    print(f"Wrote {folder}/README.md and {len(tables)} CSV files")


def main():
    parser = argparse.ArgumentParser(description="Tables and quoted numbers of the manuscript")
    parser.add_argument(
        "--dir", action="append", default=[],
        help="Run folder of the barrier mode, of the figures (repeatable)",
    )
    parser.add_argument(
        "--extra-dir", action="append", default=[],
        help="Run folder of the barrier mode that only the tables show (repeatable)",
    )
    parser.add_argument("--out-dir", required=True, help="Folder of the tables and numbers")
    parser.add_argument("--csv-dir", default=None,
                        help="Folder for the CSVs of the tables with a README (optional)")
    args = parser.parse_args()
    if not args.dir:
        parser.error("Provide --dir")
    all_dirs = args.dir + args.extra_dir
    require_distinct_runs(all_dirs)
    if len({run_label(d) for d in all_dirs}) < len(all_dirs):
        parser.error("A run is given twice")
    wrong = [d for d in all_dirs if Path(d).name != "barrier" or not (Path(d) / RUN_LOG).is_file()]
    if wrong:
        parser.error(f"Not a run folder of the barrier mode, with its log: {wrong}")

    os.makedirs(args.out_dir, exist_ok=True)
    for form, blocks in product(CALLBACK_FORMS, (BLOCKS, PACKED_BLOCKS)):
        note_missing(all_dirs, form, blocks)
    tables = [
        *(picks_table(all_dirs, form, inp)
          for inp in ("ascii", "packed") for form in CALLBACK_FORMS),
        mode_table(all_dirs), genome_table(all_dirs), duohash_table(all_dirs),
        *detail_tables(all_dirs),
    ]
    for result in tables:
        result.write(args.out_dir)
    if args.csv_dir:
        write_csv_folder(tables, args.csv_dir)
    write_numbers(numbers(args.dir, all_dirs), args.out_dir)


if __name__ == "__main__":
    main()
