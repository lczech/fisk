#!/usr/bin/env python3
"""
The tables of the manuscript and its supplement, and the numbers that its text quotes, from the
result tables of the benchmarks.

All values come from the results with the barrier sink, except where noted, at the fixed point of
plot_common.py (k = 31, ACGT, LSB, the mask set W22L31), with the mean over the cases left, which
are the masks of the single-mask suites. Values are rounded only where they are written out. The
variants to choose from are declared below: "fastest" is the fastest of the production variants, the
loops of for_each_kmer() and for_each_spaced_kmer() with every SIMD arch (these functions themselves
have only one arch, see CandidateSimdArchs), and nothing else is picked by its time, except the
fastest DuoHash method of each run in S-dr. The "pick" of a run, the default algorithm in the
tables, is the variant that for_each_kmer() or for_each_spaced_kmer() runs there.

 - S-tp, S-tp-vectors: for each CPU and compiler, the default algorithm, and the fastest production
   variant, for the k-mers and the spaced k-mers with one mask and with several, with one k-mer per
   call, and with one SIMD vector of k-mers per call;
 - S-tm: how much slower than the better of the two are the SIMD loop that for_each_kmer() runs and
   the scalar loop, in each mode of handling the k-mers (barrier, write, sum);
 - S-ge: the default algorithms on the human genome;
 - S-dr: for_each_spaced_kmer() against the fastest DuoHash method;
 - S-td-*: all variants of a suite, per CPU and compiler, for each layout (and encoding) and
   callback form;
 - numbers: the quoted numbers, each with its range over the runs, and over those on x86, with the
   run of each end, the figures and tables that show it, and its sources.

Writes each table as CSV (all digits), Markdown, HTML, and LaTeX, and the numbers as CSV, Markdown,
and HTML, into --out-dir, and the CSVs of the tables once more into --csv-dir, if given, with a
README that describes them, for use outside of the manuscript. The numbers are over the runs of the
figures (--dir), and the tables over those and the --extra-dir, which are run folders of the barrier
mode.

Usage example:
  python plot/manuscript_numbers.py --dir results/AMD_EPYC_9655/Clang_21/barrier \\
      --extra-dir results/AMD_EPYC_9684X/Clang_21/barrier --out-dir figures/Manuscript
"""

import argparse
import html
import math
import os
import re
import sys
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path

import pandas as pd

sys.path.insert(0, '.')
from plot_common import (
    BENCHMARK_ORDER,
    DEFAULT_PACKER,
    DUOHASH_FOLDER,
    DUOHASH_MASK_SETS,
    FIXED_POINT,
    RUN_LOG,
    SEQUENCE_PACK_ORDER,
    UNIT_NOUN_SINGULAR,
    at_fixed_point,
    benchmark_label,
    check_variants,
    for_each_algorithm,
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

# The SIMD archs of the production variants, in order of their width, and Neon.
ARCHS = ["sse2", "avx2", "avx512", "neon"]

# The blocks of the tables: the kinds of extraction, by the checked suite from ASCII.
BLOCKS = {
    "kmers": "kmer_extract_ascii_checked",
    "single": "spaced_kmer_extract_ascii_checked_single",
    "multi": "spaced_kmer_extract_ascii_checked_multi",
}

# The ranges of k of S-tm: the loops with shifts of their own start at k = 30, and those below k = 8
# are of little practical use.
MODE_K_RANGES = {"8-29": range(8, 30), "30-32": range(30, 33)}

# The sink modes of S-tm, S-dr and S-pm, in the order of the tables and panels.
MODES = ["barrier", "write", "sum"]

# The external packers, by their name in the numbers, with the variants that their repositories
# have; FastDNA 4x unrolled is our addition, see benchmarks/external/fastdna.hpp.
EXTERNAL_PACKERS = {
    "FastDNA": ("fastdna", ["fastdna_pext_unordered", "fastdna_pext_unordered_unroll2"]),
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


def variant_means(directory, suite, variants=None, keep=(), case=None, fixed=None):
    """
    The mean time in ns of each of the `variants` (default: all) that the table has, over the cases
    at the fixed point, or `fixed` (except for the fields in `keep`), each over the same cases;
    with `case`, only over the rows of the case fields given, such as {"mask": "0"}.
    """
    df = table(directory, suite)
    if variants is not None:
        df = df[df["benchmark"].isin(variants)]
    df = at_fixed_point(df, keep=keep, fixed=fixed)
    if case:
        fields = df["case"].map(lambda c: parse_case(str(c)))
        for key, value in case.items():
            df = df[fields.loc[df.index].map(lambda f: f.get(key) == value)]
    if df.empty:
        raise SystemExit(f"{directory}/{suite}.csv: no rows of {variants} for {case}")
    df = require_complete_variants(df)
    return df.groupby("benchmark")["ns_per_op"].mean()


def single_value(directory, suite, variant, **kwargs):
    """The mean time of one variant, see variant_means()."""
    means = variant_means(directory, suite, [variant], **kwargs)
    return means[variant]


# -------------------------------------------------------------------------------------------------
#     Production Variants
# -------------------------------------------------------------------------------------------------

def production_variants(suite, form):
    """The variants of `suite` (an extraction from ASCII) of the loops of for_each_kmer() or
    for_each_spaced_kmer(), with all archs and the callback `form`; the scalar ones call back with
    one k-mer at a time in both forms."""
    if suite.startswith("spaced_kmer"):
        scalar, simd = ["chunked_scalar_pext", "chunked_scalar_butterfly"], "chunked_simd_butterfly"
    else:
        scalar, simd = ["chunked_scalar"], "chunked_simd"
    return scalar + [f"{simd}_{arch}_{form}" for arch in ARCHS]


def pick_variant(directory, suite, form):
    """The default algorithm of `suite`, for the callback `form`: the algorithm that the run
    recorded, with the form as the suffix of the SIMD variants; must be a production variant."""
    algorithm = for_each_algorithm(str(Path(directory) / "x.csv"), suite)
    if algorithm is None:
        raise SystemExit(f"{directory}: no default algorithm recorded for {suite}")
    name = f"{algorithm}_{form}" if "simd" in algorithm.split("_") else algorithm
    if name not in production_variants(suite, form):
        raise SystemExit(f"{directory}: the default algorithm {name} is no production variant")
    return name


def pick_and_fastest(directory, suite, form, fixed=FIXED_POINT):
    """The default algorithm and the fastest production variant, and their times, at the point
    `fixed`, as {"pick", "pick_ns", "fastest", "fastest_ns"}; the pick must have been measured."""
    means = variant_means(directory, suite, production_variants(suite, form), fixed=fixed)
    pick = pick_variant(directory, suite, form)
    if pick not in means.index:
        raise SystemExit(f"{directory}: {suite} has no variant {pick}, the default algorithm")
    fastest = means.idxmin()
    return {"pick": pick, "pick_ns": means[pick], "fastest": fastest,
            "fastest_ns": means[fastest]}


def note_missing(directories, form):
    """Note the production variants that the tables of some runs lack, such as Neon on x86."""
    for suite in BLOCKS.values():
        shown = {
            run_label(d): set(table(d, suite)["benchmark"]) for d in directories
        }
        check_variants(production_variants(suite, form), shown, benchmark_label)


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


def picks(directories, form):
    """One row per run and block, with the variants of pick_and_fastest()."""
    rows = []
    for directory in sorted_runs(directories):
        for block, suite in BLOCKS.items():
            rows.append({
                **run_fields(directory), "block": block,
                **pick_and_fastest(directory, suite, form),
            })
    return pd.DataFrame(rows)


def picks_table(directories, form):
    """S-tp, or S-tp-vectors, see the description above."""
    df = picks(directories, form)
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
    for block in BLOCKS:
        group = titles[block]
        columns += [
            Column(f"{block}_default", "default algorithm", group),
            Column(f"{block}_default_g_per_s", "G/s", group, ".2f"),
            Column(f"{block}_fastest", "fastest production variant", group),
            Column(f"{block}_fastest_g_per_s", "G/s", group, ".2f"),
        ]
    per_call = "one SIMD vector of k-mers" if form == "vectors" else "one k-mer"
    caption = (
        f"Throughput in G (spaced) k-mers/s with {per_call} per call, from ASCII, checked, LSB "
        f"layout, barrier mode; S-pf draws those of the CPUs of the figures. The "
        "fastest production variant is the fastest of the loops of for_each_kmer() and "
        "for_each_spaced_kmer(), with all SIMD widths, of which these functions have one only. The spaced k-mers are of the mask set W22L31, "
        "one mask at a time (the mean over its masks), or all of its masks per position. Each "
        "throughput is 1 / the time, which is the best of 5 repeats. The default algorithm "
        "is the one that for_each_kmer() or for_each_spaced_kmer() runs, which is its estimate of "
        "the fastest one: the first one in a fixed order of preference that suits the CPU and the "
        "build, the same for all callbacks. "
    )
    if form == "vectors":
        caption += (
            "The scalar loops (Chunked scalar, Chunked PEXT, and Chunked butterfly) call back "
            "with one k-mer at a time also here. The numbers do not include the work of a consumer "
            "of the vectors."
        )
    else:
        caption += CALLBACK_NOTE
    name = "S-tp-vectors" if form == "vectors" else "S-tp"
    title = "Default algorithm and fastest production variant, " + (
        "SIMD vectors" if form == "vectors" else "one k-mer per call"
    )
    return Table(name, title, caption, columns, pd.DataFrame(rows))


def mode_table(directories):
    """S-tm, see the description above."""
    suite = BLOCKS["kmers"]
    rows = []
    for k_name, ks in MODE_K_RANGES.items():
        for mode in MODES:
            losses = {"default": [], "scalar": []}
            default_wins = 0
            for directory in sorted_runs(directories):
                folder = in_mode(directory, mode)
                pick = pick_variant(folder, suite, "scalars")
                if "simd" not in pick.split("_"):
                    raise SystemExit(f"{folder}: for_each_kmer() runs {pick}, not a SIMD loop")
                df = table(folder, suite)
                df = at_fixed_point(df[df["benchmark"].isin([pick, "chunked_scalar"])], keep=("k",))
                ks_of = df["case"].map(lambda c: int(parse_case(str(c))["k"]))
                for k in ks:
                    times = df[ks_of == k].set_index("benchmark")["ns_per_op"]
                    if len(times) != 2:
                        raise SystemExit(f"{folder}: not both loops at k = {k} in {suite}")
                    best = times.min()
                    losses["default"].append(times[pick] / best)
                    losses["scalar"].append(times["chunked_scalar"] / best)
                    default_wins += times[pick] < times["chunked_scalar"]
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


# The columns of S-ge: the panels of the genome sweep figure, see plot_genome_sweep.py.
GENOME_PANELS = {
    ("kmers", "ascii"): ("k-mers", "from ASCII"),
    ("kmers", "packed"): ("k-mers", "from packed input"),
    ("spaced_kmers", "ascii"): ("spaced k-mers", "from ASCII"),
    ("spaced_kmers", "packed"): ("spaced k-mers", "from packed input"),
}


# The figures and tables with the genome, by the input.
GENOME_FIGURES = {"ascii": ["M-ge", "S-ge"], "packed": ["M-ge", "S-ge"]}


def genome_positions(directory):
    """The number of positions of the k-mers in the genome: n - k + 1 of each of its sequences."""
    path = Path(directory) / "genome_sweep_sys_info.txt"
    match = re.search(r"(\d+) sequences, (\d+) nucleotides", path.read_text())
    if not match:
        raise SystemExit(f"{path}: no number of sequences and nucleotides")
    sequences, nucleotides = map(int, match.groups())
    return nucleotides - sequences * (int(FIXED_POINT["k"]) - 1)


def genome_time(directory, kind, inp):
    """The time of the default algorithm with one k-mer per call, on the genome, of one panel of
    S-ge."""
    df = table(directory, "genome_sweep")
    name = "for_each_spaced_kmer_scalars" if kind == "spaced_kmers" else "for_each_kmer_scalars"
    fields = df["case"].map(lambda c: parse_case(str(c)))
    rows = df[(df["benchmark"] == name) & fields.map(
        lambda f: f["kind"] == kind and f["input"] == inp
    )]
    if len(rows) != 1:
        raise SystemExit(f"{directory}/genome_sweep.csv: not one {name} row of {kind} from {inp}")
    return rows.iloc[0]["ns_per_op"]


def genome_table(directories):
    """S-ge, see the description above."""
    rows = []
    for directory in sorted_runs(directories):
        row = run_fields(directory)
        for (kind, inp) in GENOME_PANELS:
            ns = genome_time(directory, kind, inp)
            row[f"{kind}_{inp}_g_per_s"], row[f"{kind}_{inp}_ns"] = 1.0 / ns, ns
        rows.append(row)
    columns = [Column("cpu", "CPU"), Column("compiler", "Compiler")] + [
        Column(f"{kind}_{inp}_g_per_s", header, group, ".2f")
        for (kind, inp), (group, header) in GENOME_PANELS.items()
    ]
    caption = (
        "Throughput of for_each_kmer() and for_each_spaced_kmer() on the human genome in "
        f"G (spaced) k-mers/s, one k-mer per call, k = {FIXED_POINT['k']} and one mask of W22L31, "
        "checked, LSB layout, barrier mode: as M-ge with one k-mer per call, for all CPUs of the tables. Each value is "
        "the fastest of 3 passes."
    )
    return Table("S-ge", "Human genome, default algorithm", caption, columns, pd.DataFrame(rows))


def duohash_rows(directories):
    """One row per run and number of masks (single, multi): the fastest DuoHash method and its time
    per spaced k-mer, and the time of for_each_spaced_kmer(), in both modes of S-dr; runs without
    DuoHash results are left out, with a note."""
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
            case = {"mask": "0"} if masks == "single" else None
            row = {**run_fields(directory), "run": run_label(directory), "masks": masks,
                   "method": method, "duohash_ns": times[method]}
            for mode in ("barrier", "write"):
                folder = in_mode(directory, mode)
                pick = pick_variant(folder, suite, "scalars")
                ns = single_value(folder, suite, pick, case=case)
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
    columns = [
        Column("cpu", "CPU"), Column("compiler", "Compiler"), Column("masks", "Masks"),
        Column("method", "method", "DuoHash, fastest"),
        Column("duohash_g_per_s", "G/s", "DuoHash, fastest", ".3f"),
        Column("default", "variant", "fisk, default algorithm"),
        Column("fisk_barrier_g_per_s", "G/s, barrier", "fisk, default algorithm", ".2f"),
        Column("fisk_write_g_per_s", "G/s, write", "fisk, default algorithm", ".2f"),
        Column("ratio_barrier", "barrier", "fisk / DuoHash", ".1f"),
        Column("ratio_write", "write", "fisk / DuoHash", ".1f"),
    ]
    caption = (
        "Throughput in G spaced k-mers/s, mask set W22L31, from ASCII, unchecked, LSB layout. The "
        "DuoHash method is the fastest of those of S-dh in the run, as its "
        "repository has them (built with its flags, -O3 without -march; the best of 3 runs), and "
        "fisk runs the default algorithm of for_each_spaced_kmer(). With one mask, both use the "
        "first mask of the set, not the mean over its masks as in S-pf. The DuoHash benchmark of "
        "our fork uses random reads of 150 bases, and its methods allocate and store all results "
        "per read; its times are converted from input bases to spaced k-mers. As DuoHash stores "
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
        parameters.append(f"the {masks} masks of W22L31")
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

 - The detail tables, `S-td-*`, have one row per variant, CPU, and compiler, for those that the CPU runs: the `variant` by its name in the results, the time `ns` per item in nanoseconds, the best of the repeats (the mean over the masks for one mask at a time), and the throughput `g_per_s` in G items per second. Their names have the extraction, its input, the masks, the encoding where there are several, the layout, and the callback form: `scalars` for one k-mer per call, and `vectors` for one SIMD vector of k-mers per call, where the scalar variants call back with one k-mer at a time as well; the packing has no callback.
 - The other tables have one row per CPU and compiler (and number of masks), or, `S-tm`, per range of k and mode. Columns that end in `_g_per_s` and `_ns` are throughputs and times, and `default` and `fastest` name the variants by their labels, which are the algorithm, the encoder or extractor, and the instruction set. In `S-tm`, `geomean` and `worst` are the slowdowns against the better of the two loops.

"""


# -------------------------------------------------------------------------------------------------
#     Quoted Numbers
# -------------------------------------------------------------------------------------------------

@dataclass
class Number:
    """
    A number that the text quotes: its range over the runs. `values` are per run label, in the unit
    of `kind`: "throughput", times in ns per item, quoted as throughput in G items/s and as time,
    "ratio", or "seconds". `shown_in` are the figures and tables that show it, and `sources` the tables and the
    filters that it comes from.
    """
    id: str
    group: str
    what: str
    kind: str
    noun: str
    values: dict
    shown_in: list
    sources: list = field(default_factory=list)

    def shown(self, x86=False):
        """The values per run in display terms, throughput in G/s, the ratio, or the seconds; with
        `x86`, of the runs on x86 CPUs only."""
        return {
            run: 1.0 / v if self.kind == "throughput" else v for run, v in self.values.items()
            if is_x86(run) or not x86
        }

    def bounds(self, x86=False):
        """((low, run), (high, run)) in display terms, see shown()."""
        shown = self.shown(x86)
        low, high = min(shown, key=shown.get), max(shown, key=shown.get)
        return (shown[low], low), (shown[high], high)

    def value_text(self, value):
        """One value in display terms."""
        if self.kind == "ratio":
            return f"{value:.{0 if value >= 100 else 1 if value >= 2 else 2}f}x"
        return f"{value:.2f}" + (" s" if self.kind == "seconds" else "")

    def text(self, x86=False):
        (low, _), (high, _) = self.bounds(x86)
        if self.kind == "throughput":
            return (f"{low:.2f}-{high:.2f} G {self.noun}/s "
                    f"({significant(1 / high)}-{significant(1 / low)} ns per "
                    f"{UNIT_NOUN_SINGULAR[self.noun]})")
        if self.kind == "seconds":
            return f"{low:.2f}-{high:.2f} s"
        return f"{self.value_text(low).removesuffix('x')}-{self.value_text(high)}"


def numbers(directories, all_directories):
    """The quoted numbers, over the runs of the figures, and of the tables for DuoHash."""
    out = []
    label = run_label
    titles = {"kmers": "S-ok", "single": "S-os", "multi": "S-om"}
    nouns = {"kmers": "k-mers", "single": "spaced k-mers", "multi": "spaced k-mers"}
    masks_count = masks_per_position(directories, FIXED_POINT["mask_set"])
    what = {"kmers": f"k-mers, k = {FIXED_POINT['k']}",
            "single": "spaced k-mers, one mask (mean over the masks of W22L31)",
            "multi": f"spaced k-mers, {masks_count} masks of W22L31 per position"}
    conditions = "from ASCII, checked, LSB layout, barrier mode"
    filters = "checked, from ASCII, LSB, barrier"

    for form, per_call, suffix in (("scalars", "one k-mer per call", ""),
                                   ("vectors", "SIMD vectors", "-vectors")):
        for block, suite in BLOCKS.items():
            values = {}
            for d in directories:
                values[label(d)] = pick_and_fastest(d, suite, form)["pick_ns"]
            figures = {"kmers": "S-ka-vectors", "single": "S-ss-vectors", "multi": "S-sm-vectors"}
            out.append(Number(
                f"{block}_{form}", f"Default algorithm, {conditions}",
                f"{what[block]}, {per_call}" + (
                    " (PEXT calls back with one k-mer at a time)"
                    if form == "vectors" and block != "kmers" else ""
                ), "throughput", nouns[block], values,
                [f"S-tp{suffix}", "S-pf",
                 titles[block] if form == "scalars" else figures[block]],
                [f"{suite}.csv: the default algorithm with {form}, {filters}",
                 "for_each_scaling.csv: the default algorithms"],
            ))

    for block in ("single", "multi"):
        suite = BLOCKS[block]
        values = {}
        for d in directories:
            pick = pick_and_fastest(d, suite, "scalars")
            values[label(d)] = single_value(d, suite, "naive") / pick["pick_ns"]
        out.append(Number(
            f"naive_{block}", f"Speedup of the default algorithm over the naive loop, {conditions}",
            f"{what[block]}, one k-mer per call",
            "ratio", "", values, [titles[block]],
            [f"{suite}.csv: naive / default algorithm, one k-mer per call, {filters}"],
        ))

    # The k-mers against the rolling loop with the lookup table.
    values = {
        label(d): single_value(d, BLOCKS["kmers"], "rolling_scalar_table")
        / pick_and_fastest(d, BLOCKS["kmers"], "scalars")["pick_ns"] for d in directories
    }
    out.append(Number(
        "rolling", f"Speedup of the default algorithm over the rolling loop, {conditions}",
        f"{what['kmers']}, one k-mer per call, over Rolling (lookup table)", "ratio", "", values,
        ["S-ok", "S-ka-scalars"],
        [f"{BLOCKS['kmers']}.csv: rolling_scalar_table / default algorithm, {filters}"],
    ))

    # The time per position, for all masks together.
    values = {
        label(d): masks_count * pick_and_fastest(d, BLOCKS["multi"], "scalars")["pick_ns"]
        for d in directories
    }
    out.append(Number(
        "multi_position", f"Default algorithm, {conditions}",
        f"spaced k-mers, {masks_count} masks of W22L31, per position (all of its masks), one k-mer "
        "per call", "throughput", "positions", values, ["text only"],
        [f"{BLOCKS['multi']}.csv: {masks_count} x the time of the default algorithm, {filters}"],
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
            out.append(Number(
                f"duohash_{masks}_{mode}",
                "Speedup of the default algorithm over the fastest DuoHash method, W22L31, "
                "unchecked, LSB layout",
                f"{'the first mask of the set' if masks == 'single' else f'{masks_count} masks'}, "
                f"{mode} mode",
                "ratio", "", values, ["S-dr"],
                ["DuoHash/best_of_3.csv: fastest of the methods at W22L31, per spaced k-mer",
                 f"spaced_kmer_extract_ascii_unchecked_{masks}.csv: default algorithm, {mode}"],
            ))

    for (kind, inp), (noun, header) in GENOME_PANELS.items():
        out.append(Number(
            f"genome_{kind}_{inp}", "Human genome, default algorithm, one k-mer per call, checked, "
            "LSB layout, barrier mode",
            f"{noun}, {'k = ' + FIXED_POINT['k'] if kind == 'kmers' else 'one mask of W22L31'}, "
            f"{header}", "throughput",
            noun, {label(d): genome_time(d, kind, inp) for d in directories},
            GENOME_FIGURES[inp],
            ["genome_sweep.csv: for_each_kmer_scalars, for_each_spaced_kmer_scalars, barrier"],
        ))
    for (kind, inp), (noun, header) in GENOME_PANELS.items():
        out.append(Number(
            f"genome_seconds_{kind}_{inp}", "Time for the human genome, default algorithm, one "
            "k-mer per call, checked, LSB layout, barrier mode",
            f"{noun}, {header}", "seconds", "",
            {label(d): genome_time(d, kind, inp) * genome_positions(d) / 1e9 for d in directories},
            GENOME_FIGURES[inp],
            ["genome_sweep.csv: time per position x the positions of the genome, from "
             "genome_sweep_sys_info.txt"],
        ))

    # The default packer of pack_sequence() and for_each_kmer(), and its speedup over the fastest
    # variant of each external packer, of those in their repositories, for the runs that have them;
    # likewise with AVX2, and checked over the fastest external packer, which are all unchecked.
    # DefaultWordEncoder has the widest SIMD arch of the build, and the benchmarks have the archs of
    # the build, so that its variant is that of the widest arch in a table.
    packers, avx2 = EXTERNAL_PACKERS, f"{DEFAULT_PACKER}_avx2"
    widest = [f"{DEFAULT_PACKER}_{arch}" for arch in ("avx512", "avx2", "sse2", "neon")]
    times, checked = {}, {}
    speedups = {name: {} for name in packers}
    speedups_avx2 = {name: {} for name in packers}
    for d in directories:
        rows, default = {}, {}
        for suite in ("sequence_pack_unchecked", "sequence_pack_checked"):
            df = table(d, suite)
            df = df[df["case"] == "encoding=actg;layout=lsb"].set_index("benchmark")["ns_per_op"]
            if not df.index.is_unique:
                raise SystemExit(f"{d}: several rows of one variant in {suite}")
            variant = next((v for v in widest if v in df.index), None)
            if variant is None:
                raise SystemExit(f"{d}: no variant of {DEFAULT_PACKER} in {suite}")
            rows[suite], default[suite] = df, df[variant]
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
    packing = "Packing ASCII into two-bit codes, unchecked, ACTG, LSB layout"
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
            [f"sequence_pack_unchecked.csv: fastest of {', '.join(packers[name][1])} / {source}"],
        ))
    for name, values in speedups_avx2.items():
        out.append(Number(
            f"pack_avx2_{packers[name][0]}", packing,
            f"with {variant_label(avx2)}, over the fastest variant of {name}", "ratio", "", values,
            ["M-pk", "S-pk"],
            [f"sequence_pack_unchecked.csv: fastest of {', '.join(packers[name][1])} / "
             f"{variant_label(avx2)}, ACTG, LSB"],
        ))
    externals = ", ".join(v for _, variants in packers.values() for v in variants)
    out.append(Number(
        "pack_checked", "Packing ASCII into two-bit codes, checked over unchecked, ACTG, LSB layout",
        f"{with_packer}, checked, over the fastest variant of the external packers, unchecked",
        "ratio", "", checked, ["M-pk", "S-pk"],
        [f"sequence_pack_unchecked.csv: fastest of {externals}, ACTG, LSB",
         f"sequence_pack_checked.csv: {source}"],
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
            (low, low_run), (high, high_run) = n.bounds(x86)
            row |= {f"{prefix}low": low, f"{prefix}high": high, f"{prefix}low_run": low_run,
                    f"{prefix}high_run": high_run, f"{prefix}text": n.text(x86)}
        rows.append({
            **row, "runs": len(n.values), "shown_in": ", ".join(n.shown_in),
            "sources": " | ".join(n.sources),
            "values": "; ".join(f"{r}={float(v)!r}" for r, v in n.shown().items()),
        })
    base = os.path.join(out_dir, "numbers")
    pd.DataFrame(rows).to_csv(base + ".csv", index=False)

    e = html.escape
    intro = (
        "Ranges over the runs of the figures (CPU and compiler), except for DuoHash, which are "
        "over those of the tables: "
        + " | ".join(sorted({f"{len(n.values)} runs: " + "; ".join(n.values) for n in items}))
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
                ends = [f"{n.value_text(v)}: {run}" for v, run in n.bounds(x86)]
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
    note_missing(all_dirs, "scalars")
    note_missing(all_dirs, "vectors")
    tables = [
        picks_table(all_dirs, "scalars"), picks_table(all_dirs, "vectors"),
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
