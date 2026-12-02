#!/usr/bin/env python3
"""Build the review page (figures/Review/index.html) of figures/Manuscript: manuscript
figures with draft captions, quoted ranges with their origin, alternatives, tables, numbers, labels, colors, other plots.

Usage (repo root): python plot/review/make_review.py
"""
import glob
import html
import os
import re
import pandas as pd
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures"))
from content import GROUPS
import plot_common as pc

FIG = "figures"
DATA = f"{FIG}/Manuscript"
COMMIT = subprocess.run(["git", "rev-parse", "--short", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
OUT = f"{FIG}/Review"
e = html.escape
os.makedirs(f"{OUT}/img", exist_ok=True)
for f in glob.glob(f"{FIG}/Manuscript/*.png"):
    shutil.copy(f, f"{OUT}/img/")


def selector(code, main="main", choices=("main", "supp", "off")):
    radios = "".join(
        f'<label><input type="radio" name="{e(code)}" value="{c}"> {c}</label> ' for c in choices)
    return (f'<div class="choice" data-name="{e(code)}">{radios}'
            f'<input class="note" type="text" placeholder="note" size="70"></div>')


def img(name):
    return (f'<a href="img/{e(name)}.png" target="_blank"><img loading="lazy" '
            f'src="img/{e(name)}.png" alt="{e(name)}"></a>')


NUM = pd.read_csv(f"{DATA}/numbers.csv")


def ranges(files, code):
    """The quoted numbers that a figure shows, with their range and the run of each end."""
    rows = []
    names = {f for f, _ in files} | {code}
    for _, r in NUM.iterrows():
        if names & set(r.shown_in.split(", ")) or (code == "S-dh" and "S-dr" in r.shown_in) or (code == "M1c" and r.id in ("multi_position", "weight_default", "weight_naive")):
            x86 = "" if (r.low_run, r.high_run) == (r.x86_low_run, r.x86_high_run) else f" (x86: {r.x86_text}, lowest {r.x86_low_run}, highest {r.x86_high_run})"
            rows.append(f"<li>{e(r.group)}: {e(r.what)}: <b>{e(r.text)}</b>, lowest {e(r.low_run)}, highest {e(r.high_run)}{e(x86)}"
                        + (" Per run: " + e(", ".join(v.replace("=", " ") for v in per_run(r))) if r.id == "clark" else "") + "</li>")
    return ('<div class="ranges"><b>Numbers of this figure, with their origin:</b><ul>' + "".join(rows) + "</ul></div>") if rows else ""


def per_run(r):
    return [f"{x.split('=')[0]}={float(x.split('=')[1]):.1f}x" for x in r["values"].split("; ")]


figs = []
for title, entries in GROUPS:
    figs.append(f'<h2 id="{e(title.split()[0].lower())}">{e(title)}</h2>')
    for code, related, rec, files, notes, decide in entries:
        figs.append(f'<figure id="{e(code)}"><h3>{e(code)} <span class="meta">(related: {e(related)}; recommendation: {e(rec)})</span></h3>')
        for f, caption in files:
            if not os.path.exists(f"{OUT}/img/{f}.png"):
                raise SystemExit(f"missing image {f}")
            cm = ' class="col"' if f in ("M1", "M1d", "M2", "M2-avx512") else ""
            figs.append((f'<p class="meta"><b>{e(f)}</b></p>' if len(files) > 1 else "") + f"<div{cm}>" + img(f) + "</div>")
            figs.append(f"<p><b>Caption (draft{', ' + e(f) if len(files) > 1 else ''}).</b> {e(caption)}</p>")
        figs.append("<figcaption>")
        if notes:
            figs.append("<b>For the caption or the text:</b><ul>" + "".join(f"<li>{e(n)}</li>" for n in notes) + "</ul>")
        figs.append(ranges(files, code))
        if decide:
            figs.append('<div class="decide"><b>To decide:</b><ul>' + "".join(
                f"<li>{e(d)}</li>" for d in decide) + "</ul></div>")
        figs.append(selector(code) + "</figcaption></figure>")
        if code == "S-fg":
            f = sorted(glob.glob(f"{FIG}/Summaries/human_genome_per_cpu*.png"))[0]
            shutil.copy(f, f"{OUT}/img/human_genome.png")
            figs.append("<h3>Beside S-fg: the example on the human genome (human_genome)</h3>" + img("human_genome")
                        + "<p>The example times one pass of for_each_kmer() and for_each_spaced_kmer() (checked, ACGT, LSB; without reading the file) with a callback that adds up the "
                          "k-mers (checksum); S-fg is the genome sweep of the benchmark program, in barrier mode, best of 3 passes. The text quotes S-fg.</p>" + selector("human_genome"))

# Tables
names = sorted(os.path.basename(f)[:-5] for f in glob.glob(f"{DATA}/*.html"))
first = [n for n in ("S-dr",) if n in names]
rest = [n for n in names if n not in first and n != "numbers"]
tables, hidden = [], []
for n in first + rest:
    body = open(f"{DATA}/{n}.html").read()
    target = tables if n in first else hidden
    target.append(f'<div class="table" id="t-{e(n)}"><p><b>{e(n)}</b></p><div class="scroll">{body}</div>{selector("table " + n) if n in first else ""}</div>')
hidden_html = (f'<details><summary>The other tables ({len(rest)}), for the repository as CSVs in results/tables/ (S-tm, S-tp, S-tp-vectors, S-ge, S-td-*)</summary>'
               + "".join(hidden) + "</details>")
readme = open(f"{DATA}/tables/README.md").read()
numbers = open(f"{DATA}/numbers.html").read()

# Labels
import pandas as pd
root = "results"
label_rows = []
seen = set()
for f in sorted(glob.glob(f"{root}/*/*/barrier/*.csv")):
    if "/old_" in f or "github" in f or os.path.basename(f).startswith("genome") or "for_each" in f:
        continue
    for n in pd.read_csv(f, usecols=["benchmark"]).benchmark.unique():
        if n in seen or n.endswith("_vectors") and n[:-8] + "_scalars" in seen:
            continue
        seen.add(n)
for f in glob.glob(f"{root}/*/*/DuoHash/best_of_3.csv"):
    seen.update(pd.read_csv(f).benchmark.unique())
for n in sorted(seen):
    if n.endswith("_vectors") and n[:-8] + "_scalars" in seen:
        continue
    label_rows.append(f"<tr><td>{e(pc.benchmark_label(n).replace(chr(10), ' '))}</td><td><code>{e(n)}</code></td></tr>")
labels = ("<details open><summary>The label of every variant (the same in every figure and table)</summary>"
          '<div class="scroll"><table><tr><th>Label</th><th>Name in the results</th></tr>'
          + "".join(label_rows) + "</table></div></details>")


# Swatches
def swatch(colors):
    return "".join(
        f'<span class="sw"><i style="background:{c}"></i>{e(t)}<br><code>{c}</code></span>' for t, c in colors)


def mini(bars):
    """A small bar mock."""
    x, out = 4, []
    for c, h in bars:
        out.append(f'<rect x="{x}" y="{60 - h}" width="14" height="{h}" fill="{c}"/>')
        x += 17
    return f'<svg viewBox="0 0 {x + 4} 62" width="{x * 1.6:.0f}" height="100" role="img">{"".join(out)}</svg>'


A = pc.ARCH_COLORS
B = pc.BENCHMARK_COLORS
cpu = [(n, pc.PLATFORM_COLORS[k]) for n, k in (("EPYC 9655", "EPYC 9655"), ("Ryzen", "Ryzen"), ("Xeon", "Xeon"), ("M5", "M5"))]
hexa = lambda c: pc.mpl.colors.to_hex(c)
swatches = ("<h4>CPUs (bars by CPU; Clang plain, GCC hatched, in gray in the legends)</h4>" + swatch(cpu + [("compilers, forms (legend)", pc.COMPILER_GRAY)])
            + "<h4>Second bar of a pair (unchecked, MSB, ACTG, SIMD vectors, fastest): the light color of the CPU</h4>" + swatch([(n, hexa(pc.lighter(c))) for n, c in cpu])
            + "<h4>Instruction sets in the line figures (S-ka, S-kp, S-xa, S-xp): viridis at equal steps</h4>"
            + swatch([("Scalar", A["scalar"]), ("SSE2 = Neon", A["sse2"]), ("AVX2", A["avx2"]), ("AVX-512", A["avx512"]), ("Rolling (baseline)", pc.BASELINE_GRAY), ("PEXT", B["pext"])])
            + "<h4>Bars by extractor (S-ss, S-sm)</h4>" + swatch([("Naive", B["naive"]), ("Rolling block shift", B["block_shift_unrolled8"]), ("butterfly", B["butterfly"]), ("PEXT", B["pext"])])
            + "<h4>Bit extraction (S-bw, S-bb)</h4>" + swatch([("bit loop", B["bit_loop"]), ("byte lookup", B["byte_lookup"]), ("butterfly", B["butterfly"]), ("PEXT", B["pext"]), ("block shift", B["block_shift"]), ("2x", B["block_shift_unrolled2"]), ("4x", B["block_shift_unrolled4"]), ("8x", B["block_shift_unrolled8"])])
            + "<h4>Character encoders (S-ke)</h4>" + swatch([("if", B["rolling_scalar_ifs"]), ("switch", B["rolling_scalar_switch"]), ("ASCII bit trick", B["rolling_scalar_ascii"]), ("lookup table", B["rolling_scalar_table"]), ("Chunked scalar", B["chunked_scalar"])])
            + "<p>The rose/crimson pair is in no figure of the manuscript any more; only exploratory plots use it.</p>"
            + selector("colors", choices=("ok", "change")))

# Non-manuscript figures
extra = sorted(glob.glob(f"{FIG}/Summaries/*.png")) + sorted(glob.glob(f"{FIG}/AMD_EPYC_9655/GCC_15/barrier/*.png"))
# (pattern on the file name, section, script, description); the first match wins, so the specific
# patterns come first. The descriptions are of the plot type.
RULES = [
    (r"checked_vs_unchecked_grid", "cvu", "plot_checked_vs_unchecked_grid.py",
     "Grid: rows k-mers / spaced single / spaced multi, one column per CPU; unchecked and checked "
     "bars per technique, both compilers."),
    (r"checked_vs_unchecked", "cvu", "plot_checked_vs_unchecked_per_cpu.py",
     "Unchecked vs. checked per technique (the variants both suites share), one panel per CPU x "
     "compiler, at k = 31 / ACGT / MSB."),
    (r"^Fig2", "spaced", "plot_bars_per_cpu.py",
     "Draft of main Fig. 2: ASCII checked, main variants, all CPUs, bars at MSB with the LSB mark."),
    (r"DuoHash|kmer_clark", "ext", "plot_bars_per_cpu.py / plot_case_summary.py",
     "Existing methods: DuoHash's methods (FSH, ISSH, MISSH), or CLARK's k-mer loop vs. its "
     "improved form."),
    (r"genome_sweep_ratio", "foreach", "plot_genome_sweep.py",
     "Genome sweep: for_each() time / best direct call of the same callback kind, per CPU x "
     "compiler; filled = single-k-mer callback, hollow = vectors; labels name the faster algorithm."),
    (r"genome_sweep_absolute", "foreach", "plot_genome_sweep.py",
     "Genome sweep: throughput of for_each() (single-k-mer callback), with a line at the best direct "
     "call."),
    (r"human_genome", "foreach", "plot_human_genome.py",
     "Example on GRCh38: throughput of for_each_kmer() and for_each_spaced_kmer(), labeled with the "
     "algorithm they ran."),
    (r"for_each_scaling", "foreach", "plot_scaling.py",
     "for_each() over the input length, 64 bp to 4 Gi, single-k-mer and vector callbacks."),
    (r"spans", "spans", "plot_spaced_spans.py",
     "Spaced k-mers over the span of the mask, 1 to 128, one line per variant."),
    (r"vectors_scalars", "VS", "plot_vectors_scalars_per_cpu.py",
     "SIMD: the vectors a technique hands out vs. its single k-mers taken out of them, side by side."),
    (r"conventions", "CONV", "plot_conventions_per_cpu.py",
     "Each encoding x layout combination of a variant side by side, at k = 31."),
    (r"compare_per_cpu", "CMP", "plot_kmer_extract_compare_per_cpu.py",
     "The variants across CPUs at a few k (heatmap relative to the fastest, or bars)."),
    (r"^chunked_per_cpu", "kascii", "plot_chunked_per_cpu.py",
     "Chunked extraction from ASCII: direct loops on the text, the chunked loops, and packing the "
     "whole sequence first, side by side."),
    (r"bit_extract", "bit", "plot_bit_extract_*.py / plot_bars_per_cpu.py",
     "Bit extraction over the mask weight or the number of blocks (lines, one run), or their mean "
     "with min/max (bars, all CPUs)."),
    (r"sequence_pack", "pack", "plot_sequence_pack.py / plot_case_summary.py",
     "Packing ASCII into two-bit words: our word encoders per convention, and the external packers "
     "(cute-nucleotides, fastdna) in their conventions."),
    (r"char_encoder", "char", "plot_case_summary.py / plot_bars_per_cpu.py",
     "Character encoding to two-bit codes: table, switch, ifs, ASCII bit trick."),
    (r"kmer_extract_ascii", "kascii", "plot_kmer_extract.py / plot_bars_per_cpu.py / "
     "plot_case_summary.py",
     "k-mers from ASCII: lines over k (one run), or bars at k = 31 with the LSB mark (all CPUs), or "
     "mean with min/max (one run)."),
    (r"kmer_extract_packed", "kpacked", "plot_kmer_extract.py / plot_bars_per_cpu.py / "
     "plot_case_summary.py",
     "k-mers from packed sequences: lines over k per layout (one run), or bars (all CPUs; the "
     "msb/lsb x narrow/full width ones split by layout and k range)."),
    (r"spaced_kmer_extract", "spaced", "plot_spaced_kmer_extract.py / plot_bars_per_cpu.py / "
     "plot_case_summary.py",
     "Spaced k-mers: one bar per mask or mask set (one run), or the mean over the masks with the LSB "
     "mark (all CPUs)."),
]

# The topic of the plots that RULES give by kind (VS, CONV, CMP): from the suite in the name.
def topic_of_suite(name):
    if name.startswith("sequence_pack"):
        return "pack"
    if name.startswith("char_encoder"):
        return "char"
    if name.startswith("kmer_extract_ascii"):
        return "kascii"
    if name.startswith("kmer_extract_packed"):
        return "kpacked"
    if name.startswith("spaced"):
        return "spaced"
    return "ext"


def classify(name):
    for pattern, section, script, desc in RULES:
        if re.search(pattern, name):
            if section in ("VS", "CONV", "CMP"):
                section = topic_of_suite(name)
            return section, script, desc
    return "ext", "?", "(not classified)"


DESC = [  # (pattern, what it is, recommendation)
    (r"checked_vs_unchecked_grid", "Checked against unchecked grid: the old form of S-cu.", "keep as exploratory"),
]
groups = {}
for f in extra:
    name = os.path.basename(f)
    _, script, desc = classify(name)
    key = desc + (" Of one run (EPYC 9655, GCC 15)." if "AMD_EPYC" in f else "")
    groups.setdefault(key, []).append((f, script))
cards = []
n_extra = 0
for i, (desc, items) in enumerate(sorted(groups.items())):
    n_extra += len(items)
    links = []
    for f, script in items:
        rel = os.path.relpath(f, OUT)
        short = re.sub(r"_barrier_ops_linear|_ops_linear|_ops_log", "", os.path.basename(f)[:-4])
        links.append(f'<details class="card"><summary>{e(short)}</summary><a href="{e(rel)}" target="_blank"><img loading="lazy" src="{e(rel)}"></a></details>')
    cards.append(f'<div class="group"><p><b>{len(items)} plots</b> ({e(items[0][1])}): {e(desc)}<br><i>Recommendation: keep the script, not in the manuscript.</i></p>'
                 + selector(f"other: {desc[:60]}", choices=("keep", "drop")) + "".join(links) + "</div>")

# Methods facts and hardware
cpus, compilers, clocks = {}, {}, {}
for d in sorted(glob.glob("results/*/*/barrier/sys_info.txt")):
    cpu, comp = d.split("/")[-4], d.split("/")[-3]
    if cpu.startswith(("old", "github")):
        continue
    t = open(d).read()
    g = lambda pat: re.sub(r"\s+", " ", (re.search(pat, t) or [None, "n/a"])[1]).strip()
    def size(level):
        kib = re.search(rf"{level} +: (\d+) KiB", t)
        return "n/a" if not kib else (f"{int(kib[1]) // 1024} MiB" if int(kib[1]) >= 1024 else f"{kib[1]} KiB")
    cpus[cpu] = [cpu.replace("_", " "), g(r"model +: (.*)"), size("L1d"), size("L2"), size("L3"), g(r"max +: (.*?)(?: \(|\n)")]
    clocks.setdefault(cpu, []).extend(float(x) for m in ("barrier", "write", "sum") for x in re.findall(r"(?:before|after) +: ([\d.]+) GHz \(measured\)", open(d.replace("/barrier/", f"/{m}/")).read()))
    compilers.setdefault(cpu, []).append(f"{comp.replace('_', ' ')}: {g('family +: (gcc|clang)')} {g(r'version +: ([^(\n]*)')}")
hw = ("<table><tr>" + "".join(f"<th>{h}</th>" for h in ("Folder", "CPU", "L1 data", "L2", "L3 (per core complex where several)", "Max clock (OS)", "Clock measured by the benchmarks (range over the runs, before and after)"))
      + "</tr>" + "".join("<tr>" + "".join(f"<td>{e(c)}</td>" for c in r + [f"{min(clocks[k]):.2f}-{max(clocks[k]):.2f} GHz"]) + "</tr>" for k, r in cpus.items()) + "</table>"
      + "<p>Compilers:</p><ul>" + "".join(f"<li>{e(cpus[c][0])}: {e('; '.join(v))}</li>" for c, v in compilers.items()) + "</ul>")

page = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>fisk figures v6</title><style>
:root {{ --bg:#fff; --fg:#111; --meta:#666; --line:#ddd; --hi:#fff6d6; --hl:#e8eefc; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#1b1b1b; --fg:#eee; --meta:#aaa; --line:#444; --hi:#3a3412; --hl:#243046; }} }}
body {{ background:var(--bg); color:var(--fg); font:15px/1.45 system-ui,sans-serif; max-width:1500px; margin:0 auto; padding:0 16px 80px; }}
nav {{ position:sticky; top:0; background:var(--bg); padding:8px 0; border-bottom:1px solid var(--line); display:flex; flex-wrap:wrap; gap:6px 14px; z-index:2; }}
img {{ max-width:100%; background:#fff; }} figure > a img {{ max-width:min(100%,1000px); }}
figure {{ margin:18px 0; padding-bottom:14px; border-bottom:1px solid var(--line); }}
.meta {{ color:var(--meta); font-size:13px; }}
.decide {{ background:var(--hi); padding:6px 12px; border-radius:6px; }}
.choice {{ margin:8px 0; }}
.two {{ width:17cm; max-width:100%; display:grid; grid-template-columns:1fr 1fr; gap:0; background:#fff; border:1px solid var(--line); }}
.two div {{ min-width:0; }}
.table {{ margin:26px 0; }} .col {{ max-width:8.5cm; }} .ranges {{ background:var(--hl); padding:6px 12px; border-radius:6px; margin:8px 0; font-size:14px; }}
.scroll {{ overflow-x:auto; }}
table {{ border-collapse:collapse; font-size:13px; }} th,td {{ border:1px solid var(--line); padding:3px 7px; }} td {{ text-align:right; }}
td:first-child,td:nth-child(2) {{ text-align:left; }}
.sw {{ display:inline-block; margin:6px 14px 6px 0; font-size:13px; vertical-align:top; }} .sw i {{ display:block; width:64px; height:36px; border-radius:4px; }}
#export {{ width:100%; height:200px; }} code {{ font-size:12px; }}
.box {{ background:var(--hl); padding:10px 16px; border-radius:8px; }}
</style></head><body><h1>fisk manuscript figures, v6</h1>
<div class="box"><p>Built from commit {COMMIT} (branch plot-rework) with the cleaned results, including the Apple M5 and (in the tables) the M1 Pro. Sizes in cm. All figures and tables are in the barrier mode
at the fixed point (k = 31, ACGT, LSB, mask set W22L31) where a figure does not say otherwise. Choices and notes are kept in this browser;
"Export" lists them as text to paste back.</p></div>
<div class="box"><b>Read first</b><ul>
<li><b>Ratios with their origin</b> are in the table <a href="#numbers">Numbers</a> (from plot/manuscript_numbers.py), for all runs and for x86 only, and repeated below each figure that shows them.</li>
<li><b>M5 and the default k-mer algorithm:</b> in barrier mode the scalar loop is faster than the default for most k also on x86; only the sum mode is special to the M5. Visible in S-ka (M5 panel, k up to 29: 10.5 against 5.7 G/s), S-pf (k = 31), and S-pm (all modes).</li>
<li><b>For the text:</b> contiguous k-mers have no comparison with other tools; a sentence could say that the default is 1.9-3.9x faster than the rolling loop with a lookup table (Numbers). Packing: 1.01-2.0x faster than the fastest variant of cute-nucleotides, 1.9-130x than FastDNA (the upper end is the Ryzen, whose PEXT is microcoded). Cost per position of 9 masks, weight dependence, seconds per genome are in Numbers.</li>
</ul></div>
<nav><a href="#main">Main</a> <a href="#k-mers">k-mers</a> <a href="#spaced">Spaced</a> <a href="#checked,">Checked etc.</a>
<a href="#bit">Bit extraction</a> <a href="#existing">Existing</a> <a href="#default">Default</a> <a href="#tables">Tables</a> <a href="#numbers">Numbers</a> <a href="#labels">Labels</a>
<a href="#colors">Colors</a> <a href="#methods">Methods</a> <a href="#other">Other plots</a> <button onclick="exportChoices()">Export</button></nav>
{"".join(figs)}
<h2 id="tables">Tables</h2><p>All from CSVs by plot/manuscript_numbers.py. Open: S-dr (the speedups over DuoHash, the ranges in its caption; now with the M1 Pro, 12 runs). S-tm is replaced by the figure S-pm, and stays a CSV. The others are collapsed below.</p>
{"".join(tables)}
{hidden_html}
<details><summary>The README of results/tables/ (draft)</summary><pre style="white-space:pre-wrap">{e(readme)}</pre></details>
<h2 id="numbers">Numbers that the text quotes</h2><div class="scroll">{numbers}</div>
<h2 id="labels">Labels</h2>{labels}
<h2 id="colors">Colors</h2>{swatches}
<h2 id="methods">Methods facts and hardware</h2><p>Input: 256 Ki random nucleotides (fixed seed 42, N probability 0.001; for k-mers with k = 31 about 3% of the positions have an N, for a spaced k-mer of W22L31 about 2%, as only the kept positions count; such positions emit no k-mer). The bit extraction and scaling suites make their own input. Inputs are 64-byte aligned; code is built with -O3 -march=native (auto-vectorization on; DuoHash is built with its own flags, -O3 without -march) and -falign-functions=64 -falign-loops=64. Callbacks are inlined. Each measurement: whole passes filling 10 ms, 1 ms warm-up, 5 repeats, the best is reported. Pinned to one core on Linux; one thread. On the cluster, 8 cores of an otherwise idle node (not exclusive). "Throughput per position" counts n - k + 1 positions, including those with N. The span figures use masks of maximum span 128 (default 64), and the 9-mask figures a maximum of 10 masks per call (default 4), both compile-time settings. Modes: barrier passes each k-mer through an optimization barrier (a register); write stores the k-mers into a wrapping 64 KiB buffer; sum adds them up. Limits of the library: weight at most 32; all masks of one call share their span; rolling loops up to span 32. The same loop can run 14-21% apart in two places of one binary (compiler context), and for_each runs 0.75-1.26x the time of a direct call of its loop on the genome (mostly within 5%; figure runs 0.89-1.23x). The chunked loops of the benchmarks, the scalar one included, pack each chunk with DirectDouble (AVX2, or Neon on Apple), as for_each_kmer() does. DuoHash: 3 runs, best of 3, 500,000 random reads of 150 bases. The M1 Pro is in the tables only. The measured clock is that of a short loop before and after the benchmarks of a mode. Core 7: 3.6-3.8 GHz measured against 5.0 GHz from the OS, so the OS value is not what it ran at; the Ryzen reports 1.7 GHz, its base clock.</p><div class="scroll">{hw}</div><h2 id="other">Other plots ({n_extra} in {len(cards)} groups), not in the manuscript</h2><p>For the decision to keep or drop, by plot type: what it shows, the recommendation, and the plots behind it. Click a name to open a plot.</p>
{"".join(cards)}
<h2>Export</h2><textarea id="export"></textarea>
<script>
const KEY="fisk-v6-choices"; let saved={{}}; try{{saved=JSON.parse(localStorage.getItem(KEY)||"{{}}")}}catch(x){{}}
function save(){{try{{localStorage.setItem(KEY,JSON.stringify(saved))}}catch(x){{}}}}
document.querySelectorAll(".choice").forEach(d=>{{const n=d.dataset.name,s=saved[n]||{{}};
 d.querySelectorAll("input[type=radio]").forEach(r=>{{if(r.value===s.choice)r.checked=true;r.addEventListener("change",()=>{{saved[n]={{...saved[n],choice:r.value}};save()}})}});
 const t=d.querySelector(".note");t.value=s.note||"";t.addEventListener("input",()=>{{saved[n]={{...saved[n],note:t.value}};save()}});}});
function exportChoices(){{const L=[];document.querySelectorAll(".choice").forEach(d=>{{const s=saved[d.dataset.name];if(s&&(s.choice||s.note))L.push(d.dataset.name+": "+(s.choice||"-")+(s.note?" | "+s.note:""))}});
 const t=document.getElementById("export");t.value=L.join("\\n");t.scrollIntoView()}}
</script></body></html>"""
open(f"{OUT}/index.html", "w").write(page)
print(f"{OUT}/index.html: {len(page)} bytes, figures {page.count('<figure')}, tables {len(first) + len(rest)}, other plots {n_extra}, labels {len(label_rows)}")
