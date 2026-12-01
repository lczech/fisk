#!/usr/bin/env python3
"""Build the review page (figures/Review/index.html) of figures/Manuscript: manuscript figures with
draft captions, M1 as 2x2, versions to choose from, tables (open), numbers, labels, swatches, other plots.

Usage (repo root): python plot/review/make_review.py
"""
import glob
import html
import os
import re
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


figs = []
for title, entries in GROUPS:
    figs.append(f'<h2 id="{e(title.split()[0].lower())}">{e(title)}</h2>')
    for code, old, rec, files, notes, decide in entries:
        figs.append(f'<figure id="{e(code)}"><h3>{e(code)} <span class="meta">(old: {e(old)}; recommendation: {e(rec)})</span></h3>')
        for f, caption in files:
            if not os.path.exists(f"{OUT}/img/{f}.png"):
                raise SystemExit(f"missing image {f}")
            figs.append((f'<p class="meta"><b>{e(f)}</b></p>' if len(files) > 1 else "") + img(f))
            figs.append(f"<p><b>Caption (draft{', ' + e(f) if len(files) > 1 else ''}).</b> {e(caption)}</p>")
        figs.append("<figcaption>")
        if notes:
            figs.append("<b>For the caption or the text:</b><ul>" + "".join(f"<li>{e(n)}</li>" for n in notes) + "</ul>")
        if decide:
            figs.append('<div class="decide"><b>To decide:</b><ul>' + "".join(
                f"<li>{e(d)}</li>" for d in decide) + "</ul></div>")
        figs.append(selector(code) + "</figcaption></figure>")
        if code == "S-fg":
            f = sorted(glob.glob(f"{FIG}/Summaries/human_genome_per_cpu*.png"))[0]
            shutil.copy(f, f"{OUT}/img/human_genome.png")
            figs.append("<h3>Beside S-fg: the example on the human genome (human_genome)</h3>" + img("human_genome")
                        + "<p>The example times one run of for_each_kmer() and for_each_spaced_kmer() with a callback that adds up the k-mers (checksum); "
                          "S-fg is the genome sweep of the benchmark program, in barrier mode, best of 3 passes.</p>" + selector("human_genome"))

# M1 as a 2x2 page at 17 cm width (6.7 in), to judge sizes.
two = ('<div class="two">' + "".join(
    f'<div>{img(c)}</div>' for c in ("M1a", "M1b", "M1c", "M1d")) + "</div>")

# Tables
names = sorted(os.path.basename(f)[:-5] for f in glob.glob(f"{DATA}/*.html"))
first = [n for n in ("S-tp", "S-tp-vectors", "S-tm", "S-ge", "S-dr") if n in names]
rest = [n for n in names if n not in first and n != "numbers"]
tables = []
for n in first + rest:
    body = open(f"{DATA}/{n}.html").read()
    old = {"S-tp": "S-t", "S-tp-vectors": "S-t vectors", "S-ge": "S-e table"}.get(n)
    tables.append(f'<div class="table" id="t-{e(n)}"><p><b>{e(n)}</b>{" (old: " + old + ")" if old else ""}</p><div class="scroll">{body}</div>'
                  f'{selector("table " + n)}</div>')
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


INDIGO, BRICK = ["#c4c9fc", "#7b80d0", "#383780"], ["#feac9e", "#d55948", "#6f1a11"]
cur = pc.BENCHMARK_COLORS
ramp_rows = []
for tag, ramp, rolling in (("A: indigo (recommended)", INDIGO, "#A89F91"), ("B: brick", BRICK, "#9A9A9A")):
    ramp_rows.append(f"<h4>{tag}</h4>" + mini([(rolling, 20), ("#107D84", 40), (ramp[0], 46), (ramp[1], 52), (ramp[2], 58)])
                     + mini([("#23628f", 10), ("#5F5F5F", 58), ("#BB2F98", 34), (ramp[0], 40), (ramp[1], 46), (ramp[2], 54)])
                     + swatch([("SSE2 = Neon", ramp[0]), ("AVX2", ramp[1]), ("AVX-512", ramp[2]),
                               ("Rolling", rolling), ("Chunked scalar", "#107D84"), ("PEXT", "#5F5F5F"), ("Butterfly", "#BB2F98"), ("Naive", "#23628f")]))
pairs = [("1: rose / crimson (recommended)", "#E8A0A0", "#9B2335"), ("2: sand / brown", "#D9C5A0", "#7A5230"),
         ("3: yellow / charcoal", "#F2C14E", "#444444"), ("4: teal / plum", "#7FB7BE", "#8E5A9B"),
         ("5: gold / purple", "#C9A227", "#5B2A86")]
pair_rows = "".join(f"<h4>{n}</h4>" + mini([(a, 40), (b, 52), (a, 34), (b, 47)]) + swatch([("first", a), ("second", b)]) for n, a, b in pairs)
greens = swatch([("Rolling block shift SSE2 = Neon", "#BAE4B3"), ("AVX2", "#74C476"), ("AVX-512", "#31A354"), ("8x unrolled (scalar)", "#006D2C")])
bit = swatch([(n, cur[k]) for n, k in (("PEXT", "pext"), ("Bit loop", "bit_loop"), ("Byte lookup", "byte_lookup"), ("Butterfly", "butterfly"),
                                         ("Block shift", "block_shift"), ("2x", "block_shift_unrolled2"), ("4x", "block_shift_unrolled4"), ("8x", "block_shift_unrolled8"))])
swatches = ("<h4>CPU and bit-extraction colors: unchanged</h4>" + bit
            + "<h4>Instruction sets: one hue, light to dark; Neon = SSE2. Same for k-mers and spaced k-mers, scalars and vectors</h4>" + "".join(ramp_rows)
            + "<h4>Rolling block shift: greens</h4>" + greens
            + "<h4>The two-bar figures (S-sv, S-ce, S-pf): one shared pair</h4>" + pair_rows
            + "<p>Mock bars and lines, not real data. The ramps were checked with a color-blindness validator: "
              "A has a worst difference of 8.9 (colorblind vision) and 15.9 (normal), B 8.4 and 16.7.</p>" + selector("colors"))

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
import glob as _g
rows = []
for d in sorted(_g.glob("results/*/*/barrier/sys_info.txt")):
    cpu, comp = d.split("/")[-4], d.split("/")[-3]
    if cpu.startswith(("old", "github")):
        continue
    t = open(d).read()
    g = lambda pat: (re.search(pat, t) or [None, "n/a"])[1].strip()
    rows.append([cpu.replace("_", " "), comp.replace("_", " "), g(r"version +: (.*?)(?: \(|$|\n)"), g(r"L1d +: (.*)"), g(r"L2 +: (.*)"), g(r"L3 +: (.*)"),
                 g(r"source +: (.*)"), g(r"max +: (.*?)(?: \(|\n)"), g(r"before +: (.*?)(?: \(|\n)"), g(r"after +: (.*?)(?: \(|\n)")])
hw = ("<table><tr>" + "".join(f"<th>{h}</th>" for h in ("CPU", "Compiler folder", "Version", "L1d", "L2", "L3", "Source", "Max clock (OS)", "Clock before", "Clock after"))
      + "</tr>" + "".join("<tr>" + "".join(f"<td>{e(c)}</td>" for c in r) + "</tr>" for r in rows) + "</table>")

page = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>fisk figures v2</title><style>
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
.table {{ margin:26px 0; }}
.scroll {{ overflow-x:auto; }}
table {{ border-collapse:collapse; font-size:13px; }} th,td {{ border:1px solid var(--line); padding:3px 7px; }} td {{ text-align:right; }}
td:first-child,td:nth-child(2) {{ text-align:left; }}
.sw {{ display:inline-block; margin:6px 14px 6px 0; font-size:13px; vertical-align:top; }} .sw i {{ display:block; width:64px; height:36px; border-radius:4px; }}
#export {{ width:100%; height:200px; }} code {{ font-size:12px; }}
.box {{ background:var(--hl); padding:10px 16px; border-radius:8px; }}
</style></head><body><h1>fisk manuscript figures, v2</h1>
<div class="box"><p>Built from commit {COMMIT} (branch plot-rework) with the results including the Apple M5. All figures and tables are in the barrier mode
at the fixed point (k = 31, ACGT, LSB, mask set W22L31) where a figure does not say otherwise. Choices and notes are kept in this browser;
"Export" lists them as text to paste back.</p></div>
<div class="box"><b>Read first</b><ul>
<li><b>M5: the default k-mer algorithm is not the best one.</b> Chunked Neon (the default) is 1.9x slower than Chunked scalar in barrier mode (k = 8 to 29) and 1.7x in sum mode; in write mode it is 3-4% faster. Also, Rolling butterfly Neon (1.18 G/s) beats the default for spaced k-mers with one mask (1.05), but rolling loops are not production variants.</li>
<li><b>M5 sets the lower end of most quoted ratios:</b> naive 7.6-46.9x and 8.8-95.2x, DuoHash 2.1-18.3x and 2.4-30.6x (one-mask minimum from the noisy ISSH run), CLARK 10.2-35.3x. "More than an order of magnitude" over naive, and "at least 3.2" over DuoHash, as in the preprint, do not hold over all runs.</li>
</ul></div>
<nav><a href="#layout">M1 2x2</a> <a href="#main">Main</a> <a href="#k-mers">k-mers</a> <a href="#spaced">Spaced</a> <a href="#checked,">Checked etc.</a>
<a href="#bit">Bit extraction</a> <a href="#existing">Existing</a> <a href="#default">Default</a> <a href="#tables">Tables</a> <a href="#numbers">Numbers</a> <a href="#labels">Labels</a>
<a href="#colors">Colors</a> <a href="#methods">Methods</a> <a href="#other">Other plots</a> <button onclick="exportChoices()">Export</button></nav>
<h2 id="layout">M1 as a 2x2 at print width (17 cm)</h2><p>Shown at print size, to judge text and layout; the four figures are drawn as separate files.
Heights of M1a and M1b/M1c differ.</p><p>At half of the full width, the text of M1a-d is about half as large as it is at 17 cm, which it is sized for.</p>{two}{selector("M1 2x2 layout", choices=("ok", "change"))}
{"".join(figs)}
<h2 id="tables">Tables</h2><p>All from CSVs by plot/manuscript_numbers.py. In the S-td tables, bold is the largest of each CPU and compiler. S-tp, S-tp-vectors, S-tm, S-ge, S-dr, then S-td detail tables ({len(rest)}).</p>
{"".join(tables)}
<h2 id="numbers">Numbers that the text quotes</h2><div class="scroll">{numbers}</div>
<h2 id="labels">Labels</h2>{labels}
<h2 id="colors">Colors (swatches; nothing is applied yet)</h2>{swatches}
<h2 id="methods">Methods facts and hardware</h2><p>Input: 256 Ki random nucleotides (fixed seed 42, N probability 0.001; about 3% of the positions of k = 31 contain an N and emit no k-mer), the bit extraction and scaling suites make their own input. Inputs are 64-byte aligned; code is aligned with -falign-functions=64 -falign-loops=64. Each measurement: whole passes filling 10 ms, 1 ms warm-up, 5 repeats, the best is reported. Pinned to one core on Linux; one thread. "Throughput per position" counts n - k + 1 positions, including those with N. DuoHash: 3 runs, best of 3, 500,000 random reads of 150 bases. Compiler: LLVM Clang 21 and GCC 14/15 on Linux; Apple Clang 21 on the M5 (shown as "Clang"). M5: no maximum clock from the OS; the measured clock varies (3.8 to 4.6 GHz). Not used: the M1 Pro.</p><div class="scroll">{hw}</div><h2 id="other">Other plots ({n_extra} in {len(cards)} groups), not in the manuscript</h2><p>For the decision to keep or drop, by plot type: what it shows, the recommendation, and the plots behind it. Click a name to open a plot.</p>
{"".join(cards)}
<h2>Export</h2><textarea id="export"></textarea>
<script>
const KEY="fisk-v2-choices"; let saved={{}}; try{{saved=JSON.parse(localStorage.getItem(KEY)||"{{}}")}}catch(x){{}}
function save(){{try{{localStorage.setItem(KEY,JSON.stringify(saved))}}catch(x){{}}}}
document.querySelectorAll(".choice").forEach(d=>{{const n=d.dataset.name,s=saved[n]||{{}};
 d.querySelectorAll("input[type=radio]").forEach(r=>{{if(r.value===s.choice)r.checked=true;r.addEventListener("change",()=>{{saved[n]={{...saved[n],choice:r.value}};save()}})}});
 const t=d.querySelector(".note");t.value=s.note||"";t.addEventListener("input",()=>{{saved[n]={{...saved[n],note:t.value}};save()}});}});
function exportChoices(){{const L=[];document.querySelectorAll(".choice").forEach(d=>{{const s=saved[d.dataset.name];if(s&&(s.choice||s.note))L.push(d.dataset.name+": "+(s.choice||"-")+(s.note?" | "+s.note:""))}});
 const t=document.getElementById("export");t.value=L.join("\\n");t.scrollIntoView()}}
</script></body></html>"""
open(f"{OUT}/index.html", "w").write(page)
print(f"{OUT}/index.html: {len(page)} bytes, figures {page.count('<figure')}, tables {len(first) + len(rest)}, other plots {n_extra}, labels {len(label_rows)}")
