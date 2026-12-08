#!/usr/bin/env python3
"""Build the review page (by default figures/Review/index.html) from figures/Manuscript of the
repo, as plot/plot_manuscript.sh writes it: manuscript figures with draft captions and their LaTeX source, the origin of
the quoted numbers, tables, numbers, labels, colors. The plot code must be committed (clean plot/), and the outputs newer
than its commit. Every measured number in the text comes from numbers.csv: [n:id] is the text of a number,
[n:id@<run label>] the value of one run, [n:id.x86] the range over the x86 runs; an unknown id or run stops the build.

Usage (repo root): python plot/review/make_review.py [--results <folder>] [--out <folder>]
"""
import argparse
import glob
import html
import os
import re
import pandas as pd
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures"))
from content import GROUPS, TITLES, COLUMN_FIGURES, READ_FIRST, METHODS, EXTRA
import plot_common as pc
import manuscript_numbers as mn

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
parser = argparse.ArgumentParser(description="Build the review page of the manuscript figures.")
parser.add_argument("--results", default="results", help="results folder, relative to the repo root (default: results)")
parser.add_argument("--out", default="figures/Review", help="output folder, relative to the repo root (default: figures/Review)")
args = parser.parse_args()
FIG = f"{REPO}/figures"
DATA = f"{FIG}/Manuscript"
RESULTS = os.path.join(REPO, args.results)


def git(*args):
    return subprocess.run(["git", "-C", REPO, *args], check=True, capture_output=True, text=True).stdout.strip()


if git("status", "--porcelain", "--", "plot"):
    raise SystemExit("plot/ has uncommitted changes: commit, rerun plot/plot_manuscript.sh, then build")
COMMIT = git("rev-parse", "--short", "HEAD")
if os.path.getmtime(f"{DATA}/numbers.csv") < int(git("log", "-1", "--format=%ct", "--", "plot")):
    raise SystemExit("figures/Manuscript is older than the last commit of plot/: rerun plot/plot_manuscript.sh")
OUT = os.path.join(REPO, args.out)
e = html.escape
os.makedirs(f"{OUT}/img", exist_ok=True)
os.makedirs(f"{OUT}/pdf", exist_ok=True)
for f in glob.glob(f"{FIG}/Manuscript/*.png"):
    shutil.copy(f, f"{OUT}/img/")
for f in glob.glob(f"{FIG}/Manuscript/pdf/*.pdf"):
    shutil.copy(f, f"{OUT}/pdf/")


def selector(code, main="main", choices=("main", "supp", "off")):
    radios = "".join(
        f'<label><input type="radio" name="{e(code)}" value="{c}"> {c}</label> ' for c in choices)
    return (f'<div class="choice" data-name="{e(code)}">{radios}'
            f'<input class="note" type="text" placeholder="note" size="70"></div>')


def img(name):
    return (f'<a href="img/{e(name)}.png" target="_blank"><img loading="lazy" '
            f'src="img/{e(name)}.png" alt="{e(name)}"></a>')


NUM = pd.read_csv(f"{DATA}/numbers.csv")
NUMS = {r.id: r for _, r in NUM.iterrows()}


def run_values(r, x86=False):
    """The values of the number row r, by their key (run label, with a detail), as numbers.csv has
    them; with `x86`, of the x86 runs only."""
    if pd.isna(r["values"]) or not str(r["values"]):
        return {}
    values = dict(v.rsplit("=", 1) for v in str(r["values"]).split("; "))
    return {k: float(v) for k, v in values.items() if not x86 or mn.is_x86(mn.run_of(k))}


def value_text(r, value):
    """One value of the number row r, as the numbers script writes it."""
    return mn.Number(r.id, "", "", r.kind, "", {}, []).value_text(value)


def pdf_link(name):
    """The link to the PDF of a figure, if there is one."""
    return f' <a href="pdf/{e(name)}.pdf" target="_blank">PDF</a>' if os.path.exists(f"{OUT}/pdf/{name}.pdf") else ""


def fill(text):
    """The text with its number placeholders filled from numbers.csv, see the docstring: [n:id],
    [n:id@<run>], and [n:id.<x86>.<high|low|run>], each part optional."""
    def one(m):
        key, run, parts = m.group(1), m.group(2), (m.group(3) or "").split(".")[1:]
        if key not in NUMS:
            raise SystemExit(f"unknown number {key!r} in: {text[:80]}")
        r = NUMS[key]
        x86 = "x86" in parts
        values = run_values(r, x86)
        if run:
            found = [v for k, v in values.items() if mn.run_of(k) == run]
            if len(found) != 1:
                raise SystemExit(f"[n:{key}@{run}]: {len(found)} values, runs: {sorted(set(map(mn.run_of, values)))}")
            return value_text(r, found[0])
        if "high" in parts or "low" in parts or "run" in parts:
            pick = max if "low" not in parts else min
            k = pick(values, key=values.get)
            return mn.run_of(k) if "run" in parts else value_text(r, values[k])
        return r.x86_text if x86 else r.text
    out = re.sub(r"\[n:([a-z0-9_]+)(?:@([^\]]+?))?((?:\.(?:x86|high|low|run))*)\]", one, text)
    if "[n:" in out or "[numbers" in out:
        raise SystemExit(f"unfilled number in: {out[:120]}")
    return out


def tex(text):
    """A caption in LaTeX: special characters escaped, k-mers and k in italics."""
    for a, b in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("&", r"\&"), ("%", r"\%"), ("#", r"\#"),
                 ("~", r"\textasciitilde{}")):
        text = text.replace(a, b)
    text = re.sub(r"\bk-mer", r"\\textit{k}-mer", text)
    text = re.sub(r"\bk = (\d+)", r"$k = \1$", text)
    text = re.sub(r"\bk <= (\d+)", r"$k \\le \1$", text)
    return text.replace("×", r"$\times$").replace(" x ", r" $\times$ ")


def latex(name, caption):
    """The LaTeX source of a figure, for the collapsed box under it."""
    star = "" if name in COLUMN_FIGURES else "*"
    width = r"\linewidth"
    body = (f"\\begin{{figure{star}}}[!htb]\n    \\centering\n    \\includegraphics[width={width}]{{pdf/{name}.pdf}}\n"
            f"    \\caption{{\n        \\textbf{{{tex(TITLES[name])}.}}\n        {tex(caption)}\n    }}\n"
            f"    \\label{{fig:{name}}}\n\\end{{figure{star}}}\n")
    return f'<details class="latex"><summary>LaTeX</summary><pre>{e(body)}</pre></details>'


def ranges(texts):
    """The numbers that the `texts` of a figure quote, with their range and the run of each end, in
    a collapsed box."""
    rows = []
    quoted = set(re.findall(r"\[n:([a-z0-9_]+)", " ".join(texts)))
    for _, r in NUM.iterrows():
        if r.id in quoted:
            if pd.isna(r.low_run):  # No values, or a list of values with their runs.
                rows.append(f"<li>{e(r.group)}: {e(r.what)}: <b>{e(str(r.text))}</b></li>")
                continue
            x86 = "" if (r.low_run, r.high_run) == (r.x86_low_run, r.x86_high_run) else f" (x86: {r.x86_text}, lowest {r.x86_low_run}, highest {r.x86_high_run})"
            rows.append(f"<li>{e(r.group)}: {e(r.what)}: <b>{e(r.text)}</b>, lowest {e(r.low_run)}, highest {e(r.high_run)}{e(x86)}"
                        + (" Per run: " + e(", ".join(v.replace("=", " ") for v in per_run(r))) if r.id == "clark" else "") + "</li>")
    return ('<details class="ranges"><summary><b>Origin of the quoted numbers</b> (' + str(len(rows)) + ')</summary><ul>'
            + "".join(rows) + "</ul></details>") if rows else ""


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
            caption = fill(caption)
            cm = ' class="col"' if f in COLUMN_FIGURES else ""
            pdf = pdf_link(f)
            figs.append(f'<p class="meta"><b>{e(f)}</b>{pdf}</p>' + f"<div{cm}>" + img(f) + "</div>")
            figs.append(f"<p><b>Caption (draft).</b> <b>{e(TITLES[f])}.</b> {e(caption)}</p>" + latex(f, caption))
        figs.append("<figcaption>")
        if notes:
            figs.append("<b>For the caption or the text:</b><ul>" + "".join(f"<li>{e(fill(n))}</li>" for n in notes) + "</ul>")
        figs.append(ranges([c for _, c in files] + notes + decide))
        if decide:
            figs.append('<div class="decide"><b>To decide:</b><ul>' + "".join(
                f"<li>{e(fill(d))}</li>" for d in decide) + "</ul></div>")
        figs.append(selector(code) + "</figcaption></figure>")
        for after, name, title, text in EXTRA:
            if after == code:
                figs.append(f"<h3>{e(title)} ({e(name)}){pdf_link(name)}</h3>" + img(name) + f"<p>{e(fill(text))}</p>" + selector(name))

# Tables
read_first = "".join(f"<li><b>{e(t)}</b> {e(fill(x))}</li>" for t, x in READ_FIRST)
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
root = RESULTS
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

# Methods facts and hardware
cpus, compilers, clocks = {}, {}, {}
for d in sorted(glob.glob(f"{RESULTS}/*/*/barrier/sys_info.txt")):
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

# The figure codes in page order, for the second row of the sticky header.
codes = " ".join(f'<a href="#{e(entry[0])}">{e(entry[0])}</a>' for _, entries in GROUPS for entry in entries)

page = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>fisk figures v8</title><style>
:root {{ --bg:#fff; --fg:#111; --meta:#666; --line:#ddd; --hi:#fff6d6; --hl:#e8eefc; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#1b1b1b; --fg:#eee; --meta:#aaa; --line:#444; --hi:#3a3412; --hl:#243046; }} }}
body {{ background:var(--bg); color:var(--fg); font:15px/1.45 system-ui,sans-serif; max-width:1500px; margin:0 auto; padding:0 16px 80px; }}
nav {{ position:sticky; top:0; background:var(--bg); padding:8px 0; border-bottom:1px solid var(--line); display:flex; flex-wrap:wrap; gap:6px 14px; z-index:2; }}
nav .codes {{ flex-basis:100%; display:flex; flex-wrap:wrap; gap:2px 10px; font-size:13px; }}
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
.latex pre {{ white-space:pre-wrap; font-size:12px; background:var(--hl); padding:8px; }}
</style></head><body><h1>fisk manuscript figures, v8</h1>
<div class="box"><p>Built from figures/Manuscript as plot/plot_manuscript.sh writes it at commit {COMMIT} (master), on results/: the new x86 run, the Apple runs from before (Apple M5 in the figures, M1 Pro in the tables). Sizes in cm. All figures and tables are in the barrier mode
at the fixed point (k = 31, ACGT, LSB, mask set W22L31) where a figure does not say otherwise. Every number in the text below comes from plot/manuscript_numbers.py (table <a href="#numbers">Numbers</a>). Under each figure: its PDF and, collapsed, the LaTeX source with the caption. Choices and notes are kept in this browser;
"Export" lists them as text to paste back.</p></div>
<div class="box"><b>Read first</b><ul>{read_first}</ul></div>
<nav><a href="#main">Main</a> <a href="#k-mers">k-mers</a> <a href="#spaced">Spaced</a> <a href="#default">Default</a> <a href="#checked,">Checked etc.</a>
<a href="#bit">Bit extraction</a> <a href="#existing">Existing</a> <a href="#tables">Tables</a> <a href="#numbers">Numbers</a> <a href="#labels">Labels</a>
<a href="#colors">Colors</a> <a href="#methods">Methods</a> <button onclick="exportChoices()">Export</button><span class="codes">{codes}</span></nav>
{"".join(figs)}
<h2 id="tables">Tables</h2><p>All from CSVs by plot/manuscript_numbers.py: S-dr (the speedups over DuoHash), and the others collapsed below.</p>
{"".join(tables)}
{hidden_html}
<details><summary>The README of results/tables/ (draft)</summary><pre style="white-space:pre-wrap">{e(readme)}</pre></details>
<h2 id="numbers">Numbers that the text quotes</h2><div class="scroll">{numbers}</div>
<h2 id="labels">Labels</h2>{labels}
<h2 id="colors">Colors</h2>{swatches}
<h2 id="methods">Methods facts and hardware</h2><p>{e(fill(METHODS))}</p><div class="scroll">{hw}</div>
<h2>Export</h2><textarea id="export"></textarea>
<script>
// Jumps to an anchor stop below the sticky header, whose height depends on the window width.
function navPadding() {{ document.documentElement.style.scrollPaddingTop = (document.querySelector('nav').offsetHeight + 8) + 'px'; }}
window.addEventListener('resize', navPadding); navPadding();
const KEY="fisk-v8-choices"; let saved={{}}; try{{saved=JSON.parse(localStorage.getItem(KEY)||"{{}}")}}catch(x){{}}
function save(){{try{{localStorage.setItem(KEY,JSON.stringify(saved))}}catch(x){{}}}}
document.querySelectorAll(".choice").forEach(d=>{{const n=d.dataset.name,s=saved[n]||{{}};
 d.querySelectorAll("input[type=radio]").forEach(r=>{{if(r.value===s.choice)r.checked=true;r.addEventListener("change",()=>{{saved[n]={{...saved[n],choice:r.value}};save()}})}});
 const t=d.querySelector(".note");t.value=s.note||"";t.addEventListener("input",()=>{{saved[n]={{...saved[n],note:t.value}};save()}});}});
function exportChoices(){{const L=[];document.querySelectorAll(".choice").forEach(d=>{{const s=saved[d.dataset.name];if(s&&(s.choice||s.note))L.push(d.dataset.name+": "+(s.choice||"-")+(s.note?" | "+s.note:""))}});
 const t=document.getElementById("export");t.value=L.join("\\n");t.scrollIntoView()}}
</script></body></html>"""
open(f"{OUT}/index.html", "w").write(page)
print(f"{OUT}/index.html: {len(page)} bytes, figures {page.count('<figure')}, tables {len(first) + len(rest)}, labels {len(label_rows)}")
