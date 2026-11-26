#!/usr/bin/env python3
"""Build the review page of all plots: figures/Summaries/ (the overviews, four CPUs) and the plots of
one run (figures/<CPU>/<Compiler>/<mode>/), grouped by topic in the order of SECTIONS, each with its
script and one line on what it shows, and a selector (main / supp / off) per plot whose choices are
kept in the browser and exported as text.

Usage (repo root): python plot/review/make_review.py <run folder below figures/> [<out html>],
e.g. figures/AMD_EPYC_9655/Clang_21/barrier
"""

import html
import os
import re
import sys

RUN = sys.argv[1] if len(sys.argv) > 1 else "figures/AMD_EPYC_9655/Clang_21/barrier"
OUT = sys.argv[2] if len(sys.argv) > 2 else "figures/Review/index.html"
SUMMARIES = "figures/Summaries"

SECTIONS = [
    ("bit", "1. Bit extraction"),
    ("pack", "2. Sequence packing"),
    ("char", "3. Char encoder"),
    ("kascii", "4. k-mers from ASCII"),
    ("kpacked", "5. k-mers from packed sequences"),
    ("spaced", "6. Spaced k-mers, single and multiple masks"),
    ("spans", "7. Spans up to 128"),
    ("cvu", "8. Checked vs. unchecked"),
    ("ext", "9. Existing methods"),
    ("foreach", "10. for_each: scaling, genome sweep, example"),
]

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


# Order within a section: by suite (ASCII before packed, unchecked/checked, single before multi),
# then by detail (main, supp, full).
def order_key(name):
    detail = 0 if "_main" in name else 1 if "_supp" in name else 2
    return (name.replace("_main", "").replace("_supp", "").replace("_full", ""), detail)


def collect(folder, scope):
    items = []
    if not os.path.isdir(folder):
        return items
    for f in sorted(os.listdir(folder)):
        if f.endswith(".png"):
            items.append((scope, os.path.join(folder, f)))
    return items


items = collect(SUMMARIES, "Overview, four CPUs") + collect(RUN, "One run: " + RUN.removeprefix(
    "figures/"))
by_section = {key: [] for key, _ in SECTIONS}
for scope, path in items:
    name = os.path.basename(path)
    section, script, desc = classify(name)
    by_section[section].append((scope, path, name, script, desc))

# A "full" version is redundant where the same plot also has a curated one (main or supp).
def base(name):
    return re.sub(r"_(main|supp|full)(?=_)", "", name)
curated = {base(os.path.basename(p)) for _, p in items
           if re.search(r"_(main|supp)_", os.path.basename(p))}

out_dir = os.path.dirname(os.path.abspath(OUT))
parts = []
toc = []
count = 0
for key, title in SECTIONS:
    entries = by_section[key]
    if not entries:
        continue
    # Overviews first, then the plots of the run.
    entries.sort(key=lambda e: (not e[0].startswith("Overview"), order_key(e[2])))
    toc.append(f'<a href="#{key}">{html.escape(title)} ({len(entries)})</a>')
    parts.append(f'<h2 id="{key}">{html.escape(title)}</h2>')
    scope_now = None
    for scope, path, name, script, desc in entries:
        if scope != scope_now:
            parts.append(f"<h3>{html.escape(scope)}</h3>")
            scope_now = scope
        count += 1
        rel = os.path.relpath(os.path.abspath(path), out_dir)
        pid = html.escape(name)
        detail = "full" if "_full_" in name and base(name) in curated else "-"
        overview = "overview" if scope.startswith("Overview") else "run"
        # The plot type: its kind of view (the rule that matched), in overviews or in one run.
        ptype = html.escape(f"{overview}: {desc}")
        parts.append(f'''<figure id="p{count}" data-name="{pid}" data-detail="{detail}" data-scope="{overview}" data-type="{ptype}">
<figcaption><b>{count}. {pid}</b><br><span class="meta">{html.escape(script)}</span> &mdash;
{html.escape(desc)}<br>
<label><input type="radio" name="s{count}" value="main"> main</label>
<label><input type="radio" name="s{count}" value="supp"> supp</label>
<label><input type="radio" name="s{count}" value="off"> off</label>
<input class="note" type="text" placeholder="note" size="60"></figcaption>
<a href="{html.escape(rel)}" target="_blank"><img loading="lazy" src="{html.escape(rel)}"></a>
</figure>''')

page = f'''<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Plot review</title>
<style>
:root {{ --bg:#fff; --fg:#111; --meta:#666; --line:#ddd; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#1b1b1b; --fg:#eee; --meta:#aaa; --line:#444; }} }}
body {{ background:var(--bg); color:var(--fg); font:15px/1.4 system-ui,sans-serif; margin:0 16px 80px; }}
nav {{ position:sticky; top:0; background:var(--bg); padding:8px 0; border-bottom:1px solid var(--line);
       display:flex; flex-wrap:wrap; gap:6px 14px; z-index:1; }}
figure {{ margin:18px 0; padding-bottom:14px; border-bottom:1px solid var(--line); }}
img {{ max-width:100%; background:#fff; }}
.meta {{ color:var(--meta); font-size:13px; }}
#export {{ width:100%; height:200px; }}
</style></head><body>
<h1>Plot review ({count} plots)</h1>
<p>Barrier mode, throughput, PNG. Overviews: EPYC 9655, Ryzen 4750U, Xeon 8568Y, Apple M5 (DuoHash: Apple M1 Pro, which has its run). One run:
{html.escape(RUN.removeprefix("figures/"))}. Click a plot for full size. Choices and notes are kept in
this browser; "Export" lists them as text to paste back.</p>
<nav>{" ".join(toc)} <button onclick="exportChoices()">Export</button></nav>
<p>Show: <label><input type="checkbox" id="f-run" checked onchange="applyFilters()"> plots of the
one run</label> <label><input type="checkbox" id="f-full" checked onchange="applyFilters()"> "full"
versions (all variants) of plots that also have a curated main or supp version</label>
<label><input type="checkbox" id="f-type" onchange="applyFilters()"> only the first plot of each
plot type (for a first pass: decide per type, note "type" in the note field)</label>
<span id="shown"></span></p>
{"".join(parts)}
<h2>Export</h2><textarea id="export"></textarea>
<script>
const KEY = "plot-review-choices";
let saved = {{}};
try {{ saved = JSON.parse(localStorage.getItem(KEY) || "{{}}"); }} catch (e) {{}}
function save() {{ try {{ localStorage.setItem(KEY, JSON.stringify(saved)); }} catch (e) {{}} }}
document.querySelectorAll("figure").forEach(f => {{
  const name = f.dataset.name, s = saved[name] || {{}};
  f.querySelectorAll("input[type=radio]").forEach(r => {{
    if (r.value === s.choice) r.checked = true;
    r.addEventListener("change", () => {{ saved[name] = {{...saved[name], choice: r.value}}; save(); }});
  }});
  const note = f.querySelector(".note");
  note.value = s.note || "";
  note.addEventListener("input", () => {{ saved[name] = {{...saved[name], note: note.value}}; save(); }});
}});
function applyFilters() {{
  const run = document.getElementById("f-run").checked, full = document.getElementById("f-full").checked;
  const firstOfType = document.getElementById("f-type").checked, seen = new Set();
  let n = 0;
  document.querySelectorAll("figure").forEach(f => {{
    let show = (run || f.dataset.scope !== "run") && (full || f.dataset.detail !== "full");
    if (show && firstOfType) {{ show = !seen.has(f.dataset.type); seen.add(f.dataset.type); }}
    f.style.display = show ? "" : "none"; if (show) n++;
  }});
  document.getElementById("shown").textContent = `(${{n}} shown)`;
}}
applyFilters();
function exportChoices() {{
  const lines = [];
  document.querySelectorAll("figure").forEach(f => {{
    const s = saved[f.dataset.name];
    if (s && (s.choice || s.note)) lines.push(`${{f.dataset.name}}: ${{s.choice || "-"}}${{s.note ? " | " + s.note : ""}}`);
  }});
  const t = document.getElementById("export");
  t.value = lines.join("\\n"); t.scrollIntoView();
}}
</script></body></html>'''
os.makedirs(out_dir, exist_ok=True)
with open(OUT, "w") as f:
    f.write(page)
print(f"Wrote {OUT} with {count} plots")
