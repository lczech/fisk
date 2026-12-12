# Plots

The scripts that make the plots of the benchmark results, from the CSV files in `results/`, as written by [scripts/run_benchmarks.sh](../scripts/run_benchmarks.sh). The plots go to `figures/`, which is not in git, only the results; run the scripts to make them.

The scripts to call are at the top level of `plot/`. They source the shell helpers in `plot/helpers/`, of which `runs.sh` holds the CPUs to show, and call the Python scripts in `plot/figures/`, which make the plots and also write the tables and numbers.

`plot/review/make_review.py` builds an HTML page of the manuscript figures from `figures/Manuscript/`, with their draft captions, the numbers that the captions quote, and the tables, into `figures/Review/`. Its earlier versions in the git history are kept as the record of the review of the figures; only the current one runs with the current plot scripts.

## Requirements

Python with the packages of `conda-env.yaml`, available as `python`, for instance in its conda environment:

```
conda env create -f plot/conda-env.yaml
conda activate fisk-plot
```

## Usage

```
./plot/plot_all.sh [--summaries]
```

empties `figures/` and makes the plots, in these steps, which can also be run on their own (they only add and overwrite plots):

 - `plot_run.sh [<run folder>]`: the plots of one benchmark run, such as `results/Intel_Core_7_240H/GCC_15/sum/`, into the same folder below `figures/`, such as `figures/Intel_Core_7_240H/GCC_15/sum/`. Without a folder, those of every run in `results/`.
 - `plot_summaries.sh <sum|barrier|write>`, with `--summaries` only, for each sink mode: the plots across CPUs and compilers, of one sink mode, into `figures/Summaries/`. The CPUs to show are in the `CPUS` list of `helpers/runs.sh`, each with the newest version of each of its compilers. The results of DuoHash do not depend on the mode, and are plotted with `barrier` only, the main mode.
 - `plot_manuscript.sh`: the figures of the manuscript and its supplement, across CPUs, from the results with `barrier`, into `figures/Manuscript/`, such as `M-fe.png`; the PDFs of the figures are in the flat folder `pdf/` in there, to include in the manuscript. Each figure lists its variants (`--variants`); at its end, the script names the variants that are missing in some runs. The tables of the manuscript and the numbers that its text quotes are written there as well, by `manuscript_numbers.py`, as CSV, Markdown, and HTML, and the tables also as LaTeX. The folder `tables/` in there has only the CSVs of the tables, with a README that describes them; the copy in `results/tables/` is made from it.
 - `collect.sh --all`: copies of the plots of all runs, grouped by plot, into `figures/Collect/<plot>/<CPU>_<Compiler>.png`, so that one plot can be compared across them.

The plots are named `<plot>_<sink>_<unit>_<scale>`, such as `kmer_extract_ascii_checked_supp_sum_ops_log.png`: the sink mode of the results, and the unit (`ops` for throughput, `ns` for time per operation) and scale (`log` or `linear`) of the y-axis; the combinations to make are in the `COMBOS` lists of the scripts, throughput on a log scale by default. The formats are PNG and PDF; `PLOT_FORMATS=png` makes only PNG. Many plots come in several levels of detail, `main`, `supp`, and `full`, which are part of `<plot>`.
