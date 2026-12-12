#!/usr/bin/env bash
set -euo pipefail

# Make all plots of the results:
#  - the plots of each benchmark run results/<CPU>/<Compiler>/<sink>/, in the same folder below
#    figures/ (plot_run.sh),
#  - with --summaries only, the plots across CPUs and compilers, for each sink mode, in
#    figures/Summaries/ (plot_summaries.sh; the list of CPUs to show is in runs.sh),
#  - the figures of the manuscript, in figures/Manuscript/ (plot_manuscript.sh),
#  - copies of the plots of the runs, grouped by plot, in figures/Collect/ (collect.sh).

if [[ $# -gt 1 ]] || [[ $# -eq 1 && "$1" != "--summaries" ]]; then
  echo "Usage: $0 [--summaries]" >&2
  exit 1
fi
SUMMARIES=false
[[ $# -eq 1 ]] && SUMMARIES=true

# Change to top level of git repo.
# This ensures that the script can be called from any directory.
cd "$(git rev-parse --show-toplevel)"
source plot/helpers/log.sh

[[ -d results ]] || { warn "No results found in results/"; exit 0; }

# Start from an empty figures/, so that no plot of an earlier run is left that this one does not
# make anymore. The scripts on their own only add and overwrite plots.
rm -rf -- figures

./plot/plot_run.sh
if "$SUMMARIES"; then
  for sink in sum barrier write; do
    echo
    echo "Plotting the summaries of ${sink}"
    ./plot/plot_summaries.sh "$sink"
  done
fi
echo
echo "Plotting the figures of the manuscript"
./plot/plot_manuscript.sh
echo
./plot/collect.sh --all
