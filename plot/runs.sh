# The runs of the plots across CPUs and compilers, for plot_summaries.sh and plot_manuscript.sh,
# which source this after log.sh, with the sink mode in SINK.

# ------------------------------------------------------------
# Define explicit directories.
# Leave empty to auto-scan.
# ------------------------------------------------------------

# Select which CPUs we want in the plots, as their folders results/<CPU>/, see
# scripts/run_benchmarks.sh. The newest version of each compiler in there is shown, see RUNS below,
# and the results of the sink mode are in its folder in that. CPUs without results yet are left out,
# with a warning.
ROOT="results"
CPUS=(
  # "AMD_EPYC_9684X"
  "AMD_EPYC_9655"
  "AMD_Ryzen_7_Pro_4750U"
  "Intel_Xeon_Platinum_8568Y"
  # "Intel_Core_7_240H"
  # "Apple_M1_Pro"
  "Apple_M5"
)

# The folder of the results in each of the RUNS. Empty for those that do not depend on the sink.
RUN_SUBDIR="$SINK"

# The CPU and compiler folders of the CPUS, as <CPU>/<Compiler>; without CPUS, of every CPU folder
# with results. Of each CPU, the compiler folders as scripts/run_benchmarks.sh names them, such as
# GCC_15, and of each compiler the newest version only, with a note; other folders, such as
# DuoHash in a compiler folder or a backup next to it, are not runs. A folder of the sink mode
# needs its sys_info.txt. The families are in the order of COMPILER_ORDER in plot_common.py, so
# that the tables list their rows in plot order.
COMPILER_FAMILIES=( Clang GCC Apple_Clang )
RUNS=()
select_runs() {
  local cpu="$1" family dir name version newest found=false
  for dir in "${ROOT}/${cpu}"/*/; do
    [[ -d "$dir" ]] || continue
    name="$(basename "$dir")"
    [[ "$name" =~ ^(GCC|Clang|Apple_Clang)_[0-9]+$ ]] \
      || note "${cpu}/${name} is not a compiler folder, leaving it out"
  done
  for family in "${COMPILER_FAMILIES[@]}"; do
    newest=""
    for dir in "${ROOT}/${cpu}/${family}"_*/; do
      [[ -d "$dir" ]] || continue
      name="$(basename "$dir")"
      [[ "$name" =~ ^${family}_([0-9]+)$ ]] || continue
      version="${BASH_REMATCH[1]}"
      if [[ -z "$newest" ]] || ((version > ${newest##*_})); then
        [[ -n "$newest" ]] && note "${cpu}: using ${name}, leaving out ${newest}"
        newest="$name"
      else
        note "${cpu}: using ${newest}, leaving out ${name}"
      fi
    done
    [[ -n "$newest" ]] || continue
    dir="${ROOT}/${cpu}/${newest}/${SINK}"
    if [[ -d "$dir" && ! -f "${dir}/sys_info.txt" ]]; then
      error "${dir} has no sys_info.txt"
      exit 1
    fi
    RUNS+=( "${cpu}/${newest}" )
    found=true
  done
  "$found" || warn "No results for ${cpu} yet, leaving it out of the plots"
}
if ((${#CPUS[@]} == 0)); then
  for dir in "${ROOT}"/*/; do
    [[ -d "$dir" ]] || continue
    name="$(basename "$dir")"
    [[ "$name" == old_* || "$name" == github_* || "$name" == _archive ]] || CPUS+=( "$name" )
  done
fi
for cpu in ${CPUS[@]+"${CPUS[@]}"}; do
  select_runs "$cpu"
done
if ((${#RUNS[@]} == 0)); then
  error "No benchmark directories found."
  exit 1
fi

# Build the arguments --file A --file B for the given CSV names, one or more, which are searched
# in the directories given above, in their RUN_SUBDIR. A missing file stops the script: each run
# of the RUNS has all tables. Without any run, it returns 1, and the caller skips the plots of
# those CSVs.
build_file_args() {
  args=()
  local csv_name
  for run in "${RUNS[@]}"; do
    for csv_name in "$@"; do
      local f="${ROOT}/${run}${RUN_SUBDIR:+/${RUN_SUBDIR}}/${csv_name}"
      if [[ -f "$f" ]]; then
        args+=( --file "$f" )
      else
        error "${csv_name} missing for ${run}"
        exit 1
      fi
    done
  done
  ((${#args[@]} > 0)) || return 1
}

# ------------------------------------------------------------
# Formats
# ------------------------------------------------------------

# Which output formats do we want to produce?
# For now, just png, which svg optional if needed to refine figures later.
FORMATS=( ${PLOT_FORMATS:-png svg} )

# inkscape converts the SVGs to PDF. Without it, there are only the PNG and SVG plots.
HAVE_INKSCAPE=true
if ! command -v inkscape > /dev/null 2>&1; then
  warn "inkscape not found, skipping the PDFs"
  HAVE_INKSCAPE=false
fi

# Convert one SVG to PDF, next to it, if inkscape and the SVG are there.
svg_to_pdf() {
  "$HAVE_INKSCAPE" && [[ -f "$1" ]] || return 0
  inkscape "$1" --export-filename="${1%.svg}.pdf"
}
