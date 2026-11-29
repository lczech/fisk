#!/usr/bin/env bash
set -euo pipefail

# Make the plots across CPUs and compilers, for the results of one sink mode, into
# figures/Summaries/, with the sink in their names, e.g.
# kmer_extract_ascii_checked_per_cpu_supp_sum_ops_log.png, as PNG, SVG and PDF (the formats are in
# PLOT_FORMATS, if set, such as "png"). plot_all.sh runs this for each sink mode.

# Change to top level of git repo.
# This ensures that the script can be called from any directory.
cd `git rev-parse --show-toplevel`
source plot/log.sh

# Silence some warnings
export QT_QPA_PLATFORM=xcb

if [[ $# -ne 1 ]] || [[ ! "$1" =~ ^(sum|barrier|write)$ ]]; then
  echo "Usage: $0 <sum|barrier|write>" >&2
  exit 1
fi
SINK="$1"

# ------------------------------------------------------------
# Define explicit directories.
# Leave empty to auto-scan.
# ------------------------------------------------------------

# Select which CPUs we want in the summary plots, as their folders results/<CPU>/, see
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

OUT="figures/Summaries"
mkdir -p "$OUT"

# ------------------------------------------------------------
# Which --unit/--scale combinations to produce.
# Each entry is "unit:scale" -- comment lines out to skip a combination.
# Every plotting script suffixes its own --out filename with "_<unit>_<scale>"
# unconditionally, so different combos never clobber each other's output.
# ------------------------------------------------------------

COMBOS=(
  "ops:linear"    # throughput, the unit and scale of all plots
  # "ops:log"
  # "ns:linear"   # time per operation, as in the preprint
  # "ns:log"
)

# ------------------------------------------------------------
# Helper functions
# ------------------------------------------------------------

# Every plot invocation is independent (own CSV, own --out path, no shared
# state), so we run them concurrently, capped at MAX_JOBS, instead of one at
# a time. run_job backgrounds a call; every block below that produces files
# some later step depends on (an inkscape SVG->PDF conversion, or the next
# section's own plots) is followed by a bare "wait" so those files are
# guaranteed to exist before anything reads them.
# nproc is GNU-only (missing on macOS); getconf covers macOS/BSD.
MAX_JOBS="${MAX_JOBS:-$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)}"

# Block until a job slot frees up. "wait -n" needs bash >= 4.3; the stock
# macOS bash (3.2) lacks it, so there we drain the whole batch instead.
wait_any() {
  if (( BASH_VERSINFO[0] > 4 || (BASH_VERSINFO[0] == 4 && BASH_VERSINFO[1] >= 3) )); then
    wait -n
  else
    wait
  fi
}

run_job() {
  while (( $(jobs -rp | wc -l) >= MAX_JOBS )); do
    wait_any
  done
  "$@" &
}

# Build the arguments --file A --file B for the given CSV names, one or more, which are searched
# in the directories given above, in their RUN_SUBDIR. Missing files are skipped so a benchmark
# collected on only some CPUs can still be plotted. Without any file, it returns 1, and the caller
# skips the plots of those CSVs.
build_file_args() {
  args=()
  local csv_name
  for run in "${RUNS[@]}"; do
    for csv_name in "$@"; do
      local f="${ROOT}/${run}${RUN_SUBDIR:+/${RUN_SUBDIR}}/${csv_name}"
      if [[ -f "$f" ]]; then
        args+=( --file "$f" )
      else
        warn "${csv_name} missing for ${run}, leaving it out of its plots"
      fi
    done
  done
  if ((${#args[@]} == 0)); then
    warn "$* missing for all CPUs, skipping its plots"
    return 1
  fi
}

# ------------------------------------------------------------
# Combined call (all CPUs together)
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

# Convert the SVGs of the given plots (paths without the "_<sink>_<unit>_<scale>.svg" that the
# plotting scripts append) to PDF, for each unit/scale combination; the ones not produced are
# skipped.
svgs_to_pdf() {
  local name combo svg
  for name in "$@"; do
    for combo in "${COMBOS[@]}"; do
      svg="${name}_${SINK}_${combo%%:*}_${combo##*:}.svg"
      if [[ -f "$svg" ]]; then
        svg_to_pdf "$svg"
      fi
    done
  done
}

# Run one plot in each of the given modes (comma-separated, see PLOT_MODES in plot_common.py), as
# <out>_<mode>.<ext>, for each format and unit/scale combination, with --mode, --unit, --scale,
# --sink and --out appended to the given command. Waits for all of them, and converts their SVGs to
# PDF.
plot_modes() {
  local modes="$1" out="$2"; shift 2
  local mode ext combo
  for mode in ${modes//,/ }; do
    for ext in "${FORMATS[@]}"; do
      for combo in "${COMBOS[@]}"; do
        run_job "$@" --mode "$mode" --unit "${combo%%:*}" --scale "${combo##*:}" \
          --sink "$SINK" --out "${out}_${mode}.${ext}"
      done
    done
  done
  wait # every plot is on disk before converting svg -> pdf below
  for mode in ${modes//,/ }; do
    svgs_to_pdf "${out}_${mode}"
  done
}

# Benchmarks for which we want the summary plot across CPUs, as "<name> <modes> <csv>...": the
# plot is named <name>, in each of its modes, and shows the rows of all of its CSVs, such as the
# checked and the unchecked extraction from ASCII.
SUMMARIES=(
  "bit_extract_weights supp,full bit_extract_weights.csv"
  "bit_extract_blocks supp,full bit_extract_blocks.csv"
  "char_encoder full char_encoder.csv"
  "kmer_extract_ascii_checked main,supp,full"
  "kmer_extract_ascii_unchecked supp,full"
  "spaced_kmer_extract_ascii_checked_multi supp,full spaced_kmer_extract_ascii_checked_multi.csv"
  "spaced_kmer_extract_ascii_checked_single supp,full spaced_kmer_extract_ascii_checked_single.csv"
  "spaced_kmer_extract_ascii_unchecked_multi supp,full"
  "spaced_kmer_extract_ascii_unchecked_single supp,full"
  "spaced_kmer_extract_packed_unchecked_multi supp,full"
  "spaced_kmer_extract_packed_unchecked_single supp,full"
  "spaced_kmer_extract_packed_checked_multi supp,full"
  "spaced_kmer_extract_packed_checked_single supp,full"
  "kmer_clark full kmer_clark.csv"
)

echo "Plotting summaries"
for entry in "${SUMMARIES[@]}"; do
  read -r name modes csvs <<< "$entry"
  # Without a CSV given, the CSV of the plot is named after it.
  csvs="${csvs:-${name}.csv}"
  # shellcheck disable=SC2086 # csvs is a list of names
  build_file_args $csvs || continue

  # The bars are at the fixed point of plot_common.py (k = 31, ACGT, LSB, the mask set W22L31).
  plot_modes "$modes" "${OUT}/${name}_per_cpu" \
    python ./plot/plot_bars_per_cpu.py "${args[@]}" --legend-outside
done

# Simple example for reference of what we are doing
# ./plot/plot_bars_per_cpu.py --sink sum \
#     --file "results/AMD_EPYC_9684X/GCC_15/sum/kmer_extract_ascii_checked.csv" \
#     --file "results/Apple_M1/Clang_21/sum/kmer_extract_ascii_checked.csv" \
#     --file "results/Intel_Xeon_Platinum_8568Y/GCC_15/sum/kmer_extract_ascii_checked.csv"

# ------------------------------------------------------------
# Spaced k-mers, one panel per CPU
# ------------------------------------------------------------

# The variants of each CPU with both compilers, mean over the masks with min/max, at the fixed
# point of plot_common.py; the multi-mask suites have one case there, the mask set W22L31.
echo "Plotting spaced k-mers per CPU"
for suite in spaced_kmer_extract_ascii_checked_single spaced_kmer_extract_ascii_checked_multi; do
  build_file_args "${suite}.csv" || continue
  plot_modes main,supp "${OUT}/${suite}_bars_per_cpu" \
    python ./plot/plot_case_summary.py "${args[@]}"
done

# ------------------------------------------------------------
# Sequence packing: separate encoding/layout views
# ------------------------------------------------------------

# Without and with validity. The file names start with the suite, followed by the view.
echo "Plotting sequence-packing comparisons"
for suite in "sequence_pack_unchecked" "sequence_pack_checked"; do
  build_file_args "${suite}.csv" || continue

  for EXT in "${FORMATS[@]}"; do
    for combo in "${COMBOS[@]}"; do
      UNIT="${combo%%:*}"
      SCALE="${combo##*:}"

      run_job python ./plot/plot_sequence_pack.py "${args[@]}" \
        --summary --unit "$UNIT" --scale "$SCALE" --sink "$SINK" --format "$EXT" --mode full \
        --out-dir "$OUT"
    done
  done
  wait

  for combo in "${COMBOS[@]}"; do
    UNIT="${combo%%:*}"
    SCALE="${combo##*:}"
    for svg in "${OUT}/${suite}"_{overview,references}_*_per_cpu_full_"${SINK}_${UNIT}_${SCALE}".svg
    do
      [[ -e "$svg" ]] || continue
      svg_to_pdf "$svg"
    done
  done
done

# ------------------------------------------------------------
# Spaced k-mers over the span of the mask, one panel per CPU
# ------------------------------------------------------------

# Not in the generic SUMMARIES loop above: a line plot over the spans of the span sweep suites,
# with one line per variant, instead of bars per platform. Suites without result files yet are
# skipped.
echo "Plotting spaced k-mers over the span"
for suite in \
  spaced_kmer_extract_ascii_unchecked_spans spaced_kmer_extract_ascii_checked_spans \
  spaced_kmer_extract_packed_unchecked_spans spaced_kmer_extract_packed_checked_spans
do
  build_file_args "${suite}.csv" || continue
  plot_modes supp,full "${OUT}/${suite}_per_cpu" \
    python ./plot/plot_spaced_spans.py "${args[@]}"
done
# One panel across the CPUs, with the variant that for_each_spaced_kmer() picks on each of them.
if build_file_args "spaced_kmer_extract_ascii_checked_spans.csv"; then
  for ext in "${FORMATS[@]}"; do
    run_job python ./plot/plot_spaced_spans.py "${args[@]}" --across-cpus --sink "$SINK" \
      --out "${OUT}/spaced_kmer_extract_ascii_checked_spans_across_cpus.${ext}"
  done
  wait
fi

# ------------------------------------------------------------
# Vectors vs. scalars, one panel per CPU
# ------------------------------------------------------------

# Not in the generic SUMMARIES loop above: a different plot script, which compares the vectors that
# the SIMD extraction hands out with their single k-mers (`_vectors`/`_scalars`) side by side,
# instead of the platforms per benchmark. Suites without result files yet are skipped, as are the
# plots of tables without both forms.
echo "Plotting vectors vs. scalars comparison"
for suite in \
  spaced_kmer_extract_ascii_checked_single spaced_kmer_extract_ascii_checked_multi \
  spaced_kmer_extract_packed_unchecked_single spaced_kmer_extract_packed_unchecked_multi \
  spaced_kmer_extract_packed_checked_single spaced_kmer_extract_packed_checked_multi \
  kmer_extract_packed_unchecked kmer_extract_packed_checked
do
  build_file_args "${suite}.csv" || continue
  plot_modes full "${OUT}/${suite}_vectors_scalars_per_cpu" \
    python ./plot/plot_vectors_scalars_per_cpu.py "${args[@]}"
done

# ------------------------------------------------------------
# Checked vs. unchecked, one panel per CPU
# ------------------------------------------------------------

# The unchecked suites that have a checked counterpart with the same techniques, as
# "<name> <unchecked csv>", where <name> is the name of both without the check, and the checked csv
# is the unchecked one with "_checked" for "_unchecked". The plot script leaves out the CPUs without
# both tables, and skips a pair that no CPU has.
CHECKED_PAIRS=(
  "spaced_kmer_extract_packed_single spaced_kmer_extract_packed_unchecked_single.csv"
  "spaced_kmer_extract_packed_multi spaced_kmer_extract_packed_unchecked_multi.csv"
  "kmer_extract_packed kmer_extract_packed_unchecked.csv"
  "kmer_extract_ascii kmer_extract_ascii_unchecked.csv"
  "spaced_kmer_extract_ascii_single spaced_kmer_extract_ascii_unchecked_single.csv"
  "spaced_kmer_extract_ascii_multi spaced_kmer_extract_ascii_unchecked_multi.csv"
  "sequence_pack sequence_pack_unchecked.csv"
)

dir_args=()
for run in "${RUNS[@]}"; do
  dir_args+=( --dir "${ROOT}/${run}/${RUN_SUBDIR}" )
done

echo "Plotting checked vs. unchecked comparison"
for pair in "${CHECKED_PAIRS[@]}"; do
  read -r name unchecked <<< "$pair"
  checked="${unchecked/_unchecked/_checked}"
  plot_modes supp,full "${OUT}/${name}_checked_vs_unchecked_per_cpu" \
    python ./plot/plot_checked_vs_unchecked_per_cpu.py "${dir_args[@]}" \
    --unchecked "$unchecked" --checked "$checked"
done

# The same as a grid per input, ASCII and packed: the rows are the k-mers and the spaced k-mers
# with one and with several masks, the columns the CPUs.
for input in ascii packed; do
  for ext in "${FORMATS[@]}"; do
    for combo in "${COMBOS[@]}"; do
      run_job python ./plot/plot_checked_vs_unchecked_grid.py "${dir_args[@]}" --input "$input" \
        --unit "${combo%%:*}" --scale "${combo##*:}" --sink "$SINK" \
        --out "${OUT}/checked_vs_unchecked_${input}_grid.${ext}"
    done
  done
done
wait

# ------------------------------------------------------------
# Lines over k, the weight, or the blocks, one panel per CPU
# ------------------------------------------------------------

# Both compilers in each panel, as "<suite> <mode>".
echo "Plotting lines per CPU"
for spec in "kmer_extract_ascii_checked supp" "kmer_extract_ascii_checked main" \
            "kmer_extract_packed_checked main" "bit_extract_weights supp" "bit_extract_blocks supp"; do
  read -r suite mode <<< "$spec"
  for ext in "${FORMATS[@]}"; do
    for combo in "${COMBOS[@]}"; do
      run_job python ./plot/plot_lines_per_cpu.py "${dir_args[@]}" --suite "$suite" --mode "$mode" \
        --unit "${combo%%:*}" --scale "${combo##*:}" --sink "$SINK" \
        --out "${OUT}/${suite}_lines_per_cpu_${mode}.${ext}"
    done
  done
done
wait

echo "Plotting chunked extraction from ASCII"
plot_modes main "${OUT}/chunked_per_cpu" \
  python ./plot/plot_chunked_per_cpu.py "${dir_args[@]}"

# ------------------------------------------------------------
# Conventions, one panel per CPU
# ------------------------------------------------------------

# Complements the summaries above, which are at the fixed point (ACGT, LSB): compares the (encoding,
# layout) combinations of each technique that is run with more than one of them, for the suites with
# several, as "<name> <csv>...", as for SUMMARIES. Not produced for the tables without such
# techniques.
CONVENTIONS=(
  "kmer_extract_ascii_checked"
  "kmer_extract_ascii_unchecked"
  "kmer_extract_packed_unchecked"
  "kmer_extract_packed_checked"
  "spaced_kmer_extract_ascii_checked_single"
  "spaced_kmer_extract_ascii_checked_multi"
  "spaced_kmer_extract_ascii_unchecked_single"
  "spaced_kmer_extract_ascii_unchecked_multi"
  "spaced_kmer_extract_packed_unchecked_single"
  "spaced_kmer_extract_packed_unchecked_multi"
  "spaced_kmer_extract_packed_checked_single"
  "spaced_kmer_extract_packed_checked_multi"
  "sequence_pack_unchecked"
  "sequence_pack_checked"
  "char_encoder"
)

echo "Plotting conventions comparison"
for entry in "${CONVENTIONS[@]}"; do
  read -r name csvs <<< "$entry"
  csvs="${csvs:-${name}.csv}"
  # shellcheck disable=SC2086 # csvs is a list of names
  build_file_args $csvs || continue
  plot_modes full "${OUT}/${name}_conventions_per_cpu" \
    python ./plot/plot_conventions_per_cpu.py "${args[@]}"
done

# ------------------------------------------------------------
# Kmer extract packed: detailed cross-platform comparison
# ------------------------------------------------------------

# Not in the generic SUMMARIES loop above: that loop applies the same (unbounded y-axis) call to
# every CSV uniformly, but this suite needs its own y-axis limits, and its main plots are split by
# k-tier as well -- same reasoning as the "Manuscript figures" calls further below, which are for
# the same reason not in that loop either. Y-limits found by checking actual max
# throughput/ns_per_op across all current platforms (--unit ops and --unit ns need separate
# constants: they're not a fixed ratio of each other since every series inverts by a different
# amount). The full plots, with every variant, are scaled to their data.
YLIM_PACKED_MAIN_OPS=""  # empty: scaled to the data
YLIM_PACKED_SUPP_OPS=""
YLIM_PACKED_MAIN_NS="0.75"
YLIM_PACKED_SUPP_NS="1.2"

# Without and with validity, with the same limits, so that the two stay comparable.
for suite in "kmer_extract_packed_unchecked" "kmer_extract_packed_checked"; do
  build_file_args "${suite}.csv" || continue

  for combo in "${COMBOS[@]}"; do
    UNIT="${combo%%:*}"
    SCALE="${combo##*:}"
    if [[ "$UNIT" == "ops" ]]; then
      YLIM_PACKED_MAIN="$YLIM_PACKED_MAIN_OPS"
      YLIM_PACKED_SUPP="$YLIM_PACKED_SUPP_OPS"
    else
      YLIM_PACKED_MAIN="$YLIM_PACKED_MAIN_NS"
      YLIM_PACKED_SUPP="$YLIM_PACKED_SUPP_NS"
    fi

    # Main: the scalar baseline and each ISA's dispatcher only, matching the per-CPU line plots'
    # main mode and the narrow-width/full-width tier plots below -- a summary, not full detail.
    run_job python ./plot/plot_bars_per_cpu.py "${args[@]}" \
      --mode main --unit "$UNIT" --scale "$SCALE" --sink "$SINK" ${YLIM_PACKED_MAIN:+--y-max "$YLIM_PACKED_MAIN"} \
      --legend-outside \
      --out "${OUT}/${suite}_per_cpu_main.png"
    # Supplement: every variant of the family with one k-mer per call, including rolling, for
    # internal checking; the narrow-width and full-width helpers only hand out vectors.
    run_job python ./plot/plot_bars_per_cpu.py "${args[@]}" \
      --mode supp --unit "$UNIT" --scale "$SCALE" --sink "$SINK" ${YLIM_PACKED_SUPP:+--y-max "$YLIM_PACKED_SUPP"} \
      --legend-outside \
      --out "${OUT}/${suite}_per_cpu_supp.png"
    run_job python ./plot/plot_bars_per_cpu.py "${args[@]}" \
      --mode full --unit "$UNIT" --scale "$SCALE" --sink "$SINK" \
      --legend-outside \
      --out "${OUT}/${suite}_per_cpu_full.png"
  done
  wait

  # Same per-CPU grouped-bar style as the summary above (bars = platform/compiler, x-axis =
  # implementation), but split by Layout and narrow-width/full-width k-tier instead of blending
  # everything into one mean. Main, and full: at a fixed tier, each ISA's dispatcher bench already
  # resolves to whichever of narrow-width/full-width applies, so the narrow-width/full-width/rolling
  # detail rows are redundant in the main plots.
  for layout in msb lsb; do
    for combo in "${COMBOS[@]}"; do
      UNIT="${combo%%:*}"
      SCALE="${combo##*:}"
      if [[ "$UNIT" == "ops" ]]; then
        YLIM_PACKED_MAIN="$YLIM_PACKED_MAIN_OPS"
      else
        YLIM_PACKED_MAIN="$YLIM_PACKED_MAIN_NS"
      fi
      for tier in "narrow_width:k<=29" "full_width:k>=30"; do
        run_job python ./plot/plot_bars_per_cpu.py "${args[@]}" \
          --case-filter "layout=${layout}" --case-filter "${tier#*:}" --case-filter "k<=32" \
          --mode main --unit "$UNIT" --scale "$SCALE" --sink "$SINK" ${YLIM_PACKED_MAIN:+--y-max "$YLIM_PACKED_MAIN"} \
          --out "${OUT}/${suite}_per_cpu_${layout}_${tier%%:*}_main.png"
        run_job python ./plot/plot_bars_per_cpu.py "${args[@]}" \
          --case-filter "layout=${layout}" --case-filter "${tier#*:}" --case-filter "k<=32" \
          --mode full --unit "$UNIT" --scale "$SCALE" --sink "$SINK" \
          --out "${OUT}/${suite}_per_cpu_${layout}_${tier%%:*}_full.png"
      done
    done
  done
  wait
done

# ------------------------------------------------------------
# Kmer extract: the variants across CPUs at a few cases
# ------------------------------------------------------------

# Complements the summaries above (which average over all cases) with per-case grouped bar charts
# and a platform summary, one variant per bar, so individual SIMD tiers/dispatchers stay
# distinguishable rather than collapsed into one mean. For each k-mer suite, as for CONVENTIONS.
echo "Plotting kmer_extract comparison"
for entry in "${CONVENTIONS[@]}"; do
  read -r name csvs <<< "$entry"
  [[ "$name" == *kmer_extract* ]] || continue
  csvs="${csvs:-${name}.csv}"
  # shellcheck disable=SC2086 # csvs is a list of names
  build_file_args $csvs || continue
  run_job python ./plot/plot_kmer_extract_compare_per_cpu.py "${args[@]}" \
    --name "${name}_compare_per_cpu" --mode full --sink "$SINK" --out-dir "$OUT"
done
wait

# ------------------------------------------------------------
# Manuscript figures
# ------------------------------------------------------------

# Same y-max for both figures, so they stay directly comparable -- see the note on
# YLIM_PACKED_MAIN_OPS/_NS above for why --unit ops and --unit ns need separate constants. These
# are plots of the main mode, named after their figure.
Y_LIM_OPS=""  # empty: scaled to the data
Y_LIM_NS="6.0"

if build_file_args "spaced_kmer_extract_ascii_checked_single.csv" \
  && args_single=("${args[@]}") \
  && build_file_args "spaced_kmer_extract_ascii_checked_multi.csv" \
  && args_multi=("${args[@]}"); then

  for ext in "${FORMATS[@]}"; do
    for combo in "${COMBOS[@]}"; do
      UNIT="${combo%%:*}"
      SCALE="${combo##*:}"
      Y_LIM="$Y_LIM_OPS"
      [[ "$UNIT" == "ns" ]] && Y_LIM="$Y_LIM_NS"

      # Single mask spaced kmers
      run_job python ./plot/plot_bars_per_cpu.py "${args_single[@]}" \
        --mode main \
        --unit "$UNIT" --scale "$SCALE" --sink "$SINK" ${Y_LIM:+--y-max "$Y_LIM"} \
        --no-legend \
        --title "(a) Extraction from sequence to spaced k-mers with a single mask" \
        --out "${OUT}/Fig2a.${ext}"

      # Multi mask spaced kmers
      run_job python ./plot/plot_bars_per_cpu.py "${args_multi[@]}" \
        --mode main \
        --unit "$UNIT" --scale "$SCALE" --sink "$SINK" ${Y_LIM:+--y-max "$Y_LIM"} \
        --legend-outside \
        --title "(b) Extraction from sequence to spaced k-mers with multiple masks" \
        --out "${OUT}/Fig2b.${ext}"
    done
  done
  wait

  for combo in "${COMBOS[@]}"; do
    UNIT="${combo%%:*}"
    SCALE="${combo##*:}"

    svg_to_pdf "${OUT}/Fig2a_${SINK}_${UNIT}_${SCALE}.svg"
    svg_to_pdf "${OUT}/Fig2b_${SINK}_${UNIT}_${SCALE}.svg"
  done
fi

# ------------------------------------------------------------
# for_each scaling, one plot per series, with a line per CPU
# ------------------------------------------------------------

echo "Plotting the for_each scaling"
if build_file_args "for_each_scaling.csv"; then
  for series in kmer_checked kmer_unchecked spaced_kmer_checked spaced_kmer_unchecked; do
    for ext in "${FORMATS[@]}"; do
      for combo in "${COMBOS[@]}"; do
        run_job python ./plot/plot_scaling.py "${args[@]}" --series "$series" \
          --unit "${combo%%:*}" --scale "${combo##*:}" --sink "$SINK" \
          --out "${OUT}/for_each_scaling_${series}_per_cpu.${ext}"
      done
    done
  done
  wait
  for ext in "${FORMATS[@]}"; do
    run_job python ./plot/plot_scaling.py "${args[@]}" --grid all --min-length 64 --sink "$SINK" \
      --out "${OUT}/for_each_scaling_grid_per_cpu.${ext}"
  done
  wait
  for series in kmer_checked kmer_unchecked spaced_kmer_checked spaced_kmer_unchecked grid; do
    svgs_to_pdf "${OUT}/for_each_scaling_${series}_per_cpu"
  done
fi

# ------------------------------------------------------------
# Modes and the fastest algorithms
# ------------------------------------------------------------

# The modes compared to the barrier mode, from all three mode folders, once, in the barrier pass;
# and the fastest variant of each CPU and compiler, with the choice of for_each(), as a table.
if [[ "$SINK" == "barrier" ]]; then
  echo "Plotting the modes"
  mode_dirs=()
  for run in "${RUNS[@]}"; do
    mode_dirs+=( --dir "${ROOT}/${run}" )
  done
  for ext in "${FORMATS[@]}"; do
    python ./plot/plot_sink_modes.py "${mode_dirs[@]}" --csv "${OUT}/sink_modes.csv" \
      --out "${OUT}/sink_modes_per_cpu.${ext}"
  done
fi
echo "Writing the table of the fastest algorithms"
python ./plot/table_fastest.py "${dir_args[@]}" --csv "${OUT}/fastest_${SINK}.csv" \
  --md "${OUT}/fastest_${SINK}.md" --tex "${OUT}/fastest_${SINK}.tex"

# ------------------------------------------------------------
# Genome sweep: for_each() vs. the best direct call, on the genome
# ------------------------------------------------------------

# The ratio of each CPU and compiler, and the throughput of for_each() with a mark at the best
# direct call, both in four panels (k-mers and spaced k-mers, from ASCII and from packed input);
# and all of it as one table.
echo "Plotting the genome sweep"
if build_file_args "genome_sweep.csv"; then
  python ./plot/plot_genome_sweep.py "${args[@]}" --csv "${OUT}/genome_sweep_${SINK}.csv"
  for ext in "${FORMATS[@]}"; do
    for plot in ratio absolute; do
      run_job python ./plot/plot_genome_sweep.py "${args[@]}" --plot "$plot" --sink "$SINK" \
        --out "${OUT}/genome_sweep_${plot}_per_cpu.${ext}"
    done
  done
  wait
fi

# The DuoHash suites, one mask and several masks, as duohash_<suite>, see read_duohash_csv() in
# plot_common.py.
DUOHASH_SUITES=(
  "single"
  "multi"
)

# DuoHash is an external benchmark, independent of the sink mode, with one DuoHash/best_of_3.csv
# per CPU and compiler of the RUNS, next to the sink folders, see results/README.md; plotted once,
# with the barrier mode, the main one.
args_duohash=()
for run in "${RUNS[@]}"; do
  f="${ROOT}/${run}/DuoHash/best_of_3.csv"
  if [[ -f "$f" ]]; then
    args_duohash+=( --file "$f" )
  elif [[ "$SINK" == "barrier" ]]; then
    warn "DuoHash/best_of_3.csv missing for ${run}, leaving it out of the DuoHash plots"
  fi
done
if [[ "$SINK" == "barrier" ]] && ((${#args_duohash[@]} > 0)); then
  echo "Plotting DuoHash"
  for suite in "${DUOHASH_SUITES[@]}"; do
    for ext in "${FORMATS[@]}"; do
      for combo in "${COMBOS[@]}"; do
        for mode in supp full; do
          run_job python ./plot/plot_bars_per_cpu.py "${args_duohash[@]}" \
            --mode "$mode" --unit "${combo%%:*}" --scale "${combo##*:}" \
            --suite "duohash_${suite}" --legend-outside \
            --title "Spaced k-mer extraction, existing implementations, ${suite}" \
            --out "${OUT}/DuoHash_${suite}_${mode}.${ext}"
        done
      done
    done
  done
  wait

  # Without the mode in their names, as they do not depend on it.
  for suite in "${DUOHASH_SUITES[@]}"; do
    for mode in supp full; do
      for combo in "${COMBOS[@]}"; do
        svg_to_pdf "${OUT}/DuoHash_${suite}_${mode}_${combo%%:*}_${combo##*:}.svg"
      done
    done
  done
fi

# ------------------------------------------------------------
# The example on the human genome
# ------------------------------------------------------------

# One human_genome.csv per CPU and compiler, next to the sink folders, see
# example/run_human_genome.sh. The example has no sink mode, as its callback counts and sums the
# k-mers itself, so it is plotted once, with the barrier mode, the main one, and written as one
# table.
RUN_SUBDIR=""
if [[ "$SINK" == "barrier" ]] && build_file_args "human_genome.csv"; then
  echo "Plotting the example on the human genome"
  python ./plot/plot_human_genome.py "${args[@]}" --csv "${OUT}/human_genome.csv"
  for ext in "${FORMATS[@]}"; do
    for combo in "${COMBOS[@]}"; do
      run_job python ./plot/plot_human_genome.py "${args[@]}" \
        --unit "${combo%%:*}" --scale "${combo##*:}" --out "${OUT}/human_genome_per_cpu.${ext}"
    done
  done
  wait
  for combo in "${COMBOS[@]}"; do
    svg_to_pdf "${OUT}/human_genome_per_cpu_${combo%%:*}_${combo##*:}.svg"
  done
fi
