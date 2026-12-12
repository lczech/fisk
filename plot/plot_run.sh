#!/usr/bin/env bash
set -euo pipefail

# Make all plots of one benchmark run, i.e., one CPU, compiler and sink mode, such as
# results/Intel_Core_7_240H/GCC_15/sum/, as PNG and PDF (the formats are in PLOT_FORMATS, if
# set, such as "png"), into the same folder below figures/, such as
# figures/Intel_Core_7_240H/GCC_15/sum/; for a folder outside results/, into that folder. When the
# folder is named after its sink mode, as scripts/run_benchmarks.sh names them, the plot names
# contain it, e.g. kmer_extract_ascii_checked_supp_sum_ops_log.png. Without a folder, this plots
# every run in results/.

# Change to top level of git repo.
# This ensures that the script can be called from any directory.
cd `git rev-parse --show-toplevel`
source plot/helpers/log.sh

# Silence some warnings
export QT_QPA_PLATFORM=xcb

usage() {
  echo "Usage: $0 [run_dir]  (default: every run in results/)" >&2
  exit 1
}

if [[ $# -gt 1 ]]; then
  usage
fi

# Without a folder: each run in results/<CPU>/<Compiler>/<sink>/, one after the other: the folders
# of the sink modes with their sys_info.txt, not other folders of a compiler, such as DuoHash/, nor
# the folders of old results.
if [[ $# -eq 0 ]]; then
  [[ -d results ]] || { warn "No results found in results/"; exit 0; }
  # -H: results/ may be a link to the results elsewhere.
  runs="$(find -H results -mindepth 4 -maxdepth 4 -name sys_info.txt \
      \( -path "*/sum/*" -o -path "*/barrier/*" -o -path "*/write/*" \) \
      -not -path "results/old_*" -not -path "results/github_*" | sort)"
  [[ -n "$runs" ]] || { warn "No runs found in results/"; exit 0; }
  while read -r info; do
    echo "Plotting ${info%/sys_info.txt}"
    ./plot/plot_run.sh "${info%/sys_info.txt}"
  done <<< "$runs"
  exit 0
fi

DIR="${1%/}"
[[ -d "$DIR" ]] || { error "Not a directory: $DIR"; exit 1; }
OUT="$DIR"
[[ "$DIR" == results/* ]] && OUT="figures/${DIR#results/}"
mkdir -p "$OUT"

# The sink mode, if the folder is named after it.
SINK_ARGS=()
case "$(basename "$DIR")" in
  sum|barrier|write) SINK_ARGS=( --sink "$(basename "$DIR")" ) ;;
esac

# --------------------------------------------------------------------
# Which --unit/--scale combinations to produce.
# Each entry is "unit:scale" -- comment lines out to skip a combination.
# Every plotting script suffixes its own --out filename with "_<unit>_<scale>"
# unconditionally, so different combos never clobber each other's output.
# --------------------------------------------------------------------

COMBOS=(
  "ops:linear"    # throughput, the unit and scale of all plots
  # "ops:log"
  # "ns:linear"   # time per operation, as in the preprint
  # "ns:log"
)

# --------------------------------------------------------------------
# Plot calls
# --------------------------------------------------------------------

# The plot calls run in parallel, with run_job, see plot/helpers/jobs.sh; finish_jobs at the end
# waits for all of them, and stops the script if one has failed.
source plot/helpers/jobs.sh

# Run a plotting script for a given CSV, skipping gracefully (rather than
# crashing) if that benchmark hasn't been run for this CPU/compiler yet.
run_plot() {
  local csv="$1"; shift
  if [[ ! -f "$csv" ]]; then
    warn "${csv} missing, skipping its plot"
    return 0
  fi
  run_job "$@"
}

# Run one plot in each of the given modes (comma-separated, see PLOT_MODES in plot_common.py), as
# <out>_<mode>.<EXT>, with --mode and --out appended to the given command. Skipped, as run_plot(),
# if the csv is missing.
plot_modes() {
  local csv="$1" modes="$2" out="$3"; shift 3
  local mode
  for mode in ${modes//,/ }; do
    run_plot "$csv" "$@" --mode "$mode" --out "${out}_${mode}.${EXT}"
  done
}

for EXT in ${PLOT_FORMATS:-png pdf}; do
  for combo in "${COMBOS[@]}"; do
    UNIT="${combo%%:*}"
    SCALE="${combo##*:}"
    US=( --unit "$UNIT" --scale "$SCALE" ${SINK_ARGS[@]+"${SINK_ARGS[@]}"} )


    # Bit Extract Implementations

    for SUITE in bit_extract_weights bit_extract_blocks; do
      CSV="${DIR}/${SUITE}.csv"
      plot_modes "$CSV" supp,full "${OUT}/${SUITE}" \
        python "./plot/figures/plot_${SUITE}.py" "$CSV" "${US[@]}"
    done


    # Per-character encoding and CLARK, with a summary over their cases

    for SUITE in char_encoder kmer_clark; do
      CSV="${DIR}/${SUITE}.csv"
      plot_modes "$CSV" full "${OUT}/${SUITE}_bars" \
        python ./plot/figures/plot_case_summary.py "$CSV" "${US[@]}"
    done


    # Sequence Packing, without and with validity

    for SUITE in sequence_pack_unchecked sequence_pack_checked; do
      CSV="${DIR}/${SUITE}.csv"
      run_plot "$CSV" python ./plot/figures/plot_sequence_pack.py \
        "$CSV" "${US[@]}" --format "$EXT" --mode full \
        --out-dir "$OUT"
      plot_modes "$CSV" full "${OUT}/${SUITE}_bars" \
        python ./plot/figures/plot_case_summary.py "$CSV" "${US[@]}"
    done


    # Kmer Extract, from ASCII: the checked and the unchecked suite each on its own, as they share
    # variant names

    for SUITE in kmer_extract_ascii_checked kmer_extract_ascii_unchecked; do
      CSV="${DIR}/${SUITE}.csv"
      plot_modes "$CSV" supp,full "${OUT}/${SUITE}" \
        python ./plot/figures/plot_kmer_extract.py "$CSV" "${US[@]}"
    done
    for SUITE in kmer_extract_ascii_checked kmer_extract_ascii_unchecked; do
      CSV="${DIR}/${SUITE}.csv"
      plot_modes "$CSV" full "${OUT}/${SUITE}_bars" \
        python ./plot/figures/plot_case_summary.py "$CSV" "${US[@]}"
    done


    # Kmer Extract, from packed sequences, without and with validity

    # In ns/op, the main plots of both suites end at 0.7 ns, so that the two stay comparable,
    # with the slow outliers cut off; the throughput plots, and the full plots, which also show the
    # slower rolling loop, are scaled to their data.
    PACKED_Y_MAX=""
    [[ "$UNIT" == "ns" ]] && PACKED_Y_MAX="0.7"
    for SUITE in kmer_extract_packed_unchecked kmer_extract_packed_checked; do
      CSV="${DIR}/${SUITE}.csv"
      plot_modes "$CSV" main "${OUT}/${SUITE}" \
        python ./plot/figures/plot_kmer_extract.py "$CSV" --layout-panels "${US[@]}" \
        ${PACKED_Y_MAX:+--y-max "$PACKED_Y_MAX"}
      plot_modes "$CSV" full "${OUT}/${SUITE}" \
        python ./plot/figures/plot_kmer_extract.py "$CSV" --layout-panels "${US[@]}"

      # The vectors and single k-mers of the SIMD extraction. The cross-CPU plots are in
      # plot_summaries.sh.
      plot_modes "$CSV" full "${OUT}/${SUITE}_vectors_scalars" \
        python ./plot/figures/plot_vectors_scalars_per_cpu.py --file "$CSV" "${US[@]}"
      plot_modes "$CSV" full "${OUT}/${SUITE}_bars" \
        python ./plot/figures/plot_case_summary.py "$CSV" "${US[@]}"
    done


    # Kmer Spaced, from ASCII and from packed sequences, with a single mask and with several

    for SUITE in \
      spaced_kmer_extract_ascii_checked_single spaced_kmer_extract_ascii_checked_multi \
      spaced_kmer_extract_ascii_unchecked_single spaced_kmer_extract_ascii_unchecked_multi \
      spaced_kmer_extract_packed_unchecked_single spaced_kmer_extract_packed_unchecked_multi \
      spaced_kmer_extract_packed_checked_single spaced_kmer_extract_packed_checked_multi
    do
      CSV="${DIR}/${SUITE}.csv"
      plot_modes "$CSV" supp,full "${OUT}/${SUITE}" \
        python ./plot/figures/plot_spaced_kmer_extract.py "$CSV" "${US[@]}"
      # The SIMD variants that call back with whole vectors, in a plot of their own.
      plot_modes "$CSV" supp,full "${OUT}/${SUITE}_vectors" \
        python ./plot/figures/plot_spaced_kmer_extract.py "$CSV" --form vectors "${US[@]}"
      plot_modes "$CSV" full "${OUT}/${SUITE}_vectors_scalars" \
        python ./plot/figures/plot_vectors_scalars_per_cpu.py --file "$CSV" "${US[@]}"
      plot_modes "$CSV" main,supp,full "${OUT}/${SUITE}_bars" \
        python ./plot/figures/plot_case_summary.py "$CSV" "${US[@]}"
    done


    # Kmer Spaced, over the span of the mask, from ASCII and from packed sequences

    for SUITE in \
      spaced_kmer_extract_ascii_unchecked_spans spaced_kmer_extract_ascii_checked_spans \
      spaced_kmer_extract_packed_unchecked_spans spaced_kmer_extract_packed_checked_spans
    do
      CSV="${DIR}/${SUITE}.csv"
      plot_modes "$CSV" supp,full "${OUT}/${SUITE}" \
        python ./plot/figures/plot_spaced_spans.py --file "$CSV" "${US[@]}"
    done


    # Checked vs. Unchecked

    # The unchecked suites that have a checked counterpart with the same techniques, as
    # "<name> <unchecked csv>", where <name> is the name of both without the check, and the checked
    # csv is the unchecked one with "_checked" for "_unchecked". The plot is skipped if one of the
    # two tables is missing.
    for pair in \
      "spaced_kmer_extract_packed_single spaced_kmer_extract_packed_unchecked_single.csv" \
      "spaced_kmer_extract_packed_multi spaced_kmer_extract_packed_unchecked_multi.csv" \
      "kmer_extract_packed kmer_extract_packed_unchecked.csv" \
      "kmer_extract_ascii kmer_extract_ascii_unchecked.csv" \
      "spaced_kmer_extract_ascii_single spaced_kmer_extract_ascii_unchecked_single.csv" \
      "spaced_kmer_extract_ascii_multi spaced_kmer_extract_ascii_unchecked_multi.csv" \
      "sequence_pack sequence_pack_unchecked.csv"
    do
      read -r name unchecked <<< "$pair"
      checked="${unchecked/_unchecked/_checked}"
      plot_modes "${DIR}/${unchecked}" supp,full "${OUT}/${name}_checked_vs_unchecked" \
        python ./plot/figures/plot_checked_vs_unchecked_per_cpu.py \
        --dir "$DIR" --unchecked "$unchecked" --checked "$checked" "${US[@]}"
    done


    # for_each_kmer() and for_each_spaced_kmer() over the length of the input, with the cache sizes

    CSV="${DIR}/for_each_scaling.csv"
    run_plot "$CSV" python ./plot/figures/plot_scaling.py --file "$CSV" "${US[@]}" \
      --out "${OUT}/for_each_scaling.${EXT}"


    # for_each_kmer() and for_each_spaced_kmer() on the input of the other suites, as M-fe

    CSV="${DIR}/for_each_kmer.csv"
    run_plot "$CSV" python ./plot/figures/plot_genome_sweep.py --file "$CSV" \
      --file "${DIR}/for_each_spaced_kmer_single.csv" "${US[@]}" --out "${OUT}/for_each.${EXT}"

    # The default algorithm through the wrappers and the fastest variant, as S-pf and S-pp, which
    # read all three suites of the wrappers.

    for INPUT in ascii packed; do
      run_plot "${DIR}/for_each_spaced_kmer_multi.csv" python ./plot/figures/plot_picks.py --dir "$DIR" \
        --input "$INPUT" "${US[@]}" --out "${OUT}/for_each_picks_${INPUT}.${EXT}"
    done

  done
done

# Wait for every backgrounded plot job to finish, and stop if one has failed.
finish_jobs
