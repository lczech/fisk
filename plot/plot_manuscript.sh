#!/usr/bin/env bash
set -euo pipefail

# Make the figures and tables of the manuscript and its supplement, for the results of the barrier
# mode, into figures/Manuscript/. The files are named after their figure, e.g. M-fe.png, as PNG and
# PDF (the formats are in PLOT_FORMATS, if set, such as "png"), the PDFs in the flat folder pdf/ in
# there, to include in the manuscript as they are; the variants of each figure are listed here, in
# plot order;
# plot_summaries.sh has the plots of all others. The figures of the extraction come with one k-mer
# per call, and those named *-vectors with one SIMD vector of k-mers per call, where the scalar
# variants call back with one k-mer at a time as well. The tables, and the numbers that the text
# quotes, are made by manuscript_numbers.py, which also says where they use other modes, as does
# plot_picks.py for S-pm.

# Change to top level of git repo.
# This ensures that the script can be called from any directory.
cd `git rev-parse --show-toplevel`
source plot/helpers/log.sh

# Silence some warnings
export QT_QPA_PLATFORM=xcb

SINK="barrier"

# The RUNS of the CPUs to show, and the functions to build the arguments of the plot calls.
source plot/helpers/runs.sh
source plot/helpers/jobs.sh

OUT="figures/Manuscript"
mkdir -p "$OUT" "${OUT}/pdf"

# The unit and scale of the figures, throughput except where noted.
UNIT="ops"
SCALE="linear"

# ------------------------------------------------------------
# Helper functions
# ------------------------------------------------------------

# The notes of the plot calls, such as the variants that a CPU does not run, as "<figure>: <note>".
NOTES="$(mktemp)"
trap 'rm -f "$NOTES" "$JOBS_FAILED"' EXIT

# Run one call of the figure of the given name, and collect its notes.
noted_call() {
  local name="$1" messages status=0
  shift
  messages="$(mktemp)"
  "$@" 2> "$messages" || status=$?
  cat "$messages" >&2
  sed -n "s/^NOTE: /${name}: /p" "$messages" >> "$NOTES"
  rm -f "$messages"
  return "$status"
}

# Run one call of the figure of the given name for the format <ext>, and name its file after the
# figure only, as each figure has one sink, unit and scale, which the plot scripts add to the name.
# The PDFs go to their own folder.
figure_call() {
  local name="$1" ext="$2" dir="$OUT"
  shift 2
  [[ "$ext" == "pdf" ]] && dir="${OUT}/pdf"
  noted_call "$name" "$@" --unit "$UNIT" --scale "$SCALE" --sink "$SINK" \
    --out "${dir}/${name}.${ext}" &&
    mv "${dir}/${name}_${SINK}_${UNIT}_${SCALE}.${ext}" "${dir}/${name}.${ext}"
}

# Make the figure <name> with the given command, for each format.
FIGURES=" "
figure() {
  local name="$1" ext
  shift
  if [[ "$FIGURES" == *" $name "* ]]; then
    error "There are two figures named ${name}"
    exit 1
  fi
  FIGURES+="$name "
  for ext in "${FORMATS[@]}"; do
    run_job figure_call "$name" "$ext" python "$@"
  done
}

# The arguments for the tables of one suite, as --file, in args.
files() {
  build_file_args "$1.csv"
}

# The variants of DefaultWordEncoder, the packer of pack_sequence() and of the for_each loops, as
# <DEFAULT_PACKER>_<arch>: four vectors per step, of the widest SIMD arch of the build. As in
# plot_common.py.
DEFAULT_PACKER="direct_x4"

# The variants <prefix><arch><suffix> of each SIMD arch, after a comma, for the end of a list.
archs() {
  local arch
  for arch in sse2 avx2 avx512 neon; do
    printf ',%s%s%s' "$1" "$arch" "$2"
  done
}

dir_args=()
for run in "${RUNS[@]}"; do
  dir_args+=( --dir "${ROOT}/${run}/${RUN_SUBDIR}" )
done

# The tables have all CPUs of the figures, and these.
TABLE_CPUS=( "AMD_EPYC_9684X" "Intel_Core_7_240H" "Apple_M1_Pro" )
figure_runs=( "${RUNS[@]}" )
RUNS=()
for cpu in "${TABLE_CPUS[@]}"; do
  select_runs "$cpu"
done
table_args=( "${dir_args[@]}" )
for run in "${RUNS[@]}"; do
  table_args+=( --extra-dir "${ROOT}/${run}/${RUN_SUBDIR}" )
done
RUNS=( "${figure_runs[@]}" )

# The rolling loop with the lookup table is the only rolling one where there is no other encoder.
ROLLING=( --rename rolling_scalar_table=Rolling )
BARS=( ./plot/figures/plot_bars_per_cpu.py --mode main --legend-outside )
LINES=( ./plot/figures/plot_lines_per_cpu.py "${dir_args[@]}" )

# ------------------------------------------------------------
# Main text
# ------------------------------------------------------------

echo "Plotting the figures of the main text"

# M-fe: for_each_kmer() and for_each_spaced_kmer() on the random input of the suites, with the
# default algorithm of each run, k-mers above and spaced k-mers below (the mean over the masks of
# W22L31, one at a time), one column per input and callback form. M-sp and M-pk are for one column
# of a page.
build_file_args for_each_kmer.csv for_each_spaced_kmer_single.csv
figure M-fe ./plot/figures/plot_genome_sweep.py "${args[@]}" \
  --title "Through for_each_kmer() and for_each_spaced_kmer(), checked, k = 31 and one mask of W22L31 at a time"

# M-rc: canonical k-mers from ASCII, checked, one k-mer per call: for_each_kmer_canonical() and
# for_each_spaced_kmer_canonical(), with the default algorithm of each run, against the ways to get
# them without these functions, see benchmarks/README.md; k-mers above and spaced k-mers below (the
# mean over the masks of W22L31, one at a time), with the reverse complement of each k-mer and of
# each spaced k-mer as one. The spaced k-mers have no k, which their panel leaves out of the
# filters. For one column of a page, with the height of the lower panel of M-sp; the panels have
# different units, and so each its own y-range.
build_file_args for_each_kmer_canonical.csv for_each_spaced_kmer_canonical.csv
CANONICAL="for_each_kmer_canonical_ascii_checked_+for_each_spaced_kmer_canonical_ascii_checked_"
figure M-rc ./plot/figures/plot_bars_per_cpu.py --mode main "${args[@]}" --column --arrange column \
  --panel-height 4.2 \
  --suite for_each_kmer_canonical --panel-title "k-mers, k = 31" \
  --suite for_each_spaced_kmer_canonical --panel-title "Spaced k-mers, one mask of W22L31" \
  --case-filter k=31 --case-filter callback=scalars --default-algorithm "fisk=${CANONICAL}" \
  --variants "rolling_both_strands,rc_per_kmer,by_hand,two_passes" \
  --merge "RC of each\nk-mer=rc_per_kmer+by_hand" --title "Canonical k-mers from ASCII, checked"

# M-sp: spaced k-mers from ASCII, checked, with the default algorithm of for_each_spaced_kmer() on
# each CPU: above, all masks of W22L31 at once, per position, with a line at one pass per mask, and
# below, over the span of one mask.
files spaced_kmer_extract_ascii_checked_spans
figure M-sp ./plot/figures/plot_spaced_spans.py "${args[@]}" --across-cpus \
  --bars spaced_kmer_extract_ascii_checked_multi \
  --one-at-a-time spaced_kmer_extract_ascii_checked_single \
  --bars-title "With multiple masks" --title "Spaced k-mers from ASCII, checked"

# M-pk: packing, in the encoding of the external packers: the default packer of pack_sequence() and
# for_each_kmer() of each run, checked and unchecked, against the fastest variant of each external
# packer in each run, which are all unchecked. Each variant is in the LSB layout, except those that
# exist only in MSB: FastDNA's LUT and ordered PEXT, see --prefer-case. PACK_ARGS are those of the
# unchecked packing of S-pk.
files sequence_pack_unchecked
PACK_ARGS=(
  "${args[@]}" --case-filter encoding=actg --prefer-case layout=lsb
  --title "Packing ASCII into two-bit codes, unchecked"
)
# The variants of the external packers in their repositories: FastDNA's LUT and ordered PEXT, in
# MSB, and its unordered PEXT, 1x and 2x unrolled, in LSB (its 4x unrolled PEXT is our addition, in
# the tables only); cute-nucleotides in LSB. As manuscript_numbers.py has them.
FASTDNA="fastdna_lut,fastdna_pext_ordered,fastdna_pext_unordered,fastdna_pext_unordered_unroll2"
CUTE="cute_mul,cute_movemask"
# The default packer has the widest SIMD arch of the build, and the benchmarks have the archs of
# the build: it is the first of these that a run has, see --merge. Its checked variants have the
# same names, here with the suffix _checked, see --suite-suffix.
DEFAULT_PACKERS="${DEFAULT_PACKER}_avx512,${DEFAULT_PACKER}_avx2,${DEFAULT_PACKER}_sse2"
DEFAULT_PACKERS+=",${DEFAULT_PACKER}_neon"
CHECKED_PACKERS="${DEFAULT_PACKERS//,/_checked,}_checked"
build_file_args sequence_pack_checked.csv sequence_pack_unchecked.csv
# Its legend is inside the axes, in the empty space above the external packers, as the figure is
# for one column.
figure M-pk ./plot/figures/plot_bars_per_cpu.py --mode main "${args[@]}" --case-filter encoding=actg --prefer-case layout=lsb \
  --suite-suffix sequence_pack_checked=_checked --column \
  --title "Packing ASCII into two-bit codes" \
  --merge "fisk,\nchecked=${CHECKED_PACKERS//,/+}" \
  --merge "fisk,\nunchecked=${DEFAULT_PACKERS//,/+}" \
  --fastest "FastDNA=${FASTDNA//,/+}" --fastest "cute-\nnucleotides=${CUTE//,/+}" \
  --variants "${CHECKED_PACKERS},${DEFAULT_PACKERS},${FASTDNA},${CUTE}"

# human_genome: the example on the human genome, from one human_genome.csv per CPU and compiler,
# next to the sink folders, see example/run_human_genome.sh. It has no sink mode, as its callback
# counts and sums the k-mers itself, and is shown with the figures of the barrier mode; its values
# of all runs are written as one table as well. Not in the manuscript: S-ge shows the wrappers on
# the genome.
# RUN_SUBDIR="" build_file_args human_genome.csv
# run_job noted_call human_genome python ./plot/figures/plot_human_genome.py "${args[@]}" \
#   --csv "${OUT}/human_genome.csv"
# figure human_genome ./plot/figures/plot_human_genome.py "${args[@]}"

# ------------------------------------------------------------
# Supplement: summaries of the extraction
# ------------------------------------------------------------

echo "Plotting the summaries of the extraction"

# S-ok, S-os, S-om: the extraction from ASCII, checked: k-mers, spaced k-mers with one mask and with
# several.
files kmer_extract_ascii_checked
figure S-ok "${BARS[@]}" "${args[@]}" --short-labels \
  --variants "rolling_scalar_table,chunked_scalar$(archs chunked_simd_ _scalars)" "${ROLLING[@]}"
SPACED_MAIN="naive,chunked_scalar_butterfly$(archs chunked_simd_butterfly_ _scalars)"
SPACED_MAIN+=",chunked_scalar_pext"
files spaced_kmer_extract_ascii_checked_single
figure S-os "${BARS[@]}" "${args[@]}" --short-labels --variants "$SPACED_MAIN"
files spaced_kmer_extract_ascii_checked_multi
figure S-om "${BARS[@]}" "${args[@]}" --short-labels --variants "$SPACED_MAIN"
# S-pk: packing, with all variants of the external packers and all SIMD archs.
PACKERS="butterfly_scalar,direct_scalar$(archs "${DEFAULT_PACKER}_" "")"
figure S-pk "${BARS[@]}" "${PACK_ARGS[@]}" --variants "${PACKERS},${FASTDNA},${CUTE}"
# S-ge: as M-fe, on the human genome, with its first mask, see the genome sweep.
files genome_sweep
figure S-ge ./plot/figures/plot_genome_sweep.py "${args[@]}" \
  --title "Human genome, checked, k = 31 and one mask of W22L31"
# S-rc: as M-fe, for_each_kmer_canonical() and for_each_spaced_kmer_canonical(), each next to the
# forward function of M-fe in the same run, lighter.
build_file_args for_each_kmer_canonical.csv for_each_spaced_kmer_canonical.csv
figure S-rc ./plot/figures/plot_genome_sweep.py "${args[@]}" --forward \
  --title "Through for_each_kmer_canonical() and for_each_spaced_kmer_canonical(), checked, k = 31 and one mask of W22L31"

# ------------------------------------------------------------
# Supplement: k-mers and spaced k-mers
# ------------------------------------------------------------

echo "Plotting the figures of the extraction"

# S-ke: the character encoders, rolling and re-extracting, over k, on a log scale, as the variants
# differ by orders of magnitude.
# The chunked loop below the rolling ones, in the column of the legend that they fill.
ENCODERS="rolling_scalar_ifs,rolling_scalar_switch,rolling_scalar_ascii,rolling_scalar_table"
ENCODERS+=",chunked_scalar"
ENCODERS+=",reextract_scalar_ifs,reextract_scalar_switch,reextract_scalar_ascii"
ENCODERS+=",reextract_scalar_table"
SCALE=log figure S-ke "${LINES[@]}" --split-compilers --suite kmer_extract_ascii_checked \
  --variants "$ENCODERS"

# The figures of both callback forms, named *-scalars and *-vectors.
for form in scalars vectors; do
  suffix="-${form}"

  # S-ka, S-kp: k-mers from ASCII and from packed input, over k.
  figure "S-ka${suffix}" "${LINES[@]}" --suite kmer_extract_ascii_checked --arch-colors \
    --variants "chunked_scalar$(archs chunked_simd_ "_$form"),rolling_scalar_table" "${ROLLING[@]}"
  figure "S-kp${suffix}" "${LINES[@]}" --suite kmer_extract_packed_checked --arch-colors \
    --variants "bytewise_scalar$(archs bytewise_simd_ "_$form"),rolling_scalar"

  # S-ss, S-sm: spaced k-mers from ASCII, with one mask and with several.
  spaced="naive,rolling_scalar_block_shift_unrolled8$(archs rolling_simd_block_shift_ "_$form")"
  spaced+=",chunked_scalar_butterfly$(archs chunked_simd_butterfly_ "_$form"),chunked_scalar_pext"
  files spaced_kmer_extract_ascii_checked_single
  figure "S-ss${suffix}" ./plot/figures/plot_case_summary.py "${args[@]}" --variants "$spaced" --columns 2
  files spaced_kmer_extract_ascii_checked_multi
  figure "S-sm${suffix}" ./plot/figures/plot_case_summary.py "${args[@]}" --variants "$spaced" --columns 2

  # S-xa, S-xp: spaced k-mers from ASCII and from packed input, over the span.
  files spaced_kmer_extract_ascii_checked_spans
  figure "S-xa${suffix}" ./plot/figures/plot_spaced_spans.py "${args[@]}" --mode main --variants \
    "chunked_scalar_butterfly$(archs chunked_simd_butterfly_ "_$form"),chunked_scalar_pext"
  files spaced_kmer_extract_packed_checked_spans
  figure "S-xp${suffix}" ./plot/figures/plot_spaced_spans.py "${args[@]}" --mode main --variants \
    "bytewise_scalar_butterfly$(archs bytewise_simd_butterfly_ "_$form"),bytewise_scalar_pext"

  # S-fl: for_each_kmer() and for_each_spaced_kmer() over the input length.
  files for_each_scaling
  figure "S-fl${suffix}" ./plot/figures/plot_scaling.py "${args[@]}" --grid all --min-length 64 \
    --callback "$form"
done

# S-sv: single k-mers and SIMD vectors side by side, with a panel per arch, as S-la and S-ce below.
files spaced_kmer_extract_ascii_checked_single
both="$(archs chunked_simd_butterfly_ _scalars)$(archs chunked_simd_butterfly_ _vectors)"
figure S-sv ./plot/figures/plot_vectors_scalars_per_cpu.py "${args[@]}" --per technique --share-y \
  --variants "chunked_scalar_butterfly${both}" --scalar chunked_scalar_butterfly --short-labels \
  --common "chunked butterfly"

# S-cu: checked and unchecked side by side, from ASCII and from packed input.
for input in ascii packed; do
  figure "S-cu-${input}" ./plot/figures/plot_checked_vs_unchecked_grid.py "${dir_args[@]}" \
    --input "$input"
done

# ------------------------------------------------------------
# Supplement: encodings, layouts, bit extraction
# ------------------------------------------------------------

echo "Plotting the figures of the encodings, layouts, and bit extraction"

# S-la: the layouts, MSB and LSB, of the k-mers from ASCII.
files kmer_extract_ascii_checked
figure S-la ./plot/figures/plot_conventions_per_cpu.py "${args[@]}" --vary layout --per technique \
  --share-y --variants "chunked_scalar$(archs chunked_simd_ _scalars)" --short-labels \
  --common "chunked, per layout"

# S-ce: the encodings, ACGT and ACTG, of the packing.
files sequence_pack_unchecked
figure S-ce ./plot/figures/plot_conventions_per_cpu.py "${args[@]}" --vary encoding --per technique \
  --variants "butterfly_scalar$(archs "${DEFAULT_PACKER}_" "")" --short-labels

# S-bw, S-bb, S-bo: the bit extraction over the weight and over the blocks of the mask, and the
# means of both, on a log scale, as the variants differ by orders of magnitude.
BIT_EXTRACT="bit_loop,byte_lookup,butterfly,pext,block_shift,block_shift_unrolled2"
BIT_EXTRACT+=",block_shift_unrolled4,block_shift_unrolled8"
for spec in "S-bw weights" "S-bb blocks"; do
  read -r name cases <<< "$spec"
  SCALE=log figure "$name" "${LINES[@]}" --split-compilers --suite "bit_extract_${cases}" \
    --variants "$BIT_EXTRACT"
done
build_file_args bit_extract_weights.csv bit_extract_blocks.csv
SCALE=log figure S-bo "${BARS[@]}" "${args[@]}" --variants "$BIT_EXTRACT" --whiskers \
  --suite bit_extract_weights --panel-title "Mean over the mask weights" \
  --suite bit_extract_blocks --panel-title "Mean over the numbers of blocks" \
  --arrange column --panel-height 3.4 --title "Bit extraction"

# ------------------------------------------------------------
# Supplement: existing methods
# ------------------------------------------------------------

echo "Plotting the figures of the existing methods"

# S-dh: DuoHash, for the runs that have it, whose results do not depend on the mode, next to the
# sink folders, see results/README.md.
args_duohash=()
for run in "${RUNS[@]}"; do
  f="${ROOT}/${run}/DuoHash/best_of_3.csv"
  if [[ -f "$f" ]]; then
    args_duohash+=( --file "$f" )
  else
    warn "DuoHash/best_of_3.csv missing for ${run}, leaving it out of the DuoHash figures"
  fi
done
if ((${#args_duohash[@]} > 0)); then
  figure S-dh "${BARS[@]}" "${args_duohash[@]}" \
    --variants "naive,FSH,ISSH,FSH_multi,MISSH_v1,MISSH_col,MISSH_row" \
    --suite duohash_single --panel-title "One mask (the first)" \
    --suite duohash_multi --panel-title "All 9 masks" --width 15.6 --group-gap 2.6 \
    --title "Spaced k-mers with DuoHash, W22L31"
fi

# S-cl: the k-mer loop of CLARK, as it is and improved.
files kmer_clark
figure S-cl "${BARS[@]}" "${args[@]}" --variants "clark_original,clark_improved"

# ------------------------------------------------------------
# Tables, numbers, and the figure of the default algorithms
# ------------------------------------------------------------

echo "Writing the tables and numbers, and plotting the default algorithms"

# S-pf: the default algorithm through for_each_kmer() and for_each_spaced_kmer(), and the fastest
# variant as a direct call, from ASCII, the data of S-tp and S-tp-vectors, with one k-mer per call
# and with SIMD vectors.
figure S-pf ./plot/figures/plot_picks.py "${dir_args[@]}"

# S-pp: the same from packed input, the data of S-tp-packed and S-tp-packed-vectors.
figure S-pp ./plot/figures/plot_picks.py "${dir_args[@]}" --input packed

# S-pm: the same for the k-mers from ASCII, in each mode.
figure S-pm ./plot/figures/plot_picks.py "${dir_args[@]}" --modes

# S-tp, S-tp-vectors, S-tp-packed, S-tp-packed-vectors, S-tm, S-ge, S-dr, the detail tables S-td-*,
# and the numbers that the text quotes.
run_job noted_call tables python ./plot/figures/manuscript_numbers.py "${table_args[@]}" --out-dir "$OUT" \
  --csv-dir "${OUT}/tables"

# ------------------------------------------------------------
# Notes
# ------------------------------------------------------------

wait

if [[ -s "$NOTES" ]]; then
  echo "Notes of the figures:"
  sort -u "$NOTES" | sed 's/^/  /'
fi
finish_jobs
