#!/usr/bin/env bash
set -euo pipefail

# Make the figures and tables of the manuscript and its supplement, for the results of the barrier
# mode, into figures/Manuscript/. The files are named after their figure, e.g. M1a.png, as PNG, SVG
# and PDF (the formats are in PLOT_FORMATS, if set, such as "png"); the variants of each figure are
# listed here, in plot order; plot_summaries.sh has the plots of all others. The figures of the
# extraction come with one k-mer per call, and those named *-vectors with one SIMD vector of k-mers
# per call, where the scalar variants call back with one k-mer at a time as well. Some figures come
# in several arrangements. The tables, and the numbers that the text quotes, are made by
# manuscript_numbers.py, which also says where they use other modes.

# Change to top level of git repo.
# This ensures that the script can be called from any directory.
cd `git rev-parse --show-toplevel`
source plot/log.sh

# Silence some warnings
export QT_QPA_PLATFORM=xcb

SINK="barrier"

# The RUNS of the CPUs to show, and the functions to build the arguments of the plot calls.
source plot/runs.sh
source plot/jobs.sh

OUT="figures/Manuscript"
mkdir -p "$OUT"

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
figure_call() {
  local name="$1" ext="$2"
  shift 2
  noted_call "$name" "$@" --unit "$UNIT" --scale "$SCALE" --sink "$SINK" \
    --out "${OUT}/${name}.${ext}" &&
    mv "${OUT}/${name}_${SINK}_${UNIT}_${SCALE}.${ext}" "${OUT}/${name}.${ext}"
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
TABLE_CPUS=( "AMD_EPYC_9684X" "Intel_Core_7_240H" )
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
BARS=( ./plot/plot_bars_per_cpu.py --mode main --legend-outside )
LINES=( ./plot/plot_lines_per_cpu.py "${dir_args[@]}" )

# ------------------------------------------------------------
# Main text
# ------------------------------------------------------------

echo "Plotting the figures of the main text"

# M1-row, M1-column: for_each_kmer() and for_each_spaced_kmer() on the genome, from ASCII, one k-mer
# per call, in two arrangements.
files genome_sweep
GENOME_ARGS=(
  "${args[@]}" --input ascii --title "Human genome, checked, k = 31 and one mask of W22L31"
)
figure M1-row ./plot/plot_genome_sweep.py "${GENOME_ARGS[@]}" --arrange row
figure M1-column ./plot/plot_genome_sweep.py "${GENOME_ARGS[@]}" --arrange column --print-width 8.5

# M1d: spaced k-mers from ASCII, checked, over the span, with the default algorithm of
# for_each_spaced_kmer() on each CPU.
files spaced_kmer_extract_ascii_checked_spans
figure M1d ./plot/plot_spaced_spans.py "${args[@]}" --across-cpus

# M2: packing, in the convention of the external packers, for one column: the encoder of
# for_each_kmer() in the SIMD arch that it runs, and the fastest variant of each external packer in
# each run.
files sequence_pack_unchecked
PACK_ARGS=(
  "${args[@]}" --case-filter encoding=actg --case-filter layout=lsb
  --title "Packing ASCII into two-bit codes, unchecked, ACTG, LSB layout"
)
FASTDNA="fastdna_pext_unordered,fastdna_pext_unordered_unroll2,fastdna_pext_unordered_unroll4"
CUTE="cute_mul,cute_movemask"
figure M2 "${BARS[@]}" "${PACK_ARGS[@]}" --width 7.5 --print-width 8.5 \
  --variants "butterfly_scalar,direct_double_avx2,direct_double_neon,${FASTDNA},${CUTE}" \
  --rename "butterfly_scalar=Butterfly\nscalar" \
  --merge "DirectDouble\nAVX2 / Neon=direct_double_avx2+direct_double_neon" \
  --fastest "FastDNA=${FASTDNA//,/+}" --fastest "cute-\nnucleotides=${CUTE//,/+}"

# ------------------------------------------------------------
# Supplement: summaries of the extraction
# ------------------------------------------------------------

echo "Plotting the summaries of the extraction"

# M1a, M1b, M1c: the extraction from ASCII, checked: k-mers, spaced k-mers with one mask and with
# several.
files kmer_extract_ascii_checked
figure M1a "${BARS[@]}" "${args[@]}" --short-labels \
  --variants "rolling_scalar_table,chunked_scalar$(archs chunked_simd_ _scalars)" "${ROLLING[@]}"
SPACED_MAIN="naive,chunked_scalar_pext,chunked_scalar_butterfly"
SPACED_MAIN+="$(archs chunked_simd_butterfly_ _scalars)"
files spaced_kmer_extract_ascii_checked_single
figure M1b "${BARS[@]}" "${args[@]}" --short-labels --variants "$SPACED_MAIN"
files spaced_kmer_extract_ascii_checked_multi
figure M1c "${BARS[@]}" "${args[@]}" --short-labels --variants "$SPACED_MAIN"
# S-pk: packing, with all variants of the external packers and all SIMD archs.
PACKERS="butterfly_scalar$(archs direct_double_ "")"
figure S-pk "${BARS[@]}" "${PACK_ARGS[@]}" --variants "${PACKERS},${FASTDNA},${CUTE}"

# ------------------------------------------------------------
# Supplement: k-mers and spaced k-mers
# ------------------------------------------------------------

echo "Plotting the figures of the extraction"

# S-ke: the character encoders, rolling and re-extracting, over k, on a log scale, as the variants
# differ by orders of magnitude.
ENCODERS="rolling_scalar_ifs,rolling_scalar_switch,rolling_scalar_ascii,rolling_scalar_table"
ENCODERS+=",reextract_scalar_ifs,reextract_scalar_switch,reextract_scalar_ascii"
ENCODERS+=",reextract_scalar_table"
ENCODERS+=",chunked_scalar"
SCALE=log figure S-ke "${LINES[@]}" --split-compilers --suite kmer_extract_ascii_checked \
  --variants "$ENCODERS"

# The figures of both callback forms.
for form in scalars vectors; do
  suffix=""
  [[ "$form" == "vectors" ]] && suffix="-vectors"

  # S-ka, S-kp: k-mers from ASCII and from packed input, over k.
  figure "S-ka${suffix}" "${LINES[@]}" --suite kmer_extract_ascii_checked \
    --variants "rolling_scalar_table,chunked_scalar$(archs chunked_simd_ "_$form")" "${ROLLING[@]}"
  figure "S-kp${suffix}" "${LINES[@]}" --suite kmer_extract_packed_checked \
    --variants "rolling_scalar,bytewise_scalar$(archs bytewise_simd_ "_$form")"

  # S-ss, S-sm: spaced k-mers from ASCII, with one mask and with several.
  spaced="naive,rolling_scalar_block_shift_unrolled8$(archs rolling_simd_block_shift_ "_$form")"
  spaced+=",chunked_scalar_pext,chunked_scalar_butterfly$(archs chunked_simd_butterfly_ "_$form")"
  files spaced_kmer_extract_ascii_checked_single
  figure "S-ss${suffix}" ./plot/plot_case_summary.py "${args[@]}" --variants "$spaced" --columns 2
  files spaced_kmer_extract_ascii_checked_multi
  figure "S-sm${suffix}" ./plot/plot_case_summary.py "${args[@]}" --variants "$spaced" --columns 2

  # S-xa, S-xp: spaced k-mers from ASCII and from packed input, over the span.
  files spaced_kmer_extract_ascii_checked_spans
  figure "S-xa${suffix}" ./plot/plot_spaced_spans.py "${args[@]}" --mode main --variants \
    "chunked_scalar_pext,chunked_scalar_butterfly$(archs chunked_simd_butterfly_ "_$form")"
  files spaced_kmer_extract_packed_checked_spans
  figure "S-xp${suffix}" ./plot/plot_spaced_spans.py "${args[@]}" --mode main --variants \
    "bytewise_scalar_pext,bytewise_scalar_butterfly$(archs bytewise_simd_butterfly_ "_$form")"

  # S-fl: for_each_kmer() and for_each_spaced_kmer() over the input length.
  files for_each_scaling
  figure "S-fl${suffix}" ./plot/plot_scaling.py "${args[@]}" --grid all --min-length 64 \
    --callback "$form"
done

# S-sv: single k-mers and SIMD vectors side by side, by run (S-sv), and by technique (S-sv-cpus), as
# are S-la and S-ce below.
files spaced_kmer_extract_ascii_checked_single
both="$(archs chunked_simd_butterfly_ _scalars)$(archs chunked_simd_butterfly_ _vectors)"
vectors_args=(
  "${args[@]}" --variants "${both#,}" --short-labels --common "chunked butterfly"
)
figure S-sv ./plot/plot_vectors_scalars_per_cpu.py "${vectors_args[@]}"
figure S-sv-cpus ./plot/plot_vectors_scalars_per_cpu.py "${vectors_args[@]}" --per technique

# S-cu: checked and unchecked side by side, from ASCII and from packed input.
for input in ascii packed; do
  figure "S-cu-${input}" ./plot/plot_checked_vs_unchecked_grid.py "${dir_args[@]}" \
    --input "$input"
done

# S-fg: for_each_kmer() and for_each_spaced_kmer() on the genome, one k-mer per call.
files genome_sweep
figure S-fg ./plot/plot_genome_sweep.py "${args[@]}"

# ------------------------------------------------------------
# Supplement: encodings, layouts, bit extraction
# ------------------------------------------------------------

echo "Plotting the figures of the encodings, layouts, and bit extraction"

# S-la: the layouts, MSB and LSB, of the k-mers from ASCII.
files kmer_extract_ascii_checked
layout_args=(
  "${args[@]}" --mode main --vary layout
  --variants "rolling_scalar_table,chunked_scalar$(archs chunked_simd_ _scalars)" "${ROLLING[@]}"
)
figure S-la ./plot/plot_conventions_per_cpu.py "${layout_args[@]}"
figure S-la-cpus ./plot/plot_conventions_per_cpu.py "${layout_args[@]}" --per technique

# S-ce: the encodings, ACGT and ACTG, of the packing.
files sequence_pack_unchecked
encoding_args=(
  "${args[@]}" --mode main --vary encoding
  --variants "butterfly_scalar,fold_scalar,pext_scalar$(archs direct_double_ "")"
)
figure S-ce ./plot/plot_conventions_per_cpu.py "${encoding_args[@]}"
figure S-ce-cpus ./plot/plot_conventions_per_cpu.py "${encoding_args[@]}" --per technique

# S-bw, S-bb, S-bo: the bit extraction over the weight and over the blocks of the mask, and the
# means of both, on a log scale, as the variants differ by orders of magnitude.
BIT_EXTRACT="pext,bit_loop,byte_lookup,butterfly,block_shift,block_shift_unrolled2"
BIT_EXTRACT+=",block_shift_unrolled4,block_shift_unrolled8"
for spec in "S-bw weights" "S-bb blocks"; do
  read -r name cases <<< "$spec"
  SCALE=log figure "$name" "${LINES[@]}" --split-compilers --suite "bit_extract_${cases}" \
    --variants "$BIT_EXTRACT"
done
for cases in weights blocks; do
  files "bit_extract_${cases}"
  SCALE=log figure "S-bo-${cases}" "${BARS[@]}" "${args[@]}" --variants "$BIT_EXTRACT" --whiskers
done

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
  figure S-dh-single "${BARS[@]}" "${args_duohash[@]}" --suite duohash_single \
    --variants "naive,FSH,ISSH"
  figure S-dh-multi "${BARS[@]}" "${args_duohash[@]}" --suite duohash_multi \
    --variants "naive,FSH,ISSH,FSH_multi,MISSH_v1,MISSH_col,MISSH_row"
fi

# S-cl: the k-mer loop of CLARK, as it is and improved.
files kmer_clark
figure S-cl "${BARS[@]}" "${args[@]}" --variants "clark_original,clark_improved"

# ------------------------------------------------------------
# Tables, numbers, and the figure of the default algorithms
# ------------------------------------------------------------

echo "Writing the tables and numbers, and plotting the default algorithms"

# S-pf: the default algorithm and the fastest production variant, the data of S-tp.
figure S-pf ./plot/plot_picks.py "${dir_args[@]}"
figure S-pf-vectors ./plot/plot_picks.py "${dir_args[@]}" --callback vectors

# S-tp, S-tp-vectors, S-tm, S-ge, S-dr, the detail tables S-td-*, and the numbers that the text
# quotes.
run_job noted_call tables python ./plot/manuscript_numbers.py "${table_args[@]}" --out-dir "$OUT" \
  --csv-dir "${OUT}/tables"

# ------------------------------------------------------------
# PDFs and notes
# ------------------------------------------------------------

wait # every figure is on disk before converting svg -> pdf
for svg in "$OUT"/*.svg; do
  svg_to_pdf "$svg"
done

if [[ -s "$NOTES" ]]; then
  echo "Notes of the figures:"
  sort -u "$NOTES" | sed 's/^/  /'
fi
finish_jobs
