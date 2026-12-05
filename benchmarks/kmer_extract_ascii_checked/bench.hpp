#pragma once

#include <cstddef>
#include <cstdint>
#include <ostream>
#include <string>
#include <vector>

#include "fisk/core/types.hpp"
#include "seq_data.hpp"
#include "sink.hpp"

// Scratch for the chunked variants, see kmer_extract/ascii_chunked_scalar.hpp.
using CheckedAcgtMsb = fisk::PackedSequenceWithValidity<fisk::Encoding::kACGT, fisk::Layout::kMSB>;
using CheckedAcgtLsb = fisk::PackedSequenceWithValidity<fisk::Encoding::kACGT, fisk::Layout::kLSB>;

/**
 * @brief Benchmark different implementations to extract and iterate all k-mers in a sequence.
 *
 * The main differences between functions are how the characters are encoded into two bit encoding
 * (ifs, switch, ascii mangling, lookup table), and full re-extraction of each k-mer (slow) vs
 * rolling between positions. All of them check the characters, and skip the k-mers with an invalid
 * one. The rolling_simd loops encode and check a block of characters at a time with their arch, and
 * hand out one k-mer at a time (`_scalars`). For ACGT, the chunked loops pack the sequence in chunks
 * with their validity, with DefaultWordEncoder, as for_each_kmer() does, and extract the valid
 * k-mers from those. Their `_scalars` SIMD variants take the valid k-mers out of the vectors with
 * for_each_valid_lane(); the `_vectors` variants consume only the valid lanes of the vectors, see
 * consume_valid_lanes() (sink.hpp), so that all sums match.
 */
void bench_kmer_extract_ascii_checked(
    std::vector<InputSequence> const& sequences,
    std::size_t k_min,
    std::size_t k_max,
    std::ostream& csv_os
);

// Test all valid k-mer sizes.
void bench_kmer_extract_ascii_checked(
    std::vector<InputSequence> const& sequences,
    std::ostream& csv_os
);

// Kernels compared above, each defined in its own translation unit (var_*.cpp). Each one
// constructs its own local Sink (see sink.hpp) via make_sink(sink_buffer), so that Sum's
// accumulation can still auto-vectorize the way plain `hash += kmer_value(kmer)` did before -- see
// the matching comment in bit_extract_weights/bench.hpp for why a Sink built elsewhere and passed
// in by reference would defeat that.
std::uint64_t run_var_chunked_scalar_acgt_msb(
    InputSequence const& seq,
    std::size_t k,
    CheckedAcgtMsb& scratch,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_chunked_simd_scalar_scalars_acgt_msb(
    InputSequence const& seq,
    std::size_t k,
    CheckedAcgtMsb& scratch,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_chunked_simd_scalar_scalars_acgt_lsb(
    InputSequence const& seq,
    std::size_t k,
    CheckedAcgtLsb& scratch,
    SinkBuffer& sink_buffer
);
#if defined(FISK_HAS_AVX2)
std::uint64_t run_var_chunked_simd_avx2_scalars_acgt_msb(
    InputSequence const& seq,
    std::size_t k,
    CheckedAcgtMsb& scratch,
    SinkBuffer& sink_buffer
);
#endif // FISK_HAS_AVX2
#if defined(FISK_HAS_AVX512)
std::uint64_t run_var_chunked_simd_avx512_scalars_acgt_msb(
    InputSequence const& seq,
    std::size_t k,
    CheckedAcgtMsb& scratch,
    SinkBuffer& sink_buffer
);
#endif // FISK_HAS_AVX512
#if defined(FISK_HAS_NEON)
std::uint64_t run_var_chunked_simd_neon_scalars_acgt_msb(
    InputSequence const& seq,
    std::size_t k,
    CheckedAcgtMsb& scratch,
    SinkBuffer& sink_buffer
);
#endif // FISK_HAS_NEON
std::uint64_t run_var_chunked_scalar_acgt_lsb(
    InputSequence const& seq,
    std::size_t k,
    CheckedAcgtLsb& scratch,
    SinkBuffer& sink_buffer
);
#if defined(FISK_HAS_AVX2)
std::uint64_t run_var_chunked_simd_avx2_scalars_acgt_lsb(
    InputSequence const& seq,
    std::size_t k,
    CheckedAcgtLsb& scratch,
    SinkBuffer& sink_buffer
);
#endif // FISK_HAS_AVX2
#if defined(FISK_HAS_AVX512)
std::uint64_t run_var_chunked_simd_avx512_scalars_acgt_lsb(
    InputSequence const& seq,
    std::size_t k,
    CheckedAcgtLsb& scratch,
    SinkBuffer& sink_buffer
);
#endif // FISK_HAS_AVX512
#if defined(FISK_HAS_NEON)
std::uint64_t run_var_chunked_simd_neon_scalars_acgt_lsb(
    InputSequence const& seq,
    std::size_t k,
    CheckedAcgtLsb& scratch,
    SinkBuffer& sink_buffer
);
#endif // FISK_HAS_NEON
#if defined(FISK_HAS_SSE2)
std::uint64_t run_var_chunked_simd_sse2_scalars_acgt_msb(
    InputSequence const& seq,
    std::size_t k,
    CheckedAcgtMsb& scratch,
    SinkBuffer& sink_buffer
);
#endif // FISK_HAS_SSE2
std::uint64_t run_var_chunked_simd_scalar_vectors_acgt_msb(
    InputSequence const& seq,
    std::size_t k,
    CheckedAcgtMsb& scratch,
    SinkBuffer& sink_buffer
);
#if defined(FISK_HAS_SSE2)
std::uint64_t run_var_chunked_simd_sse2_vectors_acgt_msb(
    InputSequence const& seq,
    std::size_t k,
    CheckedAcgtMsb& scratch,
    SinkBuffer& sink_buffer
);
#endif // FISK_HAS_SSE2
#if defined(FISK_HAS_AVX2)
std::uint64_t run_var_chunked_simd_avx2_vectors_acgt_msb(
    InputSequence const& seq,
    std::size_t k,
    CheckedAcgtMsb& scratch,
    SinkBuffer& sink_buffer
);
#endif // FISK_HAS_AVX2
#if defined(FISK_HAS_AVX512)
std::uint64_t run_var_chunked_simd_avx512_vectors_acgt_msb(
    InputSequence const& seq,
    std::size_t k,
    CheckedAcgtMsb& scratch,
    SinkBuffer& sink_buffer
);
#endif // FISK_HAS_AVX512
#if defined(FISK_HAS_NEON)
std::uint64_t run_var_chunked_simd_neon_vectors_acgt_msb(
    InputSequence const& seq,
    std::size_t k,
    CheckedAcgtMsb& scratch,
    SinkBuffer& sink_buffer
);
#endif // FISK_HAS_NEON
#if defined(FISK_HAS_SSE2)
std::uint64_t run_var_chunked_simd_sse2_scalars_acgt_lsb(
    InputSequence const& seq,
    std::size_t k,
    CheckedAcgtLsb& scratch,
    SinkBuffer& sink_buffer
);
#endif // FISK_HAS_SSE2
std::uint64_t run_var_chunked_simd_scalar_vectors_acgt_lsb(
    InputSequence const& seq,
    std::size_t k,
    CheckedAcgtLsb& scratch,
    SinkBuffer& sink_buffer
);
#if defined(FISK_HAS_SSE2)
std::uint64_t run_var_chunked_simd_sse2_vectors_acgt_lsb(
    InputSequence const& seq,
    std::size_t k,
    CheckedAcgtLsb& scratch,
    SinkBuffer& sink_buffer
);
#endif // FISK_HAS_SSE2
#if defined(FISK_HAS_AVX2)
std::uint64_t run_var_chunked_simd_avx2_vectors_acgt_lsb(
    InputSequence const& seq,
    std::size_t k,
    CheckedAcgtLsb& scratch,
    SinkBuffer& sink_buffer
);
#endif // FISK_HAS_AVX2
#if defined(FISK_HAS_AVX512)
std::uint64_t run_var_chunked_simd_avx512_vectors_acgt_lsb(
    InputSequence const& seq,
    std::size_t k,
    CheckedAcgtLsb& scratch,
    SinkBuffer& sink_buffer
);
#endif // FISK_HAS_AVX512
#if defined(FISK_HAS_NEON)
std::uint64_t run_var_chunked_simd_neon_vectors_acgt_lsb(
    InputSequence const& seq,
    std::size_t k,
    CheckedAcgtLsb& scratch,
    SinkBuffer& sink_buffer
);
#endif // FISK_HAS_NEON
std::uint64_t run_var_reextract_scalar_ifs_acgt_msb(
    InputSequence const& seq,
    std::size_t k,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_reextract_scalar_switch_acgt_msb(
    InputSequence const& seq,
    std::size_t k,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_reextract_scalar_table_acgt_msb(
    InputSequence const& seq,
    std::size_t k,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_reextract_scalar_ascii_acgt_msb(
    InputSequence const& seq,
    std::size_t k,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_scalar_ifs_acgt_msb(
    InputSequence const& seq,
    std::size_t k,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_scalar_switch_acgt_msb(
    InputSequence const& seq,
    std::size_t k,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_scalar_table_acgt_msb(
    InputSequence const& seq,
    std::size_t k,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_scalar_ascii_acgt_msb(
    InputSequence const& seq,
    std::size_t k,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_simd_scalar_scalars_acgt_msb(
    InputSequence const& seq,
    std::size_t k,
    SinkBuffer& sink_buffer
);
#if defined(FISK_HAS_SSE2)
std::uint64_t run_var_rolling_simd_sse2_scalars_acgt_msb(
    InputSequence const& seq,
    std::size_t k,
    SinkBuffer& sink_buffer
);
#endif
#if defined(FISK_HAS_AVX2)
std::uint64_t run_var_rolling_simd_avx2_scalars_acgt_msb(
    InputSequence const& seq,
    std::size_t k,
    SinkBuffer& sink_buffer
);
#endif
#if defined(FISK_HAS_AVX512)
std::uint64_t run_var_rolling_simd_avx512_scalars_acgt_msb(
    InputSequence const& seq,
    std::size_t k,
    SinkBuffer& sink_buffer
);
#endif
#if defined(FISK_HAS_NEON)
std::uint64_t run_var_rolling_simd_neon_scalars_acgt_msb(
    InputSequence const& seq,
    std::size_t k,
    SinkBuffer& sink_buffer
);
#endif

// Variants emitting Layout::kLSB, to compare against their MSB counterparts.
std::uint64_t run_var_reextract_scalar_ifs_acgt_lsb(
    InputSequence const& seq,
    std::size_t k,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_reextract_scalar_switch_acgt_lsb(
    InputSequence const& seq,
    std::size_t k,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_reextract_scalar_table_acgt_lsb(
    InputSequence const& seq,
    std::size_t k,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_reextract_scalar_ascii_acgt_lsb(
    InputSequence const& seq,
    std::size_t k,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_scalar_ifs_acgt_lsb(
    InputSequence const& seq,
    std::size_t k,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_scalar_switch_acgt_lsb(
    InputSequence const& seq,
    std::size_t k,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_scalar_table_acgt_lsb(
    InputSequence const& seq,
    std::size_t k,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_scalar_ascii_acgt_lsb(
    InputSequence const& seq,
    std::size_t k,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_simd_scalar_scalars_acgt_lsb(
    InputSequence const& seq,
    std::size_t k,
    SinkBuffer& sink_buffer
);
#if defined(FISK_HAS_SSE2)
std::uint64_t run_var_rolling_simd_sse2_scalars_acgt_lsb(
    InputSequence const& seq,
    std::size_t k,
    SinkBuffer& sink_buffer
);
#endif
#if defined(FISK_HAS_AVX2)
std::uint64_t run_var_rolling_simd_avx2_scalars_acgt_lsb(
    InputSequence const& seq,
    std::size_t k,
    SinkBuffer& sink_buffer
);
#endif
#if defined(FISK_HAS_AVX512)
std::uint64_t run_var_rolling_simd_avx512_scalars_acgt_lsb(
    InputSequence const& seq,
    std::size_t k,
    SinkBuffer& sink_buffer
);
#endif
#if defined(FISK_HAS_NEON)
std::uint64_t run_var_rolling_simd_neon_scalars_acgt_lsb(
    InputSequence const& seq,
    std::size_t k,
    SinkBuffer& sink_buffer
);
#endif

// Variants emitting Encoding::kACTG, to compare against their ACGT counterparts.
std::uint64_t run_var_rolling_scalar_ascii_actg_msb(
    InputSequence const& seq,
    std::size_t k,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_simd_scalar_scalars_actg_msb(
    InputSequence const& seq,
    std::size_t k,
    SinkBuffer& sink_buffer
);
#if defined(FISK_HAS_SSE2)
std::uint64_t run_var_rolling_simd_sse2_scalars_actg_msb(
    InputSequence const& seq,
    std::size_t k,
    SinkBuffer& sink_buffer
);
#endif
#if defined(FISK_HAS_AVX2)
std::uint64_t run_var_rolling_simd_avx2_scalars_actg_msb(
    InputSequence const& seq,
    std::size_t k,
    SinkBuffer& sink_buffer
);
#endif
#if defined(FISK_HAS_AVX512)
std::uint64_t run_var_rolling_simd_avx512_scalars_actg_msb(
    InputSequence const& seq,
    std::size_t k,
    SinkBuffer& sink_buffer
);
#endif
#if defined(FISK_HAS_NEON)
std::uint64_t run_var_rolling_simd_neon_scalars_actg_msb(
    InputSequence const& seq,
    std::size_t k,
    SinkBuffer& sink_buffer
);
#endif
