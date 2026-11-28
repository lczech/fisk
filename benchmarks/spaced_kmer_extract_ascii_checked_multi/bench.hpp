#pragma once

#include <cstddef>
#include <cstdint>
#include <ostream>
#include <string>
#include <vector>

#include "fisk/spaced_kmer_extract/ascii_rolling_simd.hpp"
#include "fisk/spaced_kmer_extract/mask.hpp"
#include "fisk/core/kmer_spaced.hpp"
#include "fisk/simd/scalar.hpp"
#include "fisk/simd/sse2.hpp"
#include "fisk/simd/avx2.hpp"
#include "fisk/simd/avx512.hpp"
#include "fisk/simd/neon.hpp"
#include "chunked.hpp"
#include "seq_data.hpp"
#include "sink.hpp"
#include "spaced_masks.hpp"

/**
 * @brief Benchmark spaced k-mer extract with multiple masks at once.
 */
void bench_spaced_kmer_extract_ascii_checked_multi(
    std::vector<InputSequence> const& sequences,
    std::vector<std::vector<std::string>> const& multi_masks,
    std::ostream& csv_os
);

// Kernels compared above, each defined in its own translation unit (var_*.cpp). Each one takes,
// alongside the sequence, the piece of per-mask-set setup it needs (which carries the span k) --
// prepared once per mask set in bench.cpp and threaded in here, so that setup cost never enters
// the timed region. Guarded to match the ISA availability of the kernel each one benchmarks (see
// fisk/util/intrinsics.hpp). The ones taking spaced k-mer masks are overloaded for both Layouts,
// defined in var_*_msb.cpp and var_*_lsb.cpp, respectively. They hand their masks or kernels on
// as a span of fixed size, see dispatch_static_span(), and create their sink inside of it.
//
// The SIMD ones take their spaced k-mers either as vectors (`_vectors`), or one at a time with
// for_each_valid_lane() (`_scalars`). The `_vectors` ones consume only their valid lanes, see
// consume_valid_lanes() (sink.hpp), so that all variants sum the same spaced k-mers and share one
// suite.run().
std::uint64_t run_var_naive_msb(
    InputSequence const& seq,
    std::size_t k,
    std::vector<std::vector<std::size_t>> const& naive_masks,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_naive_lsb(
    InputSequence const& seq,
    std::size_t k,
    std::vector<std::vector<std::size_t>> const& naive_masks,
    SinkBuffer& sink_buffer
);

std::uint64_t run_var_rolling_scalar_bit_loop(
    InputSequence const& seq,
    std::vector<fisk::SpacedKmerMask<fisk::Layout::kMSB, fisk::BitExtractMask>> const& masks,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_scalar_bit_loop(
    InputSequence const& seq,
    std::vector<fisk::SpacedKmerMask<fisk::Layout::kLSB, fisk::BitExtractMask>> const& masks,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_scalar_byte_lookup(
    InputSequence const& seq,
    std::vector<fisk::SpacedKmerMask<fisk::Layout::kMSB, fisk::BitExtractMask>> const& masks,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_scalar_byte_lookup(
    InputSequence const& seq,
    std::vector<fisk::SpacedKmerMask<fisk::Layout::kLSB, fisk::BitExtractMask>> const& masks,
    SinkBuffer& sink_buffer
);
#if defined(FISK_HAS_BMI2)
std::uint64_t run_var_rolling_scalar_pext(
    InputSequence const& seq,
    std::vector<fisk::SpacedKmerMask<fisk::Layout::kMSB, fisk::BitExtractMask>> const& masks,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_scalar_pext(
    InputSequence const& seq,
    std::vector<fisk::SpacedKmerMask<fisk::Layout::kLSB, fisk::BitExtractMask>> const& masks,
    SinkBuffer& sink_buffer
);
#endif

std::uint64_t run_var_rolling_scalar_block_shift(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kMSB, fisk::BitExtractBlockShiftMask>
    > const& masks,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_scalar_block_shift(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kLSB, fisk::BitExtractBlockShiftMask>
    > const& masks,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_scalar_block_shift_unrolled2(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kMSB, fisk::BitExtractBlockShiftMask>
    > const& masks,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_scalar_block_shift_unrolled2(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kLSB, fisk::BitExtractBlockShiftMask>
    > const& masks,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_scalar_block_shift_unrolled4(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kMSB, fisk::BitExtractBlockShiftMask>
    > const& masks,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_scalar_block_shift_unrolled4(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kLSB, fisk::BitExtractBlockShiftMask>
    > const& masks,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_scalar_block_shift_unrolled8(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kMSB, fisk::BitExtractBlockShiftMask>
    > const& masks,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_scalar_block_shift_unrolled8(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kLSB, fisk::BitExtractBlockShiftMask>
    > const& masks,
    SinkBuffer& sink_buffer
);

std::uint64_t run_var_rolling_scalar_butterfly(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kMSB, fisk::BitExtractButterflyMask>
    > const& masks,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_scalar_butterfly(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kLSB, fisk::BitExtractButterflyMask>
    > const& masks,
    SinkBuffer& sink_buffer
);

std::uint64_t run_var_rolling_simd_butterfly_scalar_vectors(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kMSB, fisk::BitExtractKernelButterfly<fisk::SimdScalar>>
    > const& kernels,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_simd_butterfly_scalar_scalars(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kMSB, fisk::BitExtractKernelButterfly<fisk::SimdScalar>>
    > const& kernels,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_simd_butterfly_scalar_vectors(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kLSB, fisk::BitExtractKernelButterfly<fisk::SimdScalar>>
    > const& kernels,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_simd_butterfly_scalar_scalars(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kLSB, fisk::BitExtractKernelButterfly<fisk::SimdScalar>>
    > const& kernels,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_simd_block_shift_scalar_vectors(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kMSB, fisk::BitExtractKernelBlockShift<fisk::SimdScalar>>
    > const& kernels,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_simd_block_shift_scalar_scalars(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kMSB, fisk::BitExtractKernelBlockShift<fisk::SimdScalar>>
    > const& kernels,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_simd_block_shift_scalar_vectors(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kLSB, fisk::BitExtractKernelBlockShift<fisk::SimdScalar>>
    > const& kernels,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_simd_block_shift_scalar_scalars(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kLSB, fisk::BitExtractKernelBlockShift<fisk::SimdScalar>>
    > const& kernels,
    SinkBuffer& sink_buffer
);

#if defined(FISK_HAS_SSE2)
std::uint64_t run_var_rolling_simd_butterfly_sse2_vectors(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kMSB, fisk::BitExtractKernelButterfly<fisk::SimdSSE2>>
    > const& kernels,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_simd_butterfly_sse2_scalars(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kMSB, fisk::BitExtractKernelButterfly<fisk::SimdSSE2>>
    > const& kernels,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_simd_butterfly_sse2_vectors(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kLSB, fisk::BitExtractKernelButterfly<fisk::SimdSSE2>>
    > const& kernels,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_simd_butterfly_sse2_scalars(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kLSB, fisk::BitExtractKernelButterfly<fisk::SimdSSE2>>
    > const& kernels,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_simd_block_shift_sse2_vectors(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kMSB, fisk::BitExtractKernelBlockShift<fisk::SimdSSE2>>
    > const& kernels,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_simd_block_shift_sse2_scalars(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kMSB, fisk::BitExtractKernelBlockShift<fisk::SimdSSE2>>
    > const& kernels,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_simd_block_shift_sse2_vectors(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kLSB, fisk::BitExtractKernelBlockShift<fisk::SimdSSE2>>
    > const& kernels,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_simd_block_shift_sse2_scalars(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kLSB, fisk::BitExtractKernelBlockShift<fisk::SimdSSE2>>
    > const& kernels,
    SinkBuffer& sink_buffer
);
#endif

#if defined(FISK_HAS_AVX2)
std::uint64_t run_var_rolling_simd_butterfly_avx2_vectors(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kMSB, fisk::BitExtractKernelButterfly<fisk::SimdAVX2>>
    > const& kernels,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_simd_butterfly_avx2_scalars(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kMSB, fisk::BitExtractKernelButterfly<fisk::SimdAVX2>>
    > const& kernels,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_simd_butterfly_avx2_vectors(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kLSB, fisk::BitExtractKernelButterfly<fisk::SimdAVX2>>
    > const& kernels,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_simd_butterfly_avx2_scalars(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kLSB, fisk::BitExtractKernelButterfly<fisk::SimdAVX2>>
    > const& kernels,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_simd_block_shift_avx2_vectors(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kMSB, fisk::BitExtractKernelBlockShift<fisk::SimdAVX2>>
    > const& kernels,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_simd_block_shift_avx2_scalars(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kMSB, fisk::BitExtractKernelBlockShift<fisk::SimdAVX2>>
    > const& kernels,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_simd_block_shift_avx2_vectors(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kLSB, fisk::BitExtractKernelBlockShift<fisk::SimdAVX2>>
    > const& kernels,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_simd_block_shift_avx2_scalars(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kLSB, fisk::BitExtractKernelBlockShift<fisk::SimdAVX2>>
    > const& kernels,
    SinkBuffer& sink_buffer
);
#endif

#if defined(FISK_HAS_AVX512)
std::uint64_t run_var_rolling_simd_butterfly_avx512_vectors(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kMSB, fisk::BitExtractKernelButterfly<fisk::SimdAVX512>>
    > const& kernels,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_simd_butterfly_avx512_scalars(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kMSB, fisk::BitExtractKernelButterfly<fisk::SimdAVX512>>
    > const& kernels,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_simd_butterfly_avx512_vectors(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kLSB, fisk::BitExtractKernelButterfly<fisk::SimdAVX512>>
    > const& kernels,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_simd_butterfly_avx512_scalars(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kLSB, fisk::BitExtractKernelButterfly<fisk::SimdAVX512>>
    > const& kernels,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_simd_block_shift_avx512_vectors(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kMSB, fisk::BitExtractKernelBlockShift<fisk::SimdAVX512>>
    > const& kernels,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_simd_block_shift_avx512_scalars(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kMSB, fisk::BitExtractKernelBlockShift<fisk::SimdAVX512>>
    > const& kernels,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_simd_block_shift_avx512_vectors(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kLSB, fisk::BitExtractKernelBlockShift<fisk::SimdAVX512>>
    > const& kernels,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_simd_block_shift_avx512_scalars(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kLSB, fisk::BitExtractKernelBlockShift<fisk::SimdAVX512>>
    > const& kernels,
    SinkBuffer& sink_buffer
);
#endif

#if defined(FISK_HAS_NEON)
std::uint64_t run_var_rolling_simd_butterfly_neon_vectors(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kMSB, fisk::BitExtractKernelButterfly<fisk::SimdNEON>>
    > const& kernels,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_simd_butterfly_neon_scalars(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kMSB, fisk::BitExtractKernelButterfly<fisk::SimdNEON>>
    > const& kernels,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_simd_butterfly_neon_vectors(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kLSB, fisk::BitExtractKernelButterfly<fisk::SimdNEON>>
    > const& kernels,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_simd_butterfly_neon_scalars(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kLSB, fisk::BitExtractKernelButterfly<fisk::SimdNEON>>
    > const& kernels,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_simd_block_shift_neon_vectors(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kMSB, fisk::BitExtractKernelBlockShift<fisk::SimdNEON>>
    > const& kernels,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_simd_block_shift_neon_scalars(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kMSB, fisk::BitExtractKernelBlockShift<fisk::SimdNEON>>
    > const& kernels,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_simd_block_shift_neon_vectors(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kLSB, fisk::BitExtractKernelBlockShift<fisk::SimdNEON>>
    > const& kernels,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_simd_block_shift_neon_scalars(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kLSB, fisk::BitExtractKernelBlockShift<fisk::SimdNEON>>
    > const& kernels,
    SinkBuffer& sink_buffer
);
#endif

#if defined(FISK_HAS_BMI2)
std::uint64_t run_var_rolling_simd_pext_vectors(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kMSB, fisk::BitExtractKernelPext>
    > const& kernels,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_simd_pext_scalars(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kMSB, fisk::BitExtractKernelPext>
    > const& kernels,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_simd_pext_vectors(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kLSB, fisk::BitExtractKernelPext>
    > const& kernels,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_rolling_simd_pext_scalars(
    InputSequence const& seq,
    std::vector<
        fisk::SpacedKmerMask<fisk::Layout::kLSB, fisk::BitExtractKernelPext>
    > const& kernels,
    SinkBuffer& sink_buffer
);
#endif

// The chunked variants, see spaced_kmer_extract/ascii_chunked_scalar.hpp, each with a scratch
// of its own. The `_scalars` SIMD variants take the spaced k-mers out of the vectors with
// for_each_valid_lane(), the `_vectors` ones consume only their valid lanes, see
// consume_valid_lanes() (sink.hpp), so that their sums match the others.
#if defined(FISK_HAS_BMI2)
std::uint64_t run_var_chunked_scalar_pext(
    InputSequence const& seq,
    std::vector<PextMask<fisk::Layout::kMSB>> const& masks,
    ChunkedCheckedScratch<fisk::Layout::kMSB>& scratch,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_chunked_scalar_pext(
    InputSequence const& seq,
    std::vector<PextMask<fisk::Layout::kLSB>> const& masks,
    ChunkedCheckedScratch<fisk::Layout::kLSB>& scratch,
    SinkBuffer& sink_buffer
);
#endif
std::uint64_t run_var_chunked_scalar_butterfly(
    InputSequence const& seq,
    std::vector<ButterflyMask<fisk::Layout::kMSB>> const& masks,
    ChunkedCheckedScratch<fisk::Layout::kMSB>& scratch,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_chunked_scalar_butterfly(
    InputSequence const& seq,
    std::vector<ButterflyMask<fisk::Layout::kLSB>> const& masks,
    ChunkedCheckedScratch<fisk::Layout::kLSB>& scratch,
    SinkBuffer& sink_buffer
);
#if defined(FISK_HAS_SSE2)
std::uint64_t run_var_chunked_simd_butterfly_sse2_scalars(
    InputSequence const& seq,
    std::vector<ButterflyKernel<fisk::Layout::kMSB, fisk::SimdSSE2>> const& masks,
    ChunkedCheckedScratch<fisk::Layout::kMSB>& scratch,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_chunked_simd_butterfly_sse2_scalars(
    InputSequence const& seq,
    std::vector<ButterflyKernel<fisk::Layout::kLSB, fisk::SimdSSE2>> const& masks,
    ChunkedCheckedScratch<fisk::Layout::kLSB>& scratch,
    SinkBuffer& sink_buffer
);
#endif
#if defined(FISK_HAS_AVX2)
std::uint64_t run_var_chunked_simd_butterfly_avx2_scalars(
    InputSequence const& seq,
    std::vector<ButterflyKernel<fisk::Layout::kMSB, fisk::SimdAVX2>> const& masks,
    ChunkedCheckedScratch<fisk::Layout::kMSB>& scratch,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_chunked_simd_butterfly_avx2_scalars(
    InputSequence const& seq,
    std::vector<ButterflyKernel<fisk::Layout::kLSB, fisk::SimdAVX2>> const& masks,
    ChunkedCheckedScratch<fisk::Layout::kLSB>& scratch,
    SinkBuffer& sink_buffer
);
#endif
#if defined(FISK_HAS_AVX512)
std::uint64_t run_var_chunked_simd_butterfly_avx512_scalars(
    InputSequence const& seq,
    std::vector<ButterflyKernel<fisk::Layout::kMSB, fisk::SimdAVX512>> const& masks,
    ChunkedCheckedScratch<fisk::Layout::kMSB>& scratch,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_chunked_simd_butterfly_avx512_scalars(
    InputSequence const& seq,
    std::vector<ButterflyKernel<fisk::Layout::kLSB, fisk::SimdAVX512>> const& masks,
    ChunkedCheckedScratch<fisk::Layout::kLSB>& scratch,
    SinkBuffer& sink_buffer
);
#endif
#if defined(FISK_HAS_NEON)
std::uint64_t run_var_chunked_simd_butterfly_neon_scalars(
    InputSequence const& seq,
    std::vector<ButterflyKernel<fisk::Layout::kMSB, fisk::SimdNEON>> const& masks,
    ChunkedCheckedScratch<fisk::Layout::kMSB>& scratch,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_chunked_simd_butterfly_neon_scalars(
    InputSequence const& seq,
    std::vector<ButterflyKernel<fisk::Layout::kLSB, fisk::SimdNEON>> const& masks,
    ChunkedCheckedScratch<fisk::Layout::kLSB>& scratch,
    SinkBuffer& sink_buffer
);
#endif
std::uint64_t run_var_chunked_simd_butterfly_scalar_scalars(
    InputSequence const& seq,
    std::vector<ButterflyKernel<fisk::Layout::kMSB, fisk::SimdScalar>> const& masks,
    ChunkedCheckedScratch<fisk::Layout::kMSB>& scratch,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_chunked_simd_butterfly_scalar_scalars(
    InputSequence const& seq,
    std::vector<ButterflyKernel<fisk::Layout::kLSB, fisk::SimdScalar>> const& masks,
    ChunkedCheckedScratch<fisk::Layout::kLSB>& scratch,
    SinkBuffer& sink_buffer
);
#if defined(FISK_HAS_SSE2)
std::uint64_t run_var_chunked_simd_butterfly_sse2_vectors(
    InputSequence const& seq,
    std::vector<ButterflyKernel<fisk::Layout::kMSB, fisk::SimdSSE2>> const& masks,
    ChunkedCheckedScratch<fisk::Layout::kMSB>& scratch,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_chunked_simd_butterfly_sse2_vectors(
    InputSequence const& seq,
    std::vector<ButterflyKernel<fisk::Layout::kLSB, fisk::SimdSSE2>> const& masks,
    ChunkedCheckedScratch<fisk::Layout::kLSB>& scratch,
    SinkBuffer& sink_buffer
);
#endif
#if defined(FISK_HAS_AVX2)
std::uint64_t run_var_chunked_simd_butterfly_avx2_vectors(
    InputSequence const& seq,
    std::vector<ButterflyKernel<fisk::Layout::kMSB, fisk::SimdAVX2>> const& masks,
    ChunkedCheckedScratch<fisk::Layout::kMSB>& scratch,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_chunked_simd_butterfly_avx2_vectors(
    InputSequence const& seq,
    std::vector<ButterflyKernel<fisk::Layout::kLSB, fisk::SimdAVX2>> const& masks,
    ChunkedCheckedScratch<fisk::Layout::kLSB>& scratch,
    SinkBuffer& sink_buffer
);
#endif
#if defined(FISK_HAS_AVX512)
std::uint64_t run_var_chunked_simd_butterfly_avx512_vectors(
    InputSequence const& seq,
    std::vector<ButterflyKernel<fisk::Layout::kMSB, fisk::SimdAVX512>> const& masks,
    ChunkedCheckedScratch<fisk::Layout::kMSB>& scratch,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_chunked_simd_butterfly_avx512_vectors(
    InputSequence const& seq,
    std::vector<ButterflyKernel<fisk::Layout::kLSB, fisk::SimdAVX512>> const& masks,
    ChunkedCheckedScratch<fisk::Layout::kLSB>& scratch,
    SinkBuffer& sink_buffer
);
#endif
#if defined(FISK_HAS_NEON)
std::uint64_t run_var_chunked_simd_butterfly_neon_vectors(
    InputSequence const& seq,
    std::vector<ButterflyKernel<fisk::Layout::kMSB, fisk::SimdNEON>> const& masks,
    ChunkedCheckedScratch<fisk::Layout::kMSB>& scratch,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_chunked_simd_butterfly_neon_vectors(
    InputSequence const& seq,
    std::vector<ButterflyKernel<fisk::Layout::kLSB, fisk::SimdNEON>> const& masks,
    ChunkedCheckedScratch<fisk::Layout::kLSB>& scratch,
    SinkBuffer& sink_buffer
);
#endif
std::uint64_t run_var_chunked_simd_butterfly_scalar_vectors(
    InputSequence const& seq,
    std::vector<ButterflyKernel<fisk::Layout::kMSB, fisk::SimdScalar>> const& masks,
    ChunkedCheckedScratch<fisk::Layout::kMSB>& scratch,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_chunked_simd_butterfly_scalar_vectors(
    InputSequence const& seq,
    std::vector<ButterflyKernel<fisk::Layout::kLSB, fisk::SimdScalar>> const& masks,
    ChunkedCheckedScratch<fisk::Layout::kLSB>& scratch,
    SinkBuffer& sink_buffer
);