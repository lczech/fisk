#include "fisk/bit_extract/simd.hpp"
#include "fisk/core/types.hpp"
#include "fisk/simd/avx2.hpp"
#include "fisk/simd/avx512.hpp"
#include "fisk/simd/neon.hpp"
#include "fisk/simd/scalar.hpp"
#include "fisk/simd/sse2.hpp"
#include "fisk/spaced_kmer_extract/packed_bytewise_simd.hpp"
#include "spaced_kmer_extract/chunked_canonical_common.hpp"
#include "testing.hpp"

using namespace fisk;

// The functions of packed_bytewise_simd.hpp for the canonical spaced k-mers from checked packed
// input with CanonicalValidity::kBothStrands, for spans up to 32, see
// spaced_kmer_extract/chunked_canonical_common.hpp. The tests are split into
// test_packed_bytewise_simd_canonical_chunked_unchecked.cpp, _checked_both_strands.cpp, and
// _checked_either_strand.cpp, as each compiles the loops once more.

// =================================================================================================
//     Helpers
// =================================================================================================

// Checks the functions with the kernel `Kernel` in `L`, see check_spaced_canonical_chunked().
template <typename Kernel, Layout L>
static void check_kernel()
{
    check_spaced_canonical_chunked<
        CanonicalPackedSimdFamily<Kernel>, true, CanonicalValidity::kBothStrands,
        SpacedFwRcPackedChunkSizes, kDefaultPackedChunkSize, Encoding::kACGT, L
    >();
}

// Each arch with the block shift kernel, see
// test_packed_bytewise_simd_canonical_chunked_checked_either_strand.cpp for the other kernel and
// layout.
template <SimdArch Simd>
static void check_arch()
{
    check_kernel<BitExtractKernelBlockShift<Simd>, Layout::kMSB>();
}

// =================================================================================================
//     for_each_spaced_kmer_canonical_packed_checked_bytewise_simd()
// =================================================================================================

TEST(SpacedKmerExtractPackedBytewiseSimdCanonicalChunked, CheckedBothStrandsScalar)
{
    check_arch<SimdScalar>();
}

#if defined(FISK_HAS_SSE2)
TEST(SpacedKmerExtractPackedBytewiseSimdCanonicalChunked, CheckedBothStrandsSse2)
{
    check_arch<SimdSSE2>();
}
#endif

#if defined(FISK_HAS_AVX2)
TEST(SpacedKmerExtractPackedBytewiseSimdCanonicalChunked, CheckedBothStrandsAvx2)
{
    check_arch<SimdAVX2>();
}
#endif

#if defined(FISK_HAS_AVX512)
TEST(SpacedKmerExtractPackedBytewiseSimdCanonicalChunked, CheckedBothStrandsAvx512)
{
    check_arch<SimdAVX512>();
}
#endif

#if defined(FISK_HAS_NEON)
TEST(SpacedKmerExtractPackedBytewiseSimdCanonicalChunked, CheckedBothStrandsNeon)
{
    check_arch<SimdNEON>();
}
#endif

#if defined(FISK_HAS_BMI2)
TEST(SpacedKmerExtractPackedBytewiseSimdCanonicalChunked, CheckedBothStrandsPext)
{
    check_kernel<BitExtractKernelPext, Layout::kLSB>();
}
#endif
