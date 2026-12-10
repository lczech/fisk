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

// The functions of packed_bytewise_simd.hpp for the canonical spaced k-mers from unchecked packed
// input for spans up to 32, see spaced_kmer_extract/chunked_canonical_common.hpp. The tests are
// split into test_packed_bytewise_simd_canonical_chunked_unchecked.cpp, _checked_both_strands.cpp,
// and _checked_either_strand.cpp, as each compiles the loops once more.

// =================================================================================================
//     Helpers
// =================================================================================================

// Checks the functions with the kernel `Kernel` in `L`, see check_spaced_canonical_chunked().
template <typename Kernel, Layout L>
static void check_kernel()
{
    check_spaced_canonical_chunked<
        CanonicalPackedSimdFamily<Kernel>, false, CanonicalValidity::kBothStrands,
        SpacedFwRcPackedChunkSizes, kDefaultPackedChunkSize, Encoding::kACGT, L
    >();
}

// Each arch with the butterfly kernel, see
// test_packed_bytewise_simd_canonical_chunked_checked_both_strands.cpp for the other kernel and
// layout.
template <SimdArch Simd>
static void check_arch()
{
    check_kernel<BitExtractKernelButterfly<Simd>, Layout::kLSB>();
}

// =================================================================================================
//     for_each_spaced_kmer_canonical_packed_unchecked_bytewise_simd()
// =================================================================================================

TEST(SpacedKmerExtractPackedBytewiseSimdCanonicalChunked, UncheckedScalar)
{
    check_arch<SimdScalar>();
}

#if defined(FISK_HAS_SSE2)
TEST(SpacedKmerExtractPackedBytewiseSimdCanonicalChunked, UncheckedSse2)
{
    check_arch<SimdSSE2>();
}
#endif

#if defined(FISK_HAS_AVX2)
TEST(SpacedKmerExtractPackedBytewiseSimdCanonicalChunked, UncheckedAvx2)
{
    check_arch<SimdAVX2>();
}
#endif

#if defined(FISK_HAS_AVX512)
TEST(SpacedKmerExtractPackedBytewiseSimdCanonicalChunked, UncheckedAvx512)
{
    check_arch<SimdAVX512>();
}
#endif

#if defined(FISK_HAS_NEON)
TEST(SpacedKmerExtractPackedBytewiseSimdCanonicalChunked, UncheckedNeon)
{
    check_arch<SimdNEON>();
}
#endif

#if defined(FISK_HAS_BMI2)
TEST(SpacedKmerExtractPackedBytewiseSimdCanonicalChunked, UncheckedPext)
{
    check_kernel<BitExtractKernelPext, Layout::kMSB>();
}
#endif
