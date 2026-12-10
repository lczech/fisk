#include "fisk/bit_extract/simd.hpp"
#include "fisk/core/types.hpp"
#include "fisk/simd/avx2.hpp"
#include "fisk/simd/avx512.hpp"
#include "fisk/simd/neon.hpp"
#include "fisk/simd/scalar.hpp"
#include "fisk/simd/sse2.hpp"
#include "fisk/spaced_kmer_extract/ascii_chunked_simd.hpp"
#include "spaced_kmer_extract/chunked_canonical_common.hpp"
#include "testing.hpp"

using namespace fisk;

// The functions of ascii_chunked_simd.hpp for the canonical spaced k-mers from checked ASCII input
// with CanonicalValidity::kEitherStrand, for spans up to 32, see
// spaced_kmer_extract/chunked_canonical_common.hpp. The tests are split into
// test_ascii_chunked_simd_canonical_unchecked.cpp, _checked_both_strands.cpp, and
// _checked_either_strand.cpp, as each compiles the loops once more.

// =================================================================================================
//     Helpers
// =================================================================================================

// Checks the functions with the kernel `Kernel` in `L`, see check_spaced_canonical_chunked().
template <typename Kernel, Layout L>
static void check_kernel()
{
    check_spaced_canonical_chunked<
        CanonicalAsciiSimdFamily<Kernel>, true, CanonicalValidity::kEitherStrand,
        SpacedFwRcAsciiChunkSizes, kDefaultAsciiChunkSize, Encoding::kACGT, L
    >();
}

// Each arch with the butterfly kernel, see test_ascii_chunked_simd_canonical_unchecked.cpp for the
// other kernel and layout.
template <SimdArch Simd>
static void check_arch()
{
    check_kernel<BitExtractKernelButterfly<Simd>, Layout::kMSB>();
}

// =================================================================================================
//     for_each_spaced_kmer_canonical_ascii_checked_chunked_simd()
// =================================================================================================

TEST(SpacedKmerExtractAsciiChunkedSimdCanonical, CheckedEitherStrandScalar)
{
    check_arch<SimdScalar>();
}

#if defined(FISK_HAS_SSE2)
TEST(SpacedKmerExtractAsciiChunkedSimdCanonical, CheckedEitherStrandSse2)
{
    check_arch<SimdSSE2>();
}
#endif

#if defined(FISK_HAS_AVX2)
TEST(SpacedKmerExtractAsciiChunkedSimdCanonical, CheckedEitherStrandAvx2)
{
    check_arch<SimdAVX2>();
}
#endif

#if defined(FISK_HAS_AVX512)
TEST(SpacedKmerExtractAsciiChunkedSimdCanonical, CheckedEitherStrandAvx512)
{
    check_arch<SimdAVX512>();
}
#endif

#if defined(FISK_HAS_NEON)
TEST(SpacedKmerExtractAsciiChunkedSimdCanonical, CheckedEitherStrandNeon)
{
    check_arch<SimdNEON>();
}
#endif

#if defined(FISK_HAS_BMI2)
TEST(SpacedKmerExtractAsciiChunkedSimdCanonical, CheckedEitherStrandPext)
{
    check_kernel<BitExtractKernelPext, Layout::kLSB>();
}
#endif
