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
// with CanonicalValidity::kEitherStrand, with the ACTG encoding in kLSB, for spans up to 32, see
// spaced_kmer_extract/chunked_canonical_common.hpp: each arch with the butterfly kernel, see
// test_ascii_chunked_simd_canonical_checked_either_strand.cpp for ACGT.

// =================================================================================================
//     Helpers
// =================================================================================================

template <SimdArch Simd>
static void check_arch()
{
    check_spaced_canonical_chunked<
        CanonicalAsciiSimdFamily<BitExtractKernelButterfly<Simd>>, true,
        CanonicalValidity::kEitherStrand, SpacedFwRcAsciiChunkSizes, kDefaultAsciiChunkSize,
        Encoding::kACTG, Layout::kLSB
    >();
}

// =================================================================================================
//     for_each_spaced_kmer_canonical_ascii_checked_chunked_simd()
// =================================================================================================

TEST(SpacedKmerExtractAsciiChunkedSimdCanonical, CheckedEitherStrandActgScalar)
{
    check_arch<SimdScalar>();
}

#if defined(FISK_HAS_SSE2)
TEST(SpacedKmerExtractAsciiChunkedSimdCanonical, CheckedEitherStrandActgSse2)
{
    check_arch<SimdSSE2>();
}
#endif

#if defined(FISK_HAS_AVX2)
TEST(SpacedKmerExtractAsciiChunkedSimdCanonical, CheckedEitherStrandActgAvx2)
{
    check_arch<SimdAVX2>();
}
#endif

#if defined(FISK_HAS_AVX512)
TEST(SpacedKmerExtractAsciiChunkedSimdCanonical, CheckedEitherStrandActgAvx512)
{
    check_arch<SimdAVX512>();
}
#endif

#if defined(FISK_HAS_NEON)
TEST(SpacedKmerExtractAsciiChunkedSimdCanonical, CheckedEitherStrandActgNeon)
{
    check_arch<SimdNEON>();
}
#endif
