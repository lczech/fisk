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
// input with CanonicalValidity::kEitherStrand, with the ACTG encoding in kLSB, for spans up to 32,
// see spaced_kmer_extract/chunked_canonical_common.hpp: each arch with the butterfly kernel, see
// test_packed_bytewise_simd_canonical_chunked_checked_either_strand.cpp for ACGT.

// =================================================================================================
//     Helpers
// =================================================================================================

template <SimdArch Simd>
static void check_arch()
{
    check_spaced_canonical_chunked<
        CanonicalPackedSimdFamily<BitExtractKernelButterfly<Simd>>, true,
        CanonicalValidity::kEitherStrand, SpacedFwRcPackedChunkSizes, kDefaultPackedChunkSize,
        Encoding::kACTG, Layout::kLSB
    >();
}

// =================================================================================================
//     for_each_spaced_kmer_canonical_packed_checked_bytewise_simd()
// =================================================================================================

TEST(SpacedKmerExtractPackedBytewiseSimdCanonicalChunked, CheckedEitherStrandActgScalar)
{
    check_arch<SimdScalar>();
}

#if defined(FISK_HAS_SSE2)
TEST(SpacedKmerExtractPackedBytewiseSimdCanonicalChunked, CheckedEitherStrandActgSse2)
{
    check_arch<SimdSSE2>();
}
#endif

#if defined(FISK_HAS_AVX2)
TEST(SpacedKmerExtractPackedBytewiseSimdCanonicalChunked, CheckedEitherStrandActgAvx2)
{
    check_arch<SimdAVX2>();
}
#endif

#if defined(FISK_HAS_AVX512)
TEST(SpacedKmerExtractPackedBytewiseSimdCanonicalChunked, CheckedEitherStrandActgAvx512)
{
    check_arch<SimdAVX512>();
}
#endif

#if defined(FISK_HAS_NEON)
TEST(SpacedKmerExtractPackedBytewiseSimdCanonicalChunked, CheckedEitherStrandActgNeon)
{
    check_arch<SimdNEON>();
}
#endif
