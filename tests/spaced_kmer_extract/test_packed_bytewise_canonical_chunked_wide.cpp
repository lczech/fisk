#include "fisk/bit_extract/bit_extract.hpp"
#include "fisk/bit_extract/simd.hpp"
#include "fisk/core/types.hpp"
#include "fisk/simd/avx2.hpp"
#include "fisk/simd/scalar.hpp"
#include "fisk/spaced_kmer_extract/packed_bytewise_scalar.hpp"
#include "fisk/spaced_kmer_extract/packed_bytewise_simd.hpp"
#include "spaced_kmer_extract/chunked_canonical_common.hpp"
#include "testing.hpp"

using namespace fisk;

// The functions for the canonical spaced k-mers from packed input of packed_bytewise_scalar.hpp and
// packed_bytewise_simd.hpp, for spans above 32, and their errors, see
// spaced_kmer_extract/chunked_canonical_common.hpp: each mode with some of the families and one
// Layout, as each compiles the loops once more, see
// test_packed_bytewise_{scalar,simd}_canonical_chunked*.cpp for spans up to 32.

// =================================================================================================
//     Helpers
// =================================================================================================

using ScalarFamily = CanonicalPackedScalarFamily<BitExtractBitLoop>;
template <SimdArch Simd>
using SimdFamily = CanonicalPackedSimdFamily<BitExtractKernelButterfly<Simd>>;
using ChunkSizes = SpacedFwRcPackedChunkSizes;

// Checks the functions of `Family` for unchecked or checked input, `Checked`, with `Validity` for
// checked input, in `L`, see check_spaced_canonical_chunked_wide().
template <typename Family, bool Checked, CanonicalValidity Validity, Layout L>
static void check_functions()
{
    check_spaced_canonical_chunked_wide<
        Family, Checked, Validity, ChunkSizes, kDefaultPackedChunkSize, Encoding::kACGT, L
    >();
}

// =================================================================================================
//     Spans above 32
// =================================================================================================

TEST(SpacedKmerExtractPackedBytewiseCanonicalChunked, UncheckedWideScalar)
{
    check_functions<ScalarFamily, false, CanonicalValidity::kBothStrands, Layout::kMSB>();
}

TEST(SpacedKmerExtractPackedBytewiseCanonicalChunked, CheckedBothStrandsWideScalar)
{
    check_functions<ScalarFamily, true, CanonicalValidity::kBothStrands, Layout::kMSB>();
}

TEST(SpacedKmerExtractPackedBytewiseCanonicalChunked, CheckedEitherStrandWideScalar)
{
    check_functions<ScalarFamily, true, CanonicalValidity::kEitherStrand, Layout::kLSB>();
}

TEST(SpacedKmerExtractPackedBytewiseCanonicalChunked, CheckedBothStrandsWideSimdScalar)
{
    check_functions<SimdFamily<SimdScalar>, true, CanonicalValidity::kBothStrands, Layout::kMSB>();
}

#if defined(FISK_HAS_AVX2)
TEST(SpacedKmerExtractPackedBytewiseCanonicalChunked, CheckedEitherStrandWideAvx2)
{
    check_functions<SimdFamily<SimdAVX2>, true, CanonicalValidity::kEitherStrand, Layout::kLSB>();
}
#endif

// =================================================================================================
//     Errors
// =================================================================================================

TEST(SpacedKmerExtractPackedBytewiseCanonicalChunked, ErrorContract)
{
    check_spaced_canonical_chunked_throws<
        ScalarFamily, true, CanonicalValidity::kEitherStrand, 128
    >();
    check_spaced_canonical_chunked_throws<
        SimdFamily<SimdScalar>, false, CanonicalValidity::kBothStrands, 128
    >();
}
