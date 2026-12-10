#include "fisk/bit_extract/bit_extract.hpp"
#include "fisk/bit_extract/simd.hpp"
#include "fisk/core/types.hpp"
#include "fisk/simd/avx2.hpp"
#include "fisk/simd/scalar.hpp"
#include "fisk/spaced_kmer_extract/ascii_chunked_scalar.hpp"
#include "fisk/spaced_kmer_extract/ascii_chunked_simd.hpp"
#include "spaced_kmer_extract/chunked_canonical_common.hpp"
#include "testing.hpp"

using namespace fisk;

// The functions for the canonical spaced k-mers from ASCII input of ascii_chunked_scalar.hpp and
// ascii_chunked_simd.hpp, for spans above 32, and their errors, see
// spaced_kmer_extract/chunked_canonical_common.hpp: each mode with some of the families and one
// Layout, as each compiles the loops once more, see test_ascii_chunked_{scalar,simd}_canonical*.cpp
// for spans up to 32.

// =================================================================================================
//     Helpers
// =================================================================================================

using ScalarFamily = CanonicalAsciiScalarFamily<BitExtractBitLoop>;
template <SimdArch Simd>
using SimdFamily = CanonicalAsciiSimdFamily<BitExtractKernelButterfly<Simd>>;
using ChunkSizes = SpacedFwRcAsciiChunkSizes;

// Checks the functions of `Family` for unchecked or checked input, `Checked`, with `Validity` for
// checked input, in `L`, see check_spaced_canonical_chunked_wide().
template <typename Family, bool Checked, CanonicalValidity Validity, Layout L>
static void check_functions()
{
    check_spaced_canonical_chunked_wide<
        Family, Checked, Validity, ChunkSizes, kDefaultAsciiChunkSize, Encoding::kACGT, L
    >();
}

// =================================================================================================
//     Spans above 32
// =================================================================================================

TEST(SpacedKmerExtractAsciiChunkedCanonical, UncheckedWideScalar)
{
    check_functions<ScalarFamily, false, CanonicalValidity::kBothStrands, Layout::kLSB>();
}

TEST(SpacedKmerExtractAsciiChunkedCanonical, CheckedBothStrandsWideScalar)
{
    check_functions<ScalarFamily, true, CanonicalValidity::kBothStrands, Layout::kMSB>();
}

TEST(SpacedKmerExtractAsciiChunkedCanonical, CheckedEitherStrandWideScalar)
{
    check_functions<ScalarFamily, true, CanonicalValidity::kEitherStrand, Layout::kLSB>();
}

TEST(SpacedKmerExtractAsciiChunkedCanonical, CheckedEitherStrandWideSimdScalar)
{
    check_functions<SimdFamily<SimdScalar>, true, CanonicalValidity::kEitherStrand, Layout::kLSB>();
}

#if defined(FISK_HAS_AVX2)
TEST(SpacedKmerExtractAsciiChunkedCanonical, UncheckedWideAvx2)
{
    check_functions<SimdFamily<SimdAVX2>, false, CanonicalValidity::kBothStrands, Layout::kMSB>();
}

TEST(SpacedKmerExtractAsciiChunkedCanonical, CheckedEitherStrandWideAvx2)
{
    check_functions<SimdFamily<SimdAVX2>, true, CanonicalValidity::kEitherStrand, Layout::kMSB>();
}
#endif

// =================================================================================================
//     Errors
// =================================================================================================

TEST(SpacedKmerExtractAsciiChunkedCanonical, ErrorContract)
{
    check_spaced_canonical_chunked_throws<
        ScalarFamily, true, CanonicalValidity::kEitherStrand, 128
    >();
    check_spaced_canonical_chunked_throws<
        SimdFamily<SimdScalar>, false, CanonicalValidity::kBothStrands, 128
    >();
}
