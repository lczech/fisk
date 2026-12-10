#include "fisk/bit_extract/simd.hpp"
#include "fisk/core/types.hpp"
#include "fisk/simd/avx2.hpp"
#include "fisk/simd/scalar.hpp"
#include "fisk/spaced_kmer_extract/ascii_chunked_simd.hpp"
#include "spaced_kmer_extract/chunked_canonical_common.hpp"
#include "testing.hpp"

using namespace fisk;

// The SIMD functions for the canonical spaced k-mers from ASCII input of ascii_chunked_simd.hpp,
// for spans above 32, and their errors, see spaced_kmer_extract/chunked_canonical_common.hpp: each
// mode with some of the families and one Layout, as each compiles the loops once more, see
// test_ascii_chunked_simd_canonical_*.cpp for spans up to 32, and
// test_ascii_chunked_simd_canonical_wide_actg.cpp for ACTG.

// =================================================================================================
//     Helpers
// =================================================================================================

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

TEST(SpacedKmerExtractAsciiChunkedCanonical, ErrorContractSimd)
{
    check_spaced_fw_rc_chunked_throws<
        SimdFamily<SimdScalar>, false, 128, true, CanonicalValidity::kBothStrands
    >();
}
