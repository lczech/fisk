#include "fisk/bit_extract/simd.hpp"
#include "fisk/core/types.hpp"
#include "fisk/simd/avx2.hpp"
#include "fisk/simd/scalar.hpp"
#include "fisk/spaced_kmer_extract/ascii_chunked_simd.hpp"
#include "spaced_kmer_extract/chunked_canonical_common.hpp"
#include "testing.hpp"

using namespace fisk;

// The SIMD functions of ascii_chunked_simd.hpp for the canonical spaced k-mers, for spans above 32,
// with the ACTG encoding, see check_spaced_canonical_chunked_wide()
// (spaced_kmer_extract/chunked_canonical_common.hpp), and
// test_ascii_chunked_simd_canonical_wide.cpp for ACGT.

// =================================================================================================
//     Helpers
// =================================================================================================

using ChunkSizes = SpacedFwRcAsciiChunkSizes;
template <SimdArch Simd>
using SimdFamily = CanonicalAsciiSimdFamily<BitExtractKernelButterfly<Simd>>;

// Checks the functions of `Family` for unchecked or checked input, `Checked`, with `Validity` for
// checked input, in `L`, with the ACTG encoding.
template <typename Family, bool Checked, CanonicalValidity Validity, Layout L>
static void check_functions()
{
    check_spaced_canonical_chunked_wide<
        Family, Checked, Validity, ChunkSizes, kDefaultAsciiChunkSize, Encoding::kACTG, L
    >();
}

// =================================================================================================
//     Spans above 32
// =================================================================================================

TEST(SpacedKmerExtractAsciiChunkedCanonical, CheckedEitherStrandWideActgSimdScalar)
{
    check_functions<SimdFamily<SimdScalar>, true, CanonicalValidity::kEitherStrand, Layout::kMSB>();
}

#if defined(FISK_HAS_AVX2)
TEST(SpacedKmerExtractAsciiChunkedCanonical, UncheckedWideActgAvx2)
{
    check_functions<SimdFamily<SimdAVX2>, false, CanonicalValidity::kBothStrands, Layout::kLSB>();
}
#endif
