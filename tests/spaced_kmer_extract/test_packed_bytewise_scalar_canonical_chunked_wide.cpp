#include "fisk/bit_extract/bit_extract.hpp"
#include "fisk/core/types.hpp"
#include "fisk/spaced_kmer_extract/packed_bytewise_scalar.hpp"
#include "spaced_kmer_extract/chunked_canonical_common.hpp"
#include "testing.hpp"

using namespace fisk;

// The scalar functions for the canonical spaced k-mers from packed input of
// packed_bytewise_scalar.hpp, for spans above 32, and their errors, see
// spaced_kmer_extract/chunked_canonical_common.hpp: each checked mode with one Layout, as each
// compiles the loops once more, and unchecked with both, see
// test_packed_bytewise_scalar_canonical_chunked_{unchecked,checked}.cpp for spans up to 32.

// =================================================================================================
//     Helpers
// =================================================================================================

using ScalarFamily = CanonicalPackedScalarFamily<BitExtractBitLoop>;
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

TEST(SpacedKmerExtractPackedBytewiseCanonicalChunked, UncheckedWideScalarLsb)
{
    check_functions<ScalarFamily, false, CanonicalValidity::kBothStrands, Layout::kLSB>();
}

TEST(SpacedKmerExtractPackedBytewiseCanonicalChunked, CheckedBothStrandsWideScalar)
{
    check_functions<ScalarFamily, true, CanonicalValidity::kBothStrands, Layout::kMSB>();
}

TEST(SpacedKmerExtractPackedBytewiseCanonicalChunked, CheckedEitherStrandWideScalar)
{
    check_functions<ScalarFamily, true, CanonicalValidity::kEitherStrand, Layout::kLSB>();
}

// =================================================================================================
//     Errors
// =================================================================================================

TEST(SpacedKmerExtractPackedBytewiseCanonicalChunked, ErrorContractScalar)
{
    check_spaced_fw_rc_chunked_throws<
        ScalarFamily, true, 128, true, CanonicalValidity::kEitherStrand
    >();
}
