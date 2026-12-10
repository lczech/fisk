#include "fisk/bit_extract/bit_extract.hpp"
#include "fisk/core/types.hpp"
#include "fisk/spaced_kmer_extract/ascii_chunked_scalar.hpp"
#include "spaced_kmer_extract/chunked_canonical_common.hpp"
#include "testing.hpp"

using namespace fisk;

// The scalar functions for the canonical spaced k-mers from ASCII input of
// ascii_chunked_scalar.hpp, for spans above 32, and their errors, see
// spaced_kmer_extract/chunked_canonical_common.hpp: each mode with some of the families and one
// Layout, as each compiles the loops once more, see
// test_ascii_chunked_scalar_canonical_{unchecked,checked}.cpp for spans up to 32.

// =================================================================================================
//     Helpers
// =================================================================================================

using ScalarFamily = CanonicalAsciiScalarFamily<BitExtractBitLoop>;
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

// =================================================================================================
//     Errors
// =================================================================================================

TEST(SpacedKmerExtractAsciiChunkedCanonical, ErrorContractScalar)
{
    check_spaced_fw_rc_chunked_throws<
        ScalarFamily, true, 128, true, CanonicalValidity::kEitherStrand
    >();
}
