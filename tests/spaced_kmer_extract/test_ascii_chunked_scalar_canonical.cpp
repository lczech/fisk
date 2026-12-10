#include "fisk/bit_extract/bit_extract.hpp"
#include "fisk/core/types.hpp"
#include "fisk/spaced_kmer_extract/ascii_chunked_scalar.hpp"
#include "spaced_kmer_extract/chunked_canonical_common.hpp"
#include "testing.hpp"

using namespace fisk;

// The functions for the canonical spaced k-mers from ASCII input of ascii_chunked_scalar.hpp, for
// spans up to 32, see spaced_kmer_extract/chunked_canonical_common.hpp. Each mode with some of the
// Encodings and Layouts, as each combination compiles the loops once more. Spans above 32 are in
// test_ascii_chunked_canonical_wide.cpp.

// =================================================================================================
//     Helpers
// =================================================================================================

// Checks the functions for unchecked or checked input, `Checked`, with `Validity` for checked
// input, with `E` in `L`, see check_spaced_canonical_chunked().
template <bool Checked, CanonicalValidity Validity, Encoding E, Layout L>
static void check_functions()
{
    check_spaced_canonical_chunked<
        CanonicalAsciiScalarFamily<BitExtractBitLoop>, Checked, Validity,
        SpacedFwRcAsciiChunkSizes, kDefaultAsciiChunkSize, E, L
    >();
}

// =================================================================================================
//     for_each_spaced_kmer_canonical_ascii_unchecked_chunked_scalar()
// =================================================================================================

TEST(SpacedKmerExtractAsciiChunkedScalarCanonical, UncheckedAcgtLsb)
{
    check_functions<false, CanonicalValidity::kBothStrands, Encoding::kACGT, Layout::kLSB>();
}

TEST(SpacedKmerExtractAsciiChunkedScalarCanonical, UncheckedActgMsb)
{
    check_functions<false, CanonicalValidity::kBothStrands, Encoding::kACTG, Layout::kMSB>();
}

// =================================================================================================
//     for_each_spaced_kmer_canonical_ascii_checked_chunked_scalar()
// =================================================================================================

TEST(SpacedKmerExtractAsciiChunkedScalarCanonical, CheckedBothStrandsAcgtLsb)
{
    check_functions<true, CanonicalValidity::kBothStrands, Encoding::kACGT, Layout::kLSB>();
}

TEST(SpacedKmerExtractAsciiChunkedScalarCanonical, CheckedEitherStrandAcgtMsb)
{
    check_functions<true, CanonicalValidity::kEitherStrand, Encoding::kACGT, Layout::kMSB>();
}

TEST(SpacedKmerExtractAsciiChunkedScalarCanonical, CheckedBothStrandsActgLsb)
{
    check_functions<true, CanonicalValidity::kBothStrands, Encoding::kACTG, Layout::kLSB>();
}
