#include "fisk/bit_extract/bit_extract.hpp"
#include "fisk/core/types.hpp"
#include "fisk/spaced_kmer_extract/packed_bytewise_scalar.hpp"
#include "spaced_kmer_extract/chunked_canonical_common.hpp"
#include "testing.hpp"

using namespace fisk;

// The functions for the canonical spaced k-mers from packed input of packed_bytewise_scalar.hpp,
// for spans up to 32, see spaced_kmer_extract/chunked_canonical_common.hpp. Each mode with some of
// the Encodings and Layouts, as each combination compiles the loops once more. Spans above 32 are
// in test_packed_bytewise_canonical_chunked_wide.cpp.

// =================================================================================================
//     Helpers
// =================================================================================================

// Checks the functions for unchecked or checked input, `Checked`, with `Validity` for checked
// input, with `E` in `L`, see check_spaced_canonical_chunked().
template <bool Checked, CanonicalValidity Validity, Encoding E, Layout L>
static void check_functions()
{
    check_spaced_canonical_chunked<
        CanonicalPackedScalarFamily<BitExtractBitLoop>, Checked, Validity,
        SpacedFwRcPackedChunkSizes, kDefaultPackedChunkSize, E, L
    >();
}

// =================================================================================================
//     for_each_spaced_kmer_canonical_packed_unchecked_bytewise_scalar()
// =================================================================================================

TEST(SpacedKmerExtractPackedBytewiseScalarCanonicalChunked, UncheckedAcgtMsb)
{
    check_functions<false, CanonicalValidity::kBothStrands, Encoding::kACGT, Layout::kMSB>();
}

TEST(SpacedKmerExtractPackedBytewiseScalarCanonicalChunked, UncheckedActgLsb)
{
    check_functions<false, CanonicalValidity::kBothStrands, Encoding::kACTG, Layout::kLSB>();
}

// =================================================================================================
//     for_each_spaced_kmer_canonical_packed_checked_bytewise_scalar()
// =================================================================================================

TEST(SpacedKmerExtractPackedBytewiseScalarCanonicalChunked, CheckedBothStrandsAcgtMsb)
{
    check_functions<true, CanonicalValidity::kBothStrands, Encoding::kACGT, Layout::kMSB>();
}

TEST(SpacedKmerExtractPackedBytewiseScalarCanonicalChunked, CheckedEitherStrandAcgtLsb)
{
    check_functions<true, CanonicalValidity::kEitherStrand, Encoding::kACGT, Layout::kLSB>();
}

TEST(SpacedKmerExtractPackedBytewiseScalarCanonicalChunked, CheckedEitherStrandActgMsb)
{
    check_functions<true, CanonicalValidity::kEitherStrand, Encoding::kACTG, Layout::kMSB>();
}
