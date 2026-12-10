#include "fisk/bit_extract/bit_extract.hpp"
#include "fisk/core/types.hpp"
#include "fisk/spaced_kmer_extract/ascii_chunked_scalar.hpp"
#include "spaced_kmer_extract/chunked_fw_rc_common.hpp"
#include "testing.hpp"

using namespace fisk;

// The functions for the spaced k-mers of both strands from checked ASCII input of
// ascii_chunked_scalar.hpp, which pack the sequence chunk by chunk with the complement of each
// chunk, for spans up to 32, see check_spaced_fw_rc_chunked()
// (spaced_kmer_extract/chunked_fw_rc_common.hpp), _unchecked.cpp for unchecked input, and
// test_ascii_chunked_scalar_fw_rc_wide_checked.cpp for spans above 32.

// =================================================================================================
//     Helpers
// =================================================================================================

using Family = FwRcAsciiScalarFamily<BitExtractBitLoop>;
using ChunkSizes = SpacedFwRcAsciiChunkSizes;

// =================================================================================================
//     for_each_spaced_kmer_fw_rc_ascii_checked_chunked_scalar()
// =================================================================================================

TEST(SpacedKmerExtractAsciiChunkedScalarFwRc, CheckedAcgtMsb)
{
    check_spaced_fw_rc_chunked<
        Family, true, ChunkSizes, kDefaultAsciiChunkSize, Encoding::kACGT, Layout::kMSB
    >();
}

TEST(SpacedKmerExtractAsciiChunkedScalarFwRc, CheckedAcgtLsb)
{
    check_spaced_fw_rc_chunked<
        Family, true, ChunkSizes, kDefaultAsciiChunkSize, Encoding::kACGT, Layout::kLSB
    >();
}
