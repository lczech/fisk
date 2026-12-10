#include "fisk/bit_extract/bit_extract.hpp"
#include "fisk/core/types.hpp"
#include "fisk/spaced_kmer_extract/packed_bytewise_scalar.hpp"
#include "spaced_kmer_extract/chunked_fw_rc_common.hpp"
#include "testing.hpp"

using namespace fisk;

// The functions for the spaced k-mers of both strands from checked packed input of
// packed_bytewise_scalar.hpp, which run the loop chunk by chunk, for spans up to 32, see
// check_spaced_fw_rc_chunked() (spaced_kmer_extract/chunked_fw_rc_common.hpp), _unchecked.cpp for
// unchecked input, test_packed_bytewise_scalar_fw_rc_checked.cpp for the loop itself, and
// _chunked_wide_checked.cpp for spans above 32.

// =================================================================================================
//     Helpers
// =================================================================================================

using Family = FwRcPackedScalarFamily<BitExtractBitLoop>;
using ChunkSizes = SpacedFwRcPackedChunkSizes;

// =================================================================================================
//     for_each_spaced_kmer_fw_rc_packed_checked_bytewise_scalar()
// =================================================================================================

TEST(SpacedKmerExtractPackedBytewiseScalarFwRcChunked, CheckedAcgtMsb)
{
    check_spaced_fw_rc_chunked<
        Family, true, ChunkSizes, kDefaultPackedChunkSize, Encoding::kACGT, Layout::kMSB
    >();
}

TEST(SpacedKmerExtractPackedBytewiseScalarFwRcChunked, CheckedAcgtLsb)
{
    check_spaced_fw_rc_chunked<
        Family, true, ChunkSizes, kDefaultPackedChunkSize, Encoding::kACGT, Layout::kLSB
    >();
}
