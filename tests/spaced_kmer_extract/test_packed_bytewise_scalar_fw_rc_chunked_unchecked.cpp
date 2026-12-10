#include "fisk/bit_extract/bit_extract.hpp"
#include "fisk/core/types.hpp"
#include "fisk/spaced_kmer_extract/packed_bytewise_scalar.hpp"
#include "spaced_kmer_extract/chunked_fw_rc_common.hpp"
#include "testing.hpp"

using namespace fisk;

// The functions for the spaced k-mers of both strands from unchecked packed input of
// packed_bytewise_scalar.hpp, which run the loop chunk by chunk, for spans up to 32, see
// check_spaced_fw_rc_chunked() (spaced_kmer_extract/chunked_fw_rc_common.hpp), _checked.cpp for
// checked input, test_packed_bytewise_scalar_fw_rc_unchecked.cpp for the loop itself, and
// _chunked_wide_unchecked.cpp for spans above 32.

// =================================================================================================
//     Helpers
// =================================================================================================

using Family = FwRcPackedScalarFamily<BitExtractBitLoop>;
using ChunkSizes = SpacedFwRcPackedChunkSizes;

// =================================================================================================
//     for_each_spaced_kmer_fw_rc_packed_unchecked_bytewise_scalar()
// =================================================================================================

TEST(SpacedKmerExtractPackedBytewiseScalarFwRcChunked, UncheckedAcgtMsb)
{
    check_spaced_fw_rc_chunked<
        Family, false, ChunkSizes, kDefaultPackedChunkSize, Encoding::kACGT, Layout::kMSB
    >();
}

TEST(SpacedKmerExtractPackedBytewiseScalarFwRcChunked, UncheckedAcgtLsb)
{
    check_spaced_fw_rc_chunked<
        Family, false, ChunkSizes, kDefaultPackedChunkSize, Encoding::kACGT, Layout::kLSB
    >();
}
