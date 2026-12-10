#include <cstddef>
#include <string>
#include <vector>

#include "fisk/bit_extract/bit_extract.hpp"
#include "fisk/core/types.hpp"
#include "fisk/spaced_kmer_extract/ascii_chunked_scalar.hpp"
#include "fisk/spaced_kmer_extract/packed_bytewise_scalar.hpp"
#include "spaced_kmer_extract/chunked_fw_rc_common.hpp"
#include "spaced_kmer_extract/common.hpp"
#include "spaced_kmer_extract/packed_fw_rc_common.hpp"
#include "testing.hpp"

using namespace fisk;

// The functions for the spaced k-mers of both strands from ASCII input of ascii_chunked_scalar.hpp
// and from packed input of packed_bytewise_scalar.hpp, with Encoding::kACTG, whose complement
// buffers differ from those of Encoding::kACGT, see test_ascii_chunked_scalar_fw_rc.cpp and
// test_packed_bytewise_scalar_fw_rc_chunked.cpp for the other checks. Through the overload for a
// std::span of masks with `mask_idx` only.

// =================================================================================================
//     Helpers
// =================================================================================================

// Checks the functions of `Family` for unchecked or checked input, `Checked`, with the chunk sizes
// `ChunkSizes`, in `L`: against the oracle and around the ends of the chunks.
template <typename Family, typename ChunkSizes, bool Checked, Layout L>
static void check_functions()
{
    constexpr Encoding E = Encoding::kACTG;
    FwRcChunkedCollect<Family, Checked, kNarrowMaxSpan, false> const collect;
    auto const seqs = Checked
        ? fw_rc_checked_spaced_sequences(false) : fw_rc_ascii_unchecked_spaced_sequences(false);
    check_spaced_fw_rc_chunked_oracle<E, L, Checked, ChunkSizes>(
        collect, fw_rc_chunked_mask_sets(), seqs
    );
    check_spaced_fw_rc_chunked_edges<E, L, Checked, ChunkSizes>(collect, fw_rc_asymmetric_masks());
}

using AsciiFamily = FwRcAsciiScalarFamily<BitExtractBitLoop>;
using PackedFamily = FwRcPackedScalarFamily<BitExtractBitLoop>;

// =================================================================================================
//     Tests
// =================================================================================================

TEST(SpacedKmerExtractAsciiChunkedScalarFwRc, ActgAscii)
{
    check_functions<AsciiFamily, SpacedFwRcAsciiChunkSizes, false, Layout::kLSB>();
    check_functions<AsciiFamily, SpacedFwRcAsciiChunkSizes, true, Layout::kMSB>();
}

TEST(SpacedKmerExtractAsciiChunkedScalarFwRc, ActgPacked)
{
    check_functions<PackedFamily, SpacedFwRcPackedChunkSizes, false, Layout::kMSB>();
    check_functions<PackedFamily, SpacedFwRcPackedChunkSizes, true, Layout::kLSB>();
}
