#include <cstddef>
#include <string>
#include <vector>

#include "fisk/bit_extract/bit_extract.hpp"
#include "fisk/core/types.hpp"
#include "fisk/spaced_kmer_extract/packed_bytewise_scalar.hpp"
#include "spaced_kmer_extract/chunked_fw_rc_common.hpp"
#include "spaced_kmer_extract/common.hpp"
#include "spaced_kmer_extract/packed_fw_rc_common.hpp"
#include "testing.hpp"

using namespace fisk;

// The functions for the spaced k-mers of both strands from packed input of
// packed_bytewise_scalar.hpp, which run the loop chunk by chunk, for spans up to 32, see
// test_packed_bytewise_scalar_fw_rc_checked.cpp for the loop itself. Spans above 32 are in
// _chunked_wide.cpp.

// =================================================================================================
//     Helpers
// =================================================================================================

using Family = FwRcPackedScalarFamily<BitExtractBitLoop>;
using ChunkSizes = SpacedFwRcPackedChunkSizes;

// Checks the functions for unchecked or checked input, `Checked`, with `E` in `L`: against the
// oracle, around the ends of the chunks, with the default chunk size, the symmetry of the strands,
// the masks with their mirror image, the forward spaced k-mers, and a nested call.
template <bool Checked, Encoding E, Layout L>
static void check_functions()
{
    FwRcChunkedCollect<Family, Checked, kNarrowMaxSpan> const collect;
    auto const& mask_sets = fw_rc_chunked_mask_sets();
    auto const seqs = Checked
        ? fw_rc_checked_spaced_sequences(false) : fw_rc_unchecked_spaced_sequences(false);
    check_spaced_fw_rc_chunked_oracle<E, L, Checked, ChunkSizes>(collect, mask_sets, seqs);
    check_spaced_fw_rc_chunked_edges<E, L, Checked, ChunkSizes>(collect, fw_rc_asymmetric_masks());
    check_spaced_fw_rc_chunked_default<E, L, Checked, kDefaultPackedChunkSize>(collect, mask_sets);
    check_spaced_fw_rc_chunked_symmetry<E, L, Checked, ChunkSizes>(collect, mask_sets, seqs);
    check_spaced_fw_rc_chunked_mirror<E, L, Checked, ChunkSizes>(
        collect, fw_rc_single_masks(mask_sets), seqs
    );
    check_spaced_fw_rc_chunked_forward_unchanged<E, L, ChunkSizes>(
        collect, FwRcChunkedForward<Family, Checked, kNarrowMaxSpan>{}, mask_sets, seqs
    );
    check_spaced_fw_rc_chunked_nested<Family, Checked, kNarrowMaxSpan, E, L>({"1101011"});
    check_spaced_fw_rc_chunked_nested<Family, Checked, kNarrowMaxSpan, E, L>(
        {"110111", "101011", "111001"}
    );
}

// =================================================================================================
//     for_each_spaced_kmer_fw_rc_packed_unchecked_bytewise_scalar()
// =================================================================================================

TEST(SpacedKmerExtractPackedBytewiseScalarFwRcChunked, UncheckedAcgtMsb)
{
    check_functions<false, Encoding::kACGT, Layout::kMSB>();
}

TEST(SpacedKmerExtractPackedBytewiseScalarFwRcChunked, UncheckedAcgtLsb)
{
    check_functions<false, Encoding::kACGT, Layout::kLSB>();
}

// =================================================================================================
//     for_each_spaced_kmer_fw_rc_packed_checked_bytewise_scalar()
// =================================================================================================

TEST(SpacedKmerExtractPackedBytewiseScalarFwRcChunked, CheckedAcgtMsb)
{
    check_functions<true, Encoding::kACGT, Layout::kMSB>();
}

TEST(SpacedKmerExtractPackedBytewiseScalarFwRcChunked, CheckedAcgtLsb)
{
    check_functions<true, Encoding::kACGT, Layout::kLSB>();
}
