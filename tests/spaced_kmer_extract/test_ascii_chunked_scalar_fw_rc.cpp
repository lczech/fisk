#include <cstddef>
#include <string>
#include <vector>

#include "fisk/bit_extract/bit_extract.hpp"
#include "fisk/core/types.hpp"
#include "fisk/spaced_kmer_extract/ascii_chunked_scalar.hpp"
#include "spaced_kmer_extract/chunked_fw_rc_common.hpp"
#include "spaced_kmer_extract/common.hpp"
#include "spaced_kmer_extract/packed_fw_rc_common.hpp"
#include "testing.hpp"

using namespace fisk;

// The functions for the spaced k-mers of both strands from ASCII input of
// ascii_chunked_scalar.hpp, which pack the sequence chunk by chunk with the complement of each
// chunk, for spans up to 32, see test_ascii_chunked_scalar_fw_rc_wide.cpp for spans above 32.

// =================================================================================================
//     Helpers
// =================================================================================================

using Family = FwRcAsciiScalarFamily<BitExtractBitLoop>;
using ChunkSizes = SpacedFwRcAsciiChunkSizes;

// Checks the functions for unchecked or checked input, `Checked`, with `E` in `L`: against the
// oracle, around the ends of the chunks, with the default chunk size, the symmetry of the strands,
// the masks with their mirror image, the forward spaced k-mers, and a nested call.
template <bool Checked, Encoding E, Layout L>
static void check_functions()
{
    FwRcChunkedCollect<Family, Checked, kNarrowMaxSpan> const collect;
    auto const& mask_sets = fw_rc_chunked_mask_sets();
    auto const seqs = Checked
        ? fw_rc_checked_spaced_sequences(false) : fw_rc_ascii_unchecked_spaced_sequences(false);
    check_spaced_fw_rc_chunked_oracle<E, L, Checked, ChunkSizes>(collect, mask_sets, seqs);
    check_spaced_fw_rc_chunked_edges<E, L, Checked, ChunkSizes>(collect, fw_rc_asymmetric_masks());
    check_spaced_fw_rc_chunked_default<E, L, Checked, kDefaultAsciiChunkSize>(collect, mask_sets);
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
//     for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_scalar()
// =================================================================================================

TEST(SpacedKmerExtractAsciiChunkedScalarFwRc, UncheckedAcgtMsb)
{
    check_functions<false, Encoding::kACGT, Layout::kMSB>();
}

TEST(SpacedKmerExtractAsciiChunkedScalarFwRc, UncheckedAcgtLsb)
{
    check_functions<false, Encoding::kACGT, Layout::kLSB>();
}

// =================================================================================================
//     for_each_spaced_kmer_fw_rc_ascii_checked_chunked_scalar()
// =================================================================================================

TEST(SpacedKmerExtractAsciiChunkedScalarFwRc, CheckedAcgtMsb)
{
    check_functions<true, Encoding::kACGT, Layout::kMSB>();
}

TEST(SpacedKmerExtractAsciiChunkedScalarFwRc, CheckedAcgtLsb)
{
    check_functions<true, Encoding::kACGT, Layout::kLSB>();
}
