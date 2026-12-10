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

// The functions for the spaced k-mers of both strands from unchecked packed input of
// packed_bytewise_scalar.hpp, for spans above 32, and their errors, see
// test_packed_bytewise_scalar_fw_rc_chunked_unchecked.cpp for spans up to 32, and _wide_checked.cpp
// for checked input.

// =================================================================================================
//     Helpers
// =================================================================================================

using Family = FwRcPackedScalarFamily<BitExtractBitLoop>;
using ChunkSizes = SpacedFwRcPackedChunkSizes;
inline constexpr std::size_t kMaxSpan = 128;

// Checks the functions for unchecked or checked input, `Checked`, with `E` in `L`, for spans above
// 32: against the oracle, around the ends of the chunks, with the default chunk size, the symmetry
// of the strands, the masks with their mirror image, the forward spaced k-mers, and a nested call.
template <bool Checked, Encoding E, Layout L>
static void check_functions()
{
    FwRcChunkedCollect<Family, Checked, kMaxSpan> const collect;
    auto const& mask_sets = fw_rc_chunked_wide_mask_sets();
    auto const singles = fw_rc_single_masks(mask_sets);
    auto const seqs = Checked
        ? fw_rc_checked_spaced_sequences(true) : fw_rc_unchecked_spaced_sequences(true);
    check_spaced_fw_rc_chunked_oracle<E, L, Checked, ChunkSizes>(collect, mask_sets, seqs);
    check_spaced_fw_rc_chunked_edges<E, L, Checked, ChunkSizes>(collect, singles);
    check_spaced_fw_rc_chunked_default<E, L, Checked, kDefaultPackedChunkSize>(collect, mask_sets);
    check_spaced_fw_rc_chunked_symmetry<E, L, Checked, ChunkSizes>(collect, mask_sets, seqs);
    check_spaced_fw_rc_chunked_mirror<E, L, Checked, ChunkSizes>(collect, singles, seqs);
    check_spaced_fw_rc_chunked_forward_unchanged<E, L, ChunkSizes>(
        collect, FwRcChunkedForward<Family, Checked, kMaxSpan>{}, mask_sets, seqs
    );
    check_spaced_fw_rc_chunked_nested<Family, Checked, kMaxSpan, E, L>({singles.front()});
}

// =================================================================================================
//     for_each_spaced_kmer_fw_rc_packed_unchecked_bytewise_scalar()
// =================================================================================================

TEST(SpacedKmerExtractPackedBytewiseScalarFwRcChunked, UncheckedWideMsb)
{
    check_functions<false, Encoding::kACGT, Layout::kMSB>();
}

TEST(SpacedKmerExtractPackedBytewiseScalarFwRcChunked, UncheckedWideLsb)
{
    check_functions<false, Encoding::kACGT, Layout::kLSB>();
}

TEST(SpacedKmerExtractPackedBytewiseScalarFwRcChunked, UncheckedErrorContract)
{
    check_spaced_fw_rc_chunked_throws<Family, false, kMaxSpan>();
}
