// See forced_inline_common.hpp: undefined before any fisk header.
#undef FISK_ALWAYS_INLINE_FOR_EACH

#include "extraction/forced_inline_common.hpp"

// =================================================================================================
//     Spaced K-mers from Packed Sequences, Checked
// =================================================================================================

// The candidates for unchecked input are in test_forced_inline_spaced_packed_unchecked.cpp.
TEST(ForcedInline, SpacedKmerCandidatesPackedChecked)
{
    check_spaced_kmer_candidates<kPacked, kChecked, kAcgt, kMsb>();
}
