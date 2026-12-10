// See forced_inline_common.hpp: undefined before any fisk header.
#undef FISK_ALWAYS_INLINE_FOR_EACH

#include "extraction/forced_inline_common.hpp"
#include "extraction/fw_rc_common.hpp"

// =================================================================================================
//     Spaced K-mers of Both Strands from Packed Sequences, Checked, Vectors
// =================================================================================================

// The candidates of for_each_spaced_kmer_fw_rc() for checked input, see
// check_spaced_kmer_fw_rc_candidates() (extraction/fw_rc_common.hpp), for up to two masks, with a
// callback that also takes vectors; those for unchecked input are in
// test_forced_inline_spaced_fw_rc_packed_unchecked.cpp, and with a callback of single pairs in
// _checked_single.cpp.
TEST(ForcedInline, SpacedKmerFwRcCandidatesPackedCheckedVectors)
{
    check_spaced_kmer_fw_rc_candidates<
        kPacked, kChecked, kAcgt, kMsb, 2, kDefaultMaxSpan, false, CanonicalValidity::kBothStrands,
        RunCallbacks::kVectors
    >(extraction_fw_rc_candidate_mask_sets());
}
