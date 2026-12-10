// See forced_inline_common.hpp: undefined before any fisk header.
#undef FISK_ALWAYS_INLINE_FOR_EACH

#include "extraction/forced_inline_common.hpp"
#include "extraction/fw_rc_common.hpp"

// =================================================================================================
//     Canonical Spaced K-mers from Packed Sequences, Unchecked
// =================================================================================================

// The candidates of for_each_spaced_kmer_canonical() for unchecked input, see
// check_spaced_kmer_fw_rc_candidates() (extraction/fw_rc_common.hpp), for up to two masks; those
// for checked input are in test_forced_inline_spaced_canonical_packed_checked_{single,vectors}.cpp.
TEST(ForcedInline, SpacedKmerCanonicalCandidatesPackedUnchecked)
{
    check_spaced_kmer_fw_rc_candidates<
        kPacked, kUnchecked, kAcgt, kMsb, 2, kDefaultMaxSpan, true, CanonicalValidity::kBothStrands
    >(extraction_fw_rc_candidate_mask_sets());
}
