// See forced_inline_common.hpp: undefined before any fisk header.
#undef FISK_ALWAYS_INLINE_FOR_EACH

#include "extraction/forced_inline_common.hpp"
#include "extraction/fw_rc_common.hpp"

// =================================================================================================
//     K-mers of Both Strands
// =================================================================================================

// The candidates of for_each_kmer_fw_rc(), see check_kmer_fw_rc_candidates()
// (extraction/fw_rc_common.hpp); those of for_each_kmer_canonical() are in
// test_forced_inline_kmer_canonical.cpp.
TEST(ForcedInline, KmerFwRcCandidates)
{
    check_kmer_fw_rc_candidates<kAscii, kChecked, kAcgt, kMsb, false>();
    check_kmer_fw_rc_candidates<kAscii, kUnchecked, kAcgt, kMsb, false>();
    check_kmer_fw_rc_candidates<kPacked, kChecked, kAcgt, kMsb, false>();
    check_kmer_fw_rc_candidates<kPacked, kUnchecked, kAcgt, kMsb, false>();
}
