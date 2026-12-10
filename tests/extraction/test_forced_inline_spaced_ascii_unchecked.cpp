// See forced_inline_common.hpp: undefined before any fisk header.
#undef FISK_ALWAYS_INLINE_FOR_EACH

#include "extraction/forced_inline_common.hpp"

// =================================================================================================
//     Spaced K-mers from ASCII, Unchecked
// =================================================================================================

// The candidates for checked input are in test_forced_inline_spaced_ascii_checked.cpp.
TEST(ForcedInline, SpacedKmerCandidatesAsciiUnchecked)
{
    check_spaced_kmer_candidates<kAscii, kUnchecked, kAcgt, kMsb>();
}
