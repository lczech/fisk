#include "fisk/core/types.hpp"
#include "fisk/spaced_kmer_extract/mask.hpp"
#include "extraction/common.hpp"
#include "extraction/fw_rc_common.hpp"
#include "spaced_kmer_extract/common.hpp"
#include "testing.hpp"

using namespace fisk;

constexpr auto kAcgt = Encoding::kACGT;
constexpr auto kMsb = Layout::kMSB;
constexpr auto kAscii = InputFormat::kAscii;
constexpr auto kChecked = InputCheck::kChecked;

// =================================================================================================
//     Largest Mask Sets
// =================================================================================================

// for_each_spaced_kmer_fw_rc() with the most masks of the default MaxMasks, of spans up to 32, see
// check_for_each_spaced_kmer_fw_rc() (extraction/fw_rc_common.hpp), as
// test_spaced_kmer_candidates.cpp for the forward spaced k-mers; a larger maximum span in
// test_for_each_spaced_kmer_fw_rc_max_span.cpp.
TEST(ForEachSpacedKmerFwRc, DefaultMaxMasks)
{
    check_for_each_spaced_kmer_fw_rc<
        kAscii, kChecked, kAcgt, kMsb, kDefaultMaxMasks, kNarrowMaxSpan
    >({random_masks(kDefaultMaxMasks, 32, 2)});
}
