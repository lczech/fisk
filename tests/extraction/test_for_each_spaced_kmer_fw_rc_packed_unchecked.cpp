#include "extraction/fw_rc_common.hpp"
#include "testing.hpp"

using namespace fisk;

// =================================================================================================
//     Spaced K-mers of Both Strands, Packed, Unchecked
// =================================================================================================

// See check_for_each_spaced_kmer_fw_rc() (extraction/fw_rc_common.hpp).

TEST(ForEachSpacedKmerFwRc, PackedUnchecked)
{
    check_for_each_spaced_kmer_fw_rc<
        InputFormat::kPacked, InputCheck::kUnchecked, Encoding::kACTG, Layout::kMSB
    >();
}
