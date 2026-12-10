#include "extraction/fw_rc_common.hpp"
#include "testing.hpp"

using namespace fisk;

// =================================================================================================
//     Spaced K-mers of Both Strands, ASCII
// =================================================================================================

// See check_for_each_spaced_kmer_fw_rc() (extraction/fw_rc_common.hpp).

TEST(ForEachSpacedKmerFwRc, AsciiChecked)
{
    check_for_each_spaced_kmer_fw_rc<
        InputFormat::kAscii, InputCheck::kChecked, Encoding::kACTG, Layout::kLSB
    >();
}

TEST(ForEachSpacedKmerFwRc, AsciiUnchecked)
{
    check_for_each_spaced_kmer_fw_rc<
        InputFormat::kAscii, InputCheck::kUnchecked, Encoding::kACGT, Layout::kMSB
    >();
}
