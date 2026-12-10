#include "fisk/core/types.hpp"
#include "fisk/spaced_kmer_extract/mask.hpp"
#include "extraction/common.hpp"
#include "extraction/fw_rc_common.hpp"
#include "testing.hpp"

using namespace fisk;

constexpr auto kAcgt = Encoding::kACGT;
constexpr auto kMsb = Layout::kMSB;
constexpr auto kAscii = InputFormat::kAscii;
constexpr auto kChecked = InputCheck::kChecked;

// =================================================================================================
//     Maximum Span
// =================================================================================================

// for_each_spaced_kmer_canonical() with a larger maximum span than the default, 128, for masks of
// four and five pieces, the most of that span, see check_for_each_spaced_kmer_canonical()
// (extraction/fw_rc_common.hpp); the most masks in
// test_for_each_spaced_kmer_canonical_max_masks.cpp.
TEST(ForEachSpacedKmerCanonical, MaxSpan)
{
    check_for_each_spaced_kmer_canonical<
        kAscii, kChecked, kAcgt, kMsb, CanonicalValidity::kBothStrands, 1, 128
    >({random_masks(1, 85, 5), random_masks(1, 128, 6)});
}
