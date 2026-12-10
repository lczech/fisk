
#include "fisk/extraction/for_each.hpp"
#include "fisk/extraction/spaced_kmer_mask_forms.hpp"
#include "extraction/fw_rc_common.hpp"
#include "oracle.hpp"
#include "spaced_kmer_extract/chunked_canonical_common.hpp"
#include "testing.hpp"

using namespace fisk;

constexpr auto kActg = Encoding::kACTG;
constexpr auto kMsb = Layout::kMSB;
constexpr auto kPacked = InputFormat::kPacked;
constexpr auto kUnchecked = InputCheck::kUnchecked;
constexpr auto kBoth = CanonicalValidity::kBothStrands;

// =================================================================================================
//     Canonical Spaced K-mers, Packed, Unchecked
// =================================================================================================

// See check_for_each_spaced_kmer_canonical() (extraction/fw_rc_common.hpp).

TEST(ForEachSpacedKmerCanonical, PackedUnchecked)
{
    check_for_each_spaced_kmer_canonical<kPacked, kUnchecked, kActg, kMsb, kBoth>();
}
