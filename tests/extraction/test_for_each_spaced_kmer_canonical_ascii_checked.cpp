#include <string>

#include "fisk/extraction/for_each.hpp"
#include "fisk/extraction/spaced_kmer_mask_forms.hpp"
#include "extraction/fw_rc_common.hpp"
#include "oracle.hpp"
#include "spaced_kmer_extract/chunked_canonical_common.hpp"
#include "testing.hpp"

using namespace fisk;

constexpr auto kAcgt = Encoding::kACGT;
constexpr auto kActg = Encoding::kACTG;
constexpr auto kMsb = Layout::kMSB;
constexpr auto kLsb = Layout::kLSB;
constexpr auto kAscii = InputFormat::kAscii;
constexpr auto kChecked = InputCheck::kChecked;
constexpr auto kBoth = CanonicalValidity::kBothStrands;
constexpr auto kEither = CanonicalValidity::kEitherStrand;

// =================================================================================================
//     Canonical Spaced K-mers, ASCII, Checked
// =================================================================================================

// See check_for_each_spaced_kmer_canonical() (extraction/fw_rc_common.hpp).

TEST(ForEachSpacedKmerCanonical, AsciiCheckedBothStrands)
{
    check_for_each_spaced_kmer_canonical<kAscii, kChecked, kAcgt, kMsb, kBoth>();
}

TEST(ForEachSpacedKmerCanonical, AsciiCheckedEitherStrand)
{
    check_for_each_spaced_kmer_canonical<kAscii, kChecked, kActg, kLsb, kEither>();
}

// The two CanonicalValidity modes differ where only one strand of a spaced k-mer is valid, which
// the sequences with invalid characters and the masks that are not their own mirror image have.
TEST(ForEachSpacedKmerCanonical, ValidityModesDiffer)
{
    SpacedKmerMaskForms<kMsb, kMaxTestMasks> const mask_forms({"1101"});
    std::string const seq = "ACGTNACGTTGCANNACGTACGGT";
    SpacedKmerRecorder both;
    for_each_spaced_kmer_canonical<kBoth, kChecked, kAcgt, kMsb>(seq, mask_forms, both);
    SpacedKmerRecorder either;
    for_each_spaced_kmer_canonical<kEither, kChecked, kAcgt, kMsb>(seq, mask_forms, either);
    check_spaced_events(
        both.events, oracle_spaced_canonical_events<kAcgt, kMsb, true, kBoth>(seq, {"1101"})
    );
    check_spaced_events(
        either.events, oracle_spaced_canonical_events<kAcgt, kMsb, true, kEither>(seq, {"1101"})
    );
    EXPECT_TRUE(both.events.size() < either.events.size());
}
