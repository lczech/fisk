#include <cstddef>
#include <stdexcept>

#include "fisk/extraction/for_each.hpp"
#include "extraction/fw_rc_common.hpp"
#include "testing.hpp"

using namespace fisk;

constexpr auto kAcgt = Encoding::kACGT;
constexpr auto kActg = Encoding::kACTG;
constexpr auto kMsb = Layout::kMSB;
constexpr auto kLsb = Layout::kLSB;
constexpr auto kPacked = InputFormat::kPacked;
constexpr auto kChecked = InputCheck::kChecked;
constexpr auto kUnchecked = InputCheck::kUnchecked;

// =================================================================================================
//     K-mers of Both Strands, Packed
// =================================================================================================

// See check_for_each_kmer_fw_rc() (extraction/fw_rc_common.hpp).

TEST(ForEachKmerFwRc, PackedChecked)
{
    check_for_each_kmer_fw_rc<kPacked, kChecked, kAcgt, kLsb>();
}

TEST(ForEachKmerFwRc, PackedUnchecked)
{
    check_for_each_kmer_fw_rc<kPacked, kUnchecked, kActg, kMsb>();
}

TEST(ForEachKmerFwRc, Errors)
{
    KmerFwRcRecorder recorder;
    KmerRecorder canonical;
    auto const packed = pack_sequence_checked("ACGT", WordEncoderButterfly<kAcgt, kMsb>{});
    for (std::size_t k : {std::size_t{0}, std::size_t{33}}) {
        EXPECT_THROW((for_each_kmer_fw_rc<kChecked, kAcgt, kMsb>("ACGT", k, recorder)),
            std::invalid_argument);
        EXPECT_THROW((for_each_kmer_canonical<kUnchecked, kAcgt, kMsb>("ACGT", k, canonical)),
            std::invalid_argument);
        EXPECT_THROW(for_each_kmer_fw_rc(packed, k, recorder), std::invalid_argument);
        EXPECT_THROW(for_each_kmer_canonical(packed.sequence(), k, canonical),
            std::invalid_argument);
    }
}
