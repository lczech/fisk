#include <cstddef>
#include <type_traits>
#include <vector>

#include "fisk/core/kmer.hpp"
#include "fisk/core/types.hpp"
#include "fisk/kmer_extract/packed_bytewise_scalar.hpp"
#include "kmer_extract/common.hpp"
#include "testing.hpp"

using namespace fisk;

// The extraction of the k-mers of both strands by the loops of packed_bytewise_scalar.hpp, see
// test_packed_bytewise_scalar.cpp for the forward k-mers. A file of its own, as its checks compile
// the loops of all k once more.

// =================================================================================================
//     Helpers
// =================================================================================================

// The loops of the k-mers of both strands, through the dispatch of the forward loops, with a
// sequence and its complement buffer, see kmer_extract/common.hpp, in both callback forms.
static constexpr auto fw_rc = [](auto const& seq, std::size_t k) {
    using Seq = std::remove_cvref_t<decltype(seq)>;
    constexpr Encoding E = Seq::encoding;
    constexpr Layout L = Seq::layout;
    std::vector<FwRcKmers> runs(2);
    detail::for_each_kmer_packed_bytewise_scalar(seq, k, FwRcKmerCollector<E, L>{&runs[0]});
    runs[1].with_positions = false;
    detail::for_each_kmer_packed_bytewise_scalar(seq, k, FwRcKmerValueCollector<E, L>{&runs[1]});
    return runs;
};

// The same in the callback form with positions only, for the checks of the ranges, whose views
// compile the loops once more.
static constexpr auto fw_rc_positions = [](auto const& seq, std::size_t k) {
    using Seq = std::remove_cvref_t<decltype(seq)>;
    std::vector<FwRcKmers> runs(1);
    detail::for_each_kmer_packed_bytewise_scalar(
        seq, k, FwRcKmerCollector<Seq::encoding, Seq::layout>{&runs[0]}
    );
    return runs;
};

// The forward loops, on the forward sequence alone.
static constexpr auto fw_rc_forward = [](auto const& packed, std::size_t k) {
    using Seq = std::remove_cvref_t<decltype(packed)>;
    FwRcKmers out;
    detail::for_each_kmer_packed_bytewise_scalar(
        packed, k, [&](std::size_t pos, Kmer<Seq::encoding, Seq::layout> kmer) {
            out.positions.push_back(pos);
            out.fw_values.push_back(kmer_value(kmer));
        }
    );
    return out;
};

// =================================================================================================
//     Unchecked and Checked
// =================================================================================================

TEST(KmerExtractPackedBytewiseScalarFwRc, UncheckedAcgtMsb)
{
    check_fw_rc_oracle<Encoding::kACGT, Layout::kMSB, false>(fw_rc);
}

TEST(KmerExtractPackedBytewiseScalarFwRc, UncheckedAcgtLsb)
{
    check_fw_rc_oracle<Encoding::kACGT, Layout::kLSB, false>(fw_rc);
}

TEST(KmerExtractPackedBytewiseScalarFwRc, UncheckedActgMsb)
{
    check_fw_rc_oracle_short<Encoding::kACTG, Layout::kMSB, false>(fw_rc);
}

TEST(KmerExtractPackedBytewiseScalarFwRc, UncheckedActgLsb)
{
    check_fw_rc_oracle_short<Encoding::kACTG, Layout::kLSB, false>(fw_rc);
}

TEST(KmerExtractPackedBytewiseScalarFwRc, CheckedAcgtMsb)
{
    check_fw_rc_oracle<Encoding::kACGT, Layout::kMSB, true>(fw_rc);
}

TEST(KmerExtractPackedBytewiseScalarFwRc, CheckedAcgtLsb)
{
    check_fw_rc_oracle<Encoding::kACGT, Layout::kLSB, true>(fw_rc);
}

TEST(KmerExtractPackedBytewiseScalarFwRc, CheckedActgMsb)
{
    check_fw_rc_oracle_short<Encoding::kACTG, Layout::kMSB, true>(fw_rc);
}

TEST(KmerExtractPackedBytewiseScalarFwRc, CheckedActgLsb)
{
    check_fw_rc_oracle_short<Encoding::kACTG, Layout::kLSB, true>(fw_rc);
}

// =================================================================================================
//     Ranges, Symmetry, Forward K-mers
// =================================================================================================

TEST(KmerExtractPackedBytewiseScalarFwRc, RangesMsb)
{
    check_fw_rc_ranges<Encoding::kACGT, Layout::kMSB, false>(fw_rc_positions);
    check_fw_rc_ranges<Encoding::kACGT, Layout::kMSB, true>(fw_rc_positions);
    check_fw_rc_ranges<Encoding::kACTG, Layout::kMSB, false>(fw_rc_positions);
    check_fw_rc_ranges<Encoding::kACTG, Layout::kMSB, true>(fw_rc_positions);
}

TEST(KmerExtractPackedBytewiseScalarFwRc, RangesLsb)
{
    check_fw_rc_ranges<Encoding::kACGT, Layout::kLSB, false>(fw_rc_positions);
    check_fw_rc_ranges<Encoding::kACGT, Layout::kLSB, true>(fw_rc_positions);
    check_fw_rc_ranges<Encoding::kACTG, Layout::kLSB, false>(fw_rc_positions);
    check_fw_rc_ranges<Encoding::kACTG, Layout::kLSB, true>(fw_rc_positions);
}

TEST(KmerExtractPackedBytewiseScalarFwRc, SymmetryMsb)
{
    check_fw_rc_symmetry<Encoding::kACGT, Layout::kMSB, false>(fw_rc);
    check_fw_rc_symmetry<Encoding::kACGT, Layout::kMSB, true>(fw_rc);
    check_fw_rc_symmetry<Encoding::kACTG, Layout::kMSB, false>(fw_rc);
    check_fw_rc_symmetry<Encoding::kACTG, Layout::kMSB, true>(fw_rc);
}

TEST(KmerExtractPackedBytewiseScalarFwRc, SymmetryLsb)
{
    check_fw_rc_symmetry<Encoding::kACGT, Layout::kLSB, false>(fw_rc);
    check_fw_rc_symmetry<Encoding::kACGT, Layout::kLSB, true>(fw_rc);
    check_fw_rc_symmetry<Encoding::kACTG, Layout::kLSB, false>(fw_rc);
    check_fw_rc_symmetry<Encoding::kACTG, Layout::kLSB, true>(fw_rc);
}

TEST(KmerExtractPackedBytewiseScalarFwRc, ForwardUnchangedMsb)
{
    check_fw_rc_forward_unchanged<Encoding::kACGT, Layout::kMSB, false>(fw_rc, fw_rc_forward);
    check_fw_rc_forward_unchanged<Encoding::kACGT, Layout::kMSB, true>(fw_rc, fw_rc_forward);
}

TEST(KmerExtractPackedBytewiseScalarFwRc, ForwardUnchangedLsb)
{
    check_fw_rc_forward_unchanged<Encoding::kACGT, Layout::kLSB, false>(fw_rc, fw_rc_forward);
    check_fw_rc_forward_unchanged<Encoding::kACGT, Layout::kLSB, true>(fw_rc, fw_rc_forward);
}

TEST(KmerExtractPackedBytewiseScalarFwRc, Throws)
{
    check_fw_rc_throws<Encoding::kACGT, Layout::kMSB, false>(fw_rc);
    check_fw_rc_throws<Encoding::kACGT, Layout::kLSB, true>(fw_rc);
}
