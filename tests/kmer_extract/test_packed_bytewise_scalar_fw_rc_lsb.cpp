#include "fisk/core/types.hpp"
#include "kmer_extract/packed_bytewise_fw_rc_common.hpp"
#include "testing.hpp"

using namespace fisk;

// The extraction of the k-mers of both strands by the loops of packed_bytewise_scalar.hpp in the
// LSB Layout, see kmer_extract/packed_bytewise_fw_rc_common.hpp, and
// test_packed_bytewise_scalar.cpp for the forward k-mers. A file of its own, as its checks compile
// the loops of all k once more.

// =================================================================================================
//     Unchecked and Checked
// =================================================================================================

TEST(KmerExtractPackedBytewiseScalarFwRc, UncheckedAcgtLsb)
{
    check_fw_rc_oracle<Encoding::kACGT, Layout::kLSB, false>(fw_rc_packed_scalar);
}

TEST(KmerExtractPackedBytewiseScalarFwRc, UncheckedActgLsb)
{
    check_fw_rc_oracle_short<Encoding::kACTG, Layout::kLSB, false>(fw_rc_packed_scalar);
}

TEST(KmerExtractPackedBytewiseScalarFwRc, CheckedAcgtLsb)
{
    check_fw_rc_oracle<Encoding::kACGT, Layout::kLSB, true>(fw_rc_packed_scalar);
}

TEST(KmerExtractPackedBytewiseScalarFwRc, CheckedActgLsb)
{
    check_fw_rc_oracle_short<Encoding::kACTG, Layout::kLSB, true>(fw_rc_packed_scalar);
}

// =================================================================================================
//     Ranges, Symmetry, Forward K-mers, Errors
// =================================================================================================

TEST(KmerExtractPackedBytewiseScalarFwRc, RangesLsb)
{
    check_fw_rc_ranges<Encoding::kACGT, Layout::kLSB, false>(fw_rc_packed_scalar_positions);
    check_fw_rc_ranges<Encoding::kACGT, Layout::kLSB, true>(fw_rc_packed_scalar_positions);
    check_fw_rc_ranges<Encoding::kACTG, Layout::kLSB, false>(fw_rc_packed_scalar_positions);
    check_fw_rc_ranges<Encoding::kACTG, Layout::kLSB, true>(fw_rc_packed_scalar_positions);
}

TEST(KmerExtractPackedBytewiseScalarFwRc, SymmetryLsb)
{
    check_fw_rc_symmetry<Encoding::kACGT, Layout::kLSB, false>(fw_rc_packed_scalar);
    check_fw_rc_symmetry<Encoding::kACGT, Layout::kLSB, true>(fw_rc_packed_scalar);
    check_fw_rc_symmetry<Encoding::kACTG, Layout::kLSB, false>(fw_rc_packed_scalar);
    check_fw_rc_symmetry<Encoding::kACTG, Layout::kLSB, true>(fw_rc_packed_scalar);
}

TEST(KmerExtractPackedBytewiseScalarFwRc, ForwardUnchangedLsb)
{
    check_fw_rc_forward_unchanged<Encoding::kACGT, Layout::kLSB, false>(
        fw_rc_packed_scalar, fw_rc_packed_scalar_forward
    );
    check_fw_rc_forward_unchanged<Encoding::kACGT, Layout::kLSB, true>(
        fw_rc_packed_scalar, fw_rc_packed_scalar_forward
    );
}

TEST(KmerExtractPackedBytewiseScalarFwRc, ThrowsLsb)
{
    check_fw_rc_throws<Encoding::kACGT, Layout::kLSB, true>(fw_rc_packed_scalar);
}
