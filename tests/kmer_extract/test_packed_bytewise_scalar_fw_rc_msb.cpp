#include "fisk/core/types.hpp"
#include "kmer_extract/packed_bytewise_fw_rc_common.hpp"
#include "testing.hpp"

using namespace fisk;

// The extraction of the k-mers of both strands by the loops of packed_bytewise_scalar.hpp in the
// MSB Layout, see kmer_extract/packed_bytewise_fw_rc_common.hpp, and
// test_packed_bytewise_scalar.cpp for the forward k-mers. A file of its own, as its checks compile
// the loops of all k once more.

// =================================================================================================
//     Unchecked and Checked
// =================================================================================================

TEST(KmerExtractPackedBytewiseScalarFwRc, UncheckedAcgtMsb)
{
    check_fw_rc_oracle<Encoding::kACGT, Layout::kMSB, false>(fw_rc_packed_scalar);
}

TEST(KmerExtractPackedBytewiseScalarFwRc, UncheckedActgMsb)
{
    check_fw_rc_oracle_short<Encoding::kACTG, Layout::kMSB, false>(fw_rc_packed_scalar);
}

TEST(KmerExtractPackedBytewiseScalarFwRc, CheckedAcgtMsb)
{
    check_fw_rc_oracle<Encoding::kACGT, Layout::kMSB, true>(fw_rc_packed_scalar);
}

TEST(KmerExtractPackedBytewiseScalarFwRc, CheckedActgMsb)
{
    check_fw_rc_oracle_short<Encoding::kACTG, Layout::kMSB, true>(fw_rc_packed_scalar);
}

// =================================================================================================
//     Ranges, Symmetry, Forward K-mers, Errors
// =================================================================================================

TEST(KmerExtractPackedBytewiseScalarFwRc, RangesMsb)
{
    check_fw_rc_ranges<Encoding::kACGT, Layout::kMSB, false>(fw_rc_packed_scalar_positions);
    check_fw_rc_ranges<Encoding::kACGT, Layout::kMSB, true>(fw_rc_packed_scalar_positions);
    check_fw_rc_ranges<Encoding::kACTG, Layout::kMSB, false>(fw_rc_packed_scalar_positions);
    check_fw_rc_ranges<Encoding::kACTG, Layout::kMSB, true>(fw_rc_packed_scalar_positions);
}

TEST(KmerExtractPackedBytewiseScalarFwRc, SymmetryMsb)
{
    check_fw_rc_symmetry<Encoding::kACGT, Layout::kMSB, false>(fw_rc_packed_scalar);
    check_fw_rc_symmetry<Encoding::kACGT, Layout::kMSB, true>(fw_rc_packed_scalar);
    check_fw_rc_symmetry<Encoding::kACTG, Layout::kMSB, false>(fw_rc_packed_scalar);
    check_fw_rc_symmetry<Encoding::kACTG, Layout::kMSB, true>(fw_rc_packed_scalar);
}

TEST(KmerExtractPackedBytewiseScalarFwRc, ForwardUnchangedMsb)
{
    check_fw_rc_forward_unchanged<Encoding::kACGT, Layout::kMSB, false>(
        fw_rc_packed_scalar, fw_rc_packed_scalar_forward
    );
    check_fw_rc_forward_unchanged<Encoding::kACGT, Layout::kMSB, true>(
        fw_rc_packed_scalar, fw_rc_packed_scalar_forward
    );
}

TEST(KmerExtractPackedBytewiseScalarFwRc, ThrowsMsb)
{
    check_fw_rc_throws<Encoding::kACGT, Layout::kMSB, false>(fw_rc_packed_scalar);
}
