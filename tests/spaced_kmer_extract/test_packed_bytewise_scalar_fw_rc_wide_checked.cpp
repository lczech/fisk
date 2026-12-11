#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "fisk/bit_extract/bit_extract.hpp"
#include "fisk/core/types.hpp"
#include "fisk/spaced_kmer_extract/mask.hpp"
#include "fisk/spaced_kmer_extract/packed_bytewise_scalar.hpp"
#include "spaced_kmer_extract/common.hpp"
#include "spaced_kmer_extract/packed_fw_rc_common.hpp"
#include "testing.hpp"

using namespace fisk;

// The extraction of the spaced k-mers of both strands from checked input by the loop of
// packed_bytewise_scalar.hpp, for spans above 32, see
// test_packed_bytewise_scalar_fw_rc_checked.cpp, and _wide_checked_ranges.cpp for the comparison
// with the forward loop and the ranges.

// =================================================================================================
//     Helpers
// =================================================================================================

static constexpr auto as_is = [](auto const& masks) { return masks; };

// The loop with the bit loop, in all callback forms, with the default `MaxCompiledPieces`.
static constexpr auto fw_rc = [](auto const& view, std::vector<std::string> const& mask_strings) {
    return collect_spaced_fw_rc_scalar<128>(
        view, mask_strings, as_is, bit_extract_bit_loop
    );
};

// The same with a copy of the loop for one piece only, and for each piece count, through the sets
// of masks only.
static constexpr auto fw_rc_one_piece = [](
    auto const& view, std::vector<std::string> const& mask_strings
) {
    return collect_spaced_fw_rc_scalar<128, 1, false>(
        view, mask_strings, as_is, bit_extract_bit_loop
    );
};
static constexpr auto fw_rc_five_pieces = [](
    auto const& view, std::vector<std::string> const& mask_strings
) {
    return collect_spaced_fw_rc_scalar<128, 5, false>(
        view, mask_strings, as_is, bit_extract_bit_loop
    );
};

// =================================================================================================
//     Tests
// =================================================================================================

TEST(SpacedKmerExtractPackedBytewiseScalarFwRc, CheckedWideAcgtMsb)
{
    check_spaced_fw_rc_oracle<Encoding::kACGT, Layout::kMSB, true>(
        fw_rc, fw_rc_wide_mask_sets(), fw_rc_checked_spaced_sequences(true)
    );
}

TEST(SpacedKmerExtractPackedBytewiseScalarFwRc, CheckedWideAcgtLsb)
{
    check_spaced_fw_rc_oracle<Encoding::kACGT, Layout::kLSB, true>(
        fw_rc, fw_rc_wide_mask_sets(), fw_rc_checked_spaced_sequences(true)
    );
}

TEST(SpacedKmerExtractPackedBytewiseScalarFwRc, CheckedWideCompiledPieces)
{
    check_spaced_fw_rc_oracle<Encoding::kACGT, Layout::kMSB, true>(
        fw_rc_one_piece, fw_rc_wide_mask_sets(), fw_rc_checked_spaced_sequences(true)
    );
    check_spaced_fw_rc_oracle<Encoding::kACGT, Layout::kLSB, true>(
        fw_rc_five_pieces, fw_rc_wide_mask_sets(), fw_rc_checked_spaced_sequences(true)
    );
}

TEST(SpacedKmerExtractPackedBytewiseScalarFwRc, CheckedStepEndsLsb)
{
    check_spaced_fw_rc_step_ends<Encoding::kACGT, Layout::kLSB, true>(fw_rc);
}

TEST(SpacedKmerExtractPackedBytewiseScalarFwRc, CheckedWideNStressMsb)
{
    check_spaced_fw_rc_n_stress<Encoding::kACGT, Layout::kMSB>(
        fw_rc, fw_rc_single_masks(fw_rc_wide_mask_sets())
    );
}

TEST(SpacedKmerExtractPackedBytewiseScalarFwRc, CheckedWideNStressLsb)
{
    check_spaced_fw_rc_n_stress<Encoding::kACGT, Layout::kLSB>(
        fw_rc, fw_rc_single_masks(fw_rc_wide_mask_sets())
    );
}

TEST(SpacedKmerExtractPackedBytewiseScalarFwRc, CheckedWideSymmetry)
{
    auto const seqs = fw_rc_checked_spaced_sequences(true);
    check_spaced_fw_rc_symmetry<Encoding::kACGT, Layout::kMSB, true>(
        fw_rc, fw_rc_wide_mask_sets(), seqs
    );
    check_spaced_fw_rc_symmetry<Encoding::kACGT, Layout::kLSB, true>(
        fw_rc, fw_rc_wide_mask_sets(), seqs
    );
}
