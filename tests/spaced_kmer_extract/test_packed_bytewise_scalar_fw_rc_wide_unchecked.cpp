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

// The extraction of the spaced k-mers of both strands from unchecked input by the loop of
// packed_bytewise_scalar.hpp, for spans above 32, see
// test_packed_bytewise_scalar_fw_rc_checked.cpp.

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

TEST(SpacedKmerExtractPackedBytewiseScalarFwRc, UncheckedWideAcgtMsb)
{
    check_spaced_fw_rc_oracle<Encoding::kACGT, Layout::kMSB, false>(
        fw_rc, fw_rc_wide_mask_sets(), fw_rc_unchecked_spaced_sequences(true)
    );
}

TEST(SpacedKmerExtractPackedBytewiseScalarFwRc, UncheckedWideAcgtLsb)
{
    check_spaced_fw_rc_oracle<Encoding::kACGT, Layout::kLSB, false>(
        fw_rc, fw_rc_wide_mask_sets(), fw_rc_unchecked_spaced_sequences(true)
    );
}

TEST(SpacedKmerExtractPackedBytewiseScalarFwRc, UncheckedWideCompiledPieces)
{
    check_spaced_fw_rc_oracle<Encoding::kACGT, Layout::kLSB, false>(
        fw_rc_one_piece, fw_rc_wide_mask_sets(), fw_rc_unchecked_spaced_sequences(true)
    );
    check_spaced_fw_rc_oracle<Encoding::kACGT, Layout::kLSB, false>(
        fw_rc_five_pieces, fw_rc_wide_mask_sets(), fw_rc_unchecked_spaced_sequences(true)
    );
    check_spaced_fw_rc_oracle<Encoding::kACGT, Layout::kMSB, false>(
        fw_rc_five_pieces, fw_rc_wide_mask_sets(), fw_rc_unchecked_spaced_sequences(true)
    );
}

TEST(SpacedKmerExtractPackedBytewiseScalarFwRc, UncheckedStepEndsLsb)
{
    check_spaced_fw_rc_step_ends<Encoding::kACGT, Layout::kLSB, false>(fw_rc);
}

TEST(SpacedKmerExtractPackedBytewiseScalarFwRc, UncheckedWideSymmetry)
{
    check_spaced_fw_rc_symmetry<Encoding::kACGT, Layout::kLSB, false>(
        fw_rc, fw_rc_wide_mask_sets(), fw_rc_unchecked_spaced_sequences(true)
    );
}

TEST(SpacedKmerExtractPackedBytewiseScalarFwRc, UncheckedWideRanges)
{
    std::vector<std::size_t> const spans = {33, 57, 64, 100, 128};
    check_spaced_fw_rc_ranges<Encoding::kACGT, Layout::kMSB, false>(
        fw_rc, fw_rc_unchecked_spaced_sequences(true), spans
    );
}
