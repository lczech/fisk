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
// packed_bytewise_scalar.hpp, for spans up to 32, see
// test_packed_bytewise_scalar_fw_rc_checked.cpp.

// =================================================================================================
//     Helpers
// =================================================================================================

// The masks as they are, for the bit extraction functions that take a BitExtractMask.
static constexpr auto as_is = [](auto const& masks) { return masks; };

// The loop with the bit loop, in all callback forms.
static constexpr auto fw_rc = [](auto const& view, std::vector<std::string> const& mask_strings) {
    return collect_spaced_fw_rc_scalar<kNarrowMaxSpan>(
        view, mask_strings, as_is, bit_extract_bit_loop
    );
};

// The forward loop, for the comparison with the forward strand.
static constexpr auto forward = [](auto const& packed, std::vector<std::string> const& masks) {
    return forward_spaced_scalar<kNarrowMaxSpan>(packed, masks);
};

// =================================================================================================
//     Tests
// =================================================================================================

TEST(SpacedKmerExtractPackedBytewiseScalarFwRc, UncheckedAcgtMsb)
{
    check_spaced_fw_rc_oracle<Encoding::kACGT, Layout::kMSB, false>(
        fw_rc, fw_rc_mask_sets(), fw_rc_unchecked_spaced_sequences(false)
    );
}

TEST(SpacedKmerExtractPackedBytewiseScalarFwRc, UncheckedAcgtLsb)
{
    check_spaced_fw_rc_oracle<Encoding::kACGT, Layout::kLSB, false>(
        fw_rc, fw_rc_mask_sets(), fw_rc_unchecked_spaced_sequences(false)
    );
}

TEST(SpacedKmerExtractPackedBytewiseScalarFwRc, UncheckedSymmetry)
{
    auto const seqs = fw_rc_unchecked_spaced_sequences(false);
    check_spaced_fw_rc_symmetry<Encoding::kACGT, Layout::kMSB, false>(
        fw_rc, fw_rc_mask_sets(), seqs
    );
    check_spaced_fw_rc_symmetry<Encoding::kACGT, Layout::kLSB, false>(
        fw_rc, fw_rc_mask_sets(), seqs
    );
}

TEST(SpacedKmerExtractPackedBytewiseScalarFwRc, UncheckedForwardUnchanged)
{
    auto const seqs = fw_rc_unchecked_spaced_sequences(false);
    check_spaced_fw_rc_forward_unchanged<Encoding::kACGT, Layout::kMSB, false>(
        fw_rc, forward, fw_rc_mask_sets(), seqs
    );
    check_spaced_fw_rc_forward_unchanged<Encoding::kACGT, Layout::kLSB, false>(
        fw_rc, forward, fw_rc_mask_sets(), seqs
    );
}

TEST(SpacedKmerExtractPackedBytewiseScalarFwRc, UncheckedRanges)
{
    auto const seqs = fw_rc_unchecked_spaced_sequences(false);
    std::vector<std::size_t> const spans = {1, 5, 16, 29, 31, 32};
    check_spaced_fw_rc_ranges<Encoding::kACGT, Layout::kMSB, false>(fw_rc, seqs, spans);
    check_spaced_fw_rc_ranges<Encoding::kACGT, Layout::kLSB, false>(fw_rc, seqs, spans);
}

TEST(SpacedKmerExtractPackedBytewiseScalarFwRc, UncheckedManyMasks)
{
    check_spaced_fw_rc_many_masks<Encoding::kACGT, Layout::kMSB, false>();
    check_spaced_fw_rc_many_masks<Encoding::kACGT, Layout::kLSB, false>();
}
