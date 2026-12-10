#include <cstddef>
#include <string>
#include <vector>

#include "fisk/bit_extract/bit_extract.hpp"
#include "fisk/core/types.hpp"
#include "fisk/spaced_kmer_extract/packed_bytewise_scalar.hpp"
#include "spaced_kmer_extract/common.hpp"
#include "spaced_kmer_extract/packed_fw_rc_common.hpp"
#include "testing.hpp"

using namespace fisk;

// The extraction of the spaced k-mers of both strands from checked input by the loop of
// packed_bytewise_scalar.hpp, for spans above 32, compared with the forward loop, and from ranges
// of packed sequences, see test_packed_bytewise_scalar_fw_rc_wide_checked.cpp.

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

// The same through the std::span of masks only, for the ranges, which have two masks.
static constexpr auto fw_rc_sets = [](
    auto const& view, std::vector<std::string> const& mask_strings
) {
    return collect_spaced_fw_rc_scalar<128, kDefaultMaxCompiledPieces, false>(
        view, mask_strings, as_is, bit_extract_bit_loop
    );
};

// The forward loop, for the comparison with the forward strand.
static constexpr auto forward = [](auto const& packed, std::vector<std::string> const& masks) {
    return forward_spaced_scalar<128>(packed, masks);
};

// =================================================================================================
//     Tests
// =================================================================================================

TEST(SpacedKmerExtractPackedBytewiseScalarFwRc, CheckedWideForwardUnchanged)
{
    auto const seqs = fw_rc_checked_spaced_sequences(true);
    check_spaced_fw_rc_forward_unchanged<Encoding::kACGT, Layout::kMSB, true>(
        fw_rc, forward, fw_rc_wide_mask_sets(), seqs
    );
    check_spaced_fw_rc_forward_unchanged<Encoding::kACGT, Layout::kLSB, true>(
        fw_rc, forward, fw_rc_wide_mask_sets(), seqs
    );
}

TEST(SpacedKmerExtractPackedBytewiseScalarFwRc, CheckedWideRanges)
{
    auto const seqs = fw_rc_checked_spaced_sequences(true);
    std::vector<std::size_t> const spans = {33, 57, 61, 86};
    check_spaced_fw_rc_ranges<Encoding::kACGT, Layout::kMSB, true>(fw_rc_sets, seqs, spans);
    check_spaced_fw_rc_ranges<Encoding::kACGT, Layout::kLSB, true>(fw_rc_sets, seqs, spans);
}
