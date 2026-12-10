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

// The extraction of the spaced k-mers of both strands by the loop of packed_bytewise_scalar.hpp
// with the ACTG encoding, see test_packed_bytewise_scalar_fw_rc_checked.cpp and _wide_checked.cpp:
// checked in one layout and unchecked in the other, for spans up to 32 and above.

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

// The same for spans above 32.
static constexpr auto fw_rc_wide = [](
    auto const& view, std::vector<std::string> const& mask_strings
) {
    return collect_spaced_fw_rc_scalar<128>(view, mask_strings, as_is, bit_extract_bit_loop);
};

// =================================================================================================
//     Tests
// =================================================================================================

TEST(SpacedKmerExtractPackedBytewiseScalarFwRc, CheckedActgMsb)
{
    check_spaced_fw_rc_oracle<Encoding::kACTG, Layout::kMSB, true>(
        fw_rc, fw_rc_mask_sets(), fw_rc_checked_spaced_sequences(false)
    );
}

TEST(SpacedKmerExtractPackedBytewiseScalarFwRc, UncheckedActgLsb)
{
    check_spaced_fw_rc_oracle<Encoding::kACTG, Layout::kLSB, false>(
        fw_rc, fw_rc_mask_sets(), fw_rc_unchecked_spaced_sequences(false)
    );
}

TEST(SpacedKmerExtractPackedBytewiseScalarFwRc, CheckedWideActgLsb)
{
    check_spaced_fw_rc_oracle<Encoding::kACTG, Layout::kLSB, true>(
        fw_rc_wide, fw_rc_wide_mask_sets(), fw_rc_checked_spaced_sequences(true)
    );
}

TEST(SpacedKmerExtractPackedBytewiseScalarFwRc, UncheckedWideActgMsb)
{
    check_spaced_fw_rc_oracle<Encoding::kACTG, Layout::kMSB, false>(
        fw_rc_wide, fw_rc_wide_mask_sets(), fw_rc_unchecked_spaced_sequences(true)
    );
}
