#include <cstddef>
#include <string>
#include <vector>

#include "fisk/bit_extract/simd.hpp"
#include "fisk/core/types.hpp"
#include "fisk/simd/avx2.hpp"
#include "fisk/simd/avx512.hpp"
#include "fisk/simd/neon.hpp"
#include "fisk/simd/scalar.hpp"
#include "fisk/simd/sse2.hpp"
#include "fisk/spaced_kmer_extract/packed_bytewise_simd.hpp"
#include "spaced_kmer_extract/common.hpp"
#include "spaced_kmer_extract/packed_fw_rc_common.hpp"
#include "testing.hpp"

using namespace fisk;

// The extraction of the spaced k-mers of both strands by the loop of packed_bytewise_simd.hpp, for
// spans above 32, with a copy of the loop for one piece only and for each piece count, and from
// ranges of a longer sequence, see test_packed_bytewise_simd_fw_rc_checked.cpp.

// =================================================================================================
//     Helpers
// =================================================================================================

// The loop with the butterfly kernel of SimdScalar and `MaxCompiledPieces`.
template <std::size_t MaxCompiledPieces>
static constexpr auto fw_rc = [](auto const& view, std::vector<std::string> const& mask_strings) {
    return collect_spaced_fw_rc_simd<BitExtractKernelButterfly<SimdScalar>, 128, MaxCompiledPieces>(
        view, mask_strings
    );
};

// =================================================================================================
//     Tests
// =================================================================================================

// Against the oracle, unchecked and checked, in both layouts.
TEST(SpacedKmerExtractPackedBytewiseSimdFwRc, WideCompiledPieces)
{
    auto const unchecked = fw_rc_unchecked_spaced_sequences(true);
    auto const checked = fw_rc_checked_spaced_sequences(true);
    check_spaced_fw_rc_oracle<Encoding::kACGT, Layout::kMSB, false>(
        fw_rc<1>, fw_rc_wide_mask_sets(), unchecked
    );
    check_spaced_fw_rc_oracle<Encoding::kACGT, Layout::kLSB, true>(
        fw_rc<1>, fw_rc_wide_mask_sets(), checked
    );
    check_spaced_fw_rc_oracle<Encoding::kACGT, Layout::kLSB, false>(
        fw_rc<5>, fw_rc_wide_mask_sets(), unchecked
    );
    check_spaced_fw_rc_oracle<Encoding::kACGT, Layout::kMSB, true>(
        fw_rc<5>, fw_rc_wide_mask_sets(), checked
    );
}

// Ranges of a longer sequence, see check_spaced_fw_rc_ranges().
TEST(SpacedKmerExtractPackedBytewiseSimdFwRc, WideRanges)
{
    std::vector<std::size_t> const spans = {33, 57, 64, 100, 128};
    check_spaced_fw_rc_ranges<Encoding::kACGT, Layout::kLSB, false>(
        fw_rc<kDefaultMaxCompiledPieces>, fw_rc_unchecked_spaced_sequences(true), spans
    );
}
