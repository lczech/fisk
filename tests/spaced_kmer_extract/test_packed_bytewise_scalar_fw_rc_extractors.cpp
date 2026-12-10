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
// with every bit extractor, for spans up to 32, see test_packed_bytewise_scalar_fw_rc_checked.cpp.
// The loop hands the windows of both strands to the bit extractor in the same way for each of
// them, so that each extractor runs unchecked in one layout, through the sets of masks only.

// =================================================================================================
//     Helpers
// =================================================================================================

// Checks the loop with the masks in the form `convert(masks)` and the bit extractor `bit_ext`
// against the oracle, unchecked in `L`.
template <Layout L, typename Convert, typename BitExtract>
static void check_extractor(Convert const& convert, BitExtract const& bit_ext)
{
    auto const fw_rc = [&](auto const& view, std::vector<std::string> const& mask_strings) {
        return collect_spaced_fw_rc_scalar<kNarrowMaxSpan, kDefaultMaxCompiledPieces, false>(
            view, mask_strings, convert, bit_ext
        );
    };
    check_spaced_fw_rc_oracle<Encoding::kACGT, L, false>(
        fw_rc, fw_rc_mask_sets(), fw_rc_unchecked_spaced_sequences(true)
    );
}

static constexpr auto as_is = [](auto const& masks) { return masks; };
static constexpr auto block_shift = [](auto const& masks) {
    return make_spaced_kmer_block_shift_masks(masks);
};
static constexpr auto butterfly = [](auto const& masks) {
    return make_spaced_kmer_butterfly_masks(masks);
};

// =================================================================================================
//     Tests
// =================================================================================================

TEST(SpacedKmerExtractPackedBytewiseScalarFwRc, ExtractorBitLoop)
{
    check_extractor<Layout::kMSB>(as_is, bit_extract_bit_loop);
}

TEST(SpacedKmerExtractPackedBytewiseScalarFwRc, ExtractorSplit32)
{
    check_extractor<Layout::kLSB>(as_is, bit_extract_split32);
}

TEST(SpacedKmerExtractPackedBytewiseScalarFwRc, ExtractorByteLookup)
{
    check_extractor<Layout::kMSB>(as_is, bit_extract_byte_lookup);
}

TEST(SpacedKmerExtractPackedBytewiseScalarFwRc, ExtractorBlockShift)
{
    check_extractor<Layout::kLSB>(block_shift, bit_extract_block_shift);
}

TEST(SpacedKmerExtractPackedBytewiseScalarFwRc, ExtractorBlockShiftUnrolled)
{
    check_extractor<Layout::kMSB>(block_shift, bit_extract_block_shift_unrolled<2>);
    check_extractor<Layout::kLSB>(block_shift, bit_extract_block_shift_unrolled<4>);
    check_extractor<Layout::kMSB>(block_shift, bit_extract_block_shift_unrolled<8>);
}

TEST(SpacedKmerExtractPackedBytewiseScalarFwRc, ExtractorButterfly)
{
    check_extractor<Layout::kLSB>(butterfly, bit_extract_butterfly);
}

#if defined(FISK_HAS_BMI2)
TEST(SpacedKmerExtractPackedBytewiseScalarFwRc, ExtractorPext)
{
    check_extractor<Layout::kMSB>(as_is, bit_extract_pext);
}
#endif
