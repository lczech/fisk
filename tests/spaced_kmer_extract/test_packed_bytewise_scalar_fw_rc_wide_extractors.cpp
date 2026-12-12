#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <vector>

#include "fisk/bit_extract/bit_extract.hpp"
#include "fisk/core/types.hpp"
#include "fisk/spaced_kmer_extract/mask.hpp"
#include "fisk/spaced_kmer_extract/packed_bytewise_scalar.hpp"
#include "fisk/util/random.hpp"
#include "spaced_kmer_extract/common.hpp"
#include "spaced_kmer_extract/packed_fw_rc_common.hpp"
#include "testing.hpp"

using namespace fisk;

// The extraction of the spaced k-mers of both strands by the loop of packed_bytewise_scalar.hpp
// with the bit extraction mask forms of its scalar candidates in for_each_spaced_kmer_fw_rc() and
// for_each_spaced_kmer_canonical(), PEXT and the butterfly, and with the block shift, for masks of
// more than one piece, of spans above 32; see test_packed_bytewise_scalar_fw_rc_extractors.cpp for
// spans up to 32. The loop puts the spaced k-mers of more than one piece together from the bits
// that it extracts with each piece, shifted by the mask shift of the piece, which depends on the
// weights of the pieces, see make_spaced_kmer_mask(). Each form runs unchecked in both Layouts,
// through the sets of masks only.

// =================================================================================================
//     Helpers
// =================================================================================================

// The masks of fw_rc_wide_mask_sets(), and sets of two and four random masks of random weights, of
// spans 40 to 100, each of more than one piece.
static std::vector<std::vector<std::string>> const& wide_extractor_mask_sets()
{
    static std::vector<std::vector<std::string>> const sets = [] {
        std::vector<std::vector<std::string>> out = fw_rc_wide_mask_sets();
        Splitmix64 rng(4057);
        for (std::size_t const span_k : std::initializer_list<std::size_t>{40, 45, 57, 64, 100}) {
            for (std::size_t const count : std::initializer_list<std::size_t>{2, 4}) {
                std::vector<std::string> set;
                for (std::size_t m = 0; m < count; ++m) {
                    set.push_back(random_fw_rc_mask(rng, span_k, 2 + rng.get_uint64() % 31));
                }
                out.push_back(set);
            }
        }
        return out;
    }();
    return sets;
}

// Checks the loop with the masks in the form `convert(masks)` and the bit extractor `bit_ext`
// against the oracle, unchecked in `L`.
template <Layout L, typename Convert, typename BitExtract>
static void check_wide_extractor(Convert const& convert, BitExtract const& bit_ext)
{
    auto const fw_rc = [&](auto const& view, std::vector<std::string> const& mask_strings) {
        return collect_spaced_fw_rc_scalar<128, kDefaultMaxCompiledPieces, false>(
            view, mask_strings, convert, bit_ext
        );
    };
    check_spaced_fw_rc_oracle<Encoding::kACGT, L, false>(
        fw_rc, wide_extractor_mask_sets(), fw_rc_unchecked_spaced_sequences(true)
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

TEST(SpacedKmerExtractPackedBytewiseScalarFwRc, WideExtractorButterfly)
{
    check_wide_extractor<Layout::kMSB>(butterfly, bit_extract_butterfly);
    check_wide_extractor<Layout::kLSB>(butterfly, bit_extract_butterfly);
}

TEST(SpacedKmerExtractPackedBytewiseScalarFwRc, WideExtractorBlockShift)
{
    check_wide_extractor<Layout::kMSB>(block_shift, bit_extract_block_shift);
    check_wide_extractor<Layout::kLSB>(block_shift, bit_extract_block_shift);
}

#if defined(FISK_HAS_BMI2)
TEST(SpacedKmerExtractPackedBytewiseScalarFwRc, WideExtractorPext)
{
    check_wide_extractor<Layout::kMSB>(as_is, bit_extract_pext);
    check_wide_extractor<Layout::kLSB>(as_is, bit_extract_pext);
}
#endif
