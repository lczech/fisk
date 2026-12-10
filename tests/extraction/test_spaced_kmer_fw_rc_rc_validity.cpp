#include <cstddef>
#include <string>
#include <vector>

#include "fisk/bit_extract/bit_extract.hpp"
#include "fisk/bit_extract/simd.hpp"
#include "fisk/core/types.hpp"
#include "fisk/extraction/estimate.hpp"
#include "fisk/extraction/spaced_kmer_mask_forms.hpp"
#include "fisk/kmer_extract/ascii_chunked.hpp"
#include "fisk/sequence_pack/complement.hpp"
#include "fisk/spaced_kmer_extract/ascii_chunked_scalar.hpp"
#include "fisk/spaced_kmer_extract/ascii_chunked_simd.hpp"
#include "fisk/spaced_kmer_extract/packed_bytewise_scalar.hpp"
#include "fisk/spaced_kmer_extract/packed_bytewise_simd.hpp"
#include "extraction/common.hpp"
#include "extraction/fw_rc_common.hpp"
#include "oracle.hpp"
#include "testing.hpp"

using namespace fisk;

constexpr auto kAcgt = Encoding::kACGT;
constexpr auto kMsb = Layout::kMSB;

// =================================================================================================
//     Precomputed Reverse Complement Validity
// =================================================================================================

// The free functions of both strands pass the SpacedKmerRcValidity of SpacedKmerMaskForms to the
// internal functions behind the functions of both strands, which otherwise compute it from the
// masks, see with_spaced_kmer_rc_validity() (spaced_kmer_extract/mask.hpp). Each of these internal
// functions is checked here with a precomputed rc validity from checked input: that of the masks,
// which gives the calls of the oracle, and that of their mirror images, which keeps the positions
// of the forward strand, so that the rc strand is valid exactly where the forward strand is.

using RcValidity = SpacedKmerRcValidity<kDefaultMaxSpan>;
constexpr std::size_t kMasks = 2;

// The masks, mirror images of each other, and not of themselves.
std::vector<std::string> const rc_validity_masks = {"1101101", "1011011"};

// Checks `run`, called as `run(seq, rc_validity, callback)`, with the precomputed `rc_validity` of
// the masks above, and with that of their mirror images.
template <typename Run>
static void check_precomputed_rc_validity(
    SpacedKmerMaskForms<kMsb, kMasks> const& mask_forms, Run const& run
) {
    SpacedKmerMaskForms<kMsb, kMasks> const mirror_forms({"1011011", "1101101"});
    auto const masks_rc_validity = mask_forms.rc_validity().first<kMasks>();
    auto const mirror_rc_validity = mirror_forms.rc_validity().first<kMasks>();
    for (auto const& seq : extraction_fw_rc_sequences<InputCheck::kChecked>(7)) {
        auto const expected = fw_rc_by_mask(
            oracle_spaced_fw_rc_events<kAcgt, kMsb>(seq, rc_validity_masks, true)
        );
        SpacedFwRcRecorder<kAcgt, kMsb> with_masks;
        run(seq, masks_rc_validity, with_masks);
        check_spaced_fw_rc_events(fw_rc_by_mask(with_masks.events), expected);

        SpacedFwRcRecorder<kAcgt, kMsb> with_mirror;
        run(seq, mirror_rc_validity, with_mirror);
        for (auto const& event : with_mirror.events) {
            EXPECT_EQ(event.strands, kBothStrands);
        }
        check_spaced_events(
            forward_spaced_events(fw_rc_by_mask(with_mirror.events)),
            forward_spaced_events(expected)
        );
    }
}

// A callback of the SIMD loops that records the pairs one by one.
template <typename Recorder>
static auto fw_rc_lanes_recorder(Recorder& recorder)
{
    return [&recorder](
        std::size_t pos, std::size_t mask_idx, auto fw_kmers, auto rc_kmers, auto fw_lanes,
        auto rc_lanes
    ) {
        for_each_valid_lane_fw_rc(
            pos, fw_kmers, rc_kmers, fw_lanes, rc_lanes,
            [&](
                std::size_t lane_pos, auto const& fw_kmer, auto const& rc_kmer,
                StrandValidity strand_validity
            ) {
                recorder(lane_pos, mask_idx, fw_kmer, rc_kmer, strand_validity);
            }
        );
    };
}

TEST(SpacedKmerFwRcRcValidity, Precomputed)
{
    SpacedKmerMaskForms<kMsb, kMasks> const mask_forms(rc_validity_masks);
    WordEncoderButterfly<kAcgt, kMsb> const encoder{};
    PackedSequenceWithValidity<kAcgt, kMsb> scratch;
    ComplementScratch<kAcgt, kMsb> complement_scratch;
    auto const masks = mask_forms.get<BitExtractButterflyMask>().first<kMasks>();

    check_precomputed_rc_validity(mask_forms, [&](auto const& seq, auto rc_validity, auto& rec) {
        detail::for_each_spaced_kmer_fw_rc_ascii_chunked_scalar<64, kDefaultMaxCompiledPieces>(
            seq, 7, masks, encoder, bit_extract_butterfly, scratch, complement_scratch, rec,
            rc_validity
        );
    });
    check_precomputed_rc_validity(mask_forms, [&](auto const& seq, auto rc_validity, auto& rec) {
        auto const packed = pack_sequence_checked(seq, encoder);
        detail::for_each_spaced_kmer_fw_rc_packed_bytewise_scalar<
            64, kDefaultMaxCompiledPieces, false
        >(packed, 7, masks, bit_extract_butterfly, complement_scratch, rec, rc_validity);
    });

    [&]<typename... Simd>(detail::TypeList<Simd...>) {
        ([&] {
            using Kernel = BitExtractKernelButterfly<Simd>;
            auto const kernels = mask_forms.get<Kernel>().template first<kMasks>();
            check_precomputed_rc_validity(
                mask_forms, [&](auto const& seq, auto rc_validity, auto& rec) {
                    auto callback = fw_rc_lanes_recorder(rec);
                    detail::for_each_spaced_kmer_fw_rc_ascii_chunked_simd<
                        64, kDefaultMaxCompiledPieces
                    >(
                        seq, kernels, encoder, scratch, complement_scratch, callback,
                        rc_validity
                    );
                }
            );
            check_precomputed_rc_validity(
                mask_forms, [&](auto const& seq, auto rc_validity, auto& rec) {
                    auto const packed = pack_sequence_checked(seq, encoder);
                    auto callback = fw_rc_lanes_recorder(rec);
                    detail::for_each_spaced_kmer_fw_rc_packed_bytewise_simd<
                        64, kDefaultMaxCompiledPieces
                    >(packed, kernels, complement_scratch, callback, rc_validity);
                }
            );
        }(), ...);
    }(detail::CandidateSimdArchs{});
}
