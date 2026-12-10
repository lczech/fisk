#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <vector>

#include "fisk/core/kmer_callback.hpp"
#include "fisk/core/types.hpp"
#include "fisk/extraction/estimate.hpp"
#include "fisk/extraction/for_each.hpp"
#include "fisk/extraction/kmer_estimate.hpp"
#include "fisk/extraction/spaced_kmer_estimate.hpp"
#include "fisk/extraction/spaced_kmer_mask_forms.hpp"
#include "extraction/candidate_names_common.hpp"
#include "extraction/common.hpp"
#include "oracle.hpp"
#include "testing.hpp"

using namespace fisk;

inline constexpr auto kAcgt = Encoding::kACGT;
inline constexpr auto kMsb = Layout::kMSB;
inline constexpr auto kAscii = InputFormat::kAscii;
inline constexpr auto kPacked = InputFormat::kPacked;
inline constexpr auto kChecked = InputCheck::kChecked;
inline constexpr auto kUnchecked = InputCheck::kUnchecked;
inline constexpr auto kBoth = CanonicalValidity::kBothStrands;
inline constexpr auto kEither = CanonicalValidity::kEitherStrand;

// =================================================================================================
//     Algorithm Tables of Both Strands
// =================================================================================================

// The names of the candidates of the free functions of both strands and of the canonical k-mers,
// such as for_each_kmer_fw_rc() and for_each_spaced_kmer_canonical(), the twins of those of
// for_each_kmer() and for_each_spaced_kmer(), against tables of the functions of both strands and
// of the canonical k-mers, as in test_candidate_names.cpp, and each free function against the
// function of the table of the name of its algorithm, its _algorithm_name(). The tests are in
// test_candidate_names_fw_rc*.cpp, split as each compiles all candidates and functions of its
// tables.

// -------------------------------------------------------------------------------------------------
//     K-mers
// -------------------------------------------------------------------------------------------------

inline constexpr std::size_t kK = 15;

// A callback that records the pairs of k-mers, as handed out one by one or in vectors, as two
// events each, the forward k-mer with `mask_idx` 0 and its reverse complement with 1.
struct KmerFwRcTableRecorder
{
    std::vector<SpacedEvent> events;

    template <typename K>
    void operator()(std::size_t pos, K const& fw_kmer, K const& rc_kmer)
    {
        events.push_back({pos, 0, kmer_value(fw_kmer)});
        events.push_back({pos, 1, kmer_value(rc_kmer)});
    }

    template <typename V, typename Valid>
    void operator()(std::size_t pos, V fw_kmers, V rc_kmers, Valid valid)
    {
        for_each_valid_lane_fw_rc(pos, fw_kmers, rc_kmers, valid, *this);
    }
};

// The checks of the `table` of the functions of both strands, or, if `Canonical`, of the
// canonical k-mers, for the input `I` and `C`.
template <InputFormat I, InputCheck C, bool Canonical, typename Table>
inline void check_kmer_fw_rc_table(Table const& table)
{
    using Recorder = std::conditional_t<Canonical, KmerTableRecorder, KmerFwRcTableRecorder>;
    using Candidates = typename detail::KmerFwRcEstimate<I, C, kAcgt, kMsb, Canonical>::type;
    check_algorithm_table<Recorder, I, C, kAcgt, kMsb>(Candidates{}, kK, table);

    auto const input = extraction_test_input<I, C, kAcgt, kMsb>("");
    if constexpr (Canonical) {
        check_free_function_table<Recorder, I, C, kAcgt, kMsb>(
            for_each_kmer_canonical_algorithm_name<C, kAcgt, kMsb>(input, kK),
            [](auto const& seq, auto& callback) {
                for_each_kmer_canonical<C, kAcgt, kMsb>(seq, kK, callback);
            },
            table
        );
    } else {
        check_free_function_table<Recorder, I, C, kAcgt, kMsb>(
            for_each_kmer_fw_rc_algorithm_name<C, kAcgt, kMsb>(input, kK),
            [](auto const& seq, auto& callback) {
                for_each_kmer_fw_rc<C, kAcgt, kMsb>(seq, kK, callback);
            },
            table
        );
    }
}

// -------------------------------------------------------------------------------------------------
//     Spaced K-mers
// -------------------------------------------------------------------------------------------------

// The masks of the tables, mirror images of each other, and not of themselves, so that the strands
// of a spaced k-mer can differ in their validity.
inline TableMaskForms const& fw_rc_table_masks()
{
    static TableMaskForms const masks({"1101101", "1011011"});
    return masks;
}

// A callback that records the pairs of spaced k-mers, as handed out one by one or in vectors, as
// two events each, with `mask_idx` holding the mask, the strand, and the StrandValidity: the
// forward spaced k-mer with `8 * mask_idx + strands`, and the rc one with `8 * mask_idx + 4 +
// strands`, each with the value 0 if its strand is not valid, as that value is unspecified.
struct SpacedFwRcTableRecorder
{
    template <typename K>
    void operator()(std::size_t pos, std::size_t mask_idx, K const& fw_kmer, K const& rc_kmer)
    {
        (*this)(pos, mask_idx, fw_kmer, rc_kmer, StrandValidity{kBothStrandsValid});
    }

    template <typename K>
    void operator()(
        std::size_t pos, std::size_t mask_idx, K const& fw_kmer, K const& rc_kmer,
        StrandValidity strand_validity
    ) {
        std::size_t const id = 8 * mask_idx + strand_validity.bits;
        events.push_back({pos, id, strand_validity.fw_strand_valid() ? kmer_value(fw_kmer) : 0});
        events.push_back({
            pos, id + 4, strand_validity.rc_strand_valid() ? kmer_value(rc_kmer) : 0
        });
    }

    template <KmerVectorType V>
    void operator()(
        std::size_t pos, std::size_t mask_idx, V fw_kmers, V rc_kmers, std::size_t valid_count
    ) {
        for_each_valid_lane_fw_rc(
            pos, fw_kmers, rc_kmers, valid_count,
            [&](std::size_t lane_pos, auto const& fw_kmer, auto const& rc_kmer) {
                (*this)(lane_pos, mask_idx, fw_kmer, rc_kmer);
            }
        );
    }

    template <KmerVectorType V, typename Lanes>
    void operator()(
        std::size_t pos, std::size_t mask_idx, V fw_kmers, V rc_kmers, Lanes fw_lanes,
        Lanes rc_lanes
    ) {
        for_each_valid_lane_fw_rc(
            pos, fw_kmers, rc_kmers, fw_lanes, rc_lanes,
            [&](
                std::size_t lane_pos, auto const& fw_kmer, auto const& rc_kmer,
                StrandValidity strand_validity
            ) {
                (*this)(lane_pos, mask_idx, fw_kmer, rc_kmer, strand_validity);
            }
        );
    }

    static constexpr std::uint8_t kBothStrandsValid =
        StrandValidity::kFwStrandValid | StrandValidity::kRcStrandValid;

    std::vector<SpacedEvent> events;
};

// The checks of the `table` of the functions of the spaced k-mers of both strands, or, if
// `Canonical`, of the canonical spaced k-mers, for the input `I` and `C`, and for checked
// canonical spaced k-mers, the CanonicalValidity `Validity`.
template <
    InputFormat I, InputCheck C, bool Canonical, CanonicalValidity Validity, typename Table
>
inline void check_spaced_fw_rc_table(Table const& table)
{
    using Recorder = std::conditional_t<Canonical, SpacedTableRecorder, SpacedFwRcTableRecorder>;
    using Candidates = typename detail::SpacedKmerFwRcEstimate<
        I, C, kAcgt, kMsb, kTableMasks, Canonical, Validity
    >::type;
    auto const& masks = fw_rc_table_masks();
    check_algorithm_table<Recorder, I, C, kAcgt, kMsb>(Candidates{}, masks, table);

    auto const input = extraction_test_input<I, C, kAcgt, kMsb>("");
    if constexpr (!Canonical) {
        check_free_function_table<Recorder, I, C, kAcgt, kMsb>(
            for_each_spaced_kmer_fw_rc_algorithm_name<C, kAcgt, kMsb>(input, masks),
            [&](auto const& seq, auto& callback) {
                for_each_spaced_kmer_fw_rc<C, kAcgt, kMsb>(seq, masks, callback);
            },
            table
        );
    } else if constexpr (C == kChecked) {
        check_free_function_table<Recorder, I, C, kAcgt, kMsb>(
            for_each_spaced_kmer_canonical_algorithm_name<Validity, C, kAcgt, kMsb>(input, masks),
            [&](auto const& seq, auto& callback) {
                for_each_spaced_kmer_canonical<Validity, C, kAcgt, kMsb>(seq, masks, callback);
            },
            table
        );
    } else {
        check_free_function_table<Recorder, I, C, kAcgt, kMsb>(
            for_each_spaced_kmer_canonical_algorithm_name<C, kAcgt, kMsb>(input, masks),
            [&](auto const& seq, auto& callback) {
                for_each_spaced_kmer_canonical<C, kAcgt, kMsb>(seq, masks, callback);
            },
            table
        );
    }
}
