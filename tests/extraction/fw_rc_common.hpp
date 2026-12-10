#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "fisk/core/kmer_callback.hpp"
#include "fisk/core/types.hpp"
#include "fisk/extraction/for_each.hpp"
#include "fisk/extraction/spaced_kmer_mask_forms.hpp"
#include "extraction/common.hpp"
#include "oracle.hpp"
#include "spaced_kmer_extract/chunked_canonical_common.hpp"
#include "spaced_kmer_extract/packed_fw_rc_common.hpp"
#include "testing.hpp"

// =================================================================================================
//     Extraction of Both Strands: Test Helpers
// =================================================================================================

// The helpers of the tests of the free functions of both strands and of the canonical k-mers, such
// as for_each_kmer_fw_rc() and for_each_spaced_kmer_canonical(), with the oracles of the k-mers of
// both strands, see oracle_rc_kmers_all_windows() (oracle.hpp) and oracle_spaced_fw_rc_events()
// (spaced_kmer_extract/packed_fw_rc_common.hpp).

// The name of the function of the loop of the estimates for the input, such as
// "for_each_kmer_fw_rc_ascii_checked_chunked" for `function` "for_each_kmer_fw_rc", see
// expected_kmer_estimate() and expected_spaced_estimate().
template <fisk::InputFormat I, fisk::InputCheck C>
inline std::string estimate_loop_name(std::string const& function)
{
    return function + (I == fisk::InputFormat::kAscii ? "_ascii_" : "_packed_") +
        (C == fisk::InputCheck::kChecked ? "checked_" : "unchecked_") +
        (I == fisk::InputFormat::kAscii ? "chunked" : "bytewise");
}

// A callback of single pairs of k-mers that records them.
struct KmerFwRcRecorder
{
    std::vector<std::size_t> positions;
    std::vector<std::uint64_t> fw_values;
    std::vector<std::uint64_t> rc_values;

    template <typename K>
    void operator()(std::size_t pos, K const& fw_kmer, K const& rc_kmer)
    {
        positions.push_back(pos);
        fw_values.push_back(fisk::kmer_value(fw_kmer));
        rc_values.push_back(fisk::kmer_value(rc_kmer));
    }
};

// A callback of single pairs of spaced k-mers that records them, from unchecked input with both
// strands valid, and from checked input with their StrandValidity.
template <fisk::Encoding E, fisk::Layout L>
struct SpacedFwRcRecorder
{
    using K = fisk::SpacedKmer<E, L>;
    std::vector<SpacedFwRcEvent> events;

    void operator()(std::size_t pos, std::size_t mask_idx, K const& fw_kmer, K const& rc_kmer)
    {
        events.push_back({pos, mask_idx, fw_kmer.value, rc_kmer.value, kBothStrands});
    }

    void operator()(
        std::size_t pos, std::size_t mask_idx, K const& fw_kmer, K const& rc_kmer,
        fisk::StrandValidity strand_validity
    ) {
        events.push_back({pos, mask_idx, fw_kmer.value, rc_kmer.value, strand_validity.bits});
    }
};

// The calls of each mask in the order of emission, one mask after the other: the order that all
// algorithms guarantee, see for_each_spaced_kmer().
inline std::vector<SpacedFwRcEvent> fw_rc_by_mask(std::vector<SpacedFwRcEvent> events)
{
    std::stable_sort(events.begin(), events.end(), [](auto const& lhs, auto const& rhs) {
        return lhs.mask_idx < rhs.mask_idx;
    });
    return events;
}

// The sets of masks of the tests of the free functions of spaced k-mers: masks that are not their
// own mirror image, so that the strands of a spaced k-mer can differ in their validity, alone and
// in sets of up to kMaxTestMasks, of spans up to 32, and of spans above 32 around the ends of their
// pieces, of up to the default maximum span.
inline std::vector<std::vector<std::string>> extraction_fw_rc_mask_sets()
{
    std::vector<std::vector<std::string>> sets = {
        {"1101"},
        {"10011", "11001", "11011"},
        random_masks(kMaxTestMasks, 11, 1),
        {
            std::string("1").append(28, '0').append("11"),
            std::string("11").append(28, '0').append("1")
        },
    };
    for (auto const& set : fw_rc_wide_mask_sets()) {
        std::size_t const span_k = set.front().size();
        if (span_k == 33 || span_k == 57 || span_k == 61 || span_k == 64) {
            sets.push_back(set);
        }
    }
    return sets;
}

// The sequences of the tests of the free functions of spaced k-mers with the masks of `span_k`:
// those of extraction_test_sequences(), and when checked, for spans up to 11, also those of
// fw_rc_n_stress_sequences(), which have an N at each position of the windows.
template <fisk::InputCheck C>
inline std::vector<std::string> extraction_fw_rc_sequences(std::size_t span_k)
{
    auto seqs = extraction_test_sequences<C>();
    if (C == fisk::InputCheck::kChecked && span_k <= 11) {
        for (auto& seq : fw_rc_n_stress_sequences(span_k)) {
            seqs.push_back(std::move(seq));
        }
    }
    return seqs;
}

// for_each_spaced_kmer_fw_rc() extracts the spaced k-mers of both strands of each mask, those of
// the oracle, with the StrandValidity of each pair from checked input, for the sets of
// extraction_fw_rc_mask_sets(), whose masks are not their own mirror image, with a callback of
// single pairs, and with one that also takes vectors, and runs the algorithm of the estimate, see
// expected_spaced_estimate(), as for_each_spaced_kmer() does, see test_for_each_spaced_kmer.cpp.
// The tests are in test_for_each_spaced_kmer_fw_rc_*.cpp.
template <fisk::InputFormat I, fisk::InputCheck C, fisk::Encoding E, fisk::Layout L>
inline void check_for_each_spaced_kmer_fw_rc()
{
    using namespace fisk;

    auto const estimate = expected_spaced_estimate(
        estimate_loop_name<I, C>("for_each_spaced_kmer_fw_rc")
    );
    bool const simd = estimate.find("simd") != std::string::npos;

    for (auto const& strings : extraction_fw_rc_mask_sets()) {
        SpacedKmerMaskForms<L, kMaxTestMasks> const mask_forms(strings);
        for (auto const& seq : extraction_fw_rc_sequences<C>(strings.front().size())) {
            auto const expected = fw_rc_by_mask(
                oracle_spaced_fw_rc_events<E, L>(seq, strings, C == InputCheck::kChecked)
            );
            auto const input = extraction_test_input<I, C, E, L>(seq);

            SpacedFwRcRecorder<E, L> single;
            for_each_spaced_kmer_fw_rc<C, E, L>(input, mask_forms, single);
            check_spaced_fw_rc_events(fw_rc_by_mask(single.events), expected);
            EXPECT_EQ(
                (for_each_spaced_kmer_fw_rc_algorithm_name<C, E, L>(input, mask_forms)), estimate
            );

            SpacedFwRcRecorder<E, L> unpacked;
            std::size_t vectors = 0;
            using K = SpacedKmer<E, L>;
            auto const both = callback_overload{
                [&](std::size_t pos, std::size_t mask_idx, K fw_kmer, K rc_kmer) {
                    unpacked(pos, mask_idx, fw_kmer, rc_kmer);
                },
                [&](
                    std::size_t pos, std::size_t mask_idx, K fw_kmer, K rc_kmer,
                    StrandValidity strand_validity
                ) {
                    unpacked(pos, mask_idx, fw_kmer, rc_kmer, strand_validity);
                },
                [&]<KmerVectorType V>(
                    std::size_t pos, std::size_t mask_idx, V fw_kmers, V rc_kmers, auto... valid
                ) {
                    ++vectors;
                    for_each_valid_lane_fw_rc(
                        pos, fw_kmers, rc_kmers, valid...,
                        [&](
                            std::size_t lane_pos, K const& fw_kmer, K const& rc_kmer,
                            auto... strand_validity
                        ) {
                            unpacked(lane_pos, mask_idx, fw_kmer, rc_kmer, strand_validity...);
                        }
                    );
                }
            };
            for_each_spaced_kmer_fw_rc<C, E, L>(input, mask_forms, both);
            check_spaced_fw_rc_events(fw_rc_by_mask(unpacked.events), expected);
            EXPECT_TRUE(simd ? (vectors > 0 || expected.empty()) : vectors == 0);

            // Packed input gives the template arguments by its type.
            if constexpr (I == InputFormat::kPacked) {
                SpacedFwRcRecorder<E, L> deduced;
                for_each_spaced_kmer_fw_rc(input, mask_forms, deduced);
                check_spaced_fw_rc_events(deduced.events, single.events);
                EXPECT_EQ(for_each_spaced_kmer_fw_rc_algorithm_name(input, mask_forms), estimate);
            }
        }
    }
}

// Run for_each_spaced_kmer_canonical() with its template arguments for the InputCheck: the
// CanonicalValidity `Validity` first for checked input, and none for unchecked input.
template <
    fisk::InputCheck C, fisk::Encoding E, fisk::Layout L, fisk::CanonicalValidity Validity
>
struct CanonicalFreeFunction
{
    template <typename Input, typename Forms, typename Callback>
    static void run(Input const& input, Forms const& mask_forms, Callback& callback)
    {
        using namespace fisk;
        if constexpr (C == fisk::InputCheck::kChecked) {
            for_each_spaced_kmer_canonical<Validity, C, E, L>(input, mask_forms, callback);
        } else {
            for_each_spaced_kmer_canonical<C, E, L>(input, mask_forms, callback);
        }
    }

    template <typename Input, typename Forms>
    static std::string name(Input const& input, Forms const& mask_forms)
    {
        using namespace fisk;
        if constexpr (C == fisk::InputCheck::kChecked) {
            return for_each_spaced_kmer_canonical_algorithm_name<Validity, C, E, L>(
                input, mask_forms
            );
        } else {
            return for_each_spaced_kmer_canonical_algorithm_name<C, E, L>(input, mask_forms);
        }
    }
};

// for_each_spaced_kmer_canonical() extracts the canonical spaced k-mers of each mask, those of the
// oracle, see oracle_spaced_canonical_events(), from checked input at the positions that
// `Validity` asks for, for the sets of extraction_fw_rc_mask_sets(), whose masks are not their own
// mirror image, with a callback of single spaced k-mers, and with one that also takes vectors, and
// runs the canonical function of the loop of the estimate, see expected_spaced_estimate().
// The tests are in test_for_each_spaced_kmer_canonical_*.cpp.
template <
    fisk::InputFormat I, fisk::InputCheck C, fisk::Encoding E, fisk::Layout L,
    fisk::CanonicalValidity Validity
>
inline void check_for_each_spaced_kmer_canonical()
{
    using namespace fisk;

    using Free = CanonicalFreeFunction<C, E, L, Validity>;
    auto const estimate = expected_spaced_estimate(
        estimate_loop_name<I, C>("for_each_spaced_kmer_canonical")
    );
    bool const simd = estimate.find("simd") != std::string::npos;

    for (auto const& strings : extraction_fw_rc_mask_sets()) {
        SpacedKmerMaskForms<L, kMaxTestMasks> const mask_forms(strings);
        for (auto const& seq : extraction_fw_rc_sequences<C>(strings.front().size())) {
            auto const expected = by_mask(
                oracle_spaced_canonical_events<E, L, C == InputCheck::kChecked, Validity>(
                    seq, strings
                )
            );
            auto const input = extraction_test_input<I, C, E, L>(seq);

            SpacedKmerRecorder single;
            Free::run(input, mask_forms, single);
            check_spaced_events(by_mask(single.events), expected);
            EXPECT_EQ(Free::name(input, mask_forms), estimate);

            SpacedKmerRecorder unpacked;
            std::size_t vectors = 0;
            auto both = callback_overload{
                [&](std::size_t pos, std::size_t mask_idx, SpacedKmer<E, L> kmer) {
                    unpacked(pos, mask_idx, kmer);
                },
                [&](std::size_t pos, std::size_t mask_idx, auto kmers, auto valid) {
                    ++vectors;
                    for_each_valid_lane(
                        pos, kmers, valid, [&](std::size_t lane_pos, auto const& kmer) {
                            unpacked(lane_pos, mask_idx, kmer);
                        }
                    );
                }
            };
            Free::run(input, mask_forms, both);
            check_spaced_events(by_mask(unpacked.events), expected);
            EXPECT_TRUE(simd ? (vectors > 0 || expected.empty()) : vectors == 0);

            // Packed input gives the template arguments by its type, but the CanonicalValidity.
            if constexpr (I == InputFormat::kPacked && C == InputCheck::kChecked) {
                SpacedKmerRecorder deduced;
                for_each_spaced_kmer_canonical<Validity>(input, mask_forms, deduced);
                check_spaced_events(deduced.events, single.events);
                EXPECT_EQ(
                    for_each_spaced_kmer_canonical_algorithm_name<Validity>(input, mask_forms),
                    estimate
                );
            } else if constexpr (I == InputFormat::kPacked) {
                SpacedKmerRecorder deduced;
                for_each_spaced_kmer_canonical(input, mask_forms, deduced);
                check_spaced_events(deduced.events, single.events);
                EXPECT_EQ(
                    for_each_spaced_kmer_canonical_algorithm_name(input, mask_forms), estimate
                );
            }
        }
    }
}
