#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "fisk/core/kmer_callback.hpp"
#include "fisk/core/types.hpp"
#include "fisk/extraction/for_each.hpp"
#include "fisk/extraction/kmer_estimate.hpp"
#include "fisk/extraction/spaced_kmer_estimate.hpp"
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

// -------------------------------------------------------------------------------------------------
//     Runs
// -------------------------------------------------------------------------------------------------

// The canonical k-mers of the oracle: the smaller of each pair of the expected forward k-mers `fw`
// and their expected reverse complements `rc`, where both are valid.
inline std::vector<ExpectedKmer> oracle_canonical_kmers(
    std::vector<ExpectedKmer> const& fw, std::vector<ExpectedKmer> const& rc
) {
    EXPECT_EQ(fw.size(), rc.size());
    std::vector<ExpectedKmer> out;
    for (std::size_t i = 0; i < std::min(fw.size(), rc.size()); ++i) {
        std::optional<std::uint64_t> value;
        if (fw[i].value && rc[i].value) {
            value = std::min(*fw[i].value, *rc[i].value);
        }
        out.push_back({fw[i].pos, value});
    }
    return out;
}

// Checks `run(callback)`, which runs a function of the k-mers of both strands of length `k`,
// against the expected forward k-mers `fw` and their reverse complements `rc`: with a callback of
// single pairs, and with one that also takes vectors, which has to get vectors if `simd`, and
// none otherwise. Returns the pairs of the first.
template <fisk::Encoding E, fisk::Layout L, typename Run>
inline KmerFwRcRecorder check_kmer_fw_rc_run(
    Run const& run, std::vector<ExpectedKmer> const& fw, std::vector<ExpectedKmer> const& rc,
    std::size_t k, bool simd
) {
    using K = fisk::Kmer<E, L>;
    KmerFwRcRecorder single;
    run(single);
    check_emitted_kmers(fw, k, single.fw_values, &single.positions);
    check_emitted_kmers(rc, k, single.rc_values, &single.positions);

    KmerFwRcRecorder unpacked;
    std::size_t vectors = 0;
    auto const both = fisk::callback_overload{
        [&](std::size_t pos, K fw_kmer, K rc_kmer) { unpacked(pos, fw_kmer, rc_kmer); },
        [&](std::size_t pos, auto fw_kmers, auto rc_kmers, auto valid) {
            ++vectors;
            fisk::for_each_valid_lane_fw_rc(pos, fw_kmers, rc_kmers, valid, unpacked);
        }
    };
    run(both);
    check_emitted_kmers(fw, k, unpacked.fw_values, &unpacked.positions);
    check_emitted_kmers(rc, k, unpacked.rc_values, &unpacked.positions);
    EXPECT_TRUE(simd ? (vectors > 0 || fw.empty()) : vectors == 0);
    return single;
}

// The same for a function of the canonical k-mers, against the `expected` canonical k-mers, see
// oracle_canonical_kmers(), in the callback forms of the forward k-mers.
template <fisk::Encoding E, fisk::Layout L, typename Run>
inline KmerRecorder check_kmer_canonical_run(
    Run const& run, std::vector<ExpectedKmer> const& expected, std::size_t k, bool simd
) {
    KmerRecorder single;
    run(single);
    check_emitted_kmers(expected, k, single.values, &single.positions);

    KmerRecorder unpacked;
    std::size_t vectors = 0;
    auto const both = fisk::callback_overload{
        [&](std::size_t pos, fisk::Kmer<E, L> kmer) { unpacked(pos, kmer); },
        [&](std::size_t pos, auto kmers, auto valid) {
            ++vectors;
            fisk::for_each_valid_lane(pos, kmers, valid, unpacked);
        }
    };
    run(both);
    check_emitted_kmers(expected, k, unpacked.values, &unpacked.positions);
    EXPECT_TRUE(simd ? (vectors > 0 || expected.empty()) : vectors == 0);
    return single;
}

// The callback forms with which the checks of the spaced k-mers below run a function: a callback
// of single pairs or spaced k-mers, one that also takes vectors, or both one after the other.
enum class RunCallbacks { kSingle, kVectors, kAll };

// Checks `run(callback)`, which runs a function of the spaced k-mers of both strands, against the
// `expected` calls, in the order of fw_rc_by_mask(): with a callback of single pairs, and with one
// that also takes vectors, which has to get vectors if `simd`, and none otherwise, or with one of
// them, see RunCallbacks. Returns the calls of the first that runs, in the order of emission.
template <
    fisk::Encoding E, fisk::Layout L, RunCallbacks Callbacks = RunCallbacks::kAll, typename Run
>
inline std::vector<SpacedFwRcEvent> check_spaced_fw_rc_run(
    Run const& run, std::vector<SpacedFwRcEvent> const& expected, bool simd
) {
    using K = fisk::SpacedKmer<E, L>;
    SpacedFwRcRecorder<E, L> single;
    if constexpr (Callbacks != RunCallbacks::kVectors) {
        run(single);
        check_spaced_fw_rc_events(fw_rc_by_mask(single.events), expected);
    }

    SpacedFwRcRecorder<E, L> unpacked;
    if constexpr (Callbacks != RunCallbacks::kSingle) {
        std::size_t vectors = 0;
        auto const both = fisk::callback_overload{
            [&](std::size_t pos, std::size_t mask_idx, K fw_kmer, K rc_kmer) {
                unpacked(pos, mask_idx, fw_kmer, rc_kmer);
            },
            [&](
                std::size_t pos, std::size_t mask_idx, K fw_kmer, K rc_kmer,
                fisk::StrandValidity strand_validity
            ) {
                unpacked(pos, mask_idx, fw_kmer, rc_kmer, strand_validity);
            },
            [&]<fisk::KmerVectorType V>(
                std::size_t pos, std::size_t mask_idx, V fw_kmers, V rc_kmers, auto... valid
            ) {
                ++vectors;
                fisk::for_each_valid_lane_fw_rc(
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
        run(both);
        check_spaced_fw_rc_events(fw_rc_by_mask(unpacked.events), expected);
        EXPECT_TRUE(simd ? (vectors > 0 || expected.empty()) : vectors == 0);
    }
    return Callbacks == RunCallbacks::kVectors ? unpacked.events : single.events;
}

// The same for a function of the canonical spaced k-mers, against the `expected` calls, in the
// order of by_mask(), see oracle_spaced_canonical_events(), in the callback forms of the forward
// spaced k-mers.
template <
    fisk::Encoding E, fisk::Layout L, RunCallbacks Callbacks = RunCallbacks::kAll, typename Run
>
inline std::vector<SpacedEvent> check_spaced_canonical_run(
    Run const& run, std::vector<SpacedEvent> const& expected, bool simd
) {
    SpacedKmerRecorder single;
    if constexpr (Callbacks != RunCallbacks::kVectors) {
        run(single);
        check_spaced_events(by_mask(single.events), expected);
    }

    SpacedKmerRecorder unpacked;
    if constexpr (Callbacks != RunCallbacks::kSingle) {
        std::size_t vectors = 0;
        auto const both = fisk::callback_overload{
            [&](std::size_t pos, std::size_t mask_idx, fisk::SpacedKmer<E, L> kmer) {
                unpacked(pos, mask_idx, kmer);
            },
            [&](std::size_t pos, std::size_t mask_idx, auto kmers, auto valid) {
                ++vectors;
                fisk::for_each_valid_lane(
                    pos, kmers, valid, [&](std::size_t lane_pos, auto const& kmer) {
                        unpacked(lane_pos, mask_idx, kmer);
                    }
                );
            }
        };
        run(both);
        check_spaced_events(by_mask(unpacked.events), expected);
        EXPECT_TRUE(simd ? (vectors > 0 || expected.empty()) : vectors == 0);
    }
    return Callbacks == RunCallbacks::kVectors ? unpacked.events : single.events;
}

// -------------------------------------------------------------------------------------------------
//     Free Functions
// -------------------------------------------------------------------------------------------------

// for_each_kmer_fw_rc() extracts all k-mers with their reverse complements, those of the oracle,
// with a callback of single pairs, and with one that also takes vectors, which gets vectors from a
// SIMD algorithm, and runs the algorithm of the estimate, see expected_kmer_estimate(), the same
// for both callbacks. for_each_kmer_canonical() extracts the smaller of each pair, in the forms of
// for_each_kmer(), and runs the canonical function of the same loop. The tests are in
// test_for_each_kmer_fw_rc_*.cpp.
template <fisk::InputFormat I, fisk::InputCheck C, fisk::Encoding E, fisk::Layout L>
inline void check_for_each_kmer_fw_rc()
{
    using namespace fisk;
    auto const seqs = extraction_test_sequences<C>();
    auto const fw_rc_estimate = expected_kmer_estimate(
        estimate_loop_name<I, C>("for_each_kmer_fw_rc")
    );
    auto const canonical_estimate = expected_kmer_estimate(
        estimate_loop_name<I, C>("for_each_kmer_canonical")
    );
    bool const simd = fw_rc_estimate.find("simd") != std::string::npos;

    for (std::size_t k : std::initializer_list<std::size_t>{1, 15, 31, 32}) {
        for (auto const& seq : seqs) {
            auto const fw_expected = extraction_test_expected<C, E, L>(seq, k);
            auto const rc_expected = C == InputCheck::kChecked
                ? oracle_rc_kmers_skipping_invalid<E, L>(seq, k)
                : oracle_rc_kmers_all_windows<E, L>(seq, k);
            auto const input = extraction_test_input<I, C, E, L>(seq);

            // Both strands, with a callback of single pairs, and with one that takes vectors.
            auto const single = check_kmer_fw_rc_run<E, L>([&](auto& callback) {
                for_each_kmer_fw_rc<C, E, L>(input, k, callback);
            }, fw_expected, rc_expected, k, simd);
            EXPECT_EQ((for_each_kmer_fw_rc_algorithm_name<C, E, L>(input, k)), fw_rc_estimate);

            // Canonical: the smaller of each pair of the oracle.
            auto const canonical = check_kmer_canonical_run<E, L>([&](auto& callback) {
                for_each_kmer_canonical<C, E, L>(input, k, callback);
            }, oracle_canonical_kmers(fw_expected, rc_expected), k, simd);
            EXPECT_EQ(
                (for_each_kmer_canonical_algorithm_name<C, E, L>(input, k)), canonical_estimate
            );

            // Packed input gives the template arguments by its type.
            if constexpr (I == InputFormat::kPacked) {
                KmerFwRcRecorder deduced;
                for_each_kmer_fw_rc(input, k, deduced);
                EXPECT_EQ(deduced.fw_values, single.fw_values);
                EXPECT_EQ(deduced.rc_values, single.rc_values);
                EXPECT_EQ(for_each_kmer_fw_rc_algorithm_name(input, k), fw_rc_estimate);
                KmerRecorder canonical_deduced;
                for_each_kmer_canonical(input, k, canonical_deduced);
                EXPECT_EQ(canonical_deduced.values, canonical.values);
                EXPECT_EQ(for_each_kmer_canonical_algorithm_name(input, k), canonical_estimate);
            }
        }
    }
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
// `mask_sets`, by default extraction_fw_rc_mask_sets(), whose masks are not their own mirror
// image, prepared for up to `MaxMasks` masks of up to `MaxSpan`, with a callback of
// single pairs, and with one that also takes vectors, and runs the algorithm of the estimate, see
// expected_spaced_estimate(), as for_each_spaced_kmer() does, see test_for_each_spaced_kmer.cpp.
// The tests are in test_for_each_spaced_kmer_fw_rc_*.cpp.
template <
    fisk::InputFormat I, fisk::InputCheck C, fisk::Encoding E, fisk::Layout L,
    std::size_t MaxMasks = kMaxTestMasks, std::size_t MaxSpan = fisk::kDefaultMaxSpan
>
inline void check_for_each_spaced_kmer_fw_rc(
    std::vector<std::vector<std::string>> const& mask_sets = extraction_fw_rc_mask_sets()
) {
    using namespace fisk;

    auto const estimate = expected_spaced_estimate(
        estimate_loop_name<I, C>("for_each_spaced_kmer_fw_rc")
    );
    bool const simd = estimate.find("simd") != std::string::npos;

    for (auto const& strings : mask_sets) {
        SpacedKmerMaskForms<L, MaxMasks, MaxSpan> const mask_forms(strings);
        for (auto const& seq : extraction_fw_rc_sequences<C>(strings.front().size())) {
            auto const expected = fw_rc_by_mask(
                oracle_spaced_fw_rc_events<E, L>(seq, strings, C == InputCheck::kChecked)
            );
            auto const input = extraction_test_input<I, C, E, L>(seq);

            auto const single = check_spaced_fw_rc_run<E, L>([&](auto& callback) {
                for_each_spaced_kmer_fw_rc<C, E, L>(input, mask_forms, callback);
            }, expected, simd);
            EXPECT_EQ(
                (for_each_spaced_kmer_fw_rc_algorithm_name<C, E, L>(input, mask_forms)), estimate
            );

            // Packed input gives the template arguments by its type.
            if constexpr (I == InputFormat::kPacked) {
                SpacedFwRcRecorder<E, L> deduced;
                for_each_spaced_kmer_fw_rc(input, mask_forms, deduced);
                check_spaced_fw_rc_events(deduced.events, single);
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
// `Validity` asks for, for the sets of `mask_sets` prepared as for
// check_for_each_spaced_kmer_fw_rc(), with a callback of single spaced k-mers, and with one that
// also takes vectors, and
// runs the canonical function of the loop of the estimate, see expected_spaced_estimate().
// The tests are in test_for_each_spaced_kmer_canonical_*.cpp.
template <
    fisk::InputFormat I, fisk::InputCheck C, fisk::Encoding E, fisk::Layout L,
    fisk::CanonicalValidity Validity, std::size_t MaxMasks = kMaxTestMasks,
    std::size_t MaxSpan = fisk::kDefaultMaxSpan
>
inline void check_for_each_spaced_kmer_canonical(
    std::vector<std::vector<std::string>> const& mask_sets = extraction_fw_rc_mask_sets()
) {
    using namespace fisk;

    using Free = CanonicalFreeFunction<C, E, L, Validity>;
    auto const estimate = expected_spaced_estimate(
        estimate_loop_name<I, C>("for_each_spaced_kmer_canonical")
    );
    bool const simd = estimate.find("simd") != std::string::npos;

    for (auto const& strings : mask_sets) {
        SpacedKmerMaskForms<L, MaxMasks, MaxSpan> const mask_forms(strings);
        for (auto const& seq : extraction_fw_rc_sequences<C>(strings.front().size())) {
            auto const expected = by_mask(
                oracle_spaced_canonical_events<E, L, C == InputCheck::kChecked, Validity>(
                    seq, strings
                )
            );
            auto const input = extraction_test_input<I, C, E, L>(seq);

            auto const single = check_spaced_canonical_run<E, L>([&](auto& callback) {
                Free::run(input, mask_forms, callback);
            }, expected, simd);
            EXPECT_EQ(Free::name(input, mask_forms), estimate);

            // Packed input gives the template arguments by its type, but the CanonicalValidity.
            if constexpr (I == InputFormat::kPacked && C == InputCheck::kChecked) {
                SpacedKmerRecorder deduced;
                for_each_spaced_kmer_canonical<Validity>(input, mask_forms, deduced);
                check_spaced_events(deduced.events, single);
                EXPECT_EQ(
                    for_each_spaced_kmer_canonical_algorithm_name<Validity>(input, mask_forms),
                    estimate
                );
            } else if constexpr (I == InputFormat::kPacked) {
                SpacedKmerRecorder deduced;
                for_each_spaced_kmer_canonical(input, mask_forms, deduced);
                check_spaced_events(deduced.events, single);
                EXPECT_EQ(
                    for_each_spaced_kmer_canonical_algorithm_name(input, mask_forms), estimate
                );
            }
        }
    }
}

// =================================================================================================
//     Candidates of Both Strands
// =================================================================================================

// Every candidate of the estimate of for_each_kmer_fw_rc(), or, if `Canonical`, of
// for_each_kmer_canonical(), that this CPU can run, run directly, against the oracle, with a
// callback of single pairs or of single canonical k-mers, and with one that also takes vectors, see
// check_kmer_fw_rc_run() and check_kmer_canonical_run(), as check_kmer_candidates()
// (extraction/kmer_common.hpp) does for the forward k-mers.
template <
    fisk::InputFormat I, fisk::InputCheck C, fisk::Encoding E, fisk::Layout L, bool Canonical
>
inline void check_kmer_fw_rc_candidates()
{
    using Candidates = typename fisk::detail::KmerFwRcEstimate<I, C, E, L, Canonical>::type;
    auto const seqs = extraction_test_sequences<C>();

    for (std::size_t k : std::initializer_list<std::size_t>{1, 7, 15, 31, 32}) {
        std::size_t count = 0;
        for_each_available_candidate(Candidates{}, [&](auto const& candidate) {
            ++count;
            auto const name = std::remove_cvref_t<decltype(candidate)>::name();
            bool const simd = name.find("simd") != std::string::npos;
            for (auto const& seq : seqs) {
                auto const fw_expected = extraction_test_expected<C, E, L>(seq, k);
                auto const rc_expected = C == fisk::InputCheck::kChecked
                    ? oracle_rc_kmers_skipping_invalid<E, L>(seq, k)
                    : oracle_rc_kmers_all_windows<E, L>(seq, k);
                auto const input = extraction_test_input<I, C, E, L>(seq);
                auto const run = [&](auto& callback) {
                    candidate.run(k, input, callback);
                };
                if constexpr (Canonical) {
                    check_kmer_canonical_run<E, L>(
                        run, oracle_canonical_kmers(fw_expected, rc_expected), k, simd
                    );
                } else {
                    check_kmer_fw_rc_run<E, L>(run, fw_expected, rc_expected, k, simd);
                }
            }
        });
        EXPECT_NE(count, 0u);
    }
}

// The sets of masks of the checks of the candidates of spaced k-mers, of up to two masks of up to
// 64 positions, which keeps the compile time of the candidates down: one mask and two of spans up
// to 32, one of a span of 31 that keeps its last position and its mirrored one, and of spans of
// two and three pieces, see fisk::SpacedKmerMask.
inline std::vector<std::vector<std::string>> extraction_fw_rc_candidate_mask_sets()
{
    std::vector<std::vector<std::string>> sets = {
        {"1101"},
        {"10011", "11001"},
        {std::string("1").append(28, '0').append("11")},
        random_masks(1, 50, 3),
        random_masks(2, 64, 4),
    };
    return sets;
}

// Every candidate of the estimate of for_each_spaced_kmer_fw_rc(), or, if `Canonical`, of
// for_each_spaced_kmer_canonical() with `Validity` for checked input, that this CPU can run, run
// directly, against the oracle, for each of the `mask_sets`, prepared for up to `MaxMasks` masks of
// up to `MaxSpan`, on the sequences of extraction_fw_rc_sequences(), with a callback of single
// pairs or of single canonical spaced k-mers, and with one that also takes vectors, or with one of
// them, `Callbacks`, see check_spaced_fw_rc_run() and check_spaced_canonical_run().
template <
    fisk::InputFormat I, fisk::InputCheck C, fisk::Encoding E, fisk::Layout L,
    std::size_t MaxMasks, std::size_t MaxSpan, bool Canonical, fisk::CanonicalValidity Validity,
    RunCallbacks Callbacks = RunCallbacks::kAll
>
inline void check_spaced_kmer_fw_rc_candidates(
    std::vector<std::vector<std::string>> const& mask_sets
) {
    using Candidates = typename fisk::detail::SpacedKmerFwRcEstimate<
        I, C, E, L, MaxMasks, Canonical, Validity
    >::type;
    constexpr bool Checked = C == fisk::InputCheck::kChecked;

    for (auto const& strings : mask_sets) {
        fisk::SpacedKmerMaskForms<L, MaxMasks, MaxSpan> const mask_forms(strings);
        auto const seqs = extraction_fw_rc_sequences<C>(strings.front().size());
        std::size_t count = 0;
        for_each_available_candidate(Candidates{}, [&](auto const& candidate) {
            ++count;
            auto const name = std::remove_cvref_t<decltype(candidate)>::name();
            bool const simd = name.find("simd") != std::string::npos;
            for (auto const& seq : seqs) {
                auto const input = extraction_test_input<I, C, E, L>(seq);
                auto const run = [&](auto& callback) {
                    candidate.run(mask_forms, input, callback);
                };
                if constexpr (Canonical) {
                    check_spaced_canonical_run<E, L, Callbacks>(
                        run,
                        by_mask(
                            oracle_spaced_canonical_events<E, L, Checked, Validity>(seq, strings)
                        ),
                        simd
                    );
                } else {
                    check_spaced_fw_rc_run<E, L, Callbacks>(
                        run, fw_rc_by_mask(oracle_spaced_fw_rc_events<E, L>(seq, strings, Checked)),
                        simd
                    );
                }
            }
        });
        EXPECT_NE(count, 0u);
    }
}
