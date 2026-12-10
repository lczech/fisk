#pragma once

#include <algorithm>
#include <cstddef>
#include <span>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "fisk/core/kmer_callback.hpp"
#include "fisk/core/types.hpp"
#include "fisk/extraction/estimate.hpp"
#include "fisk/extraction/spaced_kmer_mask_forms.hpp"
#include "extraction/common.hpp"
#include "oracle.hpp"
#include "testing.hpp"

// =================================================================================================
//     Algorithm Tables
// =================================================================================================

// The names of the candidate algorithms of the estimate are strings, written by hand in the
// candidates, and returned by for_each_kmer_algorithm_name() and
// for_each_spaced_kmer_algorithm_name(), and by those of both strands and of the canonical k-mers,
// see test_candidate_names_fw_rc.cpp. These tests tie each name to the function that it stands
// for: a table lists the candidates of an estimate, each by a macro that takes the function once,
// and makes of it both the name, as a string, and a call. The compiler hence checks that each
// function of a table exists. The tests then check that the names of the candidates are exactly
// those of the table, and that each candidate gives the same k-mers as the function of its name.

// An algorithm of a table: its name, and a call of it with a sequence and a callback, as a lambda
// that takes the SIMD arch as a std::type_identity, for SIMD algorithms that stand for one per
// arch.
template <bool Simd, typename Call>
struct TestAlgorithm
{
    std::string name;
    Call call;
};

template <bool Simd, typename Call>
TestAlgorithm<Simd, Call> make_test_algorithm(std::string name, Call call)
{
    return { std::move(name), std::move(call) };
}

// The call of an algorithm, for the SIMD arch of the `simd` tag, which the scalar ones do not use.
#define FISK_TEST_ALGORITHM_CALL_(function, template_args, call_args)                         \
    [&](auto simd, auto const& seq, auto& callback) {                                          \
        using Simd [[maybe_unused]] = typename decltype(simd)::type;                           \
        function template_args call_args;                                                      \
    }

// An algorithm: `function`, called with the `template_args` and the `call_args`, which can use the
// `seq` and the `callback` of the test. Its name is the name of `function`, followed by the
// `suffix` of its template arguments, as the candidates name it.
#define FISK_TEST_ALGORITHM(function, template_args, suffix, call_args)                       \
    make_test_algorithm<false>(                                                                \
        std::string(#function) + suffix,                                                       \
        FISK_TEST_ALGORITHM_CALL_(function, template_args, call_args)                          \
    )

// A SIMD algorithm, as FISK_TEST_ALGORITHM, for each SIMD arch of the candidates: `Simd` in the
// `template_args` and `call_args` is the arch, whose name follows the `suffix` in the name.
#define FISK_TEST_SIMD_ALGORITHM(function, template_args, suffix, call_args)                  \
    make_test_algorithm<true>(                                                                 \
        std::string(#function) + suffix,                                                       \
        FISK_TEST_ALGORITHM_CALL_(function, template_args, call_args)                          \
    )

// Call `f(name, call)` for the `algorithm`, with the name and the call for the SIMD arch `Arch`.
template <typename Arch, typename Algorithm, typename F>
void call_test_algorithm(std::string const& name, Algorithm const& algorithm, F& f)
{
    f(name, [&](auto const& seq, auto& callback) {
        algorithm.call(std::type_identity<Arch>{}, seq, callback);
    });
}

// Call `f(name, call)` for each algorithm of the `table`, with the SIMD ones for each arch.
template <typename Table, typename F>
void for_each_test_algorithm(Table const& table, F&& f)
{
    auto const one = [&]<bool Simd, typename Call>(TestAlgorithm<Simd, Call> const& algorithm) {
        if constexpr (Simd) {
            [&]<typename... Arch>(fisk::detail::TypeList<Arch...>) {
                (
                    call_test_algorithm<Arch>(
                        algorithm.name + "_" + fisk::detail::simd_arch_name<Arch>(), algorithm, f
                    ),
                    ...
                );
            }(fisk::detail::CandidateSimdArchs{});
        } else {
            call_test_algorithm<fisk::SimdScalar>(algorithm.name, algorithm, f);
        }
    };
    std::apply([&](auto const&... algorithm) { (one(algorithm), ...); }, table);
}

// The names, sorted and joined, for comparing two lists of them.
inline std::string sorted_names(std::vector<std::string> names)
{
    std::sort(names.begin(), names.end());
    std::string result;
    for (auto const& name : names) {
        result += name + "\n";
    }
    return result;
}

// Check the names of the `Candidates`, those of the estimate, against the `table`, and that each
// candidate, run with the `param` of the extraction, extracts the same as the function of its
// name. The tests are compiled for the CPU that they run on, so that all compiled candidates are
// available.
template <
    typename Recorder, fisk::InputFormat I, fisk::InputCheck C, fisk::Encoding E, fisk::Layout L,
    typename Candidates, typename Param, typename Table
>
void check_algorithm_table(Candidates, Param const& param, Table const& table)
{
    // The names of the candidates are exactly those of the table.
    std::vector<std::string> table_names;
    for_each_test_algorithm(table, [&](std::string const& name, auto const&) {
        table_names.push_back(name);
    });
    std::vector<std::string> names;
    for_each_available_candidate(Candidates{}, [&](auto const& candidate) {
        names.push_back(std::remove_cvref_t<decltype(candidate)>::name());
    });
    ASSERT_EQ(sorted_names(names), sorted_names(table_names));

    // Each candidate extracts the same as the function of its name.
    for_each_available_candidate(Candidates{}, [&](auto const& candidate) {
        auto const name = std::remove_cvref_t<decltype(candidate)>::name();
        for_each_test_algorithm(table, [&](std::string const& table_name, auto const& call) {
            if (table_name != name) {
                return;
            }
            for (auto const& seq : extraction_test_sequences<C>()) {
                auto const input = extraction_test_input<I, C, E, L>(seq);
                Recorder expected;
                call(input, expected);
                Recorder result;
                candidate.run(param, input, result);
                check_spaced_events(result.events, expected.events);
            }
        });
    });
}

// Check that the free function `run`, such as for_each_kmer_fw_rc(), called as
// `run(input, callback)`, extracts the same as the function of the `table` whose name is `name`,
// the name of the algorithm that the free function runs.
template <
    typename Recorder, fisk::InputFormat I, fisk::InputCheck C, fisk::Encoding E, fisk::Layout L,
    typename Run, typename Table
>
void check_free_function_table(std::string const& name, Run const& run, Table const& table)
{
    std::size_t found = 0;
    for_each_test_algorithm(table, [&](std::string const& table_name, auto const& call) {
        if (table_name != name) {
            return;
        }
        ++found;
        for (auto const& seq : extraction_test_sequences<C>()) {
            auto const input = extraction_test_input<I, C, E, L>(seq);
            Recorder expected;
            call(input, expected);
            Recorder result;
            run(input, result);
            check_spaced_events(result.events, expected.events);
        }
    });
    EXPECT_EQ(found, 1u);
}

// =================================================================================================
//     Recorders
// =================================================================================================

// A callback that records the k-mers, as handed out one by one or in vectors, so that it serves
// the scalar and the SIMD functions alike.
struct KmerTableRecorder
{
    std::vector<SpacedEvent> events;

    template <typename K>
    void operator()(std::size_t pos, K const& kmer)
    {
        events.push_back({pos, 0, fisk::kmer_value(kmer)});
    }

    template <typename V, typename Valid>
    void operator()(std::size_t pos, V kmers, Valid valid)
    {
        fisk::for_each_valid_lane(pos, kmers, valid, *this);
    }
};

// A callback that records the spaced k-mers, as handed out one by one or in vectors, so that it
// serves the scalar and the SIMD functions alike.
struct SpacedTableRecorder
{
    std::vector<SpacedEvent> events;

    template <typename K>
    void operator()(std::size_t pos, std::size_t mask_idx, K const& kmer)
    {
        events.push_back({pos, mask_idx, fisk::kmer_value(kmer)});
    }

    template <typename V, typename Valid>
    void operator()(std::size_t pos, std::size_t mask_idx, V kmers, Valid valid)
    {
        fisk::for_each_valid_lane(pos, kmers, valid, [&](std::size_t lane_pos, auto const& kmer) {
            (*this)(lane_pos, mask_idx, kmer);
        });
    }
};

// =================================================================================================
//     Masks
// =================================================================================================

inline constexpr std::size_t kTableMasks = 2;

using TableMaskForms = fisk::SpacedKmerMaskForms<fisk::Layout::kMSB, kTableMasks>;

// The masks in the form `BitExtractForm`, as the std::span of fixed size that the functions take.
template <typename BitExtractForm>
std::span<fisk::SpacedKmerMask<fisk::Layout::kMSB, BitExtractForm> const, kTableMasks> fixed_masks(
    TableMaskForms const& masks
) {
    return std::span<
        fisk::SpacedKmerMask<fisk::Layout::kMSB, BitExtractForm> const, kTableMasks
    >(masks.get<BitExtractForm>().data(), kTableMasks);
}
