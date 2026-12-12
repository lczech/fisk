#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "fisk/extraction/for_each.hpp"
#include "fisk/sequence_pack/pack_sequence.hpp"
#include "for_each_loops/bench.hpp"
#include "microbench.hpp"
#include "rc_baselines.hpp"

using namespace fisk;

// =================================================================================================
//     Input and Cases
// =================================================================================================

// The input of the loops: the sequences as ASCII, and packed once, with and without validity,
// outside of the timed region, as in the packed suites. Microbench runs on the indices of the
// sequences, so that the loops of all inputs take turns in one Microbench::run() per case.
struct ForEachLoopsInput_
{
    explicit ForEachLoopsInput_(std::vector<InputSequence> const& sequences)
        : ascii(sequences)
        , indices(sequences.size())
    {
        std::iota(indices.begin(), indices.end(), std::size_t{ 0 });
        packed_checked.reserve(sequences.size());
        packed_unchecked.reserve(sequences.size());
        for (auto const& seq : sequences) {
            packed_checked.push_back(
                pack_sequence_checked(seq, WordEncoderButterfly<Encoding::kACGT, Layout::kLSB>{})
            );
            packed_unchecked.push_back(
                pack_sequence_unchecked(seq, WordEncoderButterfly<Encoding::kACGT, Layout::kLSB>{})
            );
        }
    }

    std::vector<InputSequence> const& ascii;
    std::vector<std::size_t> indices;
    std::vector<ForEachPackedChecked> packed_checked;
    std::vector<ForEachPackedUnchecked> packed_unchecked;
};

// The names of the four loops of a case, their default algorithms, in the order of
// bench_for_each_case_(): from ASCII, checked and unchecked, then from packed input.
using ForEachLoopsNames_ = std::array<std::string, 4>;

template <typename MaskForms>
static ForEachLoopsNames_ for_each_spaced_kmer_names_(MaskForms const& mask_forms)
{
    std::string_view const none;
    return {
        for_each_spaced_kmer_algorithm_name<InputCheck::kChecked, Encoding::kACGT, Layout::kLSB>(
            none, mask_forms
        ),
        for_each_spaced_kmer_algorithm_name<InputCheck::kUnchecked, Encoding::kACGT, Layout::kLSB>(
            none, mask_forms
        ),
        for_each_spaced_kmer_algorithm_name(ForEachPackedChecked{}, mask_forms),
        for_each_spaced_kmer_algorithm_name(ForEachPackedUnchecked{}, mask_forms)
    };
}

// Time the four loops of one case, each a run_var_*() function of the sequence in its form, `arg`
// (k or the mask forms), and the sink buffer. The time is per position of the span, times the
// number of masks, as in the direct suites.
template <
    typename Arg, typename AsciiChecked, typename AsciiUnchecked, typename PackedChecked,
    typename PackedUnchecked
>
static void bench_for_each_case_(
    ForEachLoopsInput_ const& input,
    SinkBuffer& sink_buffer,
    std::string const& suite_title,
    std::string const& case_label,
    ForEachLoopsNames_ const& names,
    std::size_t span,
    std::size_t mask_count,
    Arg const& arg,
    AsciiChecked ascii_checked,
    AsciiUnchecked ascii_unchecked,
    PackedChecked packed_checked,
    PackedUnchecked packed_unchecked,
    std::ostream& csv_os
) {
    Microbench<std::size_t> suite(suite_title);
    suite.units_fn([&input, span, mask_count](std::size_t i) {
        return static_cast<double>(input.ascii[i].size() - span + 1)
            * static_cast<double>(mask_count);
    }).check_sinks(false);
    auto const results = suite.run(
        input.indices,
        bench(names[0], [&](std::size_t i) {
            return ascii_checked(input.ascii[i], arg, sink_buffer);
        }),
        bench(names[1], [&](std::size_t i) {
            return ascii_unchecked(input.ascii[i], arg, sink_buffer);
        }),
        bench(names[2], [&](std::size_t i) {
            return packed_checked(input.packed_checked[i], arg, sink_buffer);
        }),
        bench(names[3], [&](std::size_t i) {
            return packed_unchecked(input.packed_unchecked[i], arg, sink_buffer);
        })
    );
    write_csv_rows(csv_os, suite_title, case_label, results, kSinkName);
}

// Time the loops of one case of the canonical suites, as bench_for_each_case_(): those from ASCII
// and from packed input, checked, named `names`, and the `baselines`, made by bench() on the index
// of the sequence. All of them hand the same values to the sink, which is compared.
template <typename Arg, typename Ascii, typename Packed, typename... Baselines>
static void bench_for_each_canonical_case_(
    ForEachLoopsInput_ const& input,
    SinkBuffer& sink_buffer,
    std::string const& suite_title,
    std::string const& case_label,
    std::array<std::string, 2> const& names,
    std::size_t span,
    Arg const& arg,
    Ascii ascii,
    Packed packed,
    std::ostream& csv_os,
    Baselines const&... baselines
) {
    Microbench<std::size_t> suite(suite_title);
    suite.units_fn([&input, span](std::size_t i) {
        return static_cast<double>(input.ascii[i].size() - span + 1);
    });
    auto const results = suite.run(
        input.indices,
        bench(names[0], [&](std::size_t i) {
            return ascii(input.ascii[i], arg, sink_buffer);
        }),
        bench(names[1], [&](std::size_t i) {
            return packed(input.packed_checked[i], arg, sink_buffer);
        }),
        baselines...
    );
    write_csv_rows(csv_os, suite_title, case_label, results, kSinkName);
}

// =================================================================================================
//     Suites
// =================================================================================================

std::size_t find_mask_set(
    std::vector<std::string> const& masks,
    std::vector<std::vector<std::string>> const& multi_masks
) {
    auto const it = std::find(multi_masks.begin(), multi_masks.end(), masks);
    if (it == multi_masks.end()) {
        throw std::invalid_argument("The single masks are none of the multi mask sets");
    }
    return static_cast<std::size_t>(it - multi_masks.begin());
}

void bench_for_each_kmer(
    std::vector<InputSequence> const& sequences,
    std::ostream& csv_os
) {
    std::string const suite_title = "for_each_kmer";
    std::cout << "\n=== for_each k-mers ===\n";
    write_csv_header(csv_os);

    ForEachLoopsInput_ const input(sequences);

    // The buffer of the Write sink, see sink.hpp; Sum and Barrier ignore it.
    auto sink_buffer = make_sink_buffer();

    // The common sizes of k.
    for (std::size_t const k : std::array<std::size_t, 2>{ 21, 31 }) {
        std::string_view const none;
        ForEachLoopsNames_ const names = {
            for_each_kmer_algorithm_name<InputCheck::kChecked, Encoding::kACGT, Layout::kLSB>(
                none, k
            ),
            for_each_kmer_algorithm_name<InputCheck::kUnchecked, Encoding::kACGT, Layout::kLSB>(
                none, k
            ),
            for_each_kmer_algorithm_name(ForEachPackedChecked{}, k),
            for_each_kmer_algorithm_name(ForEachPackedUnchecked{}, k)
        };
        std::string const k_label = ";k=" + std::to_string(k);
        bench_for_each_case_(
            input, sink_buffer, suite_title, "callback=scalars" + k_label, names, k, 1, k,
            run_var_kmer_ascii_checked, run_var_kmer_ascii_unchecked,
            run_var_kmer_packed_checked, run_var_kmer_packed_unchecked, csv_os
        );
        bench_for_each_case_(
            input, sink_buffer, suite_title, "callback=vectors" + k_label, names, k, 1, k,
            run_var_kmer_ascii_checked_vectors, run_var_kmer_ascii_unchecked_vectors,
            run_var_kmer_packed_checked_vectors, run_var_kmer_packed_unchecked_vectors, csv_os
        );
    }
}

void bench_for_each_spaced_kmer_single(
    std::vector<InputSequence> const& sequences,
    std::vector<std::string> const& single_masks,
    std::ostream& csv_os
) {
    std::string const suite_title = "for_each_spaced_kmer_single";
    std::cout << "\n=== for_each spaced k-mers, single masks ===\n";
    write_csv_header(csv_os);

    ForEachLoopsInput_ const input(sequences);

    // The buffer of the Write sink, see sink.hpp; Sum and Barrier ignore it.
    auto sink_buffer = make_sink_buffer();

    for (std::size_t m = 0; m < single_masks.size(); ++m) {
        ScalingMaskForms const mask_forms(std::vector<std::string>{ single_masks[m] });
        ForEachLoopsNames_ const names = for_each_spaced_kmer_names_(mask_forms);
        std::size_t const span = single_masks[m].size();
        std::string const mask_label = ";mask=" + std::to_string(m);
        bench_for_each_case_(
            input, sink_buffer, suite_title, "callback=scalars" + mask_label, names, span, 1,
            mask_forms, run_var_spaced_kmer_ascii_checked, run_var_spaced_kmer_ascii_unchecked,
            run_var_spaced_kmer_packed_checked, run_var_spaced_kmer_packed_unchecked, csv_os
        );
        bench_for_each_case_(
            input, sink_buffer, suite_title, "callback=vectors" + mask_label, names, span, 1,
            mask_forms, run_var_spaced_kmer_ascii_checked_vectors,
            run_var_spaced_kmer_ascii_unchecked_vectors,
            run_var_spaced_kmer_packed_checked_vectors,
            run_var_spaced_kmer_packed_unchecked_vectors, csv_os
        );
    }
}

void bench_for_each_spaced_kmer_multi(
    std::vector<InputSequence> const& sequences,
    std::vector<std::string> const& single_masks,
    std::vector<std::vector<std::string>> const& multi_masks,
    std::ostream& csv_os
) {
    std::string const suite_title = "for_each_spaced_kmer_multi";
    std::cout << "\n=== for_each spaced k-mers, multi masks ===\n";
    write_csv_header(csv_os);

    // The masks of the single suite, all at once, named by the index of their set.
    std::size_t const mask_set = find_mask_set(single_masks, multi_masks);
    ForEachMultiMaskForms const mask_forms(single_masks);
    ForEachLoopsNames_ const names = for_each_spaced_kmer_names_(mask_forms);
    std::size_t const span = single_masks.front().size();
    std::string const mask_set_label = ";mask_set=" + std::to_string(mask_set);

    ForEachLoopsInput_ const input(sequences);

    // The buffer of the Write sink, see sink.hpp; Sum and Barrier ignore it.
    auto sink_buffer = make_sink_buffer();

    bench_for_each_case_(
        input, sink_buffer, suite_title, "callback=scalars" + mask_set_label, names, span,
        single_masks.size(), mask_forms, run_var_spaced_kmer_ascii_checked_multi,
        run_var_spaced_kmer_ascii_unchecked_multi, run_var_spaced_kmer_packed_checked_multi,
        run_var_spaced_kmer_packed_unchecked_multi, csv_os
    );
    bench_for_each_case_(
        input, sink_buffer, suite_title, "callback=vectors" + mask_set_label, names, span,
        single_masks.size(), mask_forms, run_var_spaced_kmer_ascii_checked_multi_vectors,
        run_var_spaced_kmer_ascii_unchecked_multi_vectors,
        run_var_spaced_kmer_packed_checked_multi_vectors,
        run_var_spaced_kmer_packed_unchecked_multi_vectors, csv_os
    );
}

void bench_for_each_kmer_canonical(
    std::vector<InputSequence> const& sequences,
    std::ostream& csv_os
) {
    std::string const suite_title = "for_each_kmer_canonical";
    std::cout << "\n=== for_each canonical k-mers ===\n";
    write_csv_header(csv_os);

    ForEachLoopsInput_ const input(sequences);

    // The buffer of the Write sink, see sink.hpp; Sum and Barrier ignore it. The buffers of the
    // two passes, for the longest sequence.
    auto sink_buffer = make_sink_buffer();
    TwoPassesBuffers two_passes_buffers(std::max_element(
        sequences.begin(), sequences.end(), [](auto const& a, auto const& b) {
            return a.size() < b.size();
        }
    )->size());

    // The common sizes of k, as bench_for_each_kmer().
    for (std::size_t const k : std::array<std::size_t, 2>{ 21, 31 }) {
        std::string_view const none;
        std::array<std::string, 2> const names = {
            for_each_kmer_canonical_algorithm_name<
                InputCheck::kChecked, Encoding::kACGT, Layout::kLSB
            >(none, k),
            for_each_kmer_canonical_algorithm_name(ForEachPackedChecked{}, k)
        };
        std::string const k_label = ";k=" + std::to_string(k);
        bench_for_each_canonical_case_(
            input, sink_buffer, suite_title, "callback=scalars" + k_label, names, k, k,
            run_var_kmer_canonical_ascii_checked, run_var_kmer_canonical_packed_checked, csv_os,
            bench("rolling_both_strands", [&](std::size_t i) {
                return run_var_kmer_canonical_rolling_both_strands(input.ascii[i], k, sink_buffer);
            }),
            bench("rc_per_kmer", [&](std::size_t i) {
                return run_var_kmer_canonical_rc_per_kmer(input.ascii[i], k, sink_buffer);
            }),
            bench("two_passes", [&](std::size_t i) {
                return run_var_kmer_canonical_two_passes(
                    input.ascii[i], k, two_passes_buffers, sink_buffer
                );
            })
        );
        bench_for_each_canonical_case_(
            input, sink_buffer, suite_title, "callback=vectors" + k_label, names, k, k,
            run_var_kmer_canonical_ascii_checked_vectors,
            run_var_kmer_canonical_packed_checked_vectors, csv_os
        );
    }
}

void bench_for_each_spaced_kmer_canonical(
    std::vector<InputSequence> const& sequences,
    std::vector<std::string> const& single_masks,
    std::ostream& csv_os
) {
    std::string const suite_title = "for_each_spaced_kmer_canonical";
    std::cout << "\n=== for_each canonical spaced k-mers ===\n";
    write_csv_header(csv_os);

    ForEachLoopsInput_ const input(sequences);

    // The buffer of the Write sink, see sink.hpp; Sum and Barrier ignore it. The buffers of the
    // two passes, for the longest sequence.
    auto sink_buffer = make_sink_buffer();
    TwoPassesBuffers two_passes_buffers(std::max_element(
        sequences.begin(), sequences.end(), [](auto const& a, auto const& b) {
            return a.size() < b.size();
        }
    )->size());

    for (std::size_t m = 0; m < single_masks.size(); ++m) {
        ForEachCanonicalMask const mask(single_masks[m]);
        std::string_view const none;
        std::array<std::string, 2> const names = {
            for_each_spaced_kmer_canonical_algorithm_name<
                CanonicalValidity::kBothStrands, InputCheck::kChecked, Encoding::kACGT,
                Layout::kLSB
            >(none, mask.mask_forms),
            for_each_spaced_kmer_canonical_algorithm_name<CanonicalValidity::kBothStrands>(
                ForEachPackedChecked{}, mask.mask_forms
            )
        };
        std::string const mask_label = ";mask=" + std::to_string(m);
        auto const scalars_case = [&](auto const&... rolling) {
            bench_for_each_canonical_case_(
                input, sink_buffer, suite_title, "callback=scalars" + mask_label, names,
                mask.span, mask.mask_forms, run_var_spaced_kmer_canonical_ascii_checked,
                run_var_spaced_kmer_canonical_packed_checked, csv_os, rolling...,
                bench("by_hand", [&](std::size_t i) {
                    return run_var_spaced_kmer_canonical_by_hand(
                        input.ascii[i], mask, sink_buffer
                    );
                }),
                bench("two_passes", [&](std::size_t i) {
                    return run_var_spaced_kmer_canonical_two_passes(
                        input.ascii[i], mask, two_passes_buffers, sink_buffer
                    );
                })
            );
        };

        // rolling_both_strands keeps the window of each strand in one 64-bit register, which
        // holds spans up to 32.
        if (mask.span <= 32) {
            scalars_case(bench("rolling_both_strands", [&](std::size_t i) {
                return run_var_spaced_kmer_canonical_rolling_both_strands(
                    input.ascii[i], mask, sink_buffer
                );
            }));
        } else {
            scalars_case();
        }
        bench_for_each_canonical_case_(
            input, sink_buffer, suite_title, "callback=vectors" + mask_label, names, mask.span,
            mask.mask_forms, run_var_spaced_kmer_canonical_ascii_checked_vectors,
            run_var_spaced_kmer_canonical_packed_checked_vectors, csv_os
        );
    }
}
