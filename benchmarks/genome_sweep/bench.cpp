#include <cstddef>
#include <iostream>
#include <numeric>
#include <string>
#include <string_view>
#include <vector>

#include "fisk/extraction/for_each.hpp"
#include "fisk/sequence_pack/pack_sequence.hpp"
#include "genome_sweep/bench.hpp"
#include "microbench.hpp"

using namespace fisk;

// The number of k-mer positions of a sequence of `n` nucleotides, for a span `k`.
static double genome_sweep_positions_(std::size_t n, std::size_t k)
{
    return n >= k ? static_cast<double>(n - k + 1) : 0.0;
}

void bench_genome_sweep(
    std::vector<InputSequence> const& sequences,
    std::vector<std::string> const& masks,
    std::ostream& csv_os
) {
    constexpr auto C = InputCheck::kChecked;
    constexpr auto E = Encoding::kACGT;
    constexpr auto L = Layout::kLSB;
    constexpr std::size_t k = kScalingK;
    std::string const suite_title = "genome_sweep";
    std::cout << "\n=== genome sweep ===\n";
    write_csv_header(csv_os);

    // The buffer of the Write sink, see sink.hpp; Sum and Barrier ignore it.
    auto sink_buffer = make_sink_buffer();

    // The k-mers and spaced k-mers run on the indices of the sequences, so that one function times
    // the rows of each kind and input, see run_kind_ below.
    std::vector<std::size_t> indices(sequences.size());
    std::iota(indices.begin(), indices.end(), std::size_t{ 0 });

    // -------------------------------------------------------------------------
    //     Packing
    // -------------------------------------------------------------------------

    // The packed input of the packed rows below: the output of pack_sequence_checked(), whose time
    // per nucleotide is a row of its own.
    std::vector<ForEachPackedChecked> packed;
    packed.reserve(sequences.size());
    for (auto const& seq : sequences) {
        packed.push_back(pack_sequence_checked<E, L>(seq));
    }
    {
        Microbench<InputSequence> suite(suite_title);
        suite.units_fn([](InputSequence const& seq) { return static_cast<double>(seq.size()); });
        auto results = suite.run(
            sequences,
            bench(
                "pack_sequence_checked",
                [](InputSequence const& seq) { return pack_sequence_checked<E, L>(seq).length(); }
            )
        );
        write_csv_rows(csv_os, suite_title, "input=ascii;kind=pack", results, kSinkName);
    }

    // -------------------------------------------------------------------------
    //     k-mers and spaced k-mers
    // -------------------------------------------------------------------------

    // The rows of one kind from one input: the wrapper `name` with a callback of one k-mer at a
    // time (`scalars`), and with one that also takes vectors (`vectors`), each a function of the
    // index of a sequence. The time is per position of the span, times the number of masks, and
    // the case names the default algorithm of the wrapper.
    auto const run_kind_ = [&](
        std::string const& input, std::string const& kind, std::string const& estimate,
        std::string const& name, std::size_t span, std::size_t mask_count, auto scalars,
        auto vectors
    ) {
        std::string const scalars_name = name + "_scalars";
        std::string const vectors_name = name + "_vectors";
        Microbench<std::size_t> suite(suite_title);
        suite.units_fn([&sequences, span, mask_count](std::size_t i) {
            return genome_sweep_positions_(sequences[i].size(), span)
                * static_cast<double>(mask_count);
        });
        auto results = suite.run(
            indices, bench(scalars_name, scalars), bench(vectors_name, vectors)
        );
        write_csv_rows(
            csv_os, suite_title, "input=" + input + ";kind=" + kind + ";estimate=" + estimate,
            results, kSinkName
        );
    };

    // The k-mers.
    std::string_view const none;
    run_kind_(
        "ascii", "kmers", for_each_kmer_algorithm_name<C, E, L>(none, k), "for_each_kmer", k, 1,
        [&](std::size_t i) { return run_var_kmer_ascii_checked(sequences[i], k, sink_buffer); },
        [&](std::size_t i) {
            return run_var_kmer_ascii_checked_vectors(sequences[i], k, sink_buffer);
        }
    );
    run_kind_(
        "packed", "kmers", for_each_kmer_algorithm_name(ForEachPackedChecked{}, k),
        "for_each_kmer", k, 1,
        [&](std::size_t i) { return run_var_kmer_packed_checked(packed[i], k, sink_buffer); },
        [&](std::size_t i) {
            return run_var_kmer_packed_checked_vectors(packed[i], k, sink_buffer);
        }
    );

    // The spaced k-mers of the first mask.
    ScalingMaskForms const mask_forms(std::vector<std::string>{ masks.front() });
    std::size_t const span = masks.front().size();
    run_kind_(
        "ascii", "spaced_kmers", for_each_spaced_kmer_algorithm_name<C, E, L>(none, mask_forms),
        "for_each_spaced_kmer", span, 1,
        [&](std::size_t i) {
            return run_var_spaced_kmer_ascii_checked(sequences[i], mask_forms, sink_buffer);
        },
        [&](std::size_t i) {
            return run_var_spaced_kmer_ascii_checked_vectors(sequences[i], mask_forms, sink_buffer);
        }
    );
    run_kind_(
        "packed", "spaced_kmers",
        for_each_spaced_kmer_algorithm_name(ForEachPackedChecked{}, mask_forms),
        "for_each_spaced_kmer", span, 1,
        [&](std::size_t i) {
            return run_var_spaced_kmer_packed_checked(packed[i], mask_forms, sink_buffer);
        },
        [&](std::size_t i) {
            return run_var_spaced_kmer_packed_checked_vectors(packed[i], mask_forms, sink_buffer);
        }
    );

    // The spaced k-mers of all masks at once.
    ForEachMultiMaskForms const multi_mask_forms(masks);
    run_kind_(
        "ascii", "spaced_kmers_multi",
        for_each_spaced_kmer_algorithm_name<C, E, L>(none, multi_mask_forms),
        "for_each_spaced_kmer_multi", span, masks.size(),
        [&](std::size_t i) {
            return run_var_spaced_kmer_ascii_checked_multi(
                sequences[i], multi_mask_forms, sink_buffer
            );
        },
        [&](std::size_t i) {
            return run_var_spaced_kmer_ascii_checked_multi_vectors(
                sequences[i], multi_mask_forms, sink_buffer
            );
        }
    );
    run_kind_(
        "packed", "spaced_kmers_multi",
        for_each_spaced_kmer_algorithm_name(ForEachPackedChecked{}, multi_mask_forms),
        "for_each_spaced_kmer_multi", span, masks.size(),
        [&](std::size_t i) {
            return run_var_spaced_kmer_packed_checked_multi(
                packed[i], multi_mask_forms, sink_buffer
            );
        },
        [&](std::size_t i) {
            return run_var_spaced_kmer_packed_checked_multi_vectors(
                packed[i], multi_mask_forms, sink_buffer
            );
        }
    );
}
