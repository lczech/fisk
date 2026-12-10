#pragma once

#include <cstddef>
#include <cstdint>
#include <ostream>
#include <string>
#include <string_view>
#include <vector>

#include "fisk/core/types.hpp"
#include "fisk/extraction/spaced_kmer_mask_forms.hpp"
#include "for_each_scaling/bench.hpp"
#include "seq_data.hpp"
#include "sink.hpp"
#include "spaced_masks.hpp"

// The packed input of the loops, with and without validity, ACGT and LSB as the ASCII loops of
// for_each_scaling/, and the forms of a whole mask set, for the loops of all masks.
using ForEachPackedChecked
    = fisk::PackedSequenceWithValidity<fisk::Encoding::kACGT, fisk::Layout::kLSB>;
using ForEachPackedUnchecked = fisk::PackedSequence<fisk::Encoding::kACGT, fisk::Layout::kLSB>;
using ForEachMultiMaskForms = fisk::SpacedKmerMaskForms<fisk::Layout::kLSB, kBenchmarkMaxMasks>;

/**
 * @brief Benchmark for_each_kmer() with k = 21 and k = 31, whatever -k is.
 *
 * The three for_each suites time the wrappers for_each_kmer() and for_each_spaced_kmer(), each of
 * which runs its default algorithm, see for_each_kmer_algorithm_name(), which names the benchmark.
 * They run on the input of the direct suites, so that their time per k-mer compares one to one
 * with the direct call of the same algorithm there. Each case runs the loops from ASCII and from
 * packed input, checked and unchecked, ACGT, LSB, in turn; the packed input is packed once, with
 * WordEncoderButterfly, as in the packed suites. Each case has a callback of one k-mer at a time,
 * or one that also takes the vectors of the SIMD algorithms, see make_scaling_callback()
 * (for_each_scaling/variant.hpp). The sinks are not compared, as the codes of N are unspecified in
 * the unchecked loops.
 */
void bench_for_each_kmer(
    std::vector<InputSequence> const& sequences,
    std::ostream& csv_os
);

/**
 * @brief Benchmark for_each_spaced_kmer() with each of `single_masks` on its own, see
 * bench_for_each_kmer().
 */
void bench_for_each_spaced_kmer_single(
    std::vector<InputSequence> const& sequences,
    std::vector<std::string> const& single_masks,
    std::ostream& csv_os
);

/**
 * @brief Benchmark for_each_spaced_kmer() with all of `single_masks` at once, see
 * bench_for_each_kmer().
 *
 * The set is the one of the single suite, so that both time the same masks; the case names its
 * index among `multi_masks`, see find_mask_set().
 */
void bench_for_each_spaced_kmer_multi(
    std::vector<InputSequence> const& sequences,
    std::vector<std::string> const& single_masks,
    std::vector<std::vector<std::string>> const& multi_masks,
    std::ostream& csv_os
);

/**
 * @brief The index of the mask set `masks` among `multi_masks`, see main.cpp: the set of the
 * single masks, which the for_each suites and the genome sweep also run all at once. By default,
 * masks/default.txt is W22L31.txt.
 *
 * @throws std::invalid_argument if the set is none of `multi_masks`.
 */
std::size_t find_mask_set(
    std::vector<std::string> const& masks,
    std::vector<std::vector<std::string>> const& multi_masks
);

// The loops on packed input, each defined in its own translation unit (var_*.cpp), and those of all
// masks of a set; the loops of k-mers and of one mask from ASCII are those of for_each_scaling/.
std::uint64_t run_var_kmer_packed_checked(
    ForEachPackedChecked const& seq, std::size_t k, SinkBuffer& sink_buffer
);
std::uint64_t run_var_kmer_packed_checked_vectors(
    ForEachPackedChecked const& seq, std::size_t k, SinkBuffer& sink_buffer
);
std::uint64_t run_var_kmer_packed_unchecked(
    ForEachPackedUnchecked const& seq, std::size_t k, SinkBuffer& sink_buffer
);
std::uint64_t run_var_kmer_packed_unchecked_vectors(
    ForEachPackedUnchecked const& seq, std::size_t k, SinkBuffer& sink_buffer
);
std::uint64_t run_var_spaced_kmer_packed_checked(
    ForEachPackedChecked const& seq, ScalingMaskForms const& mask_forms, SinkBuffer& sink_buffer
);
std::uint64_t run_var_spaced_kmer_packed_checked_vectors(
    ForEachPackedChecked const& seq, ScalingMaskForms const& mask_forms, SinkBuffer& sink_buffer
);
std::uint64_t run_var_spaced_kmer_packed_unchecked(
    ForEachPackedUnchecked const& seq, ScalingMaskForms const& mask_forms, SinkBuffer& sink_buffer
);
std::uint64_t run_var_spaced_kmer_packed_unchecked_vectors(
    ForEachPackedUnchecked const& seq, ScalingMaskForms const& mask_forms, SinkBuffer& sink_buffer
);
std::uint64_t run_var_spaced_kmer_ascii_checked_multi(
    std::string_view seq, ForEachMultiMaskForms const& mask_forms, SinkBuffer& sink_buffer
);
std::uint64_t run_var_spaced_kmer_ascii_checked_multi_vectors(
    std::string_view seq, ForEachMultiMaskForms const& mask_forms, SinkBuffer& sink_buffer
);
std::uint64_t run_var_spaced_kmer_ascii_unchecked_multi(
    std::string_view seq, ForEachMultiMaskForms const& mask_forms, SinkBuffer& sink_buffer
);
std::uint64_t run_var_spaced_kmer_ascii_unchecked_multi_vectors(
    std::string_view seq, ForEachMultiMaskForms const& mask_forms, SinkBuffer& sink_buffer
);
std::uint64_t run_var_spaced_kmer_packed_checked_multi(
    ForEachPackedChecked const& seq, ForEachMultiMaskForms const& mask_forms,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_spaced_kmer_packed_checked_multi_vectors(
    ForEachPackedChecked const& seq, ForEachMultiMaskForms const& mask_forms,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_spaced_kmer_packed_unchecked_multi(
    ForEachPackedUnchecked const& seq, ForEachMultiMaskForms const& mask_forms,
    SinkBuffer& sink_buffer
);
std::uint64_t run_var_spaced_kmer_packed_unchecked_multi_vectors(
    ForEachPackedUnchecked const& seq, ForEachMultiMaskForms const& mask_forms,
    SinkBuffer& sink_buffer
);
