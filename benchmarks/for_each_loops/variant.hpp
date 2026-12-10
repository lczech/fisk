#pragma once

#include <cstddef>
#include <cstdint>

#include "fisk/extraction/for_each.hpp"
#include "for_each_loops/bench.hpp"
#include "for_each_scaling/variant.hpp"
#include "sink.hpp"

// =================================================================================================
//     Variants of the For Each Loops
// =================================================================================================

// The run of one loop on packed input, for its var_*.cpp, as run_scaling_kmer() and
// run_scaling_spaced_kmer() (for_each_scaling/variant.hpp) for ASCII input, with their callbacks,
// and with Canonical, the canonical k-mers and spaced k-mers as there. The type of the packed
// sequence sets the check: PackedSequenceWithValidity is checked, PackedSequence unchecked.

template <bool Vectors, bool Canonical = false, typename Packed>
std::uint64_t run_for_each_kmer_packed(Packed const& seq, std::size_t k, SinkBuffer& sink_buffer)
{
    auto sink = make_sink(sink_buffer);
    if constexpr (Canonical) {
        fisk::for_each_kmer_canonical(
            seq, k, make_scaling_callback</*Spaced=*/false, Vectors>(sink)
        );
    } else {
        fisk::for_each_kmer(seq, k, make_scaling_callback</*Spaced=*/false, Vectors>(sink));
    }
    return sink.finalize();
}

template <bool Vectors, bool Canonical = false, typename Packed, typename MaskForms>
std::uint64_t run_for_each_spaced_kmer_packed(
    Packed const& seq,
    MaskForms const& mask_forms,
    SinkBuffer& sink_buffer
) {
    auto sink = make_sink(sink_buffer);
    if constexpr (Canonical) {
        fisk::for_each_spaced_kmer_canonical<fisk::CanonicalValidity::kBothStrands>(
            seq, mask_forms, make_scaling_callback</*Spaced=*/true, Vectors>(sink)
        );
    } else {
        fisk::for_each_spaced_kmer(
            seq, mask_forms, make_scaling_callback</*Spaced=*/true, Vectors>(sink)
        );
    }
    return sink.finalize();
}
