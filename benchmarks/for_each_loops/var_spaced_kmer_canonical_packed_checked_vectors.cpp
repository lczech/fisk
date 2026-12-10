#include <cstdint>

#include "for_each_loops/bench.hpp"
#include "for_each_loops/variant.hpp"

std::uint64_t run_var_spaced_kmer_canonical_packed_checked_vectors(
    ForEachPackedChecked const& seq, ScalingMaskForms const& mask_forms, SinkBuffer& sink_buffer
) {
    return run_for_each_spaced_kmer_packed</*Vectors=*/true, /*Canonical=*/true>(
        seq, mask_forms, sink_buffer
    );
}
