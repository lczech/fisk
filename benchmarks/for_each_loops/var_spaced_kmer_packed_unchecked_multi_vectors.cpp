#include <cstdint>

#include "for_each_loops/bench.hpp"
#include "for_each_loops/variant.hpp"

std::uint64_t run_var_spaced_kmer_packed_unchecked_multi_vectors(
    ForEachPackedUnchecked const& seq, ForEachMultiMaskForms const& mask_forms,
    SinkBuffer& sink_buffer
) {
    return run_for_each_spaced_kmer_packed</*Vectors=*/true>(seq, mask_forms, sink_buffer);
}
