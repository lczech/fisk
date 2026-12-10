#include <cstddef>
#include <cstdint>

#include "for_each_loops/bench.hpp"
#include "for_each_loops/variant.hpp"

std::uint64_t run_var_kmer_packed_unchecked_vectors(
    ForEachPackedUnchecked const& seq, std::size_t k, SinkBuffer& sink_buffer
) {
    return run_for_each_kmer_packed</*Vectors=*/true>(seq, k, sink_buffer);
}
