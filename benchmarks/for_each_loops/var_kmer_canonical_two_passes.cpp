#include <cstddef>
#include <cstdint>
#include <string_view>

#include "for_each_loops/bench.hpp"
#include "rc_baselines.hpp"

std::uint64_t run_var_kmer_canonical_two_passes(
    std::string_view seq, std::size_t k, TwoPassesBuffers& buffers, SinkBuffer& sink_buffer
) {
    auto sink = make_sink(sink_buffer);
    two_passes_kmer_canonical(seq, k, buffers, sink);
    return sink.finalize();
}
