#include <cstddef>
#include <cstdint>
#include <string_view>

#include "for_each_loops/bench.hpp"
#include "rc_baselines.hpp"

std::uint64_t run_var_kmer_canonical_rolling_both_strands(
    std::string_view seq, std::size_t k, SinkBuffer& sink_buffer
) {
    auto sink = make_sink(sink_buffer);
    rolling_both_strands_canonical(seq, k, sink);
    return sink.finalize();
}
