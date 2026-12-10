#include <cstddef>
#include <cstdint>
#include <string_view>

#include "for_each_loops/bench.hpp"
#include "rc_baselines.hpp"

std::uint64_t run_var_kmer_canonical_rc_per_kmer(
    std::string_view seq, std::size_t k, SinkBuffer& sink_buffer
) {
    auto sink = make_sink(sink_buffer);
    rc_per_kmer_canonical(seq, k, sink);
    return sink.finalize();
}
