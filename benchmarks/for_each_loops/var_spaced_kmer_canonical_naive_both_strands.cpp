#include <cstdint>
#include <string_view>

#include "for_each_loops/bench.hpp"
#include "rc_baselines.hpp"

std::uint64_t run_var_spaced_kmer_canonical_naive_both_strands(
    std::string_view seq, ForEachCanonicalMask const& mask, SinkBuffer& sink_buffer
) {
    auto sink = make_sink(sink_buffer);
    naive_both_strands_canonical(seq, mask.span, mask.positions, sink);
    return sink.finalize();
}
