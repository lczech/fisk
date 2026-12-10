#include <cstdint>
#include <string_view>

#include "for_each_loops/bench.hpp"
#include "rc_baselines.hpp"

std::uint64_t run_var_spaced_kmer_canonical_two_passes(
    std::string_view seq, ForEachCanonicalMask const& mask, TwoPassesBuffers& buffers,
    SinkBuffer& sink_buffer
) {
    auto sink = make_sink(sink_buffer);
    two_passes_spaced_kmer_canonical(
        seq, mask.mask_forms, mask.span, mask.positions.size(), buffers, sink
    );
    return sink.finalize();
}
