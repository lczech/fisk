#include <cstdint>
#include <string_view>

#include "for_each_loops/bench.hpp"
#include "rc_baselines.hpp"

std::uint64_t run_var_spaced_kmer_canonical_by_hand(
    std::string_view seq, ForEachCanonicalMask const& mask, SinkBuffer& sink_buffer
) {
    auto sink = make_sink(sink_buffer);
    by_hand_canonical(seq, mask.mask_forms_with_reversed, mask.positions.size(), sink);
    return sink.finalize();
}
