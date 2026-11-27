#include <cstddef>
#include <cstdint>
#include <vector>

#include "fisk/kmer_extract/packed_bytewise_simd.hpp"
#include "kmer_extract_packed_checked/bench.hpp"

#if defined(FISK_HAS_NEON)

using namespace fisk;

std::uint64_t run_var_checked_bytewise_simd_narrow_width_neon_vectors_lsb(
    CheckedLsb const& seq,
    std::size_t k,
    SinkBuffer& sink_buffer
) {
    auto sink = make_sink(sink_buffer);
    auto const consume = [&](
        std::size_t, uint64x2_t v, SimdVectorValidLanes<SimdNEON> lanes
    ) FISK_ALWAYS_INLINE_LAMBDA {
        consume_valid_lanes<SimdNEON>(sink, v, lanes);
    };
    detail::for_each_kmer_packed_bytewise_simd_narrow_width<SimdNEON>(seq, k, consume);
    return sink.finalize();
}

#endif // FISK_HAS_NEON
