#include <cstddef>
#include <cstdint>
#include <vector>

#include "fisk/kmer_extract/packed_bytewise_simd.hpp"
#include "kmer_extract_packed_unchecked/bench.hpp"

#if defined(FISK_HAS_NEON)

using namespace fisk;

std::uint64_t run_var_unchecked_bytewise_simd_narrow_width_neon_vectors_lsb(
    PackedLsb const& seq,
    std::size_t k,
    SinkBuffer& sink_buffer
) {
    auto sink = make_sink(sink_buffer);
    detail::for_each_kmer_packed_bytewise_simd_narrow_width<SimdNEON>(
        seq, k,
        [&](std::size_t, uint64x2_t v, std::size_t valid_count) FISK_ALWAYS_INLINE_LAMBDA {
            consume_valid_lanes<SimdNEON>(sink, v, valid_count);
        }
    );
    return sink.finalize();
}

#endif // FISK_HAS_NEON
