#include <cstddef>
#include <cstdint>
#include <vector>

#include "fisk/spaced_kmer_extract/packed_bytewise_simd.hpp"
#include "spaced_kmer_extract_packed_checked_spans/bench.hpp"

#if defined(FISK_HAS_AVX512)

using namespace fisk;

std::uint64_t run_var_bytewise_simd_butterfly_avx512_scalars(
    CheckedMsb const& seq,
    SpacedKmerMask<
        Layout::kMSB, BitExtractKernelButterfly<SimdAVX512>, kSpanSweepMaxSpan
    > const& kernel,
    SinkBuffer& sink_buffer
) {
    auto sink = make_sink(sink_buffer);
    for_each_spaced_kmer_packed_checked_bytewise_simd(
        seq, kernel,
        [&](
            std::size_t pos, auto spaced_kmers, auto valid_lanes
        ) FISK_ALWAYS_INLINE_LAMBDA {
            for_each_valid_lane(
                pos, spaced_kmers, valid_lanes,
                [&](auto spaced_kmer) FISK_ALWAYS_INLINE_LAMBDA {
                    sink.consume(kmer_value(spaced_kmer));
                }
            );
        }
    );
    return sink.finalize();
}

#endif // FISK_HAS_AVX512
