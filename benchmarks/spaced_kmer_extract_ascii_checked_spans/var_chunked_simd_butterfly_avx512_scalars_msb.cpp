#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "fisk/spaced_kmer_extract/ascii_chunked_simd.hpp"
#include "chunked.hpp"
#include "spaced_kmer_extract_ascii_checked_spans/bench.hpp"

#if defined(FISK_HAS_AVX512)

using namespace fisk;

std::uint64_t run_var_chunked_simd_butterfly_avx512_scalars(
    InputSequence const& seq,
    ButterflyKernel<Layout::kMSB, fisk::SimdAVX512, kSpanSweepMaxSpan> const& kernel,
    ChunkedCheckedScratch<Layout::kMSB>& scratch,
    SinkBuffer& sink_buffer
) {
    constexpr Layout L = Layout::kMSB;
    auto sink = make_sink(sink_buffer);
    for_each_spaced_kmer_ascii_checked_chunked_simd(
        seq, kernel, ChunkedWordEncoder<Encoding::kACGT, L>{}, scratch,
        [&](std::size_t pos, std::size_t, auto kmers, auto valid) FISK_ALWAYS_INLINE_LAMBDA {
            for_each_valid_lane(pos, kmers, valid, [&](auto const& kmer) FISK_ALWAYS_INLINE_LAMBDA {
                sink.consume(kmer_value(kmer));
            });
        }
    );
    return sink.finalize();
}

#endif // FISK_HAS_AVX512
