#include <algorithm>
#include <iostream>
#include <string>
#include <vector>

#include "fisk/bit_extract/simd.hpp"
#include "fisk/spaced_kmer_extract/mask.hpp"
#include "spaced_kmer_extract_ascii_checked_spans/bench.hpp"
#include "microbench.hpp"
#include "utils.hpp"

using namespace fisk;

// Run the benchmarks of all variants for the mask of `span` in Layout `L`, in their own
// suite.run(), as Microbench::run() cross-validates the sinks of all benches within one call, and
// the Layouts emit different values.
template <Layout L>
static void bench_spaced_kmer_extract_ascii_checked_spans_layout_(
    std::vector<InputSequence> const& sequences,
    std::size_t span,
    SinkBuffer& sink_buffer,
    std::ostream& csv_os,
    std::string const& suite_title
) {
    std::string const layout_case = std::string("layout=") + ((L == Layout::kMSB) ? "msb" : "lsb")
        + ";span=" + std::to_string(span);

    Microbench<InputSequence> suite(suite_title);
    suite
        .units_fn([span](InputSequence const& seq) {
            // 1 unit per position at which a span starts
            return seq.size() >= span ? static_cast<double>(seq.size() - span + 1) : 0.0;
        });

    auto const mask = make_spaced_kmer_mask<L, kSpanSweepMaxSpan>(spaced_mask_for_span(span));
    auto const butterfly_mask = make_spaced_kmer_butterfly_mask(mask);
    auto const bf_scalar_kernel
        = make_spaced_kmer_kernel<BitExtractKernelButterfly<SimdScalar>>(mask);
    #if defined(FISK_HAS_SSE2)
    auto const bf_sse2_kernel
        = make_spaced_kmer_kernel<BitExtractKernelButterfly<SimdSSE2>>(mask);
    #endif
    #if defined(FISK_HAS_AVX2)
    auto const bf_avx2_kernel
        = make_spaced_kmer_kernel<BitExtractKernelButterfly<SimdAVX2>>(mask);
    #endif
    #if defined(FISK_HAS_AVX512)
    auto const bf_avx512_kernel
        = make_spaced_kmer_kernel<BitExtractKernelButterfly<SimdAVX512>>(mask);
    #endif
    #if defined(FISK_HAS_NEON)
    auto const bf_neon_kernel
        = make_spaced_kmer_kernel<BitExtractKernelButterfly<SimdNEON>>(mask);
    #endif

    // Scratch of the variants, one each.
    #if defined(FISK_HAS_BMI2)
    ChunkedCheckedScratch<L> scratch_scalar_pext;
    #endif
    ChunkedCheckedScratch<L> scratch_scalar_bf;
    ChunkedCheckedScratch<L> scratch_simd_bf_scalar;
    ChunkedCheckedScratch<L> scratch_simd_bf_scalar_scalars;
    #if defined(FISK_HAS_SSE2)
    ChunkedCheckedScratch<L> scratch_simd_bf_sse2;
    ChunkedCheckedScratch<L> scratch_simd_bf_sse2_scalars;
    #endif
    #if defined(FISK_HAS_AVX2)
    ChunkedCheckedScratch<L> scratch_simd_bf_avx2;
    ChunkedCheckedScratch<L> scratch_simd_bf_avx2_scalars;
    #endif
    #if defined(FISK_HAS_AVX512)
    ChunkedCheckedScratch<L> scratch_simd_bf_avx512;
    ChunkedCheckedScratch<L> scratch_simd_bf_avx512_scalars;
    #endif
    #if defined(FISK_HAS_NEON)
    ChunkedCheckedScratch<L> scratch_simd_bf_neon;
    ChunkedCheckedScratch<L> scratch_simd_bf_neon_scalars;
    #endif

    // All variants in one suite.run(): the vector variants consume only their valid lanes, see
    // consume_valid_lanes() (sink.hpp), so all of them sum the same spaced k-mers.
    auto results = suite.run(
        sequences,
        #if defined(FISK_HAS_BMI2)
        bench(
            "chunked_scalar_pext",
            [&](InputSequence const& seq) {
                return run_var_chunked_scalar_pext(seq, mask, scratch_scalar_pext, sink_buffer);
            }
        ),
        #endif
        bench(
            "chunked_simd_butterfly_scalar_vectors",
            [&](InputSequence const& seq) {
                return run_var_chunked_simd_butterfly_scalar_vectors(
                    seq, bf_scalar_kernel, scratch_simd_bf_scalar, sink_buffer
                );
            }
        ),
        bench(
            "chunked_simd_butterfly_scalar_scalars",
            [&](InputSequence const& seq) {
                return run_var_chunked_simd_butterfly_scalar_scalars(
                    seq, bf_scalar_kernel, scratch_simd_bf_scalar_scalars, sink_buffer
                );
            }
        ),
        #if defined(FISK_HAS_SSE2)
        bench(
            "chunked_simd_butterfly_sse2_vectors",
            [&](InputSequence const& seq) {
                return run_var_chunked_simd_butterfly_sse2_vectors(
                    seq, bf_sse2_kernel, scratch_simd_bf_sse2, sink_buffer
                );
            }
        ),
        bench(
            "chunked_simd_butterfly_sse2_scalars",
            [&](InputSequence const& seq) {
                return run_var_chunked_simd_butterfly_sse2_scalars(
                    seq, bf_sse2_kernel, scratch_simd_bf_sse2_scalars, sink_buffer
                );
            }
        ),
        #endif
        #if defined(FISK_HAS_AVX2)
        bench(
            "chunked_simd_butterfly_avx2_vectors",
            [&](InputSequence const& seq) {
                return run_var_chunked_simd_butterfly_avx2_vectors(
                    seq, bf_avx2_kernel, scratch_simd_bf_avx2, sink_buffer
                );
            }
        ),
        bench(
            "chunked_simd_butterfly_avx2_scalars",
            [&](InputSequence const& seq) {
                return run_var_chunked_simd_butterfly_avx2_scalars(
                    seq, bf_avx2_kernel, scratch_simd_bf_avx2_scalars, sink_buffer
                );
            }
        ),
        #endif
        #if defined(FISK_HAS_AVX512)
        bench(
            "chunked_simd_butterfly_avx512_vectors",
            [&](InputSequence const& seq) {
                return run_var_chunked_simd_butterfly_avx512_vectors(
                    seq, bf_avx512_kernel, scratch_simd_bf_avx512, sink_buffer
                );
            }
        ),
        bench(
            "chunked_simd_butterfly_avx512_scalars",
            [&](InputSequence const& seq) {
                return run_var_chunked_simd_butterfly_avx512_scalars(
                    seq, bf_avx512_kernel, scratch_simd_bf_avx512_scalars, sink_buffer
                );
            }
        ),
        #endif
        #if defined(FISK_HAS_NEON)
        bench(
            "chunked_simd_butterfly_neon_vectors",
            [&](InputSequence const& seq) {
                return run_var_chunked_simd_butterfly_neon_vectors(
                    seq, bf_neon_kernel, scratch_simd_bf_neon, sink_buffer
                );
            }
        ),
        bench(
            "chunked_simd_butterfly_neon_scalars",
            [&](InputSequence const& seq) {
                return run_var_chunked_simd_butterfly_neon_scalars(
                    seq, bf_neon_kernel, scratch_simd_bf_neon_scalars, sink_buffer
                );
            }
        ),
        #endif
        bench(
            "chunked_scalar_butterfly",
            [&](InputSequence const& seq) {
                return run_var_chunked_scalar_butterfly(
                    seq, butterfly_mask, scratch_scalar_bf, sink_buffer
                );
            }
        )
    );
    write_csv_rows(csv_os, suite_title, layout_case, results, kSinkName);
}

void bench_spaced_kmer_extract_ascii_checked_spans(
    std::vector<InputSequence> const& sequences,
    std::ostream& csv_os
) {
    // User output
    std::string const suite_title = "spaced_kmer_extract_ascii_checked_spans";
    std::cout << "\n=== spaced k-mer extract from ASCII, checked, chunked, spans 1 to "
        << kSpanSweepMaxSpan << " ===\n";

    write_csv_header(csv_os);

    // The buffer of the Write sink, see sink.hpp; Sum and Barrier ignore it.
    auto sink_buffer = make_sink_buffer();

    for (std::size_t span = 1; span <= kSpanSweepMaxSpan; ++span) {
        if (stdout_is_terminal()) {
            std::cout << "\rspan " << span << " / " << kSpanSweepMaxSpan << std::flush;
        }
        bench_spaced_kmer_extract_ascii_checked_spans_layout_<Layout::kMSB>(
            sequences, span, sink_buffer, csv_os, suite_title
        );
        bench_spaced_kmer_extract_ascii_checked_spans_layout_<Layout::kLSB>(
            sequences, span, sink_buffer, csv_os, suite_title
        );
    }
    if (stdout_is_terminal()) {
        std::cout << "\n";
    }
}
