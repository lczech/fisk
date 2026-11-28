#include <algorithm>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "kmer_extract_ascii_checked/bench.hpp"
#include "microbench.hpp"
#include "utils.hpp"

void bench_kmer_extract_ascii_checked(
    std::vector<InputSequence> const& sequences,
    std::size_t k_min,
    std::size_t k_max,
    std::ostream& csv_os
) {
    // Boundary checks
    if( k_min < 1 || k_min > 32 || k_max < 1 || k_max > 32 ) {
        throw std::runtime_error( "Invalid k outside of [1, 32]" );
    }
    if( k_min > k_max ) {
        throw std::runtime_error( "Invalid k_min > k_max" );
    }

    // User output
    std::string const suite_title = "kmer_extract_ascii_checked";
    std::cout << "\n=== k-mer extract from ASCII, checked ===\n";

    // Prepare csv output file with benchmark results
    write_csv_header(csv_os);

    // The buffer of the Write sink, see sink.hpp; Sum and Barrier ignore it.
    auto sink_buffer = make_sink_buffer();

    // Each scratch buffer stays dedicated to one variant, so retained capacity from one
    // benchmark cannot affect another variant's setup.
    CheckedAcgtMsb scratch_scalar_acgt_msb;
    CheckedAcgtMsb scratch_simd_scalar_scalars_acgt_msb;
    #if defined(FISK_HAS_AVX2)
    CheckedAcgtMsb scratch_simd_avx2_scalars_acgt_msb;
    #endif // FISK_HAS_AVX2
    #if defined(FISK_HAS_AVX512)
    CheckedAcgtMsb scratch_simd_avx512_scalars_acgt_msb;
    #endif // FISK_HAS_AVX512
    #if defined(FISK_HAS_NEON)
    CheckedAcgtMsb scratch_simd_neon_scalars_acgt_msb;
    #endif // FISK_HAS_NEON
    #if defined(FISK_HAS_SSE2)
    CheckedAcgtMsb scratch_simd_sse2_scalars_acgt_msb;
    #endif // FISK_HAS_SSE2
    CheckedAcgtMsb scratch_simd_scalar_vectors_acgt_msb;
    #if defined(FISK_HAS_SSE2)
    CheckedAcgtMsb scratch_simd_sse2_vectors_acgt_msb;
    #endif // FISK_HAS_SSE2
    #if defined(FISK_HAS_AVX2)
    CheckedAcgtMsb scratch_simd_avx2_vectors_acgt_msb;
    #endif // FISK_HAS_AVX2
    #if defined(FISK_HAS_AVX512)
    CheckedAcgtMsb scratch_simd_avx512_vectors_acgt_msb;
    #endif // FISK_HAS_AVX512
    #if defined(FISK_HAS_NEON)
    CheckedAcgtMsb scratch_simd_neon_vectors_acgt_msb;
    #endif // FISK_HAS_NEON
    CheckedAcgtLsb scratch_scalar_acgt_lsb;
    CheckedAcgtLsb scratch_simd_scalar_scalars_acgt_lsb;
    #if defined(FISK_HAS_AVX2)
    CheckedAcgtLsb scratch_simd_avx2_scalars_acgt_lsb;
    #endif // FISK_HAS_AVX2
    #if defined(FISK_HAS_AVX512)
    CheckedAcgtLsb scratch_simd_avx512_scalars_acgt_lsb;
    #endif // FISK_HAS_AVX512
    #if defined(FISK_HAS_NEON)
    CheckedAcgtLsb scratch_simd_neon_scalars_acgt_lsb;
    #endif // FISK_HAS_NEON
    #if defined(FISK_HAS_SSE2)
    CheckedAcgtLsb scratch_simd_sse2_scalars_acgt_lsb;
    #endif // FISK_HAS_SSE2
    CheckedAcgtLsb scratch_simd_scalar_vectors_acgt_lsb;
    #if defined(FISK_HAS_SSE2)
    CheckedAcgtLsb scratch_simd_sse2_vectors_acgt_lsb;
    #endif // FISK_HAS_SSE2
    #if defined(FISK_HAS_AVX2)
    CheckedAcgtLsb scratch_simd_avx2_vectors_acgt_lsb;
    #endif // FISK_HAS_AVX2
    #if defined(FISK_HAS_AVX512)
    CheckedAcgtLsb scratch_simd_avx512_vectors_acgt_lsb;
    #endif // FISK_HAS_AVX512
    #if defined(FISK_HAS_NEON)
    CheckedAcgtLsb scratch_simd_neon_vectors_acgt_lsb;
    #endif // FISK_HAS_NEON

    // Run a benchmark for each valid k.
    for( std::size_t k = k_min; k <= k_max; ++k) {
        if( stdout_is_terminal() ) {
            std::cout << "\rk " << std::setw(2) << k << std::flush;
        }

        Microbench<InputSequence> suite(suite_title);
        suite
            .units_fn([k](InputSequence const& seq) {
                // 1 unit per k-mer
                return static_cast<double>(seq.size() - k + 1);
            });

        auto results = suite.run(
            sequences, // vector<std::string>

            // Full re-extract
            bench(
                "reextract_scalar_ifs",
                [k, &sink_buffer](InputSequence const& seq){
                    return run_var_reextract_scalar_ifs_acgt_msb(seq, k, sink_buffer);
                }
            ),
            bench(
                "reextract_scalar_switch",
                [k, &sink_buffer](InputSequence const& seq){
                    return run_var_reextract_scalar_switch_acgt_msb(seq, k, sink_buffer);
                }
            ),
            bench(
                "reextract_scalar_table",
                [k, &sink_buffer](InputSequence const& seq){
                    return run_var_reextract_scalar_table_acgt_msb(seq, k, sink_buffer);
                }
            ),
            bench(
                "reextract_scalar_ascii",
                [k, &sink_buffer](InputSequence const& seq){
                    return run_var_reextract_scalar_ascii_acgt_msb(seq, k, sink_buffer);
                }
            ),

            // Shift bits
            bench(
                "rolling_scalar_ifs",
                [k, &sink_buffer](InputSequence const& seq){
                    return run_var_rolling_scalar_ifs_acgt_msb(seq, k, sink_buffer);
                }
            ),
            bench(
                "rolling_scalar_switch",
                [k, &sink_buffer](InputSequence const& seq){
                    return run_var_rolling_scalar_switch_acgt_msb(seq, k, sink_buffer);
                }
            ),
            bench(
                "rolling_scalar_table",
                [k, &sink_buffer](InputSequence const& seq){
                    return run_var_rolling_scalar_table_acgt_msb(seq, k, sink_buffer);
                }
            ),
            bench(
                "rolling_scalar_ascii",
                [k, &sink_buffer](InputSequence const& seq){
                    return run_var_rolling_scalar_ascii_acgt_msb(seq, k, sink_buffer);
                }
            ),

            bench(
                "chunked_scalar",
                [k, &scratch_scalar_acgt_msb, &sink_buffer](InputSequence const& seq){
                    return run_var_chunked_scalar_acgt_msb(
                        seq, k, scratch_scalar_acgt_msb, sink_buffer
                    );
                }
            ),
            bench(
                "chunked_simd_scalar_vectors",
                [k, &scratch_simd_scalar_vectors_acgt_msb, &sink_buffer](InputSequence const& seq){
                    return run_var_chunked_simd_scalar_vectors_acgt_msb(
                        seq, k, scratch_simd_scalar_vectors_acgt_msb, sink_buffer
                    );
                }
            ),
            bench(
                "chunked_simd_scalar_scalars",
                [k, &scratch_simd_scalar_scalars_acgt_msb, &sink_buffer](InputSequence const& seq){
                    return run_var_chunked_simd_scalar_scalars_acgt_msb(
                        seq, k, scratch_simd_scalar_scalars_acgt_msb, sink_buffer
                    );
                }
            ),
            #if defined(FISK_HAS_SSE2)
            bench(
                "chunked_simd_sse2_vectors",
                [k, &scratch_simd_sse2_vectors_acgt_msb, &sink_buffer](InputSequence const& seq){
                    return run_var_chunked_simd_sse2_vectors_acgt_msb(
                        seq, k, scratch_simd_sse2_vectors_acgt_msb, sink_buffer
                    );
                }
            ),
            bench(
                "chunked_simd_sse2_scalars",
                [k, &scratch_simd_sse2_scalars_acgt_msb, &sink_buffer](InputSequence const& seq){
                    return run_var_chunked_simd_sse2_scalars_acgt_msb(
                        seq, k, scratch_simd_sse2_scalars_acgt_msb, sink_buffer
                    );
                }
            ),
            #endif // FISK_HAS_SSE2
            #if defined(FISK_HAS_AVX2)
            bench(
                "chunked_simd_avx2_vectors",
                [k, &scratch_simd_avx2_vectors_acgt_msb, &sink_buffer](InputSequence const& seq){
                    return run_var_chunked_simd_avx2_vectors_acgt_msb(
                        seq, k, scratch_simd_avx2_vectors_acgt_msb, sink_buffer
                    );
                }
            ),
            bench(
                "chunked_simd_avx2_scalars",
                [k, &scratch_simd_avx2_scalars_acgt_msb, &sink_buffer](InputSequence const& seq){
                    return run_var_chunked_simd_avx2_scalars_acgt_msb(
                        seq, k, scratch_simd_avx2_scalars_acgt_msb, sink_buffer
                    );
                }
            ),
            #endif // FISK_HAS_AVX2
            #if defined(FISK_HAS_AVX512)
            bench(
                "chunked_simd_avx512_vectors",
                [k, &scratch_simd_avx512_vectors_acgt_msb, &sink_buffer](InputSequence const& seq){
                    return run_var_chunked_simd_avx512_vectors_acgt_msb(
                        seq, k, scratch_simd_avx512_vectors_acgt_msb, sink_buffer
                    );
                }
            ),
            bench(
                "chunked_simd_avx512_scalars",
                [k, &scratch_simd_avx512_scalars_acgt_msb, &sink_buffer](InputSequence const& seq){
                    return run_var_chunked_simd_avx512_scalars_acgt_msb(
                        seq, k, scratch_simd_avx512_scalars_acgt_msb, sink_buffer
                    );
                }
            ),
            #endif // FISK_HAS_AVX512
            #if defined(FISK_HAS_NEON)
            bench(
                "chunked_simd_neon_vectors",
                [k, &scratch_simd_neon_vectors_acgt_msb, &sink_buffer](InputSequence const& seq){
                    return run_var_chunked_simd_neon_vectors_acgt_msb(
                        seq, k, scratch_simd_neon_vectors_acgt_msb, sink_buffer
                    );
                }
            ),
            bench(
                "chunked_simd_neon_scalars",
                [k, &scratch_simd_neon_scalars_acgt_msb, &sink_buffer](InputSequence const& seq){
                    return run_var_chunked_simd_neon_scalars_acgt_msb(
                        seq, k, scratch_simd_neon_scalars_acgt_msb, sink_buffer
                    );
                }
            ),
            #endif // FISK_HAS_NEON
            #if defined(FISK_HAS_SSE2)
            bench(
                "rolling_simd_sse2_scalars",
                [k, &sink_buffer](InputSequence const& seq){
                    return run_var_rolling_simd_sse2_scalars_acgt_msb(seq, k, sink_buffer);
                }
            ),
            #endif // FISK_HAS_SSE2
            #if defined(FISK_HAS_AVX2)
            bench(
                "rolling_simd_avx2_scalars",
                [k, &sink_buffer](InputSequence const& seq){
                    return run_var_rolling_simd_avx2_scalars_acgt_msb(seq, k, sink_buffer);
                }
            ),
            #endif // FISK_HAS_AVX2
            #if defined(FISK_HAS_AVX512)
            bench(
                "rolling_simd_avx512_scalars",
                [k, &sink_buffer](InputSequence const& seq){
                    return run_var_rolling_simd_avx512_scalars_acgt_msb(seq, k, sink_buffer);
                }
            ),
            #endif // FISK_HAS_AVX512
            #if defined(FISK_HAS_NEON)
            bench(
                "rolling_simd_neon_scalars",
                [k, &sink_buffer](InputSequence const& seq){
                    return run_var_rolling_simd_neon_scalars_acgt_msb(seq, k, sink_buffer);
                }
            ),
            #endif // FISK_HAS_NEON
            bench(
                "rolling_simd_scalar_scalars",
                [k, &sink_buffer](InputSequence const& seq){
                    return run_var_rolling_simd_scalar_scalars_acgt_msb(seq, k, sink_buffer);
                }
            )
        );

        std::string const k_label = "k=" + std::to_string(k);
        write_csv_rows(
            csv_os, suite_title, "encoding=acgt;layout=msb;" + k_label, results, kSinkName
        );

        // LSB emits different k-mer values than MSB, so it needs its own suite.run() call, as
        // Microbench::run() cross-validates the sinks of all benches within one call.
        auto const results_lsb = suite.run(
            sequences,
            // Full re-extract
            bench(
                "reextract_scalar_ifs",
                [k, &sink_buffer](InputSequence const& seq){
                    return run_var_reextract_scalar_ifs_acgt_lsb(seq, k, sink_buffer);
                }
            ),
            bench(
                "reextract_scalar_switch",
                [k, &sink_buffer](InputSequence const& seq){
                    return run_var_reextract_scalar_switch_acgt_lsb(seq, k, sink_buffer);
                }
            ),
            bench(
                "reextract_scalar_table",
                [k, &sink_buffer](InputSequence const& seq){
                    return run_var_reextract_scalar_table_acgt_lsb(seq, k, sink_buffer);
                }
            ),
            bench(
                "reextract_scalar_ascii",
                [k, &sink_buffer](InputSequence const& seq){
                    return run_var_reextract_scalar_ascii_acgt_lsb(seq, k, sink_buffer);
                }
            ),

            // Shift bits
            bench(
                "rolling_scalar_ifs",
                [k, &sink_buffer](InputSequence const& seq){
                    return run_var_rolling_scalar_ifs_acgt_lsb(seq, k, sink_buffer);
                }
            ),
            bench(
                "rolling_scalar_switch",
                [k, &sink_buffer](InputSequence const& seq){
                    return run_var_rolling_scalar_switch_acgt_lsb(seq, k, sink_buffer);
                }
            ),
            bench(
                "rolling_scalar_table",
                [k, &sink_buffer](InputSequence const& seq){
                    return run_var_rolling_scalar_table_acgt_lsb(seq, k, sink_buffer);
                }
            ),
            bench(
                "rolling_scalar_ascii",
                [k, &sink_buffer](InputSequence const& seq){
                    return run_var_rolling_scalar_ascii_acgt_lsb(seq, k, sink_buffer);
                }
            ),
            bench(
                "chunked_scalar",
                [k, &scratch_scalar_acgt_lsb, &sink_buffer](InputSequence const& seq){
                    return run_var_chunked_scalar_acgt_lsb(
                        seq, k, scratch_scalar_acgt_lsb, sink_buffer
                    );
                }
            ),
            bench(
                "chunked_simd_scalar_vectors",
                [k, &scratch_simd_scalar_vectors_acgt_lsb, &sink_buffer](InputSequence const& seq){
                    return run_var_chunked_simd_scalar_vectors_acgt_lsb(
                        seq, k, scratch_simd_scalar_vectors_acgt_lsb, sink_buffer
                    );
                }
            ),
            bench(
                "chunked_simd_scalar_scalars",
                [k, &scratch_simd_scalar_scalars_acgt_lsb, &sink_buffer](InputSequence const& seq){
                    return run_var_chunked_simd_scalar_scalars_acgt_lsb(
                        seq, k, scratch_simd_scalar_scalars_acgt_lsb, sink_buffer
                    );
                }
            ),
            #if defined(FISK_HAS_SSE2)
            bench(
                "chunked_simd_sse2_vectors",
                [k, &scratch_simd_sse2_vectors_acgt_lsb, &sink_buffer](InputSequence const& seq){
                    return run_var_chunked_simd_sse2_vectors_acgt_lsb(
                        seq, k, scratch_simd_sse2_vectors_acgt_lsb, sink_buffer
                    );
                }
            ),
            bench(
                "chunked_simd_sse2_scalars",
                [k, &scratch_simd_sse2_scalars_acgt_lsb, &sink_buffer](InputSequence const& seq){
                    return run_var_chunked_simd_sse2_scalars_acgt_lsb(
                        seq, k, scratch_simd_sse2_scalars_acgt_lsb, sink_buffer
                    );
                }
            ),
            #endif // FISK_HAS_SSE2
            #if defined(FISK_HAS_AVX2)
            bench(
                "chunked_simd_avx2_vectors",
                [k, &scratch_simd_avx2_vectors_acgt_lsb, &sink_buffer](InputSequence const& seq){
                    return run_var_chunked_simd_avx2_vectors_acgt_lsb(
                        seq, k, scratch_simd_avx2_vectors_acgt_lsb, sink_buffer
                    );
                }
            ),
            bench(
                "chunked_simd_avx2_scalars",
                [k, &scratch_simd_avx2_scalars_acgt_lsb, &sink_buffer](InputSequence const& seq){
                    return run_var_chunked_simd_avx2_scalars_acgt_lsb(
                        seq, k, scratch_simd_avx2_scalars_acgt_lsb, sink_buffer
                    );
                }
            ),
            #endif // FISK_HAS_AVX2
            #if defined(FISK_HAS_AVX512)
            bench(
                "chunked_simd_avx512_vectors",
                [k, &scratch_simd_avx512_vectors_acgt_lsb, &sink_buffer](InputSequence const& seq){
                    return run_var_chunked_simd_avx512_vectors_acgt_lsb(
                        seq, k, scratch_simd_avx512_vectors_acgt_lsb, sink_buffer
                    );
                }
            ),
            bench(
                "chunked_simd_avx512_scalars",
                [k, &scratch_simd_avx512_scalars_acgt_lsb, &sink_buffer](InputSequence const& seq){
                    return run_var_chunked_simd_avx512_scalars_acgt_lsb(
                        seq, k, scratch_simd_avx512_scalars_acgt_lsb, sink_buffer
                    );
                }
            ),
            #endif // FISK_HAS_AVX512
            #if defined(FISK_HAS_NEON)
            bench(
                "chunked_simd_neon_vectors",
                [k, &scratch_simd_neon_vectors_acgt_lsb, &sink_buffer](InputSequence const& seq){
                    return run_var_chunked_simd_neon_vectors_acgt_lsb(
                        seq, k, scratch_simd_neon_vectors_acgt_lsb, sink_buffer
                    );
                }
            ),
            bench(
                "chunked_simd_neon_scalars",
                [k, &scratch_simd_neon_scalars_acgt_lsb, &sink_buffer](InputSequence const& seq){
                    return run_var_chunked_simd_neon_scalars_acgt_lsb(
                        seq, k, scratch_simd_neon_scalars_acgt_lsb, sink_buffer
                    );
                }
            ),
            #endif // FISK_HAS_NEON
            #if defined(FISK_HAS_SSE2)
            bench(
                "rolling_simd_sse2_scalars",
                [k, &sink_buffer](InputSequence const& seq){
                    return run_var_rolling_simd_sse2_scalars_acgt_lsb(seq, k, sink_buffer);
                }
            ),
            #endif // FISK_HAS_SSE2
            #if defined(FISK_HAS_AVX2)
            bench(
                "rolling_simd_avx2_scalars",
                [k, &sink_buffer](InputSequence const& seq){
                    return run_var_rolling_simd_avx2_scalars_acgt_lsb(seq, k, sink_buffer);
                }
            ),
            #endif // FISK_HAS_AVX2
            #if defined(FISK_HAS_AVX512)
            bench(
                "rolling_simd_avx512_scalars",
                [k, &sink_buffer](InputSequence const& seq){
                    return run_var_rolling_simd_avx512_scalars_acgt_lsb(seq, k, sink_buffer);
                }
            ),
            #endif // FISK_HAS_AVX512
            #if defined(FISK_HAS_NEON)
            bench(
                "rolling_simd_neon_scalars",
                [k, &sink_buffer](InputSequence const& seq){
                    return run_var_rolling_simd_neon_scalars_acgt_lsb(seq, k, sink_buffer);
                }
            ),
            #endif // FISK_HAS_NEON
            bench(
                "rolling_simd_scalar_scalars",
                [k, &sink_buffer](InputSequence const& seq){
                    return run_var_rolling_simd_scalar_scalars_acgt_lsb(seq, k, sink_buffer);
                }
            )
        );
        write_csv_rows(
            csv_os, suite_title, "encoding=acgt;layout=lsb;" + k_label, results_lsb, kSinkName
        );

        // ACTG emits different k-mer values than ACGT, so it gets its own suite.run() call too.
        auto const results_actg = suite.run(
            sequences,
            bench(
                "rolling_scalar_ascii",
                [k, &sink_buffer](InputSequence const& seq){
                    return run_var_rolling_scalar_ascii_actg_msb(seq, k, sink_buffer);
                }
            ),
            #if defined(FISK_HAS_SSE2)
            bench(
                "rolling_simd_sse2_scalars",
                [k, &sink_buffer](InputSequence const& seq){
                    return run_var_rolling_simd_sse2_scalars_actg_msb(seq, k, sink_buffer);
                }
            ),
            #endif // FISK_HAS_SSE2
            #if defined(FISK_HAS_AVX2)
            bench(
                "rolling_simd_avx2_scalars",
                [k, &sink_buffer](InputSequence const& seq){
                    return run_var_rolling_simd_avx2_scalars_actg_msb(seq, k, sink_buffer);
                }
            ),
            #endif // FISK_HAS_AVX2
            #if defined(FISK_HAS_AVX512)
            bench(
                "rolling_simd_avx512_scalars",
                [k, &sink_buffer](InputSequence const& seq){
                    return run_var_rolling_simd_avx512_scalars_actg_msb(seq, k, sink_buffer);
                }
            ),
            #endif // FISK_HAS_AVX512
            #if defined(FISK_HAS_NEON)
            bench(
                "rolling_simd_neon_scalars",
                [k, &sink_buffer](InputSequence const& seq){
                    return run_var_rolling_simd_neon_scalars_actg_msb(seq, k, sink_buffer);
                }
            ),
            #endif // FISK_HAS_NEON
            bench(
                "rolling_simd_scalar_scalars",
                [k, &sink_buffer](InputSequence const& seq){
                    return run_var_rolling_simd_scalar_scalars_actg_msb(seq, k, sink_buffer);
                }
            )
        );
        write_csv_rows(
            csv_os, suite_title, "encoding=actg;layout=msb;" + k_label, results_actg, kSinkName
        );
    }
    if( stdout_is_terminal() ) {
        std::cout << "\n";
    }
}

void bench_kmer_extract_ascii_checked(
    std::vector<InputSequence> const& sequences,
    std::ostream& csv_os
) {
    // Test all valid k-mer sizes
    bench_kmer_extract_ascii_checked( sequences, 1, 32, csv_os );
}
