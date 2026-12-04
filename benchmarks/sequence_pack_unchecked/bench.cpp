#include <iostream>
#include <string>
#include <vector>

#include "microbench.hpp"
#include "sequence_pack_unchecked/bench.hpp"
#include "sequence_pack_unchecked/validate_external.hpp"

using namespace fisk;

namespace {

// Order-insensitive checksum over a PackedSequence: sufficient for cross-validation within one
// encoding/layout group (bit match expected), and to keep the compiler from optimizing
// pack_sequence_unchecked() calls away, without adding an order-sensitive (and more expensive)
// reduction to the timed region.
template <Encoding E, Layout L>
std::uint64_t pack_sequence_sink(PackedSequence<E, L> const& s)
{
    std::uint64_t h = 0;
    for (auto const w : s.codes()) {
        h += w;
    }
    return h;
}

} // namespace

void bench_sequence_pack_unchecked(
    std::vector<InputSequence> const& sequences, std::ostream& csv_os
)
{
    std::string const suite_title = "sequence_pack_unchecked";
    std::cout << "\n=== sequence pack ===\n";

    external_validation::validate(sequences);

    write_csv_header(csv_os);

    // -----------------------------------------------------------------------
    //     encoding=acgt;layout=lsb
    // -----------------------------------------------------------------------
    {
        PackedSequence<Encoding::kACGT, Layout::kLSB> out;
        Microbench<InputSequence> suite(suite_title);
        suite
            .units_fn([](InputSequence const& in) { return static_cast<double>(in.size()); })
            .finalize([&out]() { return pack_sequence_sink(out); });
        auto results = suite.run(
            sequences,
            #if defined(FISK_HAS_BMI2)
            bench(
                "pext_scalar",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_pext_scalar_acgt_lsb(seq, out);
                }
            ),
            #if defined(FISK_HAS_SSE2)
            bench(
                "pext_sse2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_pext_sse2_acgt_lsb(seq, out);
                }
            ),
            #endif
            #if defined(FISK_HAS_AVX2)
            bench(
                "pext_avx2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_pext_avx2_acgt_lsb(seq, out);
                }
            ),
            #endif
            #if defined(FISK_HAS_AVX512)
            bench(
                "pext_avx512",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_pext_avx512_acgt_lsb(seq, out);
                }
            ),
            #endif
            #endif
            #if defined(FISK_HAS_SSE2)
            bench(
                "butterfly_sse2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_butterfly_sse2_acgt_lsb(seq, out);
                }
            ),
            bench(
                "fold_sse2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_fold_sse2_acgt_lsb(seq, out);
                }
            ),
            bench(
                "direct_x1_sse2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x1_sse2_acgt_lsb(seq, out);
                }
            ),
            #if defined(FISK_HAS_SSSE3)
            bench(
                "direct_x2_sse2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x2_sse2_acgt_lsb(seq, out);
                }
            ),
            bench(
                "direct_x4_sse2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x4_sse2_acgt_lsb(seq, out);
                }
            ),
            #endif
            #endif
            #if defined(FISK_HAS_AVX2)
            bench(
                "butterfly_avx2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_butterfly_avx2_acgt_lsb(seq, out);
                }
            ),
            bench(
                "fold_avx2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_fold_avx2_acgt_lsb(seq, out);
                }
            ),
            bench(
                "direct_x1_avx2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x1_avx2_acgt_lsb(seq, out);
                }
            ),
            bench(
                "direct_x2_avx2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x2_avx2_acgt_lsb(seq, out);
                }
            ),
            bench(
                "direct_x4_avx2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x4_avx2_acgt_lsb(seq, out);
                }
            ),
            #endif
            #if defined(FISK_HAS_AVX512)
            bench(
                "butterfly_avx512",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_butterfly_avx512_acgt_lsb(seq, out);
                }
            ),
            bench(
                "fold_avx512",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_fold_avx512_acgt_lsb(seq, out);
                }
            ),
            bench(
                "direct_x1_avx512",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x1_avx512_acgt_lsb(seq, out);
                }
            ),
            bench(
                "direct_x2_avx512",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x2_avx512_acgt_lsb(seq, out);
                }
            ),
            bench(
                "direct_x4_avx512",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x4_avx512_acgt_lsb(seq, out);
                }
            ),
            #endif
            #if defined(FISK_HAS_NEON)
            bench(
                "butterfly_neon",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_butterfly_neon_acgt_lsb(seq, out);
                }
            ),
            bench(
                "fold_neon",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_fold_neon_acgt_lsb(seq, out);
                }
            ),
            bench(
                "direct_x1_neon",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x1_neon_acgt_lsb(seq, out);
                }
            ),
            bench(
                "direct_x2_neon",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x2_neon_acgt_lsb(seq, out);
                }
            ),
            bench(
                "direct_x4_neon",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x4_neon_acgt_lsb(seq, out);
                }
            ),
            #endif
            bench(
                "fold_scalar",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_fold_scalar_acgt_lsb(seq, out);
                }
            ),
            bench(
                "direct_scalar",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_scalar_acgt_lsb(seq, out);
                }
            ),
            bench(
                "butterfly_scalar",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_butterfly_scalar_acgt_lsb(seq, out);
                }
            )
        );
        write_csv_rows(csv_os, suite_title, "encoding=acgt;layout=lsb", results, kNoSinkName);
    }

    // -----------------------------------------------------------------------
    //     encoding=acgt;layout=msb
    // -----------------------------------------------------------------------
    {
        PackedSequence<Encoding::kACGT, Layout::kMSB> out;
        Microbench<InputSequence> suite(suite_title);
        suite
            .units_fn([](InputSequence const& in) { return static_cast<double>(in.size()); })
            .finalize([&out]() { return pack_sequence_sink(out); });
        auto results = suite.run(
            sequences,
            #if defined(FISK_HAS_BMI2)
            bench(
                "pext_scalar",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_pext_scalar_acgt_msb(seq, out);
                }
            ),
            #if defined(FISK_HAS_SSE2)
            bench(
                "pext_sse2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_pext_sse2_acgt_msb(seq, out);
                }
            ),
            #endif
            #if defined(FISK_HAS_AVX2)
            bench(
                "pext_avx2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_pext_avx2_acgt_msb(seq, out);
                }
            ),
            #endif
            #if defined(FISK_HAS_AVX512)
            bench(
                "pext_avx512",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_pext_avx512_acgt_msb(seq, out);
                }
            ),
            #endif
            #endif
            #if defined(FISK_HAS_SSE2)
            bench(
                "butterfly_sse2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_butterfly_sse2_acgt_msb(seq, out);
                }
            ),
            bench(
                "fold_sse2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_fold_sse2_acgt_msb(seq, out);
                }
            ),
            bench(
                "direct_x1_sse2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x1_sse2_acgt_msb(seq, out);
                }
            ),
            #if defined(FISK_HAS_SSSE3)
            bench(
                "direct_x2_sse2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x2_sse2_acgt_msb(seq, out);
                }
            ),
            bench(
                "direct_x4_sse2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x4_sse2_acgt_msb(seq, out);
                }
            ),
            #endif
            #endif
            #if defined(FISK_HAS_AVX2)
            bench(
                "butterfly_avx2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_butterfly_avx2_acgt_msb(seq, out);
                }
            ),
            bench(
                "fold_avx2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_fold_avx2_acgt_msb(seq, out);
                }
            ),
            bench(
                "direct_x1_avx2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x1_avx2_acgt_msb(seq, out);
                }
            ),
            bench(
                "direct_x2_avx2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x2_avx2_acgt_msb(seq, out);
                }
            ),
            bench(
                "direct_x4_avx2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x4_avx2_acgt_msb(seq, out);
                }
            ),
            #endif
            #if defined(FISK_HAS_AVX512)
            bench(
                "butterfly_avx512",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_butterfly_avx512_acgt_msb(seq, out);
                }
            ),
            bench(
                "fold_avx512",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_fold_avx512_acgt_msb(seq, out);
                }
            ),
            bench(
                "direct_x1_avx512",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x1_avx512_acgt_msb(seq, out);
                }
            ),
            bench(
                "direct_x2_avx512",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x2_avx512_acgt_msb(seq, out);
                }
            ),
            bench(
                "direct_x4_avx512",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x4_avx512_acgt_msb(seq, out);
                }
            ),
            #endif
            #if defined(FISK_HAS_NEON)
            bench(
                "butterfly_neon",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_butterfly_neon_acgt_msb(seq, out);
                }
            ),
            bench(
                "fold_neon",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_fold_neon_acgt_msb(seq, out);
                }
            ),
            bench(
                "direct_x1_neon",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x1_neon_acgt_msb(seq, out);
                }
            ),
            bench(
                "direct_x2_neon",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x2_neon_acgt_msb(seq, out);
                }
            ),
            bench(
                "direct_x4_neon",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x4_neon_acgt_msb(seq, out);
                }
            ),
            #endif
            bench(
                "fold_scalar",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_fold_scalar_acgt_msb(seq, out);
                }
            ),
            bench(
                "direct_scalar",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_scalar_acgt_msb(seq, out);
                }
            ),
            bench(
                "butterfly_scalar",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_butterfly_scalar_acgt_msb(seq, out);
                }
            )
        );
        write_csv_rows(csv_os, suite_title, "encoding=acgt;layout=msb", results, kNoSinkName);
    }

    // -----------------------------------------------------------------------
    //     encoding=actg;layout=lsb
    // -----------------------------------------------------------------------
    {
        PackedSequence<Encoding::kACTG, Layout::kLSB> out;
        Microbench<InputSequence> suite(suite_title);
        suite
            .units_fn([](InputSequence const& in) { return static_cast<double>(in.size()); })
            .finalize([&out]() { return pack_sequence_sink(out); });
        auto results = suite.run(
            sequences,
            #if defined(FISK_HAS_AVX2)
            bench(
                "cute_mul",
                [&](InputSequence const& seq) {
                    return run_var_cute_mul(seq, out);
                }
            ),
            bench(
                "cute_movemask",
                [&](InputSequence const& seq) {
                    return run_var_cute_movemask(seq, out);
                }
            ),
            #endif
            #if defined(FISK_HAS_BMI2)
            bench(
                "fastdna_pext_unordered",
                [&](InputSequence const& seq) {
                    return run_var_fastdna_pext_unordered(seq, out);
                }
            ),
            bench(
                "fastdna_pext_unordered_unroll2",
                [&](InputSequence const& seq) {
                    return run_var_fastdna_pext_unordered_unroll2(seq, out);
                }
            ),
            bench(
                "fastdna_pext_unordered_unroll4",
                [&](InputSequence const& seq) {
                    return run_var_fastdna_pext_unordered_unroll4(seq, out);
                }
            ),
            bench(
                "pext_scalar",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_pext_scalar_actg_lsb(seq, out);
                }
            ),
            #if defined(FISK_HAS_SSE2)
            bench(
                "pext_sse2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_pext_sse2_actg_lsb(seq, out);
                }
            ),
            #endif
            #if defined(FISK_HAS_AVX2)
            bench(
                "pext_avx2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_pext_avx2_actg_lsb(seq, out);
                }
            ),
            #endif
            #if defined(FISK_HAS_AVX512)
            bench(
                "pext_avx512",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_pext_avx512_actg_lsb(seq, out);
                }
            ),
            #endif
            #endif
            #if defined(FISK_HAS_SSE2)
            bench(
                "butterfly_sse2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_butterfly_sse2_actg_lsb(seq, out);
                }
            ),
            bench(
                "fold_sse2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_fold_sse2_actg_lsb(seq, out);
                }
            ),
            bench(
                "direct_x1_sse2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x1_sse2_actg_lsb(seq, out);
                }
            ),
            #if defined(FISK_HAS_SSSE3)
            bench(
                "direct_x2_sse2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x2_sse2_actg_lsb(seq, out);
                }
            ),
            bench(
                "direct_x4_sse2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x4_sse2_actg_lsb(seq, out);
                }
            ),
            #endif
            #endif
            #if defined(FISK_HAS_AVX2)
            bench(
                "butterfly_avx2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_butterfly_avx2_actg_lsb(seq, out);
                }
            ),
            bench(
                "fold_avx2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_fold_avx2_actg_lsb(seq, out);
                }
            ),
            bench(
                "direct_x1_avx2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x1_avx2_actg_lsb(seq, out);
                }
            ),
            bench(
                "direct_x2_avx2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x2_avx2_actg_lsb(seq, out);
                }
            ),
            bench(
                "direct_x4_avx2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x4_avx2_actg_lsb(seq, out);
                }
            ),
            #endif
            #if defined(FISK_HAS_AVX512)
            bench(
                "butterfly_avx512",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_butterfly_avx512_actg_lsb(seq, out);
                }
            ),
            bench(
                "fold_avx512",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_fold_avx512_actg_lsb(seq, out);
                }
            ),
            bench(
                "direct_x1_avx512",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x1_avx512_actg_lsb(seq, out);
                }
            ),
            bench(
                "direct_x2_avx512",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x2_avx512_actg_lsb(seq, out);
                }
            ),
            bench(
                "direct_x4_avx512",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x4_avx512_actg_lsb(seq, out);
                }
            ),
            #endif
            #if defined(FISK_HAS_NEON)
            bench(
                "butterfly_neon",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_butterfly_neon_actg_lsb(seq, out);
                }
            ),
            bench(
                "fold_neon",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_fold_neon_actg_lsb(seq, out);
                }
            ),
            bench(
                "direct_x1_neon",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x1_neon_actg_lsb(seq, out);
                }
            ),
            bench(
                "direct_x2_neon",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x2_neon_actg_lsb(seq, out);
                }
            ),
            bench(
                "direct_x4_neon",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x4_neon_actg_lsb(seq, out);
                }
            ),
            #endif
            bench(
                "fold_scalar",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_fold_scalar_actg_lsb(seq, out);
                }
            ),
            bench(
                "direct_scalar",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_scalar_actg_lsb(seq, out);
                }
            ),
            bench(
                "butterfly_scalar",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_butterfly_scalar_actg_lsb(seq, out);
                }
            )
        );
        write_csv_rows(csv_os, suite_title, "encoding=actg;layout=lsb", results, kNoSinkName);
    }

    // -----------------------------------------------------------------------
    //     encoding=actg;layout=msb
    // -----------------------------------------------------------------------
    {
        PackedSequence<Encoding::kACTG, Layout::kMSB> out;
        Microbench<InputSequence> suite(suite_title);
        suite
            .units_fn([](InputSequence const& in) { return static_cast<double>(in.size()); })
            .finalize([&out]() { return pack_sequence_sink(out); });
        auto results = suite.run(
            sequences,
            bench(
                "fastdna_lut",
                [&](InputSequence const& seq) {
                    return run_var_fastdna_lut(seq, out);
                }
            ),
            #if defined(FISK_HAS_BMI2)
            bench(
                "fastdna_pext_ordered",
                [&](InputSequence const& seq) {
                    return run_var_fastdna_pext_ordered(seq, out);
                }
            ),
            bench(
                "pext_scalar",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_pext_scalar_actg_msb(seq, out);
                }
            ),
            #if defined(FISK_HAS_SSE2)
            bench(
                "pext_sse2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_pext_sse2_actg_msb(seq, out);
                }
            ),
            #endif
            #if defined(FISK_HAS_AVX2)
            bench(
                "pext_avx2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_pext_avx2_actg_msb(seq, out);
                }
            ),
            #endif
            #if defined(FISK_HAS_AVX512)
            bench(
                "pext_avx512",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_pext_avx512_actg_msb(seq, out);
                }
            ),
            #endif
            #endif
            #if defined(FISK_HAS_SSE2)
            bench(
                "butterfly_sse2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_butterfly_sse2_actg_msb(seq, out);
                }
            ),
            bench(
                "fold_sse2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_fold_sse2_actg_msb(seq, out);
                }
            ),
            bench(
                "direct_x1_sse2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x1_sse2_actg_msb(seq, out);
                }
            ),
            #if defined(FISK_HAS_SSSE3)
            bench(
                "direct_x2_sse2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x2_sse2_actg_msb(seq, out);
                }
            ),
            bench(
                "direct_x4_sse2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x4_sse2_actg_msb(seq, out);
                }
            ),
            #endif
            #endif
            #if defined(FISK_HAS_AVX2)
            bench(
                "butterfly_avx2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_butterfly_avx2_actg_msb(seq, out);
                }
            ),
            bench(
                "fold_avx2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_fold_avx2_actg_msb(seq, out);
                }
            ),
            bench(
                "direct_x1_avx2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x1_avx2_actg_msb(seq, out);
                }
            ),
            bench(
                "direct_x2_avx2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x2_avx2_actg_msb(seq, out);
                }
            ),
            bench(
                "direct_x4_avx2",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x4_avx2_actg_msb(seq, out);
                }
            ),
            #endif
            #if defined(FISK_HAS_AVX512)
            bench(
                "butterfly_avx512",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_butterfly_avx512_actg_msb(seq, out);
                }
            ),
            bench(
                "fold_avx512",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_fold_avx512_actg_msb(seq, out);
                }
            ),
            bench(
                "direct_x1_avx512",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x1_avx512_actg_msb(seq, out);
                }
            ),
            bench(
                "direct_x2_avx512",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x2_avx512_actg_msb(seq, out);
                }
            ),
            bench(
                "direct_x4_avx512",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x4_avx512_actg_msb(seq, out);
                }
            ),
            #endif
            #if defined(FISK_HAS_NEON)
            bench(
                "butterfly_neon",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_butterfly_neon_actg_msb(seq, out);
                }
            ),
            bench(
                "fold_neon",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_fold_neon_actg_msb(seq, out);
                }
            ),
            bench(
                "direct_x1_neon",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x1_neon_actg_msb(seq, out);
                }
            ),
            bench(
                "direct_x2_neon",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x2_neon_actg_msb(seq, out);
                }
            ),
            bench(
                "direct_x4_neon",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_x4_neon_actg_msb(seq, out);
                }
            ),
            #endif
            bench(
                "fold_scalar",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_fold_scalar_actg_msb(seq, out);
                }
            ),
            bench(
                "direct_scalar",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_direct_scalar_actg_msb(seq, out);
                }
            ),
            bench(
                "butterfly_scalar",
                [&](InputSequence const& seq) {
                    return run_var_unchecked_butterfly_scalar_actg_msb(seq, out);
                }
            )
        );
        write_csv_rows(csv_os, suite_title, "encoding=actg;layout=msb", results, kNoSinkName);
    }
}
