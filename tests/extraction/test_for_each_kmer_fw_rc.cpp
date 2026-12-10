#include <cstddef>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "fisk/extraction/for_each.hpp"
#include "extraction/common.hpp"
#include "extraction/fw_rc_common.hpp"
#include "oracle.hpp"
#include "testing.hpp"

using namespace fisk;

constexpr auto kAcgt = Encoding::kACGT;
constexpr auto kActg = Encoding::kACTG;
constexpr auto kMsb = Layout::kMSB;
constexpr auto kLsb = Layout::kLSB;
constexpr auto kAscii = InputFormat::kAscii;
constexpr auto kPacked = InputFormat::kPacked;
constexpr auto kChecked = InputCheck::kChecked;
constexpr auto kUnchecked = InputCheck::kUnchecked;

// =================================================================================================
//     K-mers of Both Strands
// =================================================================================================

// for_each_kmer_fw_rc() extracts all k-mers with their reverse complements, those of the oracle,
// with a callback of single pairs, and with one that also takes vectors, which gets vectors from a
// SIMD algorithm, and runs the algorithm of the estimate, see expected_kmer_estimate(), the same
// for both callbacks. for_each_kmer_canonical() extracts the smaller of each pair, in the forms of
// for_each_kmer(), and runs the canonical function of the same loop.
template <InputFormat I, InputCheck C, Encoding E, Layout L>
static void check_for_each_kmer_fw_rc()
{
    auto const seqs = extraction_test_sequences<C>();
    auto const fw_rc_estimate = expected_kmer_estimate(
        estimate_loop_name<I, C>("for_each_kmer_fw_rc")
    );
    auto const canonical_estimate = expected_kmer_estimate(
        estimate_loop_name<I, C>("for_each_kmer_canonical")
    );
    bool const simd = fw_rc_estimate.find("simd") != std::string::npos;

    for (std::size_t k : std::initializer_list<std::size_t>{1, 15, 31, 32}) {
        for (auto const& seq : seqs) {
            auto const fw_expected = extraction_test_expected<C, E, L>(seq, k);
            auto const rc_expected = C == kChecked
                ? oracle_rc_kmers_skipping_invalid<E, L>(seq, k)
                : oracle_rc_kmers_all_windows<E, L>(seq, k);
            auto const input = extraction_test_input<I, C, E, L>(seq);

            // Both strands, with a callback of single pairs, and with one that takes vectors.
            auto const single = check_kmer_fw_rc_run<E, L>([&](auto& callback) {
                for_each_kmer_fw_rc<C, E, L>(input, k, callback);
            }, fw_expected, rc_expected, k, simd);
            EXPECT_EQ((for_each_kmer_fw_rc_algorithm_name<C, E, L>(input, k)), fw_rc_estimate);

            // Canonical: the smaller of each pair of the oracle.
            auto const canonical = check_kmer_canonical_run<E, L>([&](auto& callback) {
                for_each_kmer_canonical<C, E, L>(input, k, callback);
            }, oracle_canonical_kmers(fw_expected, rc_expected), k, simd);
            EXPECT_EQ(
                (for_each_kmer_canonical_algorithm_name<C, E, L>(input, k)), canonical_estimate
            );

            // Packed input gives the template arguments by its type.
            if constexpr (I == kPacked) {
                KmerFwRcRecorder deduced;
                for_each_kmer_fw_rc(input, k, deduced);
                EXPECT_EQ(deduced.fw_values, single.fw_values);
                EXPECT_EQ(deduced.rc_values, single.rc_values);
                EXPECT_EQ(for_each_kmer_fw_rc_algorithm_name(input, k), fw_rc_estimate);
                KmerRecorder canonical_deduced;
                for_each_kmer_canonical(input, k, canonical_deduced);
                EXPECT_EQ(canonical_deduced.values, canonical.values);
                EXPECT_EQ(for_each_kmer_canonical_algorithm_name(input, k), canonical_estimate);
            }
        }
    }
}

TEST(ForEachKmerFwRc, AsciiChecked)
{
    check_for_each_kmer_fw_rc<kAscii, kChecked, kAcgt, kMsb>();
    check_for_each_kmer_fw_rc<kAscii, kChecked, kActg, kLsb>();
}

TEST(ForEachKmerFwRc, AsciiUnchecked)
{
    check_for_each_kmer_fw_rc<kAscii, kUnchecked, kAcgt, kLsb>();
}

TEST(ForEachKmerFwRc, PackedChecked)
{
    check_for_each_kmer_fw_rc<kPacked, kChecked, kAcgt, kLsb>();
}

TEST(ForEachKmerFwRc, PackedUnchecked)
{
    check_for_each_kmer_fw_rc<kPacked, kUnchecked, kActg, kMsb>();
}

// ASCII input as std::string, std::string_view, and C string.
TEST(ForEachKmerFwRc, AsciiInputTypes)
{
    std::string const seq = "ACGTNACGTACGTTGCA";
    auto const run = [](auto const& input) {
        KmerFwRcRecorder recorder;
        for_each_kmer_fw_rc<kChecked, kAcgt, kMsb>(input, 4, recorder);
        KmerRecorder canonical;
        for_each_kmer_canonical<kChecked, kAcgt, kMsb>(input, 4, canonical);
        return std::vector{recorder.fw_values, recorder.rc_values, canonical.values};
    };
    auto const expected = run(seq);
    EXPECT_FALSE(expected[0].empty());
    EXPECT_EQ(run(std::string_view(seq)), expected);
    EXPECT_EQ(run(seq.c_str()), expected);
}

TEST(ForEachKmerFwRc, Errors)
{
    KmerFwRcRecorder recorder;
    KmerRecorder canonical;
    auto const packed = pack_sequence_checked("ACGT", WordEncoderButterfly<kAcgt, kMsb>{});
    for (std::size_t k : {std::size_t{0}, std::size_t{33}}) {
        EXPECT_THROW((for_each_kmer_fw_rc<kChecked, kAcgt, kMsb>("ACGT", k, recorder)),
            std::invalid_argument);
        EXPECT_THROW((for_each_kmer_canonical<kUnchecked, kAcgt, kMsb>("ACGT", k, canonical)),
            std::invalid_argument);
        EXPECT_THROW(for_each_kmer_fw_rc(packed, k, recorder), std::invalid_argument);
        EXPECT_THROW(for_each_kmer_canonical(packed.sequence(), k, canonical),
            std::invalid_argument);
    }
}

// =================================================================================================
//     Threads
// =================================================================================================

// for_each_kmer_fw_rc() and for_each_kmer_canonical() on several threads at once, each with the
// buffers of its thread for the chunks of the ASCII input and their complements.
TEST(ForEachKmerFwRc, Threads)
{
    auto const seqs = extraction_test_sequences<kChecked>();
    std::size_t const k = 21;
    std::vector<KmerFwRcRecorder> expected(seqs.size());
    std::vector<KmerRecorder> canonical_expected(seqs.size());
    for (std::size_t i = 0; i < seqs.size(); ++i) {
        for_each_kmer_fw_rc<kChecked, kAcgt, kMsb>(seqs[i], k, expected[i]);
        for_each_kmer_canonical<kChecked, kAcgt, kMsb>(seqs[i], k, canonical_expected[i]);
        check_emitted_kmers(
            oracle_kmers_skipping_invalid<kAcgt, kMsb>(seqs[i], k), k, expected[i].fw_values,
            &expected[i].positions
        );
    }

    std::size_t const thread_count = 4;
    std::vector<std::vector<KmerFwRcRecorder>> results(thread_count);
    std::vector<std::vector<KmerRecorder>> canonical_results(thread_count);
    std::vector<std::thread> threads;
    for (std::size_t t = 0; t < thread_count; ++t) {
        threads.emplace_back([&, t] {
            for (std::size_t round = 0; round < 10; ++round) {
                results[t].assign(seqs.size(), KmerFwRcRecorder{});
                canonical_results[t].assign(seqs.size(), KmerRecorder{});
                for (std::size_t i = 0; i < seqs.size(); ++i) {
                    for_each_kmer_fw_rc<kChecked, kAcgt, kMsb>(seqs[i], k, results[t][i]);
                    for_each_kmer_canonical<kChecked, kAcgt, kMsb>(
                        seqs[i], k, canonical_results[t][i]
                    );
                }
            }
        });
    }
    for (auto& thread : threads) {
        thread.join();
    }
    for (std::size_t t = 0; t < thread_count; ++t) {
        for (std::size_t i = 0; i < seqs.size(); ++i) {
            EXPECT_EQ(results[t][i].positions, expected[i].positions);
            EXPECT_EQ(results[t][i].fw_values, expected[i].fw_values);
            EXPECT_EQ(results[t][i].rc_values, expected[i].rc_values);
            EXPECT_EQ(canonical_results[t][i].values, canonical_expected[i].values);
        }
    }
}
