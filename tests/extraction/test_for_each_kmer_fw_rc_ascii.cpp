#include <cstddef>
#include <initializer_list>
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
constexpr auto kChecked = InputCheck::kChecked;
constexpr auto kUnchecked = InputCheck::kUnchecked;

// =================================================================================================
//     K-mers of Both Strands, ASCII
// =================================================================================================

// See check_for_each_kmer_fw_rc() (extraction/fw_rc_common.hpp).

TEST(ForEachKmerFwRc, AsciiChecked)
{
    check_for_each_kmer_fw_rc<kAscii, kChecked, kAcgt, kMsb>();
    check_for_each_kmer_fw_rc<kAscii, kChecked, kActg, kLsb>();
}

TEST(ForEachKmerFwRc, AsciiUnchecked)
{
    check_for_each_kmer_fw_rc<kAscii, kUnchecked, kAcgt, kLsb>();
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
