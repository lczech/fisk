#include <cstddef>
#include <string>
#include <thread>
#include <vector>

#include "fisk/extraction/for_each.hpp"
#include "fisk/extraction/spaced_kmer_mask_forms.hpp"
#include "extraction/fw_rc_common.hpp"
#include "oracle.hpp"
#include "spaced_kmer_extract/chunked_canonical_common.hpp"
#include "testing.hpp"

using namespace fisk;

constexpr auto kAcgt = Encoding::kACGT;
constexpr auto kActg = Encoding::kACTG;
constexpr auto kMsb = Layout::kMSB;
constexpr auto kLsb = Layout::kLSB;
constexpr auto kAscii = InputFormat::kAscii;
constexpr auto kChecked = InputCheck::kChecked;
constexpr auto kBoth = CanonicalValidity::kBothStrands;
constexpr auto kEither = CanonicalValidity::kEitherStrand;

// =================================================================================================
//     Canonical Spaced K-mers, ASCII, Checked
// =================================================================================================

// See check_for_each_spaced_kmer_canonical() (extraction/fw_rc_common.hpp).

TEST(ForEachSpacedKmerCanonical, AsciiCheckedBothStrands)
{
    check_for_each_spaced_kmer_canonical<kAscii, kChecked, kAcgt, kMsb, kBoth>();
}

TEST(ForEachSpacedKmerCanonical, AsciiCheckedEitherStrand)
{
    check_for_each_spaced_kmer_canonical<kAscii, kChecked, kActg, kLsb, kEither>();
}

// The two CanonicalValidity modes differ where only one strand of a spaced k-mer is valid, which
// the sequences with invalid characters and the masks that are not their own mirror image have.
TEST(ForEachSpacedKmerCanonical, ValidityModesDiffer)
{
    SpacedKmerMaskForms<kMsb, kMaxTestMasks> const mask_forms({"1101"});
    std::string const seq = "ACGTNACGTTGCANNACGTACGGT";
    SpacedKmerRecorder both;
    for_each_spaced_kmer_canonical<kBoth, kChecked, kAcgt, kMsb>(seq, mask_forms, both);
    SpacedKmerRecorder either;
    for_each_spaced_kmer_canonical<kEither, kChecked, kAcgt, kMsb>(seq, mask_forms, either);
    check_spaced_events(
        both.events, oracle_spaced_canonical_events<kAcgt, kMsb, true, kBoth>(seq, {"1101"})
    );
    check_spaced_events(
        either.events, oracle_spaced_canonical_events<kAcgt, kMsb, true, kEither>(seq, {"1101"})
    );
    EXPECT_TRUE(both.events.size() < either.events.size());
}

// =================================================================================================
//     Threads
// =================================================================================================

// for_each_spaced_kmer_canonical() on several threads at once, each with the buffers of its thread
// for the chunks of the ASCII input and their complements, against the oracle, with the types of
// AsciiCheckedEitherStrand.
TEST(ForEachSpacedKmerCanonical, Threads)
{
    std::vector<std::string> const strings = {"10011", "11001", "11011"};
    SpacedKmerMaskForms<kLsb, kMaxTestMasks> const mask_forms(strings);
    auto const seqs = extraction_test_sequences<kChecked>();

    std::size_t const thread_count = 4;
    std::vector<std::vector<SpacedKmerRecorder>> results(thread_count);
    std::vector<std::thread> threads;
    for (std::size_t t = 0; t < thread_count; ++t) {
        threads.emplace_back([&, t] {
            for (std::size_t round = 0; round < 10; ++round) {
                results[t].assign(seqs.size(), SpacedKmerRecorder{});
                for (std::size_t i = 0; i < seqs.size(); ++i) {
                    for_each_spaced_kmer_canonical<kEither, kChecked, kActg, kLsb>(
                        seqs[i], mask_forms, results[t][i]
                    );
                }
            }
        });
    }
    for (auto& thread : threads) {
        thread.join();
    }
    for (std::size_t i = 0; i < seqs.size(); ++i) {
        auto const expected = by_mask(
            oracle_spaced_canonical_events<kActg, kLsb, true, kEither>(seqs[i], strings)
        );
        for (std::size_t t = 0; t < thread_count; ++t) {
            check_spaced_events(by_mask(results[t][i].events), expected);
        }
    }
}
