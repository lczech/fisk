#include <cstddef>
#include <string>
#include <thread>
#include <vector>

#include "fisk/extraction/for_each.hpp"
#include "fisk/extraction/spaced_kmer_mask_forms.hpp"
#include "extraction/fw_rc_common.hpp"
#include "testing.hpp"

using namespace fisk;

// =================================================================================================
//     Spaced K-mers of Both Strands, ASCII
// =================================================================================================

// See check_for_each_spaced_kmer_fw_rc() (extraction/fw_rc_common.hpp).

TEST(ForEachSpacedKmerFwRc, AsciiChecked)
{
    check_for_each_spaced_kmer_fw_rc<
        InputFormat::kAscii, InputCheck::kChecked, Encoding::kACTG, Layout::kLSB
    >();
}

TEST(ForEachSpacedKmerFwRc, AsciiUnchecked)
{
    check_for_each_spaced_kmer_fw_rc<
        InputFormat::kAscii, InputCheck::kUnchecked, Encoding::kACGT, Layout::kMSB
    >();
}

// =================================================================================================
//     Threads
// =================================================================================================

// for_each_spaced_kmer_fw_rc() on several threads at once, each with the buffers of its thread for
// the chunks of the ASCII input and their complements, against the oracle, with the types of
// AsciiChecked.
TEST(ForEachSpacedKmerFwRc, Threads)
{
    constexpr InputCheck C = InputCheck::kChecked;
    constexpr Encoding E = Encoding::kACTG;
    constexpr Layout L = Layout::kLSB;
    std::vector<std::string> const strings = {"10011", "11001", "11011"};
    SpacedKmerMaskForms<L, kMaxTestMasks> const mask_forms(strings);
    auto const seqs = extraction_test_sequences<C>();

    std::size_t const thread_count = 4;
    std::vector<std::vector<SpacedFwRcRecorder<E, L>>> results(thread_count);
    std::vector<std::thread> threads;
    for (std::size_t t = 0; t < thread_count; ++t) {
        threads.emplace_back([&, t] {
            for (std::size_t round = 0; round < 10; ++round) {
                results[t].assign(seqs.size(), SpacedFwRcRecorder<E, L>{});
                for (std::size_t i = 0; i < seqs.size(); ++i) {
                    for_each_spaced_kmer_fw_rc<C, E, L>(seqs[i], mask_forms, results[t][i]);
                }
            }
        });
    }
    for (auto& thread : threads) {
        thread.join();
    }
    for (std::size_t i = 0; i < seqs.size(); ++i) {
        auto const expected = fw_rc_by_mask(
            oracle_spaced_fw_rc_events<E, L>(seqs[i], strings, true)
        );
        for (std::size_t t = 0; t < thread_count; ++t) {
            check_spaced_fw_rc_events(fw_rc_by_mask(results[t][i].events), expected);
        }
    }
}
