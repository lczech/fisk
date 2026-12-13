#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "fisk/core/kmer_callback.hpp"
#include "fisk/core/types.hpp"
#include "fisk/sequence_pack/complement.hpp"
#include "fisk/spaced_kmer_extract/mask.hpp"
#include "fisk/spaced_kmer_extract/packed_bytewise_scalar.hpp"
#include "fisk/spaced_kmer_extract/packed_bytewise_simd.hpp"
#include "fisk/util/random.hpp"
#include "fisk/util/static_span.hpp"
#include "complement_views.hpp"
#include "corpus.hpp"
#include "oracle.hpp"
#include "spaced_kmer_extract/common.hpp"
#include "testing.hpp"

// =================================================================================================
//     Spaced K-mers of Both Strands from Packed Sequences: Shared Test Helpers
// =================================================================================================

// The packed bytewise loops extract the spaced k-mers of both strands, the forward spaced k-mers
// and their reverse complements (rc), from a forward sequence with its complement buffer, see
// fisk::detail::PackedSequenceWithComplement (sequence_pack/complement.hpp). The rc spaced k-mer
// of a window is the mask applied to the rc strand of the window, see fisk::StrandValidity. The
// oracle builds the rc strand of each window character by character, and applies the mask to it,
// independent of the complement buffer, the mask tables, and SpacedKmerRcValidity.

// -------------------------------------------------------------------------------------------------
//     Oracle
// -------------------------------------------------------------------------------------------------

// One call of a fw_rc loop for one mask at one position: the values of both strands, and which of
// them are valid, as the bits of fisk::StrandValidity. The value of an invalid strand is
// unspecified.
struct SpacedFwRcEvent
{
    std::size_t pos;
    std::size_t mask_idx;
    std::uint64_t fw_value;
    std::uint64_t rc_value;
    std::uint8_t strands;
};

inline constexpr std::uint8_t kBothStrands = 3;

// The expected calls of a fw_rc loop on `seq` with the masks `masks`, a set of masks of the same
// span, given as strings, in the order of the positions, and per position, of the masks. For each
// window, the forward spaced k-mer takes the characters of the window at the positions that the
// mask keeps, in order, and the rc spaced k-mer takes those of the rc strand of the window: the
// window read backwards, each character complemented in upper case, or 'N' if it is not a
// nucleotide. A strand is valid if all of its kept characters are nucleotides. Checked, the
// windows where at least one strand is valid are called, with the valid strands; unchecked, every
// window is, with both strands as valid, for sequences of nucleotides only.
template <fisk::Encoding E, fisk::Layout L>
inline std::vector<SpacedFwRcEvent> oracle_spaced_fw_rc_events(
    std::string const& seq, std::span<std::string const> masks, bool checked
) {
    std::vector<SpacedFwRcEvent> out;
    if (masks.empty() || seq.size() < masks.front().size()) {
        return out;
    }
    std::size_t const span_k = masks.front().size();
    for (std::size_t pos = 0; pos + span_k <= seq.size(); ++pos) {
        std::string rc_window;
        for (std::size_t i = pos + span_k; i > pos; --i) {
            unsigned char const c = static_cast<unsigned char>(seq[i - 1]);
            rc_window += oracle_complement_char(static_cast<char>(std::toupper(c)));
        }
        for (std::size_t mask_idx = 0; mask_idx < masks.size(); ++mask_idx) {
            std::string fw_kept;
            std::string rc_kept;
            for (std::size_t i = 0; i < span_k; ++i) {
                if (masks[mask_idx][i] == '1') {
                    fw_kept += seq[pos + i];
                    rc_kept += rc_window[i];
                }
            }
            auto const fw = oracle_encode<E, L>(fw_kept);
            auto const rc = oracle_encode<E, L>(rc_kept);
            auto const strands = static_cast<std::uint8_t>(
                (fw ? fisk::StrandValidity::kFwStrandValid : 0)
                | (rc ? fisk::StrandValidity::kRcStrandValid : 0)
            );
            if (!checked) {
                EXPECT_EQ(strands, kBothStrands);
                out.push_back({pos, mask_idx, fw.value_or(0), rc.value_or(0), kBothStrands});
            } else if (strands != 0) {
                out.push_back({pos, mask_idx, fw.value_or(0), rc.value_or(0), strands});
            }
        }
    }
    return out;
}

// Checks the calls `got` of a fw_rc loop, in order, against `expected`: the positions, the masks,
// which strands are valid, and the values of the valid strands. Stops at the first call that
// differs, so that a broken loop reports one call, not all of them.
inline void check_spaced_fw_rc_events(
    std::vector<SpacedFwRcEvent> const& got, std::vector<SpacedFwRcEvent> const& expected
) {
    EXPECT_EQ(got.size(), expected.size());
    std::size_t const n = std::min(got.size(), expected.size());
    for (std::size_t i = 0; i < n; ++i) {
        auto const& g = got[i];
        auto const& e = expected[i];
        bool const fw_ok = !(e.strands & 1u) || g.fw_value == e.fw_value;
        bool const rc_ok = !(e.strands & 2u) || g.rc_value == e.rc_value;
        bool const same = g.pos == e.pos && g.mask_idx == e.mask_idx && g.strands == e.strands;
        if (!same || !fw_ok || !rc_ok) {
            EXPECT_EQ(g.pos, e.pos);
            EXPECT_EQ(g.mask_idx, e.mask_idx);
            EXPECT_EQ(g.strands, e.strands);
            EXPECT_TRUE(fw_ok);
            EXPECT_TRUE(rc_ok);
            return;
        }
    }
}

// The forward spaced k-mers of the calls of a fw_rc loop: those whose forward strand is valid, as
// SpacedEvent, for the comparison with the forward loops.
inline std::vector<SpacedEvent> forward_spaced_events(std::vector<SpacedFwRcEvent> const& events)
{
    std::vector<SpacedEvent> out;
    for (auto const& e : events) {
        if (e.strands & fisk::StrandValidity::kFwStrandValid) {
            out.push_back({e.pos, e.mask_idx, e.fw_value});
        }
    }
    return out;
}

// -------------------------------------------------------------------------------------------------
//     Masks
// -------------------------------------------------------------------------------------------------

// A random mask of the given span, which keeps the first and the last position, and the others
// with probability one half, or with a `weight` of at least 2, at most `weight - 2` others at
// random positions, so that it keeps at most `weight` positions in all.
inline std::string random_fw_rc_mask(
    fisk::Splitmix64& rng, std::size_t span_k, std::size_t weight = 0
) {
    std::string mask(span_k, '0');
    if (weight == 0) {
        for (auto& c : mask) {
            c = (rng.get_uint64() & 1u) ? '1' : '0';
        }
    } else {
        for (std::size_t i = 2; i < weight; ++i) {
            mask[rng.get_uint64() % span_k] = '1';
        }
    }
    mask.front() = '1';
    mask.back() = '1';
    return mask;
}

// Masks of spans up to 32 that are not their own mirror image, with kept positions next to each
// other and far apart, at the start and at the end, and that keep the first and last positions
// only on one side; and masks that are their own mirror image.
inline std::vector<std::string> const& fw_rc_asymmetric_masks()
{
    static std::vector<std::string> const masks = {
        "1101", "1011", "10011", "11001", "110111", "1100101", "1110111", "100000011",
        "1100000000001", std::string("11").append(14, '0').append("1"),
        std::string("1").append(26, '0').append("111"),
        std::string("11").append(27, '0').append("1"),
        std::string("1").append(28, '0').append("11"),
        std::string("111").append(28, '0').append("1"),
        std::string("11").append(29, '0').append("1"),
        std::string(30, '1').append("01")
    };
    return masks;
}

inline std::vector<std::string> const& fw_rc_symmetric_masks()
{
    static std::vector<std::string> const masks = {
        "1", "11", "101", "1001", "11011", "1110111", "10111111101",
        std::string("1").append(28, '0').append("1"),
        std::string("11").append(26, '0').append("11"),
        std::string(31, '1'), std::string(32, '1'), std::string("1").append(30, '0').append("1")
    };
    return masks;
}

// The sets of masks of spans up to 32 of the checks against the oracle: each of the masks above
// alone, two of them of the same span with a random third one, and for every span from 1 to 32, a
// random mask alone and a set of three random masks, as the forward tests have.
inline std::vector<std::vector<std::string>> const& fw_rc_mask_sets()
{
    static std::vector<std::vector<std::string>> const sets = [] {
        std::vector<std::vector<std::string>> out;
        for (auto const& mask : fw_rc_asymmetric_masks()) {
            out.push_back({mask});
        }
        for (auto const& mask : fw_rc_symmetric_masks()) {
            out.push_back({mask});
        }
        fisk::Splitmix64 rng(14101);
        out.push_back({"1101", "1011", random_fw_rc_mask(rng, 4)});
        out.push_back({"10011", "11001", "11011"});
        out.push_back({
            std::string("1").append(28, '0').append("11"),
            std::string("11").append(28, '0').append("1"),
            random_fw_rc_mask(rng, 31)
        });
        for (std::size_t span_k = 1; span_k <= 32; ++span_k) {
            out.push_back({random_fw_rc_mask(rng, span_k)});
            out.push_back({
                random_fw_rc_mask(rng, span_k), random_fw_rc_mask(rng, span_k),
                random_fw_rc_mask(rng, span_k)
            });
        }
        return out;
    }();
    return sets;
}

// Masks of spans above 32, around the ends of their pieces, see fisk::SpacedKmerMask: random ones
// with at most 32 kept positions, alone and in sets of three; masks that keep the first and the
// last position, and next to them a second one at one end only; and masks that keep the positions
// at the ends of the pieces of 28, from the start, or from the end, which the rc strand reads in
// the opposite order. The spans of the last two kinds cover each residue modulo 4.
inline std::vector<std::vector<std::string>> const& fw_rc_wide_mask_sets()
{
    static std::vector<std::vector<std::string>> const sets = [] {
        std::vector<std::vector<std::string>> out;
        fisk::Splitmix64 rng(14102);
        for (std::size_t const span_k : std::initializer_list<std::size_t>{
            29, 30, 31, 32, 33, 34, 35, 36, 56, 57, 58, 59, 60, 61, 63, 64, 84, 85, 86, 88, 100,
            113, 114, 128
        }) {
            std::size_t const weight = 2 + rng.get_uint64() % 31;
            out.push_back({random_fw_rc_mask(rng, span_k, weight)});
            out.push_back({
                random_fw_rc_mask(rng, span_k, 2 + rng.get_uint64() % 31),
                random_fw_rc_mask(rng, span_k, 2 + rng.get_uint64() % 31),
                random_fw_rc_mask(rng, span_k, 2 + rng.get_uint64() % 31)
            });
        }
        for (std::size_t const span_k : std::initializer_list<std::size_t>{
            33, 57, 59, 61, 63, 86, 115, 128
        }) {
            std::string const ends = std::string("1").append(span_k - 2, '0').append("1");
            std::string head = ends;
            head[1] = '1';
            std::string tail = ends;
            tail[span_k - 2] = '1';
            out.push_back({head});
            out.push_back({tail, head, ends});
        }
        for (std::size_t const span_k : std::initializer_list<std::size_t>{
            59, 60, 63, 86, 113, 115
        }) {
            std::string from_start(span_k, '0');
            std::string from_end(span_k, '0');
            for (std::size_t const i : std::initializer_list<std::size_t>{
                0, 1, 26, 27, 28, 29, 54, 55, 56, 57, 82, 83, 84, 85
            }) {
                if (i < span_k) {
                    from_start[i] = '1';
                    from_end[span_k - 1 - i] = '1';
                }
            }
            from_start.back() = '1';
            from_end.front() = '1';
            out.push_back({from_start});
            out.push_back({from_end, from_start, random_fw_rc_mask(rng, span_k, 20)});
        }
        return out;
    }();
    return sets;
}

// Sets of 5 and 6 masks of spans up to 32, more than the at most 4 masks of the other checks:
// random ones, and masks with their mirror images.
inline std::vector<std::vector<std::string>> const& fw_rc_many_mask_sets()
{
    static std::vector<std::vector<std::string>> const sets = [] {
        std::vector<std::vector<std::string>> out;
        fisk::Splitmix64 rng(14107);
        for (std::size_t const span_k : std::initializer_list<std::size_t>{4, 11, 29, 31, 32}) {
            for (std::size_t const n : std::initializer_list<std::size_t>{5, 6}) {
                std::vector<std::string> masks;
                for (std::size_t i = 0; i < n; ++i) {
                    masks.push_back(random_fw_rc_mask(rng, span_k));
                }
                out.push_back(std::move(masks));
            }
        }
        out.push_back({"1100101", "1010011", "1110111", "1101011", "1100001", "1000011"});
        out.push_back({
            std::string("11").append(27, '0').append("1"),
            std::string("1").append(27, '0').append("11"),
            std::string(30, '1'), std::string("1").append(28, '0').append("1"),
            std::string("111").append(26, '0').append("1")
        });
        return out;
    }();
    return sets;
}

// The single masks of a set of mask sets, for the checks of the masks alone and with their mirror
// image.
inline std::vector<std::string> fw_rc_single_masks(
    std::vector<std::vector<std::string>> const& mask_sets
) {
    std::vector<std::string> out;
    for (auto const& mask_strings : mask_sets) {
        if (mask_strings.size() == 1) {
            out.push_back(mask_strings.front());
        }
    }
    return out;
}

// -------------------------------------------------------------------------------------------------
//     Sequences
// -------------------------------------------------------------------------------------------------

// The lengths of one, two, four, eight, and sixteen blocks of 32 positions, each also one
// nucleotide shorter and longer, which the lists of sequences below have for any span.
inline constexpr std::size_t kFwRcBlockEdgeLengths[] = {
    31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513
};

// Appends a random sequence of each length of kFwRcBlockEdgeLengths that `out` does not have yet,
// with invalid characters at the `invalid_rate`.
inline void add_fw_rc_block_edge_sequences(
    std::vector<std::string>& out, fisk::Splitmix64& rng, double invalid_rate
) {
    for (std::size_t const len : kFwRcBlockEdgeLengths) {
        bool const present = std::any_of(out.begin(), out.end(), [len](std::string const& seq) {
            return seq.size() == len;
        });
        if (!present) {
            std::string seq = random_sequence(rng, len);
            inject_invalid(seq, rng, invalid_rate, kHandPickedInvalid);
            out.push_back(std::move(seq));
        }
    }
}

// The sequences of the unchecked checks: the lengths 0..100 and two longer ones of the forward
// tests, see packed_test_sequences(), and every third of them for spans above 32, as those have
// more masks to check, and the lengths of kFwRcBlockEdgeLengths.
inline std::vector<std::string> fw_rc_unchecked_spaced_sequences(bool wide)
{
    auto const& all = packed_test_sequences();
    std::vector<std::string> out;
    for (std::size_t i = 0; i < all.size(); ++i) {
        if (!wide || i % 3 == 0 || all[i].size() > 100) {
            out.push_back(all[i]);
        }
    }
    fisk::Splitmix64 rng(14105);
    add_fw_rc_block_edge_sequences(out, rng, 0.0);
    return out;
}

// The sequences of the checked checks: the random ones of the forward tests with invalid characters
// at three densities, see packed_checked_test_sequences(), every second or, for spans above 32,
// every fourth one, the lengths of kFwRcBlockEdgeLengths, plus runs of N at the start, at the end,
// and across the edges of the blocks of 32 positions, and of lengths around the span.
inline std::vector<std::string> fw_rc_checked_spaced_sequences(bool wide)
{
    auto const& all = packed_checked_test_sequences();
    std::vector<std::string> out;
    for (std::size_t i = 0; i < all.size(); i += wide ? 4 : 2) {
        out.push_back(all[i]);
    }
    fisk::Splitmix64 rng(14103);
    for (std::size_t const run : std::initializer_list<std::size_t>{1, 3, 17, 40}) {
        out.push_back(std::string(run, 'N') + random_sequence(rng, 150));
        out.push_back(random_sequence(rng, 150) + std::string(run, 'n'));
        for (std::size_t const at : std::initializer_list<std::size_t>{30, 31, 32, 63, 64}) {
            out.push_back(
                random_sequence(rng, at) + std::string(run, 'N') + random_sequence(rng, 130)
            );
        }
    }
    add_fw_rc_block_edge_sequences(out, rng, 0.02);
    return out;
}

// The sequences of the checks of the invalid characters with the masks of `span_k`, see
// check_spaced_fw_rc_n_stress(): a random sequence of `span_k + 70` nucleotides with one N at each
// of its positions, so that every window has one at each of its positions, with an invalid
// character other than N at some; runs of N of every length up to the span at offsets around the
// blocks of 32 positions; and Ns at the ends of the blocks and of the pieces of 28 positions of
// the windows, from the start and from the end of the span.
inline std::vector<std::string> fw_rc_n_stress_sequences(std::size_t span_k)
{
    fisk::Splitmix64 rng(14104 + span_k);
    std::vector<std::string> out;
    std::string const original = random_sequence(rng, span_k + 70);
    for (std::size_t at = 0; at < original.size(); ++at) {
        std::string seq = original;
        seq[at] = at % 7 == 3 ? '.' : 'N';
        out.push_back(std::move(seq));
    }
    for (std::size_t run = 2; run <= span_k; run += run < 6 ? 1 : 1 + span_k / 8) {
        for (std::size_t const at : std::initializer_list<std::size_t>{0, 5, 31, 32, 33}) {
            out.push_back(
                random_sequence(rng, at) + std::string(run, 'N') + random_sequence(rng, span_k + 40)
            );
        }
    }
    std::string edges = random_sequence(rng, 2 * span_k + 96);
    for (std::size_t const at : std::initializer_list<std::size_t>{31, 32, 63, 64, 95}) {
        edges[at] = 'N';
    }
    out.push_back(edges);
    for (std::size_t const offset : std::initializer_list<std::size_t>{27, 28, 55, 56, 83, 84}) {
        if (offset < span_k) {
            std::string seq = random_sequence(rng, 2 * span_k + 40);
            seq[40 + offset] = 'N';
            seq[40 + span_k - 1 - offset] = 'N';
            out.push_back(std::move(seq));
        }
    }
    return out;
}

// -------------------------------------------------------------------------------------------------
//     Collect
// -------------------------------------------------------------------------------------------------

// Runs `extract`, called as `extract(callback)`, once with each callback form of single spaced
// k-mers of both strands, see fisk::SpacedKmerFwRcCallback and
// SpacedKmerFwRcStrandValidityCallback: with `mask_idx`, and for a single mask, also with only
// `pos` and without either. Returns the calls of each run; the run without positions takes them
// from the first run, so that it checks the values and their order. Checked, the forms take the
// StrandValidity, whose accessors have to agree with its bits.
template <fisk::Encoding E, fisk::Layout L, bool Checked, bool SingleMask, typename Extract>
inline std::vector<std::vector<SpacedFwRcEvent>> collect_spaced_fw_rc_forms(Extract&& extract)
{
    using V = fisk::SpacedKmer<E, L>;
    using SV = fisk::StrandValidity;
    std::vector<std::vector<SpacedFwRcEvent>> runs(1);
    auto const strands_of = [](SV sv) {
        EXPECT_EQ(sv.fw_strand_valid(), (sv.bits & 1u) != 0);
        EXPECT_EQ(sv.rc_strand_valid(), (sv.bits & 2u) != 0);
        EXPECT_EQ(sv.both_strands_valid(), sv.bits == kBothStrands);
        EXPECT_TRUE(sv.bits != 0 && sv.bits <= kBothStrands);
        return sv.bits;
    };
    auto const push = [&](
        std::size_t run, std::size_t pos, std::size_t mask_idx, V fw, V rc, std::uint8_t strands
    ) {
        runs[run].push_back({pos, mask_idx, fisk::kmer_value(fw), fisk::kmer_value(rc), strands});
    };
    if constexpr (Checked) {
        extract([&](std::size_t pos, std::size_t mask_idx, V const& fw, V const& rc, SV sv) {
            push(0, pos, mask_idx, fw, rc, strands_of(sv));
        });
    } else {
        extract([&](std::size_t pos, std::size_t mask_idx, V const& fw, V const& rc) {
            push(0, pos, mask_idx, fw, rc, kBothStrands);
        });
    }
    if constexpr (SingleMask) {
        runs.resize(3);
        if constexpr (Checked) {
            extract([&](std::size_t pos, V const& fw, V const& rc, SV sv) {
                push(1, pos, 0, fw, rc, strands_of(sv));
            });
            extract([&](V const& fw, V const& rc, SV sv) {
                push(2, 0, 0, fw, rc, strands_of(sv));
            });
        } else {
            extract([&](std::size_t pos, V const& fw, V const& rc) {
                push(1, pos, 0, fw, rc, kBothStrands);
            });
            extract([&](V const& fw, V const& rc) { push(2, 0, 0, fw, rc, kBothStrands); });
        }
        for (std::size_t i = 0; i < std::min(runs[0].size(), runs[2].size()); ++i) {
            runs[2][i].pos = runs[0][i].pos;
        }
    }
    return runs;
}

// The calls of a run of a vector callback of the spaced k-mers of both strands, as the calls of
// their lanes, see SpacedFwRcVectorCollector, for `mask_count` masks and `positions` windows.
// With `check_shape`, the vectors of each mask follow each other without gaps, as for chunk sizes
// that are multiples of 32.
struct SpacedFwRcVectorRun
{
    std::vector<SpacedFwRcEvent> events;
    std::vector<std::size_t> next_pos;
    std::size_t expected_mask = 0;
    std::size_t positions = 0;
    bool check_shape = true;
};

// The vector callback of the spaced k-mers of both strands of the arch `Simd`, with `mask_idx`, for
// unchecked or checked input, `Checked`, which appends the lanes to `run`. Checks the shape of the
// vectors on the way: the masks in order per vector of positions, with `check_shape` consecutive
// positions per mask, unchecked a count of 1 to all lanes, and checked, no lanes set above the
// lanes of the arch or at positions past the last window. Checked, a lane is a call if it is set
// in `fw_lanes` or `rc_lanes`, with these as its strands, which are hence checked exactly. A named
// type, as SpacedFwRcCollector (chunked_fw_rc_common.hpp).
template <typename Simd, fisk::Encoding E, fisk::Layout L, bool Checked>
struct SpacedFwRcVectorCollector
{
    using V = fisk::SpacedKmerVector<E, L, Simd>;
    using Lanes = fisk::SimdVectorValidLanes<Simd>;
    SpacedFwRcVectorRun* run;

    void operator()(std::size_t pos, std::size_t mask_idx, V fw, V rc, std::size_t count) const
        requires (!Checked)
    {
        EXPECT_TRUE(count >= 1 && count <= Simd::lanes);
        std::uint64_t const bits = (std::uint64_t{1} << std::min(count, Simd::lanes)) - 1u;
        on_vector(pos, mask_idx, fw, rc, bits, bits, count);
    }

    void operator()(
        std::size_t pos, std::size_t mask_idx, V fw, V rc, Lanes fw_lanes, Lanes rc_lanes
    ) const requires Checked {
        on_vector(pos, mask_idx, fw, rc, fw_lanes.bits, rc_lanes.bits, Simd::lanes);
    }

    // Checks the end of the run: the last vector is one of the last mask, and with `check_shape`,
    // the vectors of each mask end after the last window, unchecked right after it, and checked
    // not before the end of its vector.
    void check_end() const
    {
        EXPECT_EQ(run->expected_mask, std::size_t{0});
        for (std::size_t const end : run->next_pos) {
            if (!run->check_shape) {
                continue;
            }
            if (Checked) {
                EXPECT_TRUE(
                    end >= (run->positions + Simd::lanes - 1) / Simd::lanes * Simd::lanes
                );
            } else {
                EXPECT_EQ(end, run->positions);
            }
        }
    }

    // Not inlined into each step of the unrolled loops, as that multiplies the compile time.
    FISK_NOINLINE void on_vector(
        std::size_t pos, std::size_t mask_idx, V fw, V rc, std::uint64_t fw_bits,
        std::uint64_t rc_bits, std::size_t advance
    ) const {
        constexpr std::size_t lanes = Simd::lanes;
        std::size_t const mask_count = run->next_pos.size();
        EXPECT_EQ(mask_idx, run->expected_mask);
        run->expected_mask = (run->expected_mask + 1) % mask_count;
        if (mask_idx >= mask_count) {
            return;
        }
        if (run->check_shape) {
            EXPECT_EQ(pos, run->next_pos[mask_idx]);
        }
        run->next_pos[mask_idx] = pos + advance;
        EXPECT_EQ(fw_bits >> lanes, std::uint64_t{0});
        EXPECT_EQ(rc_bits >> lanes, std::uint64_t{0});
        alignas(64) std::uint64_t fw_buf[lanes];
        alignas(64) std::uint64_t rc_buf[lanes];
        Simd::store_aligned(fw.value, fw_buf);
        Simd::store_aligned(rc.value, rc_buf);
        for (std::size_t j = 0; j < lanes; ++j) {
            auto const strands = static_cast<std::uint8_t>(
                ((fw_bits >> j) & 1u) | (((rc_bits >> j) & 1u) << 1)
            );
            if (strands != 0) {
                EXPECT_TRUE(pos + j < run->positions);
                run->events.push_back({pos + j, mask_idx, fw_buf[j], rc_buf[j], strands});
            }
        }
    }
};

// Runs `extract`, called as `extract(callback)` with a SpacedFwRcVectorCollector for `mask_count`
// masks and `positions` windows, and returns the calls of its lanes, sorted by position and mask,
// after the checks of the shape of the vectors. With `Shorthand`, the callback is the single-mask
// form without `mask_idx`.
template <
    typename Simd, fisk::Encoding E, fisk::Layout L, bool Checked, bool Shorthand = false,
    typename Extract
>
inline std::vector<SpacedFwRcEvent> collect_spaced_fw_rc_vector_events(
    std::size_t mask_count, std::size_t positions, Extract&& extract
) {
    using V = fisk::SpacedKmerVector<E, L, Simd>;
    using Lanes = fisk::SimdVectorValidLanes<Simd>;
    SpacedFwRcVectorRun vectors;
    vectors.next_pos.assign(mask_count, 0);
    vectors.positions = positions;
    SpacedFwRcVectorCollector<Simd, E, L, Checked> const collector{&vectors};
    if constexpr (!Shorthand) {
        extract(collector);
    } else if constexpr (Checked) {
        extract([&](std::size_t pos, V fw, V rc, Lanes fw_lanes, Lanes rc_lanes) {
            collector(pos, 0, fw, rc, fw_lanes, rc_lanes);
        });
    } else {
        extract([&](std::size_t pos, V fw, V rc, std::size_t count) {
            collector(pos, 0, fw, rc, count);
        });
    }
    collector.check_end();
    sort_spaced_events_by_position(vectors.events);
    return vectors.events;
}

// -------------------------------------------------------------------------------------------------
//     Runs
// -------------------------------------------------------------------------------------------------

// The SpacedKmerRcValidity of each mask, as the fw_rc loops take them from checked input.
template <typename Mask, std::size_t N>
inline auto make_fw_rc_rc_validity(std::span<Mask const, N> masks)
{
    std::array<fisk::SpacedKmerRcValidity<Mask::max_span>, N> out;
    for (std::size_t m = 0; m < N; ++m) {
        out[m] = fisk::make_spaced_kmer_rc_validity(masks[m]);
    }
    return out;
}

// Runs the scalar loop of both strands on `view` with `masks`, a std::span of fixed size, or with
// the single mask itself with `SingleMask`, and checked with their rc validity.
template <
    std::size_t MaxCompiledPieces, bool SingleMask, typename Seq, typename Mask, std::size_t N,
    typename BitExtract, typename Callback
>
inline void run_spaced_fw_rc_scalar(
    Seq const& view, std::span<Mask const, N> masks, BitExtract const& bit_ext,
    Callback const& callback
) {
    static_assert(!SingleMask || N == 1);
    auto const rc_validity = make_fw_rc_rc_validity(masks);
    using RcValidity = fisk::SpacedKmerRcValidity<Mask::max_span>;
    auto const rc_span = std::span<RcValidity const, N>(rc_validity);
    std::size_t const span_k = masks[0].span_k;
    auto cb = callback;
    auto ext = bit_ext;
    auto const run = [&](auto const& mask_or_masks) {
        if constexpr (fisk::PackedSequenceWithValidityType<Seq>) {
            fisk::detail::for_each_spaced_kmer_packed_bytewise_scalar<
                MaxCompiledPieces, SingleMask
            >(view, span_k, mask_or_masks, ext, cb, rc_span);
        } else {
            fisk::detail::for_each_spaced_kmer_packed_bytewise_scalar<
                MaxCompiledPieces, SingleMask
            >(view, span_k, mask_or_masks, ext, cb);
        }
    };
    if constexpr (SingleMask) {
        run(masks[0]);
    } else {
        run(masks);
    }
}

// The same for the SIMD loop with the kernels `kernels`.
template <
    std::size_t MaxCompiledPieces, typename Seq, typename Kernel, std::size_t N, typename Callback
>
inline void run_spaced_fw_rc_simd(
    Seq const& view, std::span<Kernel const, N> kernels, Callback const& callback
) {
    auto const rc_validity = make_fw_rc_rc_validity(kernels);
    auto const rc_span = std::span<fisk::SpacedKmerRcValidity<Kernel::max_span> const, N>(
        rc_validity
    );
    std::size_t const span_k = kernels[0].span_k;
    auto cb = callback;
    if constexpr (fisk::PackedSequenceWithValidityType<Seq>) {
        fisk::detail::for_each_spaced_kmer_packed_bytewise_simd<MaxCompiledPieces>(
            view, span_k, kernels, cb, rc_span
        );
    } else {
        fisk::detail::for_each_spaced_kmer_packed_bytewise_simd<MaxCompiledPieces>(
            view, span_k, kernels, cb
        );
    }
}

// The runs of the scalar loop of both strands on `view` with the masks `mask_strings`, made with
// `MaxSpan`, in the form that `convert(masks)` gives the std::vector of BitExtractMask `masks`, and
// with `bit_ext`: through a std::span of fixed size of 1 to 4 masks, see dispatch_static_span(),
// with `mask_idx`, and for a single mask also through the mask itself, in all callback forms, see
// collect_spaced_fw_rc_forms(). Without `SingleMaskForms`, only through the std::span.
template <
    std::size_t MaxSpan, std::size_t MaxCompiledPieces = fisk::kDefaultMaxCompiledPieces,
    bool SingleMaskForms = true, typename Seq, typename Convert, typename BitExtract
>
inline std::vector<std::vector<SpacedFwRcEvent>> collect_spaced_fw_rc_scalar(
    Seq const& view, std::vector<std::string> const& mask_strings, Convert const& convert,
    BitExtract const& bit_ext
) {
    constexpr fisk::Encoding E = Seq::encoding;
    constexpr fisk::Layout L = Seq::layout;
    constexpr bool Checked = fisk::PackedSequenceWithValidityType<Seq>;
    auto const masks = convert(fisk::make_spaced_kmer_masks<L, MaxSpan>(mask_strings));
    return fisk::dispatch_static_span<4>(masks, [&](auto mask_span) {
        constexpr std::size_t N = decltype(mask_span)::extent;
        auto runs = collect_spaced_fw_rc_forms<E, L, Checked, false>([&](auto const& callback) {
            run_spaced_fw_rc_scalar<MaxCompiledPieces, false>(view, mask_span, bit_ext, callback);
        });
        if constexpr (SingleMaskForms && N == 1) {
            auto const single = collect_spaced_fw_rc_forms<E, L, Checked, true>(
                [&](auto const& callback) {
                    run_spaced_fw_rc_scalar<MaxCompiledPieces, true>(
                        view, mask_span, bit_ext, callback
                    );
                }
            );
            runs.insert(runs.end(), single.begin(), single.end());
        }
        return runs;
    });
}

// The runs of the SIMD loop of both strands on `view` with the masks `mask_strings` as kernels of
// the type `Kernel`, made with `MaxSpan`: through a std::span of fixed size of 1 to 4 kernels, with
// `mask_idx`, and for a single kernel also in the form without it, see
// collect_spaced_fw_rc_vector_events().
template <
    typename Kernel, std::size_t MaxSpan,
    std::size_t MaxCompiledPieces = fisk::kDefaultMaxCompiledPieces, typename Seq
>
inline std::vector<std::vector<SpacedFwRcEvent>> collect_spaced_fw_rc_simd(
    Seq const& view, std::vector<std::string> const& mask_strings
) {
    using Simd = typename Kernel::simd_arch;
    constexpr fisk::Encoding E = Seq::encoding;
    constexpr fisk::Layout L = Seq::layout;
    constexpr bool Checked = fisk::PackedSequenceWithValidityType<Seq>;
    auto const kernels = fisk::make_spaced_kmer_kernels<Kernel>(
        fisk::make_spaced_kmer_masks<L, MaxSpan>(mask_strings)
    );
    std::size_t const span_k = mask_strings.front().size();
    std::size_t const positions = view.length() < span_k ? 0 : view.length() - span_k + 1;
    return fisk::dispatch_static_span<4>(kernels, [&](auto kernel_span) {
        constexpr std::size_t N = decltype(kernel_span)::extent;
        std::vector<std::vector<SpacedFwRcEvent>> runs;
        runs.push_back(collect_spaced_fw_rc_vector_events<Simd, E, L, Checked>(
            N, positions, [&](auto const& callback) {
                run_spaced_fw_rc_simd<MaxCompiledPieces>(view, kernel_span, callback);
            }
        ));
        if constexpr (N == 1) {
            runs.push_back(collect_spaced_fw_rc_vector_events<Simd, E, L, Checked, true>(
                N, positions, [&](auto const& callback) {
                    run_spaced_fw_rc_simd<MaxCompiledPieces>(view, kernel_span, callback);
                }
            ));
        }
        return runs;
    });
}

// The calls of the forward scalar loop on `packed` with the masks `mask_strings`, made with
// `MaxSpan`, with the bit loop, unchecked or checked as `packed` is, for
// check_spaced_fw_rc_forward_unchanged(). The tests of the SIMD loops compare with this loop as
// well, which the tests of the forward loops check to agree with the SIMD loops.
template <std::size_t MaxSpan, typename Seq>
inline std::vector<SpacedEvent> forward_spaced_scalar(
    Seq const& packed, std::vector<std::string> const& mask_strings
) {
    auto const masks = fisk::make_spaced_kmer_masks<Seq::layout, MaxSpan>(mask_strings);
    std::vector<SpacedEvent> events;
    auto const callback = [&](std::size_t pos, std::size_t mask_idx, auto const& spaced_kmer) {
        events.push_back({pos, mask_idx, fisk::kmer_value(spaced_kmer)});
    };
    fisk::dispatch_static_span<4>(masks, [&](auto mask_span) {
        if constexpr (fisk::PackedSequenceWithValidityType<Seq>) {
            fisk::for_each_spaced_kmer_packed_checked_bytewise_scalar(
                packed, mask_span, fisk::bit_extract_bit_loop, callback
            );
        } else {
            fisk::for_each_spaced_kmer_packed_unchecked_bytewise_scalar(
                packed, mask_span, fisk::bit_extract_bit_loop, callback
            );
        }
    });
    return events;
}

// -------------------------------------------------------------------------------------------------
//     Checks
// -------------------------------------------------------------------------------------------------

// The checks take the loop under test as a callable `collect`, called as `collect(view,
// mask_strings)` with a sequence with its complement buffer, see with_fw_rc_view()
// (complement_views.hpp), which returns the calls of each of its runs, such as
// collect_spaced_fw_rc_scalar(). Each check stops at its first failure, see with_fw_rc_view().

// Checks `collect` with each set of masks of `mask_sets` on each sequence of `seqs` against the
// oracle, unchecked or checked. The complement buffer is a range of a longer sequence for every
// third sequence, and every second one has the codes set after its length, see with_fw_rc_view().
template <fisk::Encoding E, fisk::Layout L, bool Checked, typename Collect>
inline void check_spaced_fw_rc_oracle(
    Collect const& collect, std::vector<std::vector<std::string>> const& mask_sets,
    std::vector<std::string> const& seqs
) {
    for (auto const& mask_strings : mask_sets) {
        for (std::size_t i = 0; i < seqs.size(); ++i) {
            auto const expected = oracle_spaced_fw_rc_events<E, L>(seqs[i], mask_strings, Checked);
            with_fw_rc_view<E, L, Checked>(
                seqs[i], 32 * (i % 3) + 4 * (i % 2), i % 2 == 1, [&](auto const& view, auto&) {
                    for (auto const& run : collect(view, mask_strings)) {
                        check_spaced_fw_rc_events(run, expected);
                    }
                }
            );
        }
    }
}

// Checks `collect` from checked input with the invalid characters of fw_rc_n_stress_sequences(),
// against the oracle, for each mask of `masks` alone, together with its mirror image, so that the
// rc strand of one is the forward strand of the other, and with two random masks. For the masks
// that are not their own mirror image, some windows have to be valid on the forward strand only,
// and some on the rc strand only.
template <fisk::Encoding E, fisk::Layout L, typename Collect>
inline void check_spaced_fw_rc_n_stress(
    Collect const& collect, std::vector<std::string> const& masks
)
{
    fisk::Splitmix64 rng(14105);
    for (auto const& mask : masks) {
        std::string const mirror(mask.rbegin(), mask.rend());
        std::size_t const span_k = mask.size();
        std::vector<std::vector<std::string>> const mask_sets = {
            {mask}, {mask, mirror},
            {random_fw_rc_mask(rng, span_k, 8), mask, mirror, random_fw_rc_mask(rng, span_k, 8)}
        };
        std::size_t fw_only = 0;
        std::size_t rc_only = 0;
        for (auto const& mask_strings : mask_sets) {
            for (auto const& seq : fw_rc_n_stress_sequences(span_k)) {
                auto const expected = oracle_spaced_fw_rc_events<E, L>(seq, mask_strings, true);
                for (auto const& e : expected) {
                    fw_only += e.strands == fisk::StrandValidity::kFwStrandValid;
                    rc_only += e.strands == fisk::StrandValidity::kRcStrandValid;
                }
                with_fw_rc_view<E, L, true>(seq, 0, false, [&](auto const& view, auto&) {
                    for (auto const& run : collect(view, mask_strings)) {
                        check_spaced_fw_rc_events(run, expected);
                    }
                });
            }
        }
        if (mask != mirror) {
            EXPECT_TRUE(fw_only > 0);
            EXPECT_TRUE(rc_only > 0);
        }
    }
}

// The calls `events` of a sequence of length `n` as its reverse complement has them, for masks of
// the span `span_k`: at the mirrored positions `n - span_k - pos`, with the values of the two
// strands and their validity swapped, sorted by position and mask.
inline std::vector<SpacedFwRcEvent> mirror_spaced_fw_rc_events(
    std::vector<SpacedFwRcEvent> const& events, std::size_t n, std::size_t span_k
) {
    std::vector<SpacedFwRcEvent> mirrored;
    for (auto const& e : events) {
        auto const strands = static_cast<std::uint8_t>(
            ((e.strands & 1u) << 1) | ((e.strands >> 1) & 1u)
        );
        mirrored.push_back({n - span_k - e.pos, e.mask_idx, e.rc_value, e.fw_value, strands});
    }
    sort_spaced_events_by_position(mirrored);
    return mirrored;
}

// Checks the symmetry of the strands, which holds for every mask, with invalid characters as well:
// the reverse complement `rc_seq` of a sequence `seq` of length `n`, with invalid characters as N,
// has the calls of `seq` at the mirrored positions `n - span_k - pos`, with the values of the two
// strands and their validity swapped. Both from the first run of `collect`, which has the
// positions.
template <fisk::Encoding E, fisk::Layout L, bool Checked, typename Collect>
inline void check_spaced_fw_rc_symmetry(
    Collect const& collect, std::vector<std::vector<std::string>> const& mask_sets,
    std::vector<std::string> const& seqs
) {
    for (auto const& mask_strings : mask_sets) {
        std::size_t const span_k = mask_strings.front().size();
        for (auto const& seq : seqs) {
            if (seq.size() < span_k) {
                continue;
            }
            std::string const rc_seq = oracle_reverse_complement_string(oracle_upper_string(seq));
            std::vector<SpacedFwRcEvent> a;
            std::vector<SpacedFwRcEvent> b;
            with_fw_rc_view<E, L, Checked>(seq, 0, false, [&](auto const& view, auto&) {
                a = collect(view, mask_strings).front();
            });
            with_fw_rc_view<E, L, Checked>(rc_seq, 0, false, [&](auto const& view, auto&) {
                b = collect(view, mask_strings).front();
            });
            check_spaced_fw_rc_events(b, mirror_spaced_fw_rc_events(a, seq.size(), span_k));
        }
    }
}

// Checks that the forward spaced k-mers of `collect`, and their validity, are those of the forward
// loops on the same sequence, which `forward(packed, mask_strings)` returns as SpacedEvent, from
// the first run of `collect`, which has the positions.
template <fisk::Encoding E, fisk::Layout L, bool Checked, typename Collect, typename Forward>
inline void check_spaced_fw_rc_forward_unchanged(
    Collect const& collect, Forward const& forward,
    std::vector<std::vector<std::string>> const& mask_sets, std::vector<std::string> const& seqs
) {
    for (auto const& mask_strings : mask_sets) {
        for (auto const& seq : seqs) {
            with_fw_rc_view<E, L, Checked>(seq, 0, false, [&](auto const& view, auto& packed) {
                check_spaced_events(
                    forward_spaced_events(collect(view, mask_strings).front()),
                    forward(packed, mask_strings)
                );
            });
        }
    }
}

// Checks `collect` with the sequences as ranges of a longer sequence, see with_fw_rc_range_view()
// (complement_views.hpp), at starts across bytes, words, and vectors, at the end of that
// sequence and before a suffix of valid nucleotides, with two random masks of each of the spans
// `spans`, with at most 24 kept positions above 32, and the codes after the length of the
// complement buffer set. Checked, the starts are multiples of 8, and before the suffix, the span
// is the one whose windows start in whole blocks of 32, as for the chunks, see
// check_fw_rc_ranges() (kmer_extract/common.hpp).
template <fisk::Encoding E, fisk::Layout L, bool Checked, typename Collect>
inline void check_spaced_fw_rc_ranges(
    Collect const& collect, std::vector<std::string> const& seqs,
    std::vector<std::size_t> const& spans
) {
    fisk::Splitmix64 rng(14106);
    std::string const suffixes[] = {"", random_sequence(rng, 40)};
    for (auto const& seq : seqs) {
        for (std::size_t const start : std::initializer_list<std::size_t>{0, 4, 8, 36, 64, 132}) {
            if (Checked && start % 8 != 0) {
                continue;
            }
            for (auto const& suffix : suffixes) {
                // Built rather than assigned to, on which GCC 12 warns about the bounds of the
                // initializer list.
                std::vector<std::size_t> const range_spans = Checked && !suffix.empty()
                    ? std::vector<std::size_t>{seq.size() % 32 + 1}
                    : spans;
                for (std::size_t const span_k : range_spans) {
                    std::size_t const weight = span_k > 32 ? 24 : 0;
                    std::vector<std::string> const mask_strings = {
                        random_fw_rc_mask(rng, span_k, weight),
                        random_fw_rc_mask(rng, span_k, weight)
                    };
                    auto const expected = oracle_spaced_fw_rc_events<E, L>(
                        seq, mask_strings, Checked
                    );
                    with_fw_rc_range_view<E, L, Checked>(seq, start, suffix, [&](auto const& view) {
                        for (auto const& run : collect(view, mask_strings)) {
                            check_spaced_fw_rc_events(run, expected);
                        }
                    });
                }
            }
        }
    }
}

// Checks `collect` against the oracle at the last step of the scalar loop of both strands, whose
// steps cover 8 bytes when a word of Layout kMSB rolls over their bytes, such as for kLSB that of
// the rc tail, see packed_bytewise_scalar.hpp: with a mask of span 31, of one piece, and of span
// 57, of two pieces, alone and in a set of three, on sequences of 1 to 64 windows, so that the
// last step ends at each of its 32 positions, after no whole step or after one, checked with
// invalid characters. The codes after the length of the sequence and of its complement buffer are
// set, see with_fw_rc_view(), so that the words of the last step hold codes that are not zero past
// the last window.
template <fisk::Encoding E, fisk::Layout L, bool Checked, typename Collect>
inline void check_spaced_fw_rc_step_ends(Collect const& collect)
{
    fisk::Splitmix64 rng(14108);
    for (std::size_t const span_k : std::initializer_list<std::size_t>{31, 57}) {
        std::size_t const weight = span_k > 32 ? 24 : 0;
        std::vector<std::vector<std::string>> const mask_sets = {
            {random_fw_rc_mask(rng, span_k, weight)},
            {
                random_fw_rc_mask(rng, span_k, weight), random_fw_rc_mask(rng, span_k, weight),
                random_fw_rc_mask(rng, span_k, weight)
            }
        };
        for (std::size_t windows = 1; windows <= 64; ++windows) {
            std::string seq = random_sequence(rng, span_k - 1 + windows);
            if constexpr (Checked) {
                inject_invalid(seq, rng, 0.02, kHandPickedInvalid);
            }
            for (auto const& mask_strings : mask_sets) {
                auto const expected = oracle_spaced_fw_rc_events<E, L>(seq, mask_strings, Checked);
                with_fw_rc_view<E, L, Checked>(seq, 0, true, [&](auto const& view, auto&) {
                    for (auto const& run : collect(view, mask_strings)) {
                        check_spaced_fw_rc_events(run, expected);
                    }
                });
            }
        }
    }
}

// Checks the loops with the sets of 5 and 6 masks of fw_rc_many_mask_sets() against the oracle,
// unchecked or checked, under the conventions of `E` and `L`, through a std::span of fixed size
// with `mask_idx`: the SIMD loop with the kernel `Kernel`, or the scalar loop with the bit loop for
// `Kernel` void. The other checks hand on at most 4 masks, see collect_spaced_fw_rc_scalar().
template <fisk::Encoding E, fisk::Layout L, bool Checked, typename Kernel = void>
inline void check_spaced_fw_rc_many_masks()
{
    auto const seqs = Checked
        ? fw_rc_checked_spaced_sequences(false)
        : fw_rc_unchecked_spaced_sequences(false);
    auto const with_span = [](auto const& range, auto const& f) {
        using T = typename std::remove_cvref_t<decltype(range)>::value_type;
        if (range.size() == 5) {
            f(std::span<T const, 5>(range.data(), 5));
        } else if (range.size() == 6) {
            f(std::span<T const, 6>(range.data(), 6));
        } else {
            EXPECT_TRUE(false);
        }
    };
    for (auto const& mask_strings : fw_rc_many_mask_sets()) {
        auto const masks = fisk::make_spaced_kmer_masks<L, kNarrowMaxSpan>(mask_strings);
        std::size_t const span_k = mask_strings.front().size();
        for (std::size_t i = 0; i < seqs.size(); ++i) {
            auto const expected = oracle_spaced_fw_rc_events<E, L>(seqs[i], mask_strings, Checked);
            with_fw_rc_view<E, L, Checked>(
                seqs[i], 32 * (i % 3) + 4 * (i % 2), i % 2 == 1, [&](auto const& view, auto&) {
                    if constexpr (std::is_void_v<Kernel>) {
                        with_span(masks, [&](auto mask_span) {
                            check_spaced_fw_rc_events(
                                collect_spaced_fw_rc_forms<E, L, Checked, false>(
                                    [&](auto const& callback) {
                                        run_spaced_fw_rc_scalar<
                                            fisk::kDefaultMaxCompiledPieces, false
                                        >(view, mask_span, fisk::bit_extract_bit_loop, callback);
                                    }
                                ).front(),
                                expected
                            );
                        });
                    } else {
                        using Simd = typename Kernel::simd_arch;
                        auto const kernels = fisk::make_spaced_kmer_kernels<Kernel>(masks);
                        std::size_t const positions = seqs[i].size() < span_k
                            ? 0 : seqs[i].size() - span_k + 1;
                        with_span(kernels, [&](auto kernel_span) {
                            constexpr std::size_t N = decltype(kernel_span)::extent;
                            check_spaced_fw_rc_events(
                                collect_spaced_fw_rc_vector_events<Simd, E, L, Checked>(
                                    N, positions, [&](auto const& callback) {
                                        run_spaced_fw_rc_simd<fisk::kDefaultMaxCompiledPieces>(
                                            view, kernel_span, callback
                                        );
                                    }
                                ),
                                expected
                            );
                        });
                    }
                }
            );
        }
    }
}
