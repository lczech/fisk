#pragma once

// Shared ground truth, and the checks built on it, for the whole test suite.
//
// The oracle is built from characters with plain per-character rules, deliberately independent of
// every encoder, packer and extractor under test, so that a mistake in the bit tricks cannot
// cancel itself out against the reference. It only uses the library's convention tags (Encoding,
// Layout), its data types (Kmer, PackedSequence), and the kInvalidNucleotide constant, all of
// which are part of the contracts being tested, not of their implementations.

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <vector>

#include "fisk/core/char_encoder.hpp"
#include "fisk/core/kmer.hpp"
#include "fisk/core/types.hpp"
#include "fisk/sequence_pack/pack_sequence.hpp"
#include "corpus.hpp"
#include "testing.hpp"

// =================================================================================================
//     Characters
// =================================================================================================

// Two-bit code of `c` under E, case-insensitive, or kInvalidNucleotide for anything that is not a
// nucleotide, matching the contract of the library's validating char encoders. Ends in a
// static_assert for the same reason the encoders themselves do: a third Encoding must break the
// oracle loudly rather than be silently treated as one of the existing two.
template <fisk::Encoding E>
inline std::uint8_t oracle_code(char c)
{
    if constexpr (E == fisk::Encoding::kACGT) {
        switch (c) {
            case 'A': case 'a': return 0;
            case 'C': case 'c': return 1;
            case 'G': case 'g': return 2;
            case 'T': case 't': return 3;
            default:            return fisk::kInvalidNucleotide;
        }
    } else if constexpr (E == fisk::Encoding::kACTG) {
        switch (c) {
            case 'A': case 'a': return 0;
            case 'C': case 'c': return 1;
            case 'T': case 't': return 2;
            case 'G': case 'g': return 3;
            default:            return fisk::kInvalidNucleotide;
        }
    } else {
        static_assert(fisk::detail::dependent_false_v<E>, "Unhandled Encoding in the test oracle");
        return fisk::kInvalidNucleotide;
    }
}

// =================================================================================================
//     Nucleotide String Operations
// =================================================================================================

// Character-level nucleotide operations used to derive expected decoded strings without invoking
// the k-mer operations being tested. Their callers pass upper-case nucleotides.
inline char oracle_complement_char(char c)
{
    switch (c) {
        case 'A': return 'T';
        case 'C': return 'G';
        case 'G': return 'C';
        case 'T': return 'A';
    }
    return 'N';
}

inline std::string oracle_complement_string(std::string seq)
{
    for (char& c : seq) {
        c = oracle_complement_char(c);
    }
    return seq;
}

inline std::string oracle_reverse_string(std::string seq)
{
    std::reverse(seq.begin(), seq.end());
    return seq;
}

inline std::string oracle_reverse_complement_string(std::string const& seq)
{
    return oracle_reverse_string(oracle_complement_string(seq));
}

// `seq` in upper case, as the functions above take it.
inline std::string oracle_upper_string(std::string seq)
{
    for (char& c : seq) {
        c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    }
    return seq;
}

// =================================================================================================
//     Encoded Windows
// =================================================================================================

// Encode a whole window into a single raw word, nucleotide by nucleotide, honoring both
// conventions: nucleotide `i` goes into two-bit slot `i` under kLSB and slot `size - 1 - i` under
// kMSB. Nullopt if any character in it is not a nucleotide. The window must be at most 32
// characters.
template <fisk::Encoding E, fisk::Layout L>
inline std::optional<std::uint64_t> oracle_encode(std::string_view window)
{
    std::uint64_t word = 0;
    for (std::size_t i = 0; i < window.size(); ++i) {
        std::uint8_t const code = oracle_code<E>(window[i]);
        if (code >= fisk::kInvalidNucleotide) {
            return std::nullopt;
        }
        std::size_t slot = 0;
        if constexpr (L == fisk::Layout::kMSB) {
            slot = window.size() - 1 - i;
        } else if constexpr (L == fisk::Layout::kLSB) {
            slot = i;
        } else {
            static_assert(
                fisk::detail::dependent_false_v<L>, "Unhandled Layout in the test oracle"
            );
        }
        word |= std::uint64_t{code} << (2 * slot);
    }
    return word;
}

// The k-mer of type K for a string of nucleotides, via the oracle rather than via any of the
// library's own encoders. Works for every type built from one raw word, such as Kmer or SpacedKmer.
template <typename K>
inline K oracle_kmer(std::string_view seq)
{
    return K{oracle_encode<K::encoding, K::layout>(seq).value()};
}

// =================================================================================================
//     Expected K-mers
// =================================================================================================

// One expected emission of a k-mer extractor: the window start position, and its value, or
// nullopt if the window overlaps a character that is not a nucleotide.
struct ExpectedKmer
{
    std::size_t pos;
    std::optional<std::uint64_t> value;
};

// Every window of length k in `seq`, in order, valid or not. This is what the extractors that
// assume valid input emit: one k-mer per window, whose value is only specified for windows that
// do not overlap an invalid character.
template <fisk::Encoding E, fisk::Layout L>
inline std::vector<ExpectedKmer> oracle_kmers_all_windows(std::string_view seq, std::size_t k)
{
    std::vector<ExpectedKmer> out;
    for (std::size_t pos = 0; pos + k <= seq.size(); ++pos) {
        out.push_back({pos, oracle_encode<E, L>(seq.substr(pos, k))});
    }
    return out;
}

// The windows of `windows` that consist of nucleotides only, those with a value, in order.
inline std::vector<ExpectedKmer> oracle_drop_invalid(std::vector<ExpectedKmer> windows)
{
    std::erase_if(windows, [](ExpectedKmer const& e) { return !e.value.has_value(); });
    return windows;
}

// Only the windows of length k in `seq` that consist of nucleotides only, in order. This is what
// the validating extractors emit: every window that overlaps an invalid character is skipped.
template <fisk::Encoding E, fisk::Layout L>
inline std::vector<ExpectedKmer> oracle_kmers_skipping_invalid(std::string_view seq, std::size_t k)
{
    return oracle_drop_invalid(oracle_kmers_all_windows<E, L>(seq, k));
}

// The reverse complement of every window of length k in `seq`, in order, valid or not: the window
// read backwards, with each nucleotide complemented, in upper case, character by character, and
// encoded as oracle_kmers_all_windows() does. The value is nullopt for the windows that overlap a
// character that is not a nucleotide, as there.
template <fisk::Encoding E, fisk::Layout L>
inline std::vector<ExpectedKmer> oracle_rc_kmers_all_windows(std::string_view seq, std::size_t k)
{
    std::vector<ExpectedKmer> out;
    for (std::size_t pos = 0; pos + k <= seq.size(); ++pos) {
        std::string rc;
        for (std::size_t i = pos + k; i > pos; --i) {
            unsigned char const c = static_cast<unsigned char>(seq[i - 1]);
            rc += oracle_complement_char(static_cast<char>(std::toupper(c)));
        }
        out.push_back({pos, oracle_encode<E, L>(rc)});
    }
    return out;
}

// Only the windows of oracle_rc_kmers_all_windows() that consist of nucleotides only, in order.
template <fisk::Encoding E, fisk::Layout L>
inline std::vector<ExpectedKmer> oracle_rc_kmers_skipping_invalid(
    std::string_view seq, std::size_t k
) {
    return oracle_drop_invalid(oracle_rc_kmers_all_windows<E, L>(seq, k));
}

// The k-mers that an extractor of checked input emits, oracle_kmers_skipping_invalid(), with
// `Checked`, and those of unchecked input, oracle_kmers_all_windows(), otherwise.
template <fisk::Encoding E, fisk::Layout L, bool Checked>
inline std::vector<ExpectedKmer> oracle_kmers(std::string_view seq, std::size_t k)
{
    return Checked ? oracle_kmers_skipping_invalid<E, L>(seq, k)
        : oracle_kmers_all_windows<E, L>(seq, k);
}

// The same for the reverse complements.
template <fisk::Encoding E, fisk::Layout L, bool Checked>
inline std::vector<ExpectedKmer> oracle_rc_kmers(std::string_view seq, std::size_t k)
{
    return Checked ? oracle_rc_kmers_skipping_invalid<E, L>(seq, k)
        : oracle_rc_kmers_all_windows<E, L>(seq, k);
}

// The canonical k-mers of the windows of length k in `seq`, in order: the smaller of the values of
// the forward k-mer and its reverse complement of the oracle, see oracle_kmers_all_windows() and
// oracle_rc_kmers_all_windows(), and nullopt where either is. Checked, only the windows of
// nucleotides only.
template <fisk::Encoding E, fisk::Layout L, bool Checked>
inline std::vector<ExpectedKmer> oracle_canonical_kmers(std::string_view seq, std::size_t k)
{
    auto const fw = oracle_kmers_all_windows<E, L>(seq, k);
    auto const rc = oracle_rc_kmers_all_windows<E, L>(seq, k);
    std::vector<ExpectedKmer> out;
    for (std::size_t i = 0; i < fw.size(); ++i) {
        std::optional<std::uint64_t> value;
        if (fw[i].value && rc[i].value) {
            value = std::min(*fw[i].value, *rc[i].value);
        }
        if (!Checked || value) {
            out.push_back({fw[i].pos, value});
        }
    }
    return out;
}

// =================================================================================================
//     K-mer Checks
// =================================================================================================

// Checks one extractor call's output, in emission order, against `expected`: the values always,
// and the positions if given (they are not, for the callback form without `pos`). Windows the
// oracle has no value for are those overlapping an invalid character, fed to an extractor that
// assumes valid input; their value is unspecified, but must still be a valid k-mer of width k.
inline void check_emitted_kmers(
    std::vector<ExpectedKmer> const& expected, std::size_t k,
    std::vector<std::uint64_t> const& values, std::vector<std::size_t> const* positions
) {
    EXPECT_EQ(values.size(), expected.size());
    if (positions) {
        EXPECT_EQ(positions->size(), values.size());
    }

    std::size_t const n = std::min(values.size(), expected.size());
    for (std::size_t i = 0; i < n; ++i) {
        if (positions && i < positions->size()) {
            EXPECT_EQ((*positions)[i], expected[i].pos);
        }
        if (expected[i].value) {
            EXPECT_EQ(values[i], *expected[i].value);
        } else if (k < 32) {
            EXPECT_EQ(values[i] >> (2 * k), std::uint64_t{0});
        }
    }
}

// Runs `extract`, called as `extract(callback)`, once with a `callback(pos, kmer)` and once with a
// `callback(kmer)`, and checks both against `expected`. Both callback forms are accepted by every
// scalar extractor (see invoke_kmer_callback()), so both are checked for every one of them.
template <fisk::Encoding E, fisk::Layout L, typename Extract>
inline void check_kmer_callbacks(
    std::vector<ExpectedKmer> const& expected, std::size_t k, Extract&& extract
) {
    std::vector<std::size_t> positions;
    std::vector<std::uint64_t> values;
    extract([&](std::size_t pos, fisk::Kmer<E, L> kmer) {
        positions.push_back(pos);
        values.push_back(fisk::kmer_value(kmer));
    });
    check_emitted_kmers(expected, k, values, &positions);

    values.clear();
    extract([&](fisk::Kmer<E, L> kmer) { values.push_back(fisk::kmer_value(kmer)); });
    check_emitted_kmers(expected, k, values, nullptr);
}

// =================================================================================================
//     Expected Spaced K-mers
// =================================================================================================

// One expected emission of a spaced k-mer extractor: the start position of the full span, the
// index of the mask, and the selected nucleotides.
struct SpacedEvent
{
    std::size_t pos;
    std::size_t mask_idx;
    std::uint64_t value;
};

// Sorts the calls of a run, such as SpacedEvent, by position and mask, as the vector callbacks emit
// the lanes of the masks one vector after the other.
template <typename Event>
inline void sort_spaced_events_by_position(std::vector<Event>& events)
{
    std::sort(events.begin(), events.end(), [](auto const& lhs, auto const& rhs) {
        return std::tie(lhs.pos, lhs.mask_idx) < std::tie(rhs.pos, rhs.mask_idx);
    });
}

// Builds the public spaced-k-mer contract from characters, without any rolling word or bit-extract
// helper: each output event is (full-span start position, mask index, packed selected nucleotides),
// with the first selected nucleotide in the highest bits for MSB, and in the lowest bits for LSB.
// Spans in which a selected character is not a nucleotide are skipped.
template <fisk::Encoding E, fisk::Layout L>
inline std::vector<SpacedEvent> oracle_spaced_events(
    std::string const& seq, std::span<std::string const> masks
) {
    std::vector<SpacedEvent> out;
    if (masks.empty() || seq.size() < masks.front().size()) {
        return out;
    }

    std::size_t const span_k = masks.front().size();
    for (std::size_t pos = 0; pos + span_k <= seq.size(); ++pos) {
        for (std::size_t mask_idx = 0; mask_idx < masks.size(); ++mask_idx) {
            std::uint64_t value = 0;
            std::size_t kept = 0;
            bool valid = true;
            for (std::size_t i = 0; i < span_k; ++i) {
                if (masks[mask_idx][i] != '1') {
                    continue;
                }
                std::uint8_t const code = oracle_code<E>(seq[pos + i]);
                if (code >= fisk::kInvalidNucleotide) {
                    valid = false;
                    break;
                }
                if constexpr (L == fisk::Layout::kMSB) {
                    value = (value << 2) | code;
                } else {
                    value |= std::uint64_t{code} << (2 * kept);
                }
                ++kept;
            }
            if (valid) {
                out.push_back({pos, mask_idx, value});
            }
        }
    }
    return out;
}

// =================================================================================================
//     Spaced K-mer Checks
// =================================================================================================

// Checks one extractor call's output, in emission order, against `expected`.
inline void check_spaced_events(
    std::vector<SpacedEvent> const& got, std::vector<SpacedEvent> const& expected
) {
    EXPECT_EQ(got.size(), expected.size());
    std::size_t const n = std::min(got.size(), expected.size());
    for (std::size_t i = 0; i < n; ++i) {
        EXPECT_EQ(got[i].pos, expected[i].pos);
        EXPECT_EQ(got[i].mask_idx, expected[i].mask_idx);
        EXPECT_EQ(got[i].value, expected[i].value);
    }
}

// Runs `extract`, called as `extract(callback)`, once with a `callback(pos, mask_idx, value)`, and,
// if SingleMask, once more with each of the `callback(pos, value)` and `callback(value)`
// shorthands, which are only accepted for a single mask known at compile time (see
// invoke_spaced_kmer_callback()). Returns the events of each run, to be checked against the same
// expected events. The spaced k-mers have to be in `L`. The run without positions takes them from
// the first run, so that it checks the values and their order.
template <fisk::Layout L, bool SingleMask, typename Extract>
inline std::vector<std::vector<SpacedEvent>> collect_spaced_callback_forms(Extract&& extract)
{
    std::vector<std::vector<SpacedEvent>> runs(1);
    extract([&](std::size_t pos, std::size_t mask_idx, auto const& value) {
        static_assert(std::remove_cvref_t<decltype(value)>::layout == L);
        runs[0].push_back({pos, mask_idx, fisk::kmer_value(value)});
    });
    if constexpr (SingleMask) {
        runs.emplace_back();
        extract([&](std::size_t pos, auto const& value) {
            static_assert(std::remove_cvref_t<decltype(value)>::layout == L);
            runs[1].push_back({pos, 0, fisk::kmer_value(value)});
        });
        runs.emplace_back();
        extract([&](auto const& value) {
            static_assert(std::remove_cvref_t<decltype(value)>::layout == L);
            runs[2].push_back({0, 0, fisk::kmer_value(value)});
        });
        for (std::size_t i = 0; i < std::min(runs[0].size(), runs[2].size()); ++i) {
            runs[2][i].pos = runs[0][i].pos;
        }
    }
    return runs;
}

// =================================================================================================
//     Error Contract
// =================================================================================================

// Checks that `extract`, called as `extract(seq, k)`, rejects every invalid k with
// std::invalid_argument: 0, one past `max_k`, and a value large enough to overflow any `k - 1` or
// `2 * k` arithmetic done before the range check. Each on empty input too, so that an early return
// for sequences shorter than k cannot skip the check.
template <typename Extract>
inline void check_invalid_k_throws(std::size_t max_k, Extract&& extract)
{
    for (std::string const& seq : {std::string{}, std::string(129, 'T')}) {
        for (std::size_t const k : {
            std::size_t{0}, max_k + 1, std::numeric_limits<std::size_t>::max()
        }) {
            EXPECT_THROW(extract(seq, k), std::invalid_argument);
        }
    }
}

// =================================================================================================
//     Packed Sequences
// =================================================================================================

// Everything beyond the length is zero, see PackedSequence and PackedSequenceWithValidity in
// core/types.hpp: the bits of the last byte of the codes beyond the length, and for a length above
// 0, the `codes_padding` bytes after the codes, and the same for the validity bits, if any.
template <fisk::PackedSequenceType Seq>
inline void check_zero_beyond_length(Seq const& packed)
{
    std::size_t const length = packed.length();
    if (length == 0) {
        return;
    }

    auto const codes = packed.codes();
    ASSERT_EQ(codes.size(), (length + 3) / 4);
    std::size_t const used = length % 4;
    if (used != 0) {
        unsigned unused_bits = 0;
        if constexpr (Seq::layout == fisk::Layout::kMSB) {
            unused_bits = codes.back() & (0xFFu >> (2 * used));
        } else if constexpr (Seq::layout == fisk::Layout::kLSB) {
            unused_bits = static_cast<unsigned>(codes.back()) >> (2 * used);
        } else {
            static_assert(
                fisk::detail::dependent_false_v<Seq::layout>, "Unhandled Layout in the test oracle"
            );
        }
        EXPECT_EQ(unused_bits, 0u);
    }
    for (std::size_t i = 0; i < Seq::codes_padding; ++i) {
        EXPECT_EQ(codes.data()[codes.size() + i], 0u);
    }

    if constexpr (fisk::PackedSequenceWithValidityType<Seq>) {
        auto const validity = packed.validity();
        ASSERT_EQ(validity.size(), (length + 7) / 8);
        if (length % 8 != 0) {
            EXPECT_EQ(static_cast<unsigned>(validity.back()) >> (length % 8), 0u);
        }
        for (std::size_t i = 0; i < Seq::validity_padding; ++i) {
            EXPECT_EQ(validity.data()[validity.size() + i], 0u);
        }
    }
}

// Runs `check_one(seq, packed, k, expected)` for every sequence in `seqs`, plus a fixed set of
// edge cases, packed with `encoder`, and every k in [1, max_k], with `expected` the oracle's k-mers
// for that sequence and k. Shared by the scalar and SIMD packed extractor tests, so that both are
// held to the same inputs. Also checks the padding of every sequence it packs.
template <typename Encoder, typename CheckOne>
inline void sweep_packed_extractors(
    Encoder const& encoder, std::vector<std::string> const& seqs, std::size_t max_k,
    CheckOne&& check_one
) {
    constexpr auto E = Encoder::encoding;
    constexpr auto L = Encoder::layout;

    auto check_sequence = [&](std::string const& seq) {
        auto const packed = fisk::pack_sequence_unchecked(seq, encoder);
        check_zero_beyond_length(packed);
        for (std::size_t k = 1; k <= max_k; ++k) {
            check_one(seq, packed, k, oracle_kmers_all_windows<E, L>(seq, k));
        }
    };
    for (auto const& seq : seqs) {
        check_sequence(seq);
    }

    // All-zero/all-one windows and isolated nonzero nucleotides expose lost high bits, bad masks.
    check_sequence(std::string(129, 'A'));
    check_sequence(std::string(129, 'T'));
    for (std::size_t p = 0; p < 40; ++p) {
        std::string seq(40, 'A');
        seq[p] = 'T';
        check_sequence(seq);
    }
}
