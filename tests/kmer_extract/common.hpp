#pragma once

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "fisk/core/cast.hpp"
#include "fisk/util/random.hpp"
#include "fisk/core/kmer.hpp"
#include "fisk/core/kmer_callback.hpp"
#include "fisk/simd/simd.hpp"
#include "fisk/simd/scalar.hpp"
#include "fisk/core/types.hpp"
#include "fisk/kmer_extract/ascii_chunked.hpp"
#include "fisk/kmer_extract/packed_bytewise_scalar.hpp"
#include "fisk/sequence_pack/complement.hpp"
#include "fisk/sequence_pack/pack_sequence.hpp"
#include "fisk/sequence_pack/word_encoder.hpp"
#include "complement_views.hpp"
#include "corpus.hpp"
#include "oracle.hpp"

// =================================================================================================
//     Extraction from ASCII
// =================================================================================================

// The checks of the extraction from ASCII take the loop under test as a callable `extract`, called
// as `extract.template operator()<E, L>(seq, k, callback)` for the k-mers of the conventions E and
// L. A loop that takes an encoder runs with the lookup table encoder of E. The loops that take an
// encoder are also checked with other encoders, by a callable `extract_with`, called as
// `extract_with.template operator()<L>(seq, k, encoder, callback)`.

// -------------------------------------------------------------------------------------------------
//     Helpers
// -------------------------------------------------------------------------------------------------

// Checks `extract` against the oracle for one (seq, k) under the conventions E and L: exact
// positions and values, in order, skipping every window that overlaps an invalid character, in
// both callback forms.
template <fisk::Encoding E, fisk::Layout L, typename Extract>
inline void check_ascii_extractor_in(std::string const& seq, std::size_t k, Extract const& extract)
{
    auto const expected = oracle_kmers_skipping_invalid<E, L>(seq, k);
    check_kmer_callbacks<E, L>(expected, k, [&](auto const& callback) {
        extract.template operator()<E, L>(seq, k, callback);
    });
}

// Same, under all four conventions.
template <typename Extract>
inline void check_ascii_extractor(std::string const& seq, std::size_t k, Extract const& extract)
{
    using fisk::Encoding;
    using fisk::Layout;
    check_ascii_extractor_in<Encoding::kACGT, Layout::kMSB>(seq, k, extract);
    check_ascii_extractor_in<Encoding::kACGT, Layout::kLSB>(seq, k, extract);
    check_ascii_extractor_in<Encoding::kACTG, Layout::kMSB>(seq, k, extract);
    check_ascii_extractor_in<Encoding::kACTG, Layout::kLSB>(seq, k, extract);
}

// Checks `extract_with` with the encoder `enc` against the oracle for one (seq, k), in both
// layouts and both callback forms. `as_seen` is `seq` as the encoder sees it, for the oracle; it
// differs from `seq` only for an encoder that deems other characters invalid than the oracle does.
template <typename Enc, typename ExtractWith>
inline void check_ascii_extractor_with(
    std::string const& seq, std::size_t k, Enc const& enc, std::string const& as_seen,
    ExtractWith const& extract_with
) {
    constexpr auto E = Enc::encoding;
    auto const check_in = [&]<fisk::Layout L>() {
        auto const expected = oracle_kmers_skipping_invalid<E, L>(as_seen, k);
        check_kmer_callbacks<E, L>(expected, k, [&](auto const& callback) {
            extract_with.template operator()<L>(seq, k, enc, callback);
        });
    };
    check_in.template operator()<fisk::Layout::kMSB>();
    check_in.template operator()<fisk::Layout::kLSB>();
}

// Valid-only sequences (pure ACGT/acgt), shared across the oracle sweep and the invalid-sentinel
// check below (whose custom encoder repurposes the lowercase half of this alphabet as "invalid").
// Lengths 0..70 plus a batch of longer random lengths.
inline std::vector<std::string> const& valid_sequences()
{
    static std::vector<std::string> const seqs = [] {
        std::vector<std::string> out;
        fisk::Splitmix64 rng(90210);
        for (std::size_t len = 0; len <= 70; ++len) {
            out.push_back(random_sequence(rng, len));
        }
        for (int i = 0; i < 20; ++i) {
            std::size_t const len = static_cast<std::size_t>(rng.get_uint64() % 300);
            out.push_back(random_sequence(rng, len));
        }
        return out;
    }();
    return seqs;
}

// -------------------------------------------------------------------------------------------------
//     Oracle Correctness
// -------------------------------------------------------------------------------------------------

// Correct k-mers, correct positions, correct order, correct encoding and layout, for every
// length/k combination in the shared sequence set.
template <typename Extract>
inline void check_ascii_oracle(Extract const& extract)
{
    for (auto const& seq : valid_sequences()) {
        for (auto const k : test_ks()) {
            check_ascii_extractor(seq, k, extract);
        }
    }
}

// -------------------------------------------------------------------------------------------------
//     k and Length Boundaries
// -------------------------------------------------------------------------------------------------

// Empty input, and sequences one shorter than / exactly / one longer than k: zero, one, and two
// k-mers respectively, with no out-of-bounds access at any of these edges.
template <typename Extract>
inline void check_ascii_length_boundaries(Extract const& extract)
{
    std::string seq;
    while (seq.size() < 40) {
        seq += "ACGT";
    }

    for (auto const k : test_ks()) {
        check_ascii_extractor("", k, extract);
        check_ascii_extractor(seq.substr(0, k - 1), k, extract);
        check_ascii_extractor(seq.substr(0, k), k, extract);
        check_ascii_extractor(seq.substr(0, k + 1), k, extract);
    }
}

// -------------------------------------------------------------------------------------------------
//     Invalid Characters
// -------------------------------------------------------------------------------------------------

// Hand-crafted placements: invalid at the very start/middle/end, a run of several in a row,
// alternating valid/invalid, and a sequence that is entirely invalid. Every k-mer overlapping an
// invalid nucleotide must be suppressed, and the window must fully refill before emitting again.
// Written with 'N' for readability, and then checked with every hand-picked invalid character in
// its place.
template <typename Extract>
inline void check_ascii_invalid_character_placement(Extract const& extract)
{
    std::vector<std::string> const seqs = {
        "NACGTACGTACGT",
        "ACGTACGNTACGT",
        "ACGTACGTACGTN",
        "ACGTNNNACGTACGT",
        "ANCNGNTNACNGNTN",
        "NNNNNNNNNNNNNNN",
        "N",
        "A",
        // Longer placements, so that k=16 and k=32 below exercise invalid-run-skipping and the
        // window refill too, rather than degenerating into a "sequence shorter than k" check.
        std::string("N").append(45, 'A'),
        std::string(45, 'A') + "N",
        std::string(20, 'A') + "N" + std::string(20, 'A'),
        std::string(20, 'A') + "NNN" + std::string(20, 'A'),
    };
    std::vector<std::size_t> const ks = { 1, 3, 4, 8, 16, 32 };

    for (auto const marker : kHandPickedInvalid) {
        for (auto seq : seqs) {
            std::replace(seq.begin(), seq.end(), 'N', marker);
            for (auto const k : ks) {
                check_ascii_extractor(seq, k, extract);
            }
        }
    }
}

// Custom encoder whose invalid sentinel is not exactly 4 (255 here, and lowercase nucleotides are
// deliberately "invalid" under it), for the loops that take an encoder, which honor the documented
// ">= 4 is invalid" contract rather than special-casing the value 4. Also shows the shape a
// user-defined encoder takes: a functor that states its encoding.
struct SentinelNotFourEncoder
{
    static constexpr fisk::Encoding encoding = fisk::Encoding::kACGT;

    constexpr std::uint8_t operator()(char c) const noexcept
    {
        switch (c) {
            case 'A': return 0;
            case 'C': return 1;
            case 'G': return 2;
            case 'T': return 3;
            default:  return 255;
        }
    }
};

// Checks `extract_with` with SentinelNotFourEncoder on the valid-only sequences, whose lowercase
// nucleotides it deems invalid.
template <typename ExtractWith>
inline void check_ascii_invalid_sentinel_not_four(ExtractWith const& extract_with)
{
    SentinelNotFourEncoder const enc;
    for (auto const& seq : valid_sequences()) {
        // What the encoder sees as invalid, spelled out for the oracle: every lowercase nucleotide.
        std::string as_seen = seq;
        for (auto& c : as_seen) {
            if (std::islower(static_cast<unsigned char>(c))) {
                c = 'N';
            }
        }
        for (auto const k : test_ks()) {
            check_ascii_extractor_with(seq, k, enc, as_seen, extract_with);
        }
    }
}

// Randomized sequences with invalid characters from the full byte range injected at a controlled
// rate, swept across sparse, moderate, and heavy regimes.
template <typename Extract>
inline void check_ascii_invalid_injection_fuzz(Extract const& extract)
{
    struct Rate { double p; std::uint64_t seed; };
    std::vector<Rate> const rates = {
        {0.02, 111111},
        {0.10, 222222},
        {0.30, 333333},
    };

    for (auto const& r : rates) {
        for (auto const& seq : invalid_injected_sequences(40, 149, r.p, r.seed)) {
            for (auto const k : test_ks()) {
                check_ascii_extractor(seq, k, extract);
            }
        }
    }
}

// -------------------------------------------------------------------------------------------------
//     Block Boundaries
// -------------------------------------------------------------------------------------------------

// for_each_kmer_ascii_checked_rolling_simd() processes blocks of 8 characters per lane of its SIMD
// arch, that is, 8 (SimdScalar), 16 (SSE2, Neon), 32 (AVX2) or 64 (AVX512) characters, then
// finishes with a byte-at-a-time remainder. The loops without blocks are checked on the same
// sequences.
//
// For each block size, builds sequences one-under/on/one-over one and two block widths, with an
// invalid marker at the last character of a block, the first character of the next, or straddling
// both -- exactly where a block-boundary bug would hide. The marker cycles through the hand-picked
// invalid characters from one sequence to the next.
template <typename Extract>
inline void check_ascii_block_boundaries(Extract const& extract)
{
    std::vector<std::size_t> const block_sizes = { 8, 16, 32, 64 };
    fisk::Splitmix64 rng(424242);
    std::size_t marker_idx = 0;

    for (auto const bs : block_sizes) {
        std::vector<std::size_t> const lens = {
            1 * bs - 1, 1 * bs, 1 * bs + 1,
            2 * bs - 1, 2 * bs, 2 * bs + 1,
            3 * bs - 1, 3 * bs, 3 * bs + 1,
            4 * bs - 1, 4 * bs, 4 * bs + 1
        };
        std::vector<std::vector<std::size_t>> const marker_sets = {
            { bs - 1 },             // last char of the first block
            { bs },                 // first char of the second block
            { bs - 1, bs },         // straddling the boundary
            { bs - 2, bs - 1, bs, bs + 1 }, // a run straddling the boundary
        };

        for (auto const len : lens) {
            std::string const original = random_sequence(rng, len, "ACGT");

            for (auto const& markers : marker_sets) {
                std::string seq = original;
                char const marker = kHandPickedInvalid[marker_idx++ % kHandPickedInvalid.size()];
                bool any_in_range = false;
                for (auto const pos : markers) {
                    if (pos < seq.size()) {
                        seq[pos] = marker;
                        any_in_range = true;
                    }
                }
                if (!any_in_range) {
                    continue;
                }

                for (auto const k : test_ks()) {
                    check_ascii_extractor(seq, k, extract);
                }
            }
        }
    }
}

// -------------------------------------------------------------------------------------------------
//     Case Insensitivity
// -------------------------------------------------------------------------------------------------

// A single deterministic, easy-to-eyeball mixed-case sequence, checked end-to-end. Per-character
// case handling is already exhaustively covered in core/test_char_encoder.cpp; this just confirms
// it survives all the way through k-mer assembly.
template <typename Extract>
inline void check_ascii_mixed_case(Extract const& extract)
{
    std::string const seq = "AcGtACgtacGTAcGtACgtacGTAcGtACgt";
    std::vector<std::size_t> const ks = { 1, 4, 8, 16, 32 };
    for (auto const k : ks) {
        check_ascii_extractor(seq, k, extract);
    }
}

// =================================================================================================
//     Extraction from a PackedSequence
// =================================================================================================

// The oracle (oracle.hpp) decodes directly from the ASCII input, independent of the packed
// extractors under test; the packing step itself is checked in sequence_pack/.

// -------------------------------------------------------------------------------------------------
//     Unchecked
// -------------------------------------------------------------------------------------------------

// Sequence lengths 0..512, each with random per-position content.
inline std::vector<std::string> const& packed_test_sequences()
{
    static std::vector<std::string> const seqs = [] {
        std::vector<std::string> out;
        fisk::Splitmix64 rng(5005);
        for (std::size_t len = 0; len <= 512; ++len) {
            out.push_back(random_sequence(rng, len));
        }
        return out;
    }();
    return seqs;
}

// Checks one unchecked packed extractor, called as `extract(packed, k, callback)`, under the
// conventions of E and L: the complete ordered output, positions and values, in both callback
// forms, for every k and every test sequence, plus its invalid-k contract.
template <fisk::Encoding E, fisk::Layout L, typename Extract>
inline void check_packed_variant(Extract const& extract)
{
    fisk::WordEncoderButterfly<E, L> const encoder;
    sweep_packed_extractors(
        encoder, packed_test_sequences(), 32,
        [&](std::string const&, auto const& packed, std::size_t k, auto const& expected) {
            check_kmer_callbacks<E, L>(expected, k, [&](auto const& callback) {
                extract(packed, k, callback);
            });
        }
    );
    check_invalid_k_throws(32, [&](std::string const& seq, std::size_t k) {
        extract(fisk::pack_sequence_unchecked(seq, encoder), k, [](fisk::Kmer<E, L>) {});
    });
}

// -------------------------------------------------------------------------------------------------
//     Checked
// -------------------------------------------------------------------------------------------------

// The checks of the checked extraction take the loop under test as a callable `check`, called as
// `check(packed, k, expected)`, which runs the loop on the PackedSequenceWithValidity `packed` for
// k-mers of length `k`, and checks its k-mers against `expected`.

// Random sequences of the lengths 0..300 with lower and upper case nucleotides, without invalid
// characters, with scattered ones, and with many. Plus longer ones around blocks of 32 and 64
// positions, and with runs of N of up to 100, as in assemblies.
inline std::vector<std::string> const& checked_test_sequences()
{
    static std::vector<std::string> const seqs = [] {
        std::vector<std::string> out;
        fisk::Splitmix64 rng(7007);
        for (std::size_t len = 0; len <= 300; ++len) {
            std::string seq = random_sequence(rng, len);
            double const rates[] = {0.0, 0.02, 0.2};
            inject_invalid(seq, rng, rates[len % 3], all_invalid_bytes());
            out.push_back(std::move(seq));
        }
        std::size_t const long_lengths[] = {511, 512, 513, 1000, 1023, 1024, 1025};
        for (std::size_t len : long_lengths) {
            std::string seq = random_sequence(rng, len);
            inject_invalid(seq, rng, 0.005, kHandPickedInvalid);
            out.push_back(std::move(seq));
        }
        for (std::size_t i = 0; i < 8; ++i) {
            std::string seq = random_sequence(rng, 2000);
            for (std::size_t r = 0; r < 5; ++r) {
                std::size_t const run = 1 + rng.get_uint64() % 100;
                std::size_t const at = rng.get_uint64() % (seq.size() - run);
                seq.replace(at, run, run, 'N');
            }
            out.push_back(std::move(seq));
        }
        return out;
    }();
    return seqs;
}

// Runs `check` on `packed`, for all k, against `expected_of(k)`.
template <fisk::Encoding E, fisk::Layout L, typename ExpectedOf, typename Check>
inline void check_checked_extractor(
    fisk::PackedSequenceWithValidity<E, L> const& packed, ExpectedOf&& expected_of,
    Check const& check
) {
    for (std::size_t k = 1; k <= 32; ++k) {
        check(packed, k, expected_of(k));
    }
}

// A `check` for a checked extractor that calls back with single k-mers, called as
// `extract(packed, k, callback)`, in both callback forms.
template <typename Extract>
inline auto checked_kmers_check(Extract const& extract)
{
    return [extract](auto const& packed, std::size_t k, std::vector<ExpectedKmer> const& expected) {
        using Seq = std::remove_cvref_t<decltype(packed)>;
        check_kmer_callbacks<Seq::encoding, Seq::layout>(expected, k, [&](auto const& callback) {
            extract(packed, k, callback);
        });
    };
}

// Runs `check` on `seq`, packed with its validity, against the k-mers of its windows without
// invalid characters.
template <fisk::Encoding E, fisk::Layout L, typename Check>
inline void check_checked_sequence(std::string const& seq, Check const& check)
{
    auto const packed = fisk::pack_sequence_checked(seq, fisk::WordEncoderButterfly<E, L>{});
    check_checked_extractor(packed, [&](std::size_t k) {
        return oracle_kmers_skipping_invalid<E, L>(seq, k);
    }, check);
}

template <fisk::Encoding E, fisk::Layout L, typename Check>
inline void check_checked_random_sequences(Check const& check)
{
    for (auto const& seq : checked_test_sequences()) {
        check_checked_sequence<E, L>(seq, check);
    }
}

// One N at each position, on lengths that span two blocks of 32 plus the k - 1 nucleotides after
// them: its first and last nucleotides, and the edges of blocks and of the windows of their test.
template <fisk::Encoding E, fisk::Layout L, typename Check>
inline void check_checked_single_invalid(Check const& check)
{
    fisk::Splitmix64 rng(8008);
    std::size_t const lengths[] = {64, 97, 130};
    for (std::size_t len : lengths) {
        std::string const original = random_sequence(rng, len);
        for (std::size_t at = 0; at < len; ++at) {
            std::string seq = original;
            seq[at] = 'N';
            check_checked_sequence<E, L>(seq, check);
        }
    }
}

// A run of valid nucleotides of each length up to 40 between two Ns, so that the k-mers in the
// run are valid just for k up to its length, at offsets around the edges of the first block.
template <fisk::Encoding E, fisk::Layout L, typename Check>
inline void check_checked_valid_runs(Check const& check)
{
    fisk::Splitmix64 rng(9009);
    std::size_t const offsets[] = {0, 1, 20, 30, 31, 32, 33};
    for (std::size_t run = 0; run <= 40; ++run) {
        for (std::size_t offset : offsets) {
            std::string const seq = random_sequence(rng, offset) + "N" + random_sequence(rng, run)
                + "N" + random_sequence(rng, 40);
            check_checked_sequence<E, L>(seq, check);
        }
    }
}

// With all validity bits set, the checked extractors emit the same k-mers as the unchecked ones,
// whatever the characters were.
template <fisk::Encoding E, fisk::Layout L, typename Check>
inline void check_checked_all_valid_equals_unchecked(Check const& check)
{
    for (auto const& seq : checked_test_sequences()) {
        auto packed = fisk::pack_sequence_checked(seq, fisk::WordEncoderButterfly<E, L>{});
        auto const validity = packed.validity();
        for (std::size_t i = 0; i < packed.length(); ++i) {
            validity[i / 8] = static_cast<std::uint8_t>(validity[i / 8] | (1u << (i % 8)));
        }
        check_checked_extractor(packed, [&](std::size_t k) {
            std::vector<ExpectedKmer> expected;
            fisk::for_each_kmer_packed_unchecked_bytewise_scalar(
                packed, k, [&](std::size_t pos, fisk::Kmer<E, L> kmer) {
                    expected.push_back({pos, fisk::kmer_value(kmer)});
                }
            );
            return expected;
        }, check);
    }
}

// A nucleotide that is invalid only by its validity bit is invalid for the checked extractors: they
// never look at the codes for validity. The unchecked extractor of the same algorithm,
// `unchecked`, called as `unchecked(packed, k, callback)` with single k-mers, takes the same
// sequence, and ignores its validity bits.
template <fisk::Encoding E, fisk::Layout L, typename Check, typename Unchecked>
inline void check_checked_invalid_in_validity_only(Check const& check, Unchecked const& unchecked)
{
    fisk::Splitmix64 rng(9009);
    std::string const seq = random_sequence(rng, 200);
    std::size_t const invalid_at[] = {0, 1, 31, 32, 63, 64, 95, 96, 150, 199};
    for (std::size_t at : invalid_at) {
        auto packed = fisk::pack_sequence_checked(seq, fisk::WordEncoderButterfly<E, L>{});
        auto const validity = packed.validity();
        validity[at / 8] = static_cast<std::uint8_t>(validity[at / 8] & ~(1u << (at % 8)));
        std::string marked = seq;
        marked[at] = 'N';
        check_checked_extractor(packed, [&](std::size_t k) {
            return oracle_kmers_skipping_invalid<E, L>(marked, k);
        }, check);

        for (std::size_t k = 1; k <= 32; ++k) {
            auto const expected = oracle_kmers_skipping_invalid<E, L>(seq, k);
            check_kmer_callbacks<E, L>(expected, k, [&](auto const& callback) {
                unchecked(packed, k, callback);
            });
        }
    }
}

// An invalid k throws, for a checked extractor called as `extract(packed, k)`.
template <fisk::Encoding E, fisk::Layout L, typename Extract>
inline void check_checked_throws(Extract const& extract)
{
    check_invalid_k_throws(32, [&](std::string const& seq, std::size_t k) {
        extract(fisk::pack_sequence_checked(seq, fisk::WordEncoderButterfly<E, L>{}), k);
    });
}

// =================================================================================================
//     Chunked Extraction from ASCII
// =================================================================================================

// The chunked loops pack the input chunk by chunk, see kmer_extract/ascii_chunked.hpp. They are
// checked through a callable `extract`, called as
// `extract.template operator()<ChunkSize>(seq, k, encoder, scratch, callback)`, where `scratch`
// points to the scratch to use, or is null for the overload with the thread-local buffer, and
// `callback` takes single k-mers, in both forms; the loops that call back with vectors hand on
// their lanes with for_each_valid_lane(). The oracle decodes directly from the ASCII input, since
// these checks are also meant to exercise the packing step.

// Sequence lengths 0..300, each with random per-position content -- deliberately covering many
// exact multiples, one-more, and one-less relationships against every chunk size in
// for_each_chunk_size() below, rather than hand-picking a handful of specific (length, chunk
// size) pairs.
inline std::vector<std::string> const& chunked_test_sequences()
{
    static std::vector<std::string> const seqs = [] {
        std::vector<std::string> out;
        fisk::Splitmix64 rng(90125);
        for (std::size_t len = 0; len <= 300; ++len) {
            out.push_back(random_sequence(rng, len));
        }
        return out;
    }();
    return seqs;
}

// Smaller sweeps for ACTG: these exist to isolate the Encoding axis on its own, not to re-cover
// every (length, k, chunk size) combination the ACGT ones already do.
inline std::vector<std::string> const& chunked_actg_test_sequences()
{
    static std::vector<std::string> const seqs = [] {
        std::vector<std::string> out;
        for (std::size_t const len : std::vector<std::size_t>{0, 1, 31, 63, 64, 200}) {
            out.push_back(chunked_test_sequences()[len]);
        }
        return out;
    }();
    return seqs;
}

// Sequences with invalid characters: hand-picked characters at the start, end, and around the
// word and chunk boundaries of the packing step, plus random bytes from the full range. The
// unchecked loops silently encode each as some nucleotide, which must only change the k-mers
// overlapping it, not their count or positions, nor any other k-mer; the checked loops skip the
// k-mers overlapping it, also across the ends of the chunks.
inline std::vector<std::string> const& chunked_invalid_sequences()
{
    static std::vector<std::string> const seqs = [] {
        std::vector<std::string> out;
        fisk::Splitmix64 rng(90126);
        std::size_t marker_idx = 0;
        for (std::size_t const len : std::vector<std::size_t>{1, 8, 33, 100}) {
            for (std::size_t const pos : {std::size_t{0}, len / 2, len - 1}) {
                std::string seq = random_sequence(rng, len);
                seq[pos] = kHandPickedInvalid[marker_idx++ % kHandPickedInvalid.size()];
                out.push_back(std::move(seq));
            }
        }
        for (auto& seq : invalid_injected_sequences(30, 150, 0.05, 90127)) {
            out.push_back(std::move(seq));
        }
        return out;
    }();
    return seqs;
}

// Calls `f(std::integral_constant<std::size_t, ChunkSize>{})` for chunk sizes spanning: smaller
// than most k (each chunk then emits fewer k-mers than it looks ahead by), around the blocks of 32
// positions of the packed loops, and much larger than the longest test sequence (degenerating to a
// single chunk). Few of them, as the chunked loops are inlined into each chunk size, which makes
// them expensive to compile. The size goes in as a value rather than as a template argument of a
// lambda, as Clang 13 and MSVC fail on lambdas with a template parameter list that capture the
// locals of a check.
template <typename F>
inline void for_each_chunk_size(F&& f)
{
    [&]<std::size_t... Sizes>(std::index_sequence<Sizes...>) {
        (f(std::integral_constant<std::size_t, Sizes>{}), ...);
    }(std::index_sequence<1, 7, 31, 32, 33, 1000>{});
}

// The callbacks of the checks below, in both forms, as named types rather than lambdas: the
// lambdas of a check would have a type of their own for each chunk size, which would compile the
// packed loops once per chunk size.
template <fisk::Encoding E, fisk::Layout L>
struct ChunkedKmerCollector
{
    std::vector<std::size_t>* positions;
    std::vector<std::uint64_t>* values;

    void operator()(std::size_t pos, fisk::Kmer<E, L> kmer) const
    {
        positions->push_back(pos);
        values->push_back(fisk::kmer_value(kmer));
    }
};

template <fisk::Encoding E, fisk::Layout L>
struct ChunkedKmerValueCollector
{
    std::vector<std::uint64_t>* values;

    void operator()(fisk::Kmer<E, L> kmer) const
    {
        values->push_back(fisk::kmer_value(kmer));
    }
};

// A vector callback that hands on the k-mers of the valid lanes to a callback of single k-mers,
// with for_each_valid_lane(). A named type, for the reason given above.
template <typename Callback>
struct LaneCallback
{
    Callback const& callback;

    template <typename Kmers, typename Valid>
    void operator()(std::size_t pos, Kmers kmers, Valid valid) const
    {
        fisk::for_each_valid_lane(pos, kmers, valid, callback);
    }
};

// Checks `extract` with the word encoder of the given conventions, for every sequence in `seqs`,
// every valid k, and every chunk size, with a scratch and with the thread-local buffer, in both
// callback forms. Unchecked, against every window: exact positions, and exact values for every
// window that consists of nucleotides only. Checked, against the windows that consist of
// nucleotides only.
template <fisk::Encoding E, fisk::Layout L, bool Checked, typename Extract>
inline void check_ascii_chunked(std::vector<std::string> const& seqs, Extract const& extract)
{
    using Scratch = std::conditional_t<
        Checked, fisk::PackedSequenceWithValidity<E, L>, fisk::PackedSequence<E, L>
    >;
    fisk::WordEncoderButterfly<E, L> const encoder;
    Scratch scratch;
    std::vector<std::size_t> positions;
    std::vector<std::uint64_t> values;
    for (auto const& seq : seqs) {
        for (std::size_t k = 1; k <= 32; ++k) {
            auto const expected = Checked
                ? oracle_kmers_skipping_invalid<E, L>(seq, k)
                : oracle_kmers_all_windows<E, L>(seq, k);
            for_each_chunk_size([&](auto chunk_size) {
                constexpr std::size_t ChunkSize = decltype(chunk_size)::value;
                for (Scratch* const s : {static_cast<Scratch*>(nullptr), &scratch}) {
                    positions.clear();
                    values.clear();
                    extract.template operator()<ChunkSize>(
                        seq, k, encoder, s, ChunkedKmerCollector<E, L>{&positions, &values}
                    );
                    check_emitted_kmers(expected, k, values, &positions);

                    values.clear();
                    extract.template operator()<ChunkSize>(
                        seq, k, encoder, s, ChunkedKmerValueCollector<E, L>{&values}
                    );
                    check_emitted_kmers(expected, k, values, nullptr);
                }
            });
        }
    }
}

// The checks of a chunked loop: the sweep above under all four conventions, on random and on
// invalid sequences, and an invalid k throws, with and without a scratch.
template <bool Checked, typename Extract>
inline void check_ascii_chunked_all(Extract const& extract)
{
    using fisk::Encoding;
    using fisk::Layout;
    check_ascii_chunked<Encoding::kACGT, Layout::kMSB, Checked>(chunked_test_sequences(), extract);
    check_ascii_chunked<Encoding::kACGT, Layout::kLSB, Checked>(chunked_test_sequences(), extract);
    check_ascii_chunked<Encoding::kACTG, Layout::kMSB, Checked>(
        chunked_actg_test_sequences(), extract
    );
    check_ascii_chunked<Encoding::kACTG, Layout::kLSB, Checked>(
        chunked_actg_test_sequences(), extract
    );
    check_ascii_chunked<Encoding::kACGT, Layout::kMSB, Checked>(
        chunked_invalid_sequences(), extract
    );
    check_ascii_chunked<Encoding::kACGT, Layout::kLSB, Checked>(
        chunked_invalid_sequences(), extract
    );
    check_ascii_chunked<Encoding::kACTG, Layout::kMSB, Checked>(
        chunked_invalid_sequences(), extract
    );
    check_ascii_chunked<Encoding::kACTG, Layout::kLSB, Checked>(
        chunked_invalid_sequences(), extract
    );

    using Scratch = std::conditional_t<
        Checked,
        fisk::PackedSequenceWithValidity<Encoding::kACGT, Layout::kMSB>,
        fisk::PackedSequence<Encoding::kACGT, Layout::kMSB>
    >;
    fisk::WordEncoderButterfly<Encoding::kACGT, Layout::kMSB> const encoder;
    Scratch scratch;
    for (Scratch* const s : {static_cast<Scratch*>(nullptr), &scratch}) {
        check_invalid_k_throws(32, [&](std::string const& seq, std::size_t k) {
            std::vector<std::uint64_t> ignored;
            extract.template operator()<7>(
                seq, k, encoder, s,
                ChunkedKmerValueCollector<Encoding::kACGT, Layout::kMSB>{&ignored}
            );
        });
    }
}

// The checked chunked loops as an `extract` for the checks of the extraction from ASCII above,
// called as `extract.template operator()<E, L>(seq, k, callback)`, with a small chunk size, so that
// the sequences of those checks span several chunks, and with the word encoder of E and L.
template <typename Extract>
inline auto ascii_chunked_as_ascii_extractor(Extract const& extract)
{
    return [extract]<fisk::Encoding E, fisk::Layout L>(
        std::string const& seq, std::size_t k, auto const& callback
    ) {
        fisk::PackedSequenceWithValidity<E, L> scratch;
        fisk::WordEncoderButterfly<E, L> const encoder;
        extract.template operator()<7>(seq, k, encoder, &scratch, callback);
    };
}

// =================================================================================================
//     Extraction of Both Strands from a PackedSequence
// =================================================================================================

// The fw_rc loops extract the k-mers of both strands, the forward k-mers and their reverse
// complements, from a forward sequence with its complement buffer, see
// fisk::detail::PackedSequenceWithComplement (sequence_pack/complement.hpp). The checks take the
// loop under test as a callable `collect`, called as `collect(seq, k)` with such a sequence, which
// runs the loop once for each of its callback forms, and returns the output of each run. The
// expected reverse complements come from the oracle, which builds them character by character,
// see oracle_rc_kmers_all_windows(), independent of the complement buffer.

// -------------------------------------------------------------------------------------------------
//     Helpers
// -------------------------------------------------------------------------------------------------

// The output of one run of a fw_rc loop, in the order of the calls: the positions, if the callback
// form has them, and the values of the k-mers of both strands.
struct FwRcKmers
{
    bool with_positions = true;
    std::vector<std::size_t> positions;
    std::vector<std::uint64_t> fw_values;
    std::vector<std::uint64_t> rc_values;

    bool operator==(FwRcKmers const&) const = default;
};

// The callbacks for single k-mers of both strands, in both forms, as named types, so that a loop
// is compiled once per form.
template <fisk::Encoding E, fisk::Layout L>
struct FwRcKmerCollector
{
    FwRcKmers* out;

    void operator()(std::size_t pos, fisk::Kmer<E, L> fw_kmer, fisk::Kmer<E, L> rc_kmer) const
    {
        out->positions.push_back(pos);
        out->fw_values.push_back(fisk::kmer_value(fw_kmer));
        out->rc_values.push_back(fisk::kmer_value(rc_kmer));
    }
};

template <fisk::Encoding E, fisk::Layout L>
struct FwRcKmerValueCollector
{
    FwRcKmers* out;

    void operator()(fisk::Kmer<E, L> fw_kmer, fisk::Kmer<E, L> rc_kmer) const
    {
        out->fw_values.push_back(fisk::kmer_value(fw_kmer));
        out->rc_values.push_back(fisk::kmer_value(rc_kmer));
    }
};

// Appends the k-mers of both strands of the vectors `fw` and `rc` from `pos` on to `out`: the
// first `validity` lanes for a count, or the lanes set in `validity` for valid lanes. Also checks
// that no lane beyond the last of the `num_kmers` k-mers is valid, and with `check_shape`, that
// the vectors cover the positions in order, `Simd::lanes` at a time from `next_pos` on, and that
// only the last one has fewer than all lanes for a count, as the vectors of the loops on a whole
// sequence do. With a `chunk_size` other than 0, for the functions that run the loops chunk by
// chunk, also that a vector with a valid lane starts within the chunk of the k-mer of that lane,
// at a multiple of `Simd::lanes` from the start of the chunk, as the loops start each chunk anew.
template <fisk::SimdArch Simd, typename Validity>
inline void append_fw_rc_lanes(
    FwRcKmers& out, std::size_t& next_pos, std::size_t num_kmers, std::size_t pos,
    typename Simd::simd_vector fw, typename Simd::simd_vector rc, Validity validity,
    bool check_shape = true, std::size_t chunk_size = 0
) {
    constexpr std::size_t lanes = Simd::lanes;
    if (check_shape) {
        EXPECT_EQ(pos, next_pos);
    }
    next_pos = pos + lanes;

    alignas(64) std::uint64_t fw_buf[lanes];
    alignas(64) std::uint64_t rc_buf[lanes];
    Simd::store_aligned(fw, fw_buf);
    Simd::store_aligned(rc, rc_buf);
    std::uint64_t bits = 0;
    if constexpr (std::is_same_v<Validity, fisk::SimdVectorValidLanes<Simd>>) {
        bits = validity.bits;
        EXPECT_EQ(bits >> lanes, std::uint64_t{0});
    } else {
        EXPECT_TRUE(pos < num_kmers);
        if (check_shape) {
            std::size_t const remaining = pos < num_kmers ? num_kmers - pos : 0;
            std::size_t const count = remaining < lanes ? remaining : lanes;
            EXPECT_EQ(validity, count);
        }
        bits = (std::uint64_t{1} << (validity < lanes ? validity : lanes)) - 1u;
    }
    for (std::size_t j = 0; j < lanes; ++j) {
        if ((bits >> j) & 1u) {
            EXPECT_TRUE(pos + j < num_kmers);
            if (chunk_size != 0) {
                std::size_t const chunk_start = (pos + j) / chunk_size * chunk_size;
                EXPECT_TRUE(pos >= chunk_start);
                EXPECT_EQ((pos - chunk_start) % lanes, std::size_t{0});
            }
            out.positions.push_back(pos + j);
            out.fw_values.push_back(fw_buf[j]);
            out.rc_values.push_back(rc_buf[j]);
        }
    }
}

// Checks the `runs` of a fw_rc loop for one k against the expected forward k-mers `fw` and their
// expected reverse complements `rc`.
inline void check_fw_rc_runs(
    std::vector<ExpectedKmer> const& fw, std::vector<ExpectedKmer> const& rc, std::size_t k,
    std::vector<FwRcKmers> const& runs
) {
    for (auto const& run : runs) {
        auto const* const positions = run.with_positions ? &run.positions : nullptr;
        check_emitted_kmers(fw, k, run.fw_values, positions);
        check_emitted_kmers(rc, k, run.rc_values, positions);
    }
}

// -------------------------------------------------------------------------------------------------
//     Checks
// -------------------------------------------------------------------------------------------------

// Checks the `runs` of a fw_rc loop on `seq` for one k against the oracle: unchecked, every
// window, and checked, the windows of nucleotides only.
template <fisk::Encoding E, fisk::Layout L, bool Checked>
inline void check_fw_rc_oracle_for_k(
    std::string const& seq, std::size_t k, std::vector<FwRcKmers> const& runs
) {
    if constexpr (Checked) {
        check_fw_rc_runs(
            oracle_kmers_skipping_invalid<E, L>(seq, k),
            oracle_rc_kmers_skipping_invalid<E, L>(seq, k), k, runs
        );
    } else {
        check_fw_rc_runs(
            oracle_kmers_all_windows<E, L>(seq, k), oracle_rc_kmers_all_windows<E, L>(seq, k), k,
            runs
        );
    }
}

// Checks the runs that `collect_k(k)` returns for `seq` against the oracle, see
// check_fw_rc_oracle_for_k(), for every k from `k_min` to 32. Stops at the first k that fails.
template <fisk::Encoding E, fisk::Layout L, bool Checked, typename CollectK>
inline void check_fw_rc_oracle_runs(
    std::string const& seq, CollectK const& collect_k, std::size_t k_min = 1
) {
    for (std::size_t k = k_min; k <= 32 && !fisk_testing::detail::current_test_failed(); ++k) {
        check_fw_rc_oracle_for_k<E, L, Checked>(seq, k, collect_k(k));
    }
}

// Checks `collect` on `seq` for every k from `k_min` against the oracle, see
// check_fw_rc_oracle_runs(), and with_fw_rc_view() for `start` and `fill_beyond_length`.
template <fisk::Encoding E, fisk::Layout L, bool Checked, typename Collect>
inline void check_fw_rc_sequence(
    std::string const& seq, Collect const& collect, std::size_t start = 0,
    bool fill_beyond_length = false, std::size_t k_min = 1
) {
    with_fw_rc_view<E, L, Checked>(seq, start, fill_beyond_length, [&](auto const& view, auto&) {
        check_fw_rc_oracle_runs<E, L, Checked>(seq, [&](std::size_t k) {
            return collect(view, k);
        }, k_min);
    });
}

// The sequences of the unchecked checks: random ones of the lengths 0..512, which cover the edges
// of the blocks of 32 positions and of the steps and vectors of every arch, as for the forward
// loops, plus sequences of all A and all T, and of one T in A at each position.
inline std::vector<std::string> const& fw_rc_unchecked_sequences()
{
    static std::vector<std::string> const seqs = [] {
        std::vector<std::string> out = packed_test_sequences();
        out.push_back(std::string(129, 'A'));
        out.push_back(std::string(129, 'T'));
        for (std::size_t p = 0; p < 40; ++p) {
            std::string seq(40, 'A');
            seq[p] = 'T';
            out.push_back(std::move(seq));
        }
        return out;
    }();
    return seqs;
}

// The sequences of the checked checks: those of the forward checks, see checked_test_sequences(),
// plus one N at each position of lengths that span two blocks of 32 and the k - 1 nucleotides
// after them, a run of valid nucleotides of each length up to 40 between two Ns at offsets around
// the edges of the first block, and runs of N at the start, at the end, and across a block edge.
inline std::vector<std::string> const& fw_rc_checked_sequences()
{
    static std::vector<std::string> const seqs = [] {
        std::vector<std::string> out = checked_test_sequences();
        fisk::Splitmix64 rng(14014);
        for (std::size_t const len : std::initializer_list<std::size_t>{64, 97, 130}) {
            std::string const original = random_sequence(rng, len);
            for (std::size_t at = 0; at < len; ++at) {
                std::string seq = original;
                seq[at] = 'N';
                out.push_back(std::move(seq));
            }
        }
        for (std::size_t run = 0; run <= 40; ++run) {
            for (std::size_t const offset : std::initializer_list<std::size_t>{
                0, 1, 20, 30, 31, 32, 33
            }) {
                out.push_back(
                    random_sequence(rng, offset) + "N" + random_sequence(rng, run) + "N"
                    + random_sequence(rng, 40)
                );
            }
        }
        for (std::size_t const run : std::initializer_list<std::size_t>{1, 5, 33}) {
            out.push_back(std::string(run, 'N') + random_sequence(rng, 70));
            out.push_back(random_sequence(rng, 70) + std::string(run, 'N'));
            out.push_back(
                random_sequence(rng, 30) + std::string(run, 'N') + random_sequence(rng, 70)
            );
        }
        return out;
    }();
    return seqs;
}

// Long sequences of valid nucleotides, for the full-width k only, which are the slowest to check:
// the loops then run over many blocks of 32 positions, and through many vectors and chunks.
inline std::vector<std::string> const& fw_rc_long_sequences()
{
    static std::vector<std::string> const seqs = [] {
        fisk::Splitmix64 rng(14016);
        return std::vector<std::string>{random_sequence(rng, 2003), random_sequence(rng, 4133)};
    }();
    return seqs;
}

// Checks `collect` on the sequences above against the oracle, unchecked or checked, and unchecked
// also on the long sequences, for k from 29 on.
template <fisk::Encoding E, fisk::Layout L, bool Checked, typename Collect>
inline void check_fw_rc_oracle(Collect const& collect)
{
    auto const& seqs = Checked ? fw_rc_checked_sequences() : fw_rc_unchecked_sequences();
    for (auto const& seq : seqs) {
        check_fw_rc_sequence<E, L, Checked>(seq, collect);
    }
    if constexpr (!Checked) {
        for (auto const& seq : fw_rc_long_sequences()) {
            check_fw_rc_sequence<E, L, Checked>(seq, collect, 0, false, 29);
        }
    }
}

// The same for fewer sequences, for the other Encoding: the lengths 0..100 and some longer ones.
template <fisk::Encoding E, fisk::Layout L, bool Checked, typename Collect>
inline void check_fw_rc_oracle_short(Collect const& collect)
{
    auto const& seqs = Checked ? fw_rc_checked_sequences() : fw_rc_unchecked_sequences();
    for (std::size_t i = 0; i < seqs.size(); i += seqs[i].size() <= 100 ? 1u : 7u) {
        check_fw_rc_sequence<E, L, Checked>(seqs[i], collect);
    }
}

// The sequences of the range checks below, of the lengths around the ends of one, two, and four
// blocks of 32 positions, 30 to 34, 62 to 66, and 126 to 130: of valid nucleotides, and checked
// also with an N at the start, in the middle, or at the end, or all three.
inline std::vector<std::string> const& fw_rc_range_edge_sequences(bool checked)
{
    auto const make_ = [](bool with_n) {
        std::vector<std::string> out;
        fisk::Splitmix64 rng(with_n ? 14018 : 14017);
        for (std::size_t const base : std::initializer_list<std::size_t>{32, 64, 128}) {
            for (std::size_t len = base - 2; len <= base + 2; ++len) {
                std::string const seq = random_sequence(rng, len);
                out.push_back(seq);
                if (!with_n) {
                    continue;
                }
                for (std::size_t const at : {std::size_t{0}, len / 2, len - 1}) {
                    std::string with = seq;
                    with[at] = 'N';
                    out.push_back(std::move(with));
                }
                std::string all = seq;
                all[0] = 'N';
                all[len / 2] = 'N';
                all[len - 1] = 'N';
                out.push_back(std::move(all));
            }
        }
        return out;
    };
    static std::vector<std::string> const unchecked_seqs = make_(false);
    static std::vector<std::string> const checked_seqs = make_(true);
    return checked ? checked_seqs : unchecked_seqs;
}

// Checks `collect` with the sequence and its complement buffer as ranges of a longer sequence, see
// with_fw_rc_range_view(), at starts that move the range across bytes, words, and vectors, both at
// the end of that sequence and before a suffix of valid nucleotides, and with the codes after the
// length of the complement buffer set: the loops have to leave out what follows the range as they
// do the zeros at the end of a sequence. Checked, the starts are multiples of 8, as the validity
// bits of a range start at a byte, as are those of the chunks, and before the suffix, the range
// ends as the chunks do, see fisk::detail::PackedSequenceRangeWithValidity: for the one k with
// which it has its starts in whole blocks of 32, as the checked loops rely on zero validity bits
// after the length otherwise.
template <fisk::Encoding E, fisk::Layout L, bool Checked, typename Collect>
inline void check_fw_rc_ranges(Collect const& collect)
{
    auto const& seqs = Checked ? fw_rc_checked_sequences() : fw_rc_unchecked_sequences();
    std::vector<std::string> range_seqs;
    for (std::size_t i = 0; i < seqs.size(); i += 5) {
        range_seqs.push_back(seqs[i]);
    }
    for (auto const& seq : fw_rc_range_edge_sequences(Checked)) {
        range_seqs.push_back(seq);
    }
    fisk::Splitmix64 rng(14019);
    std::string const suffixes[] = {"", random_sequence(rng, 40)};
    for (auto const& seq : range_seqs) {
        for (std::size_t const start : std::initializer_list<std::size_t>{
            0, 4, 8, 32, 36, 64, 68, 128, 132
        }) {
            if (Checked && start % 8 != 0) {
                continue;
            }
            for (auto const& suffix : suffixes) {
                with_fw_rc_range_view<E, L, Checked>(seq, start, suffix, [&](auto const& view) {
                    if (Checked && !suffix.empty()) {
                        std::size_t const k = seq.size() % 32 + 1;
                        check_fw_rc_runs(
                            oracle_kmers_skipping_invalid<E, L>(seq, k),
                            oracle_rc_kmers_skipping_invalid<E, L>(seq, k), k, collect(view, k)
                        );
                    } else {
                        check_fw_rc_oracle_runs<E, L, Checked>(seq, [&](std::size_t k) {
                            return collect(view, k);
                        });
                    }
                });
            }
        }
    }
}

// Checks the symmetry of the strands: the reverse complement `rc_seq` of a sequence `seq`, with
// each window at the mirrored position `n - k - pos`, has the forward k-mers of `seq` as its
// reverse complements, and the other way round, in reverse order. Both from `collect`, from the
// first run, which has the positions.
template <fisk::Encoding E, fisk::Layout L, bool Checked, typename Collect>
inline void check_fw_rc_symmetry(Collect const& collect)
{
    auto const& seqs = Checked ? fw_rc_checked_sequences() : fw_rc_unchecked_sequences();
    for (std::size_t i = 0; i < seqs.size(); i += 3) {
        std::string const& seq = seqs[i];
        std::string upper = seq;
        for (char& c : upper) {
            c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        }
        std::string const rc_seq = oracle_reverse_complement_string(upper);
        std::size_t const n = seq.size();
        for (std::size_t k = 1; k <= 32 && k <= n; ++k) {
            FwRcKmers a;
            FwRcKmers b;
            with_fw_rc_view<E, L, Checked>(seq, 0, false, [&](auto const& view, auto&) {
                a = collect(view, k).front();
            });
            with_fw_rc_view<E, L, Checked>(rc_seq, 0, false, [&](auto const& view, auto&) {
                b = collect(view, k).front();
            });
            EXPECT_EQ(a.positions.size(), b.positions.size());
            std::size_t const m = std::min(a.positions.size(), b.positions.size());
            for (std::size_t j = 0; j < m && a.positions.size() == b.positions.size(); ++j) {
                EXPECT_EQ(b.positions[j], n - k - a.positions[m - 1 - j]);
                EXPECT_EQ(b.rc_values[j], a.fw_values[m - 1 - j]);
                EXPECT_EQ(b.fw_values[j], a.rc_values[m - 1 - j]);
            }
        }
    }
}

// Checks that the forward k-mers of `collect` are those of the forward loop `forward`, called as
// `forward(packed, k)` on the forward sequence alone, which returns them as the forward values of
// a FwRcKmers with their positions.
template <fisk::Encoding E, fisk::Layout L, bool Checked, typename Collect, typename Forward>
inline void check_fw_rc_forward_unchanged(Collect const& collect, Forward const& forward)
{
    auto const& seqs = Checked ? fw_rc_checked_sequences() : fw_rc_unchecked_sequences();
    for (std::size_t i = 0; i < seqs.size(); i += 3) {
        with_fw_rc_view<E, L, Checked>(seqs[i], 0, false, [&](auto const& view, auto& packed) {
            for (std::size_t k = 1; k <= 32 && !fisk_testing::detail::current_test_failed(); ++k) {
                FwRcKmers const expected = forward(packed, k);
                for (auto const& run : collect(view, k)) {
                    EXPECT_EQ(run.fw_values, expected.fw_values);
                    if (run.with_positions) {
                        EXPECT_EQ(run.positions, expected.positions);
                    }
                }
            }
        });
    }
}

// An invalid k throws, for `collect` called on a sequence with its complement buffer.
template <fisk::Encoding E, fisk::Layout L, bool Checked, typename Collect>
inline void check_fw_rc_throws(Collect const& collect)
{
    check_invalid_k_throws(32, [&](std::string const& seq, std::size_t k) {
        with_fw_rc_view<E, L, Checked>(seq, 0, false, [&](auto const& view, auto&) {
            collect(view, k);
        });
    });
}

// =================================================================================================
//     Extraction of Both Strands, Chunked
// =================================================================================================

// The functions for the k-mers of both strands run the fw_rc loops chunk by chunk, see
// kmer_extract/ascii_chunked.hpp: from ASCII input on each packed chunk with its complement
// buffer, and from packed input on the ranges of the sequence. The checks take the function under
// test as a callable `collect`, called as `collect.template operator()<E, L, ChunkSize>(seq, k)`
// with an ASCII sequence `seq`, which packs it, for the functions that take packed input, runs the
// function once for each of its callback forms, and returns the output of each run. The expected
// k-mers come from the oracle, as above.

// -------------------------------------------------------------------------------------------------
//     Helpers
// -------------------------------------------------------------------------------------------------

// The chunk sizes of the checks: for packed input, the multiples of 32 of one, two, and three
// blocks of the loops, and the default; for ASCII input also chunks of fewer nucleotides than k,
// and of sizes that are not a multiple of 32, one under and one over a block. The sequences of the
// checks span several chunks of all but the default sizes, see
// check_fw_rc_chunked_default_chunk_size() for that.
using FwRcPackedChunkSizes = std::index_sequence<32, 64, 96, fisk::kDefaultPackedChunkSize>;
using FwRcAsciiChunkSizes = std::index_sequence<
    1, 7, 31, 32, 33, 96, fisk::kDefaultAsciiChunkSize
>;

// Calls `f(std::integral_constant<std::size_t, ChunkSize>{})` for each chunk size of `Sizes`, see
// for_each_chunk_size().
template <std::size_t... Sizes, typename F>
inline void for_each_fw_rc_chunk_size(std::index_sequence<Sizes...>, F&& f)
{
    (f(std::integral_constant<std::size_t, Sizes>{}), ...);
}

// The sequences of the checked checks around the ends of the chunks: sequences of valid nucleotides
// of the lengths `32 * m + r`, for `m` in [1, 9] and `r` in [0, 33], whose chunks have valid
// nucleotides right after their ends, up to the k - 1 nucleotides of the last k-mers that start in
// them and beyond; one N at each position within 2 of a multiple of 32, of a sequence of three
// chunks of 96 and more; and runs of N across the ends of the chunks, at the start, and at the end.
inline std::vector<std::string> const& fw_rc_chunk_edge_sequences()
{
    static std::vector<std::string> const seqs = [] {
        std::vector<std::string> out;
        fisk::Splitmix64 rng(14020);
        for (std::size_t m = 1; m <= 9; ++m) {
            for (std::size_t r = 0; r <= 33; ++r) {
                out.push_back(random_sequence(rng, 32 * m + r));
            }
        }
        std::string const original = random_sequence(rng, 300);
        for (std::size_t at = 0; at < original.size(); ++at) {
            if ((at + 2) % 32 <= 4 || at + 1 == original.size()) {
                std::string seq = original;
                seq[at] = 'N';
                out.push_back(std::move(seq));
            }
        }
        for (auto const& [at, run] : std::initializer_list<std::pair<std::size_t, std::size_t>>{
            {0, 1}, {0, 33}, {30, 4}, {60, 8}, {90, 13}, {94, 40}, {127, 2}, {150, 100}, {267, 33},
            {299, 1}
        }) {
            std::string seq = original;
            seq.replace(at, run, run, 'N');
            out.push_back(std::move(seq));
        }
        return out;
    }();
    return seqs;
}

// The sequence `n` nucleotides long that the reverse complements `rc_values` of a run of all
// windows of length `k`, at `positions`, spell: the reverse complement of the sequence of that run.
template <fisk::Encoding E, fisk::Layout L>
inline std::string fw_rc_spelled_reverse_complement(
    FwRcKmers const& run, std::size_t n, std::size_t k
) {
    std::string out(n, '?');
    for (std::size_t i = 0; i < run.positions.size(); ++i) {
        std::size_t const pos = run.positions[i];
        EXPECT_TRUE(pos + k <= n);
        if (pos + k <= n) {
            auto const rc_kmer = fisk::kmer_cast<E, L>(run.rc_values[i], k);
            out.replace(n - k - pos, k, fisk::kmer_decode(rc_kmer, k));
        }
    }
    return out;
}

// The vector callbacks of the functions for the k-mers of both strands of the arch `Simd`, as
// named types, for the reason given for ChunkedKmerCollector. The first appends the lanes to `out`,
// see append_fw_rc_lanes(), for the sequence of `num_kmers` k-mers, in chunks of `chunk_size`, if
// not 0. The second hands the pairs of k-mers of the valid lanes on to a callback of single pairs,
// with for_each_valid_lane_fw_rc().
template <fisk::SimdArch Simd>
struct FwRcVectorCollector
{
    FwRcKmers* out;
    std::size_t* next_pos;
    std::size_t num_kmers;
    bool check_shape;
    std::size_t chunk_size = 0;

    template <typename Kmers, typename Validity>
    void operator()(std::size_t pos, Kmers fw_kmers, Kmers rc_kmers, Validity validity) const
    {
        append_fw_rc_lanes<Simd>(
            *out, *next_pos, num_kmers, pos, fisk::kmer_value(fw_kmers),
            fisk::kmer_value(rc_kmers), validity, check_shape, chunk_size
        );
    }
};

template <typename Callback>
struct FwRcLaneCallback
{
    Callback callback;

    template <typename Kmers, typename Validity>
    void operator()(std::size_t pos, Kmers fw_kmers, Kmers rc_kmers, Validity validity) const
    {
        fisk::for_each_valid_lane_fw_rc(pos, fw_kmers, rc_kmers, validity, callback);
    }
};

// A callback of single k-mers of both strands that collects them, as FwRcKmerCollector, and calls
// `nested()` after each, for check_fw_rc_chunked_nested(). A named type, for the reason given for
// ChunkedKmerCollector.
template <fisk::Encoding E, fisk::Layout L, typename Nested>
struct FwRcNestingCollector
{
    FwRcKmers* out;
    Nested const* nested;

    void operator()(std::size_t pos, fisk::Kmer<E, L> fw_kmer, fisk::Kmer<E, L> rc_kmer) const
    {
        FwRcKmerCollector<E, L>{out}(pos, fw_kmer, rc_kmer);
        (*nested)();
    }
};

// -------------------------------------------------------------------------------------------------
//     Checks
// -------------------------------------------------------------------------------------------------

// Checks `collect` on `seq` against the oracle for every k from `k_min`, as
// check_fw_rc_oracle_runs() does, with each chunk size of `ChunkSizes`, and that the first runs of
// all chunk sizes are the same. Stops at the first k that fails.
template <
    fisk::Encoding E, fisk::Layout L, bool Checked, typename ChunkSizes, typename Collect
>
inline void check_fw_rc_chunked_sequence(
    std::string const& seq, Collect const& collect, std::size_t k_min = 1
) {
    for (std::size_t k = k_min; k <= 32 && !fisk_testing::detail::current_test_failed(); ++k) {
        auto const fw = Checked
            ? oracle_kmers_skipping_invalid<E, L>(seq, k)
            : oracle_kmers_all_windows<E, L>(seq, k);
        auto const rc = Checked
            ? oracle_rc_kmers_skipping_invalid<E, L>(seq, k)
            : oracle_rc_kmers_all_windows<E, L>(seq, k);
        std::optional<FwRcKmers> first;
        for_each_fw_rc_chunk_size(ChunkSizes{}, [&](auto chunk_size) {
            constexpr std::size_t ChunkSize = decltype(chunk_size)::value;
            auto const runs = collect.template operator()<E, L, ChunkSize>(seq, k);
            check_fw_rc_runs(fw, rc, k, runs);
            if (!first) {
                first = runs.front();
            } else {
                EXPECT_EQ(runs.front().positions, first->positions);
                EXPECT_EQ(runs.front().fw_values, first->fw_values);
                EXPECT_EQ(runs.front().rc_values, first->rc_values);
            }
        });
    }
}

// Checks `collect` against the oracle under the conventions of `E` and `L`, for each chunk size of
// `ChunkSizes`: on the sequences of the checks of the loops, see check_fw_rc_oracle(), checked
// also on those around the ends of the chunks, and unchecked on the long ones, for k from 29 on.
// For the other Encoding, on fewer of them, see check_fw_rc_oracle_short().
template <
    fisk::Encoding E, fisk::Layout L, bool Checked, typename ChunkSizes, typename Collect
>
inline void check_fw_rc_chunked_oracle(Collect const& collect)
{
    auto const& seqs = Checked ? fw_rc_checked_sequences() : fw_rc_unchecked_sequences();
    if constexpr (E == fisk::Encoding::kACGT) {
        for (auto const& seq : seqs) {
            check_fw_rc_chunked_sequence<E, L, Checked, ChunkSizes>(seq, collect);
        }
        if constexpr (Checked) {
            for (auto const& seq : fw_rc_chunk_edge_sequences()) {
                check_fw_rc_chunked_sequence<E, L, Checked, ChunkSizes>(seq, collect);
            }
        } else {
            for (auto const& seq : fw_rc_long_sequences()) {
                check_fw_rc_chunked_sequence<E, L, Checked, ChunkSizes>(seq, collect, 29);
            }
        }
    } else {
        for (std::size_t i = 0; i < seqs.size(); i += seqs[i].size() <= 100 ? 1u : 7u) {
            check_fw_rc_chunked_sequence<E, L, Checked, ChunkSizes>(seqs[i], collect);
        }
    }
}

// Checks the symmetry of the strands through `collect`, as check_fw_rc_symmetry() does for the
// loops, for each chunk size of `ChunkSizes`. Unchecked, also that the reverse complement is an
// involution: the reverse complements of all windows of a sequence spell its reverse complement,
// and those of that spell the sequence again.
template <
    fisk::Encoding E, fisk::Layout L, bool Checked, typename ChunkSizes, typename Collect
>
inline void check_fw_rc_chunked_symmetry(Collect const& collect)
{
    auto const& seqs = Checked ? fw_rc_checked_sequences() : fw_rc_unchecked_sequences();
    for (std::size_t i = 0; i < seqs.size(); i += 3) {
        std::string upper = seqs[i];
        for (char& c : upper) {
            c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        }
        std::string const rc_seq = oracle_reverse_complement_string(upper);
        std::size_t const n = upper.size();
        for (std::size_t k = 1; k <= 32 && k <= n; ++k) {
            for_each_fw_rc_chunk_size(ChunkSizes{}, [&](auto chunk_size) {
                constexpr std::size_t ChunkSize = decltype(chunk_size)::value;
                if (fisk_testing::detail::current_test_failed()) {
                    return;
                }
                auto const collect_ = [&](std::string const& seq) {
                    return collect.template operator()<E, L, ChunkSize>(seq, k).front();
                };
                FwRcKmers const a = collect_(seqs[i]);
                FwRcKmers const b = collect_(rc_seq);
                EXPECT_EQ(a.positions.size(), b.positions.size());
                std::size_t const m = std::min(a.positions.size(), b.positions.size());
                for (std::size_t j = 0; j < m && a.positions.size() == b.positions.size(); ++j) {
                    EXPECT_EQ(b.positions[j], n - k - a.positions[m - 1 - j]);
                    EXPECT_EQ(b.rc_values[j], a.fw_values[m - 1 - j]);
                    EXPECT_EQ(b.fw_values[j], a.rc_values[m - 1 - j]);
                }
                if constexpr (!Checked) {
                    std::string const spelled = fw_rc_spelled_reverse_complement<E, L>(a, n, k);
                    EXPECT_EQ(spelled, rc_seq);
                    FwRcKmers const c = collect_(spelled);
                    std::string const again = fw_rc_spelled_reverse_complement<E, L>(c, n, k);
                    EXPECT_EQ(again, upper);
                }
            });
        }
    }
}

// Checks that the forward k-mers of `collect` are those of the forward function `forward`, called
// as `forward.template operator()<E, L, ChunkSize>(seq, k)`, which returns them as the forward
// values of a FwRcKmers with their positions, for each chunk size of `ChunkSizes`.
template <
    fisk::Encoding E, fisk::Layout L, bool Checked, typename ChunkSizes, typename Collect,
    typename Forward
>
inline void check_fw_rc_chunked_forward_unchanged(Collect const& collect, Forward const& forward)
{
    auto const& seqs = Checked ? fw_rc_checked_sequences() : fw_rc_unchecked_sequences();
    for (std::size_t i = 0; i < seqs.size(); i += 3) {
        for (std::size_t k = 1; k <= 32 && !fisk_testing::detail::current_test_failed(); ++k) {
            for_each_fw_rc_chunk_size(ChunkSizes{}, [&](auto chunk_size) {
                constexpr std::size_t ChunkSize = decltype(chunk_size)::value;
                FwRcKmers const expected
                    = forward.template operator()<E, L, ChunkSize>(seqs[i], k);
                for (auto const& run : collect.template operator()<E, L, ChunkSize>(seqs[i], k)) {
                    EXPECT_EQ(run.fw_values, expected.fw_values);
                    if (run.with_positions) {
                        EXPECT_EQ(run.positions, expected.positions);
                    }
                }
            });
        }
    }
}

// Checks a nested call under the conventions of `E` and `L`: `run(seq, k, callback, scratch...)`
// runs the function under test on `seq` with a callback of single pairs of k-mers, with its
// thread-local buffers when called without `scratch`, and with the given buffers otherwise. A run
// with the thread-local buffers on one sequence has a callback that runs the function with
// `scratch` on another sequence at each call, as the overloads that take them allow. Both runs
// have to give the k-mers of the oracle: a nested run that wrote into the thread-local buffers
// would change those of the outer run, as it reads them. The sequences have invalid characters,
// which the functions for unchecked input encode as some nucleotide.
template <fisk::Encoding E, fisk::Layout L, bool Checked, typename Run, typename... Scratch>
inline void check_fw_rc_chunked_nested(Run const& run, Scratch&... scratch)
{
    fisk::Splitmix64 rng(14023);
    std::string outer_seq = random_sequence(rng, 150);
    std::string inner_seq = random_sequence(rng, 100);
    inject_invalid(outer_seq, rng, 0.05, kHandPickedInvalid);
    inject_invalid(inner_seq, rng, 0.05, kHandPickedInvalid);
    auto const fw_ = [](std::string const& seq, std::size_t k) {
        return Checked
            ? oracle_kmers_skipping_invalid<E, L>(seq, k)
            : oracle_kmers_all_windows<E, L>(seq, k);
    };
    auto const rc_ = [](std::string const& seq, std::size_t k) {
        return Checked
            ? oracle_rc_kmers_skipping_invalid<E, L>(seq, k)
            : oracle_rc_kmers_all_windows<E, L>(seq, k);
    };
    for (std::size_t const k : {std::size_t{5}, std::size_t{31}}) {
        auto const inner_fw = fw_(inner_seq, k);
        auto const inner_rc = rc_(inner_seq, k);
        std::size_t inner_runs = 0;
        auto const nested = [&] {
            if (fisk_testing::detail::current_test_failed()) {
                return;
            }
            FwRcKmers inner;
            run(inner_seq, k, FwRcKmerCollector<E, L>{&inner}, scratch...);
            check_fw_rc_runs(inner_fw, inner_rc, k, {inner});
            ++inner_runs;
        };
        FwRcKmers outer;
        run(outer_seq, k, FwRcNestingCollector<E, L, decltype(nested)>{&outer, &nested});
        check_fw_rc_runs(fw_(outer_seq, k), rc_(outer_seq, k), k, {outer});
        EXPECT_EQ(inner_runs, outer.positions.size());
    }
}

// Checks that the overloads that take buffers use them, under the conventions of `E` and `L`:
// `run(seq, k, callback, buffers...)` runs the function under test as for
// check_fw_rc_chunked_nested(), with the chunk size `ChunkSize`, and the buffers are those of
// FwRcChunkedBuffers (complement_views.hpp), of the functions from packed input with `Packed`.
// Filled with other sequences before each run with them, they have to hold its last chunk after
// it, and still after a run with the thread-local buffers on another sequence. The runs with them
// have to give the k-mers of the oracle, on sequences around one and two chunks long with invalid
// characters, and an invalid k throws with them as well.
template <
    fisk::Encoding E, fisk::Layout L, bool Checked, bool Packed, std::size_t ChunkSize,
    typename Run
>
inline void check_fw_rc_chunked_buffers(Run const& run)
{
    fisk::Splitmix64 rng(14024);
    FwRcChunkedBuffers<E, L, Checked, Packed> buffers;
    std::string const other = random_sequence(rng, 3 * ChunkSize + 40);
    for (std::size_t const len : {
        std::size_t{1}, ChunkSize - 1, ChunkSize, ChunkSize + 1, 2 * ChunkSize + 33,
        std::size_t{150}
    }) {
        std::string seq = random_sequence(rng, len);
        inject_invalid(seq, rng, 0.03, kHandPickedInvalid);
        check_fw_rc_oracle_runs<E, L, Checked>(seq, [&](std::size_t k) {
            buffers.fill(rng);
            std::vector<FwRcKmers> runs(1);
            buffers.apply([&](auto&... b) {
                run(seq, k, FwRcKmerCollector<E, L>{&runs[0]}, b...);
            });
            buffers.template check<ChunkSize>(seq, k);
            FwRcKmers ignored;
            run(other, k, FwRcKmerCollector<E, L>{&ignored});
            buffers.template check<ChunkSize>(seq, k);
            return runs;
        });
    }
    buffers.apply([&](auto&... b) {
        check_invalid_k_throws(32, [&](std::string const& seq, std::size_t k) {
            FwRcKmers ignored;
            run(seq, k, FwRcKmerCollector<E, L>{&ignored}, b...);
        });
    });
}

// Checks the function under test with buffers that have not been used before, so that their
// storage has the size of their first chunk, and the reads and writes past it show under a
// sanitizer: `run(seq, k, callback, buffers...)` runs it as for check_fw_rc_chunked_buffers(),
// with the chunk size `ChunkSize`, once with new buffers of FwRcChunkedBuffers, and once on a new
// thread with the thread-local buffers of that thread, against the oracle, on sequences of the
// lengths `32 * m - 1`, `32 * m`, and `32 * m + 1` for `m` in [1, 4], with invalid characters.
template <
    fisk::Encoding E, fisk::Layout L, bool Checked, bool Packed, std::size_t ChunkSize,
    typename Run
>
inline void check_fw_rc_chunked_fresh_buffers(Run const& run)
{
    fisk::Splitmix64 rng(14027 + ChunkSize);
    for (std::size_t m = 1; m <= 4; ++m) {
        for (std::size_t const len : {32 * m - 1, 32 * m, 32 * m + 1}) {
            std::string seq = random_sequence(rng, len);
            inject_invalid(seq, rng, 0.03, kHandPickedInvalid);
            check_fw_rc_oracle_runs<E, L, Checked>(seq, [&](std::size_t k) {
                std::vector<FwRcKmers> runs(2);
                FwRcChunkedBuffers<E, L, Checked, Packed> buffers;
                buffers.apply([&](auto&... b) {
                    run(seq, k, FwRcKmerCollector<E, L>{&runs[0]}, b...);
                });
                buffers.template check<ChunkSize>(seq, k);
                std::thread([&] {
                    run(seq, k, FwRcKmerCollector<E, L>{&runs[1]});
                }).join();
                return runs;
            });
        }
    }
}

// Checks the function under test in its call form without a chunk size, `run(seq, k, callback)`
// with a callback of single pairs of k-mers, whose default chunk size is `DefaultChunkSize`, under
// the conventions of `E` and `L`, against the oracle, for k 1, 17, and 32, on a sequence of two
// chunks, the second of 100 nucleotides. Checked, with invalid characters around the end of the
// first chunk.
template <
    fisk::Encoding E, fisk::Layout L, bool Checked, std::size_t DefaultChunkSize, typename Run
>
inline void check_fw_rc_chunked_default_chunk_size(Run const& run)
{
    fisk::Splitmix64 rng(14025);
    std::string seq = random_sequence(rng, DefaultChunkSize + 100);
    if constexpr (Checked) {
        inject_invalid(seq, rng, 0.001, kHandPickedInvalid);
        for (std::size_t const at : {
            DefaultChunkSize - 40, DefaultChunkSize - 3, DefaultChunkSize - 1, DefaultChunkSize,
            DefaultChunkSize + 2, DefaultChunkSize + 50
        }) {
            seq[at] = 'N';
        }
    }
    for (std::size_t const k : {std::size_t{1}, std::size_t{17}, std::size_t{32}}) {
        std::vector<FwRcKmers> runs(1);
        run(seq, k, FwRcKmerCollector<E, L>{&runs[0]});
        check_fw_rc_oracle_for_k<E, L, Checked>(seq, k, runs);
    }
}

// A nucleotide that is invalid only by its validity bit is invalid for the function for checked
// packed input, which never looks at the codes for validity, also next to the ends of its chunks;
// the function for unchecked input takes the same sequence, and ignores its validity bits, see
// check_checked_invalid_in_validity_only(). `run(packed, k, callback)` runs the function for
// unchecked or checked input, `Checked`, with chunks of 32 nucleotides, on a sequence packed with
// its validity, with a callback of single pairs of k-mers. One validity bit at a time is cleared,
// at the last or the first nucleotide of one of the first chunks.
template <fisk::Encoding E, fisk::Layout L, bool Checked, typename Run>
inline void check_fw_rc_chunked_invalid_in_validity_only(Run const& run)
{
    fisk::Splitmix64 rng(14026);
    std::string const seq = random_sequence(rng, 200);
    for (std::size_t const at : std::initializer_list<std::size_t>{31, 32, 63, 64, 95, 96}) {
        auto packed = fisk::pack_sequence_checked(seq, fisk::WordEncoderButterfly<E, L>{});
        auto const validity = packed.validity();
        validity[at / 8] = static_cast<std::uint8_t>(validity[at / 8] & ~(1u << (at % 8)));
        std::string marked = seq;
        marked[at] = 'N';
        check_fw_rc_oracle_runs<E, L, Checked>(Checked ? marked : seq, [&](std::size_t k) {
            std::vector<FwRcKmers> runs(1);
            run(packed, k, FwRcKmerCollector<E, L>{&runs[0]});
            return runs;
        });
    }
}

// All checks of `collect` against the oracle and of the symmetry, for both Encodings and Layouts,
// and that an invalid k throws.
template <bool Checked, typename ChunkSizes, typename Collect>
inline void check_fw_rc_chunked_all(Collect const& collect)
{
    using fisk::Encoding;
    using fisk::Layout;
    check_fw_rc_chunked_oracle<Encoding::kACGT, Layout::kMSB, Checked, ChunkSizes>(collect);
    check_fw_rc_chunked_oracle<Encoding::kACGT, Layout::kLSB, Checked, ChunkSizes>(collect);
    check_fw_rc_chunked_oracle<Encoding::kACTG, Layout::kMSB, Checked, ChunkSizes>(collect);
    check_fw_rc_chunked_oracle<Encoding::kACTG, Layout::kLSB, Checked, ChunkSizes>(collect);
    check_fw_rc_chunked_symmetry<Encoding::kACGT, Layout::kMSB, Checked, ChunkSizes>(collect);
    check_fw_rc_chunked_symmetry<Encoding::kACGT, Layout::kLSB, Checked, ChunkSizes>(collect);
    check_fw_rc_chunked_symmetry<Encoding::kACTG, Layout::kMSB, Checked, ChunkSizes>(collect);
    check_fw_rc_chunked_symmetry<Encoding::kACTG, Layout::kLSB, Checked, ChunkSizes>(collect);
    check_invalid_k_throws(32, [&](std::string const& seq, std::size_t k) {
        collect.template operator()<Encoding::kACGT, Layout::kMSB, 32>(seq, k);
    });
}
