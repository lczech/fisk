#pragma once

// Packed sequences with their complement buffer, as the extraction of the k-mers and spaced k-mers
// of both strands reads them, see fisk::detail::PackedSequenceWithComplement
// (sequence_pack/complement.hpp), for the tests of the loops of both strands, and the buffers of
// the functions that run these loops chunk by chunk, for the tests of those.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <type_traits>

#include "fisk/core/types.hpp"
#include "fisk/sequence_pack/complement.hpp"
#include "fisk/sequence_pack/pack_sequence.hpp"
#include "fisk/sequence_pack/word_encoder.hpp"
#include "fisk/simd/scalar.hpp"
#include "fisk/util/random.hpp"
#include "corpus.hpp"
#include "testing.hpp"

// =================================================================================================
//     Sequences with Their Complement Buffer
// =================================================================================================

// Sets every bit of the codes of `packed` after its length to one: the unused bits of its last
// byte, and its padding. The fw_rc loops then read codes there that are not zero, as they do in
// the chunks of a longer sequence.
template <fisk::PackedSequenceType Seq>
inline void fill_codes_beyond_length(Seq& packed)
{
    std::size_t const length = packed.length();
    if (length == 0) {
        return;
    }
    auto const codes = packed.codes();
    unsigned const used = static_cast<unsigned>(length % 4);
    if (used != 0) {
        unsigned unused_bits = 0;
        if constexpr (Seq::layout == fisk::Layout::kMSB) {
            unused_bits = 0xFFu >> (2 * used);
        } else if constexpr (Seq::layout == fisk::Layout::kLSB) {
            unused_bits = (0xFFu << (2 * used)) & 0xFFu;
        } else {
            static_assert(
                fisk::detail::dependent_false_v<Seq::layout>,
                "Unhandled Layout in fill_codes_beyond_length()"
            );
        }
        codes.back() = static_cast<std::uint8_t>(codes.back() | unused_bits);
    }
    for (std::size_t i = 0; i < Seq::codes_padding; ++i) {
        codes.data()[codes.size() + i] = 0xFF;
    }
}

// `seq` packed with its validity if `Checked`, and without otherwise.
template <fisk::Encoding E, fisk::Layout L, bool Checked>
inline auto pack_for_fw_rc(std::string const& seq)
{
    fisk::WordEncoderButterfly<E, L> const encoder;
    if constexpr (Checked) {
        return fisk::pack_sequence_checked(seq, encoder);
    } else {
        return fisk::pack_sequence_unchecked(seq, encoder);
    }
}

// Runs `check(view, packed)` with `seq` packed, see pack_for_fw_rc(), and its complement buffer as
// a PackedSequenceWithComplement `view`. The complement buffer is built from the codes of `seq`
// after a random prefix of `start` nucleotides, a multiple of 4, so that it is a range of a longer
// sequence whose positions line up with those of `seq`. With `fill_beyond_length`, the codes after
// the length of both are set, see fill_codes_beyond_length(). Once the test has a failure, this
// runs nothing, and the checks below stop at the first k that fails, so that a broken loop reports
// the k-mers of one sequence and one k, not those of all of them.
template <fisk::Encoding E, fisk::Layout L, bool Checked, typename Check>
inline void with_fw_rc_view(
    std::string const& seq, std::size_t start, bool fill_beyond_length, Check&& check
) {
    if (fisk_testing::detail::current_test_failed()) {
        return;
    }
    auto packed = pack_for_fw_rc<E, L, Checked>(seq);
    fisk::Splitmix64 rng(1 + start + 1000 * seq.size());
    auto const source = pack_for_fw_rc<E, L, Checked>(random_sequence(rng, start) + seq);
    fisk::PackedSequence<E, fisk::detail::complement_buffer_layout<L>> complement;
    fisk::detail::build_complement_buffer<fisk::SimdScalar>(
        source, start, seq.size(), complement
    );
    if (fill_beyond_length) {
        fill_codes_beyond_length(packed);
        fill_codes_beyond_length(complement);
    }
    using Seq = std::remove_cvref_t<decltype(packed)>;
    fisk::detail::PackedSequenceWithComplement<Seq> const view(packed, complement);
    check(view, packed);
}

// Runs `check(view)` with `seq` as a range of a longer sequence, as the extraction of both strands
// from packed input chunks it: `seq` after a random prefix of `start` nucleotides and before
// `suffix`, packed as pack_for_fw_rc() does, as a PackedSequenceRange of that, see
// fisk::detail::PackedSequenceRange (sequence_pack/complement.hpp), with its validity bits in
// place, and its complement buffer with the codes after its length set, see
// fill_codes_beyond_length(). The loops then read codes and validity bits of the suffix after the
// range, and set bits after the complement buffer. As with_fw_rc_view(), this runs nothing once
// the test has a failure.
template <fisk::Encoding E, fisk::Layout L, bool Checked, typename Check>
inline void with_fw_rc_range_view(
    std::string const& seq, std::size_t start, std::string const& suffix, Check&& check
) {
    if (fisk_testing::detail::current_test_failed()) {
        return;
    }
    fisk::Splitmix64 rng(2 + start + 1000 * seq.size());
    auto const source = pack_for_fw_rc<E, L, Checked>(random_sequence(rng, start) + seq + suffix);
    using Range = std::conditional_t<
        Checked, fisk::detail::PackedSequenceRangeWithValidity<E, L>,
        fisk::detail::PackedSequenceRange<E, L>
    >;
    Range const range(source, start, seq.size());
    fisk::PackedSequence<E, fisk::detail::complement_buffer_layout<L>> complement;
    fisk::detail::build_complement_buffer<fisk::SimdScalar>(range, 0, seq.size(), complement);
    fill_codes_beyond_length(complement);
    fisk::detail::PackedSequenceWithComplement<Range> const view(range, complement);
    check(view);
}

// =================================================================================================
//     Buffers of the Chunked Extraction
// =================================================================================================

// The code of nucleotide `i` of the packed `codes` of Layout `L`.
template <fisk::Layout L>
inline unsigned fw_rc_packed_code_at(std::span<std::uint8_t const> codes, std::size_t i)
{
    unsigned const byte = codes[i / 4];
    if constexpr (L == fisk::Layout::kMSB) {
        return (byte >> (6 - 2 * (i % 4))) & 3u;
    } else if constexpr (L == fisk::Layout::kLSB) {
        return (byte >> (2 * (i % 4))) & 3u;
    } else {
        static_assert(
            fisk::detail::dependent_false_v<L>, "Unhandled Layout in fw_rc_packed_code_at()"
        );
    }
}

// Checks that the packed sequence `got` holds the first `len` nucleotides of `expected`, and with
// validity bits, their validity, comparing the nucleotides rather than the bytes, whose bits after
// the length can differ.
template <fisk::PackedSequenceType Got, fisk::PackedSequenceType Expected>
inline void check_fw_rc_packed_prefix(Got const& got, Expected const& expected, std::size_t len)
{
    EXPECT_EQ(got.length(), len);
    if (got.length() != len || expected.length() < len) {
        return;
    }
    std::size_t mismatches = 0;
    for (std::size_t i = 0; i < len; ++i) {
        mismatches += fw_rc_packed_code_at<Got::layout>(got.codes(), i)
            != fw_rc_packed_code_at<Expected::layout>(expected.codes(), i);
        if constexpr (fisk::PackedSequenceWithValidityType<Got>) {
            auto const bit = [i](auto const& seq) {
                return (static_cast<unsigned>(seq.validity()[i / 8]) >> (i % 8)) & 1u;
            };
            mismatches += bit(got) != bit(expected);
        }
    }
    EXPECT_EQ(mismatches, std::size_t{0});
}

// The buffers of the overloads that take them: from ASCII input, `Packed` false, the scratch, with
// validity if `Checked`, and the complement scratch; from packed input, the complement scratch.
// fill() sets them to the packing of random sequences, so that check() can tell that a run wrote
// them: after a run with a chunk size `ChunkSize` on `seq` with k-mers or masks of span `span_k`,
// they hold the last chunk, the one at the largest multiple of the chunk size from which a window
// fits.
template <fisk::Encoding E, fisk::Layout L, bool Checked, bool Packed>
struct FwRcChunkedBuffers
{
    static constexpr fisk::Layout Lc = fisk::detail::complement_buffer_layout<L>;
    using Scratch = std::conditional_t<
        Checked, fisk::PackedSequenceWithValidity<E, L>, fisk::PackedSequence<E, L>
    >;
    Scratch scratch;
    fisk::ComplementScratch<E, L> complement;

    void fill(fisk::Splitmix64& rng)
    {
        std::string garbage = random_sequence(rng, 211);
        inject_invalid(garbage, rng, 0.1, kHandPickedInvalid);
        scratch = pack_for_fw_rc<E, L, Checked>(garbage);
        complement = fisk::pack_sequence_unchecked(
            random_sequence(rng, 211, "ACGT"), fisk::WordEncoderButterfly<E, Lc>{}
        );
    }

    // Calls `f(buffers...)` with the buffers that the overloads take.
    template <typename F>
    void apply(F&& f)
    {
        if constexpr (Packed) {
            f(complement);
        } else {
            f(scratch, complement);
        }
    }

    template <std::size_t ChunkSize>
    void check(std::string const& seq, std::size_t span_k) const
    {
        if (seq.size() < span_k) {
            return;
        }
        std::size_t const last = (seq.size() - span_k) / ChunkSize * ChunkSize;
        std::size_t const len = std::min(last + ChunkSize + span_k - 1, seq.size()) - last;
        auto const chunk = pack_for_fw_rc<E, L, Checked>(seq.substr(last, len));
        if constexpr (!Packed) {
            check_fw_rc_packed_prefix(scratch, chunk, len);
        }
        fisk::ComplementScratch<E, L> expected;
        fisk::detail::build_complement_buffer<fisk::SimdScalar>(chunk, 0, len, expected);
        check_fw_rc_packed_prefix(complement, expected, len);
    }
};
