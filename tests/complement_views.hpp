#pragma once

// Packed sequences with their complement buffer, as the extraction of the k-mers and spaced k-mers
// of both strands reads them, see fisk::detail::PackedSequenceWithComplement
// (sequence_pack/complement.hpp), for the tests of the loops of both strands.

#include <cstddef>
#include <cstdint>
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
        unsigned const unused_bits = Seq::layout == fisk::Layout::kMSB
            ? 0xFFu >> (2 * used)
            : (0xFFu << (2 * used)) & 0xFFu;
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
