#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>

#include "fisk/util/intrinsics.hpp"
#include "fisk/simd/scalar.hpp"
#include "fisk/core/types.hpp"
#include "fisk/sequence_pack/word_encoder.hpp"

namespace fisk {

// =================================================================================================
//     Pack Sequence
// =================================================================================================

// -----------------------------------------------------------------------------
//     Chunk Write Helper
// -----------------------------------------------------------------------------

namespace detail {

/**
 * @brief Write the packed nucleotides of one encoder call to `dest`, respecting `L`.
 */
template <Layout L, int Bytes = 2>
inline void write_two_bit_chunk(char* dest, std::uint64_t value) noexcept
{
    // Each word encoder packs 8 nucleotides (16 bits) into the low bits of its return value. A byte
    // is the smallest addressable unit of PackedSequence's storage, so those 16 bits become 2
    // sequential output bytes. For `kLSB`, the encoder already produces those 2 bytes in the
    // right relative order for free (the first of the 8 nucleotides ends up in the low bits of the
    // first byte, and so on); for `kMSB`, the two bytes come out address-reversed relative to
    // nucleotide order (the byte holding the later 4 nucleotides lands first), so they need a
    // fix-up swap before the sequential write.
    //
    // `Bytes` (1 or 2) is a template parameter rather than a runtime one so that the hot full-chunk
    // call sites below (always 2) keep a fixed-width store with no added branch; only the ragged
    // tail chunk (<=4 real nucleotides) ever instantiates the 1-byte write, and byte 0 -- the first
    // of the two output bytes post-swap -- is the one holding those nucleotides in both layouts.

    static_assert(Bytes == 1 || Bytes == 2, "write_two_bit_chunk() only supports 1 or 2 bytes");
    assert(dest != nullptr);
    assert(value <= 0xFFFF);
    std::uint16_t v16 = static_cast<std::uint16_t>(value);
    if constexpr (L == Layout::kMSB) {
        v16 = byte_swap_16(v16);
    } else if constexpr (L == Layout::kLSB) {
        // The bytes are already in output order.
    } else {
        static_assert(dependent_false_v<L>, "Unhandled Layout in write_two_bit_chunk()");
    }
    std::memcpy(dest, &v16, Bytes);
}

} // namespace detail

// -----------------------------------------------------------------------------
//     Pack Loop
// -----------------------------------------------------------------------------

namespace detail {

/**
 * @brief Encoders that name an encoder of half the step, see NarrowerWordEncoder.
 */
template <typename Encoder>
concept WordEncoderWithNarrower = requires {
    typename NarrowerWordEncoder<Encoder>::type;
};

/**
 * @brief Encoders whose narrower encoder is the same one with half as many vectors of the same
 * arch, see NarrowerWordEncoder.
 */
template <typename Encoder>
concept WordEncoderWithFewerVectors = WordEncoderWithNarrower<Encoder> && requires {
    requires Encoder::vectors > 1;
};

/**
 * @brief Pack the `Encoder::lanes` full 8-nucleotide chunks of `seq` from byte offset `off` on,
 * in one step of `encoder`.
 */
template <bool WithValidity, typename Encoder>
FISK_ALWAYS_INLINE
inline void pack_step(
    std::string_view seq, Encoder const& encoder, std::size_t off, char* out_bytes,
    std::uint8_t* valid
) {
    auto const x = Encoder::load_unaligned(seq.data() + off);
    Encoder::store_packed(encoder(x), out_bytes + off / 4);
    if constexpr (WithValidity) {
        Encoder::store_valid_bits(x, valid + off / 8);
    }
}

/**
 * @brief Pack the `rest` bytes of `seq` before `words_end` in one step that ends there, of the
 * encoder of the fewest vectors whose step covers them, see NarrowerWordEncoder.
 *
 * The step overlaps the previous one, whose chunks it packs again into the same bytes.
 */
template <bool WithValidity, typename Encoder>
FISK_ALWAYS_INLINE
inline void pack_covering_step(
    std::string_view seq, Encoder const& encoder, std::size_t rest, std::size_t words_end,
    char* out_bytes, std::uint8_t* valid
) {
    if constexpr (WordEncoderWithFewerVectors<Encoder>) {
        using Narrower = typename NarrowerWordEncoder<Encoder>::type;
        if (rest <= Narrower::lanes * 8) {
            pack_covering_step<WithValidity>(seq, Narrower{}, rest, words_end, out_bytes, valid);
            return;
        }
    }
    pack_step<WithValidity>(seq, encoder, words_end - Encoder::lanes * 8, out_bytes, valid);
}

/**
 * @brief Pack the full 8-nucleotide chunks of `seq` in steps of `encoder`, and return the byte
 * offset up to which they are packed.
 *
 * A sequence shorter than one step is packed by the narrower encoder, if any, see
 * NarrowerWordEncoder. Otherwise, the full steps are followed by one step that ends at the last
 * full chunk, see pack_covering_step(). What remains are the chunks of sequences shorter than one
 * step of the narrowest encoder.
 */
template <bool WithValidity, typename Encoder>
FISK_ALWAYS_INLINE
inline std::size_t pack_steps(
    std::string_view seq, Encoder const& encoder, char* out_bytes, std::uint8_t* valid
) {
    constexpr std::size_t step_bytes = Encoder::lanes * 8;
    std::size_t const seq_len = seq.size();
    if constexpr (WordEncoderWithNarrower<Encoder>) {
        if (seq_len < step_bytes) {
            using Narrower = typename NarrowerWordEncoder<Encoder>::type;
            return pack_steps<WithValidity>(seq, Narrower{}, out_bytes, valid);
        }
    }

    std::size_t i = 0;
    for (; i + step_bytes <= seq_len; i += step_bytes) {
        pack_step<WithValidity>(seq, encoder, i, out_bytes, valid);
    }
    std::size_t const words_end = seq_len - (seq_len % 8);
    if (i < words_end && words_end >= step_bytes) {
        pack_covering_step<WithValidity>(seq, encoder, words_end - i, words_end, out_bytes, valid);
        i = words_end;
    }
    return i;
}

/**
 * @brief Pack `seq` into the codes at `codes`, and with `WithValidity`, also its validity bits
 * into `valid`.
 *
 * The loop shared by pack_sequence_unchecked() and pack_sequence_checked(). `codes` has to hold
 * `ceil(seq.size() / 4)` bytes, all of which are written, including the unused bits of the last
 * one. Without `WithValidity`, `valid` is unused and may be null. With it, `valid` has to hold
 * `ceil(seq.size() / 8)` bytes, all of which are written as well.
 */
template <bool WithValidity, WordEncoder Encoder>
FISK_ALWAYS_INLINE
inline void pack_sequence_loop(
    std::string_view seq,
    Encoder const& encoder,
    std::uint8_t* codes,
    std::uint8_t* valid
) {
    constexpr Layout layout = Encoder::layout;

    std::size_t const seq_len = seq.size();
    char* const out_bytes = reinterpret_cast<char*>(codes);
    char const* const data = seq.data();

    // Read the 8-byte chunk starting at seq byte offset `off`.
    auto read_chunk = [data](std::size_t off) -> std::uint64_t {
        std::uint64_t word;
        std::memcpy(&word, data + off, 8);
        return word;
    };

    // byte offset into seq. Each 8 bytes of it give one byte of validity bits, at offset `i / 8`.
    std::size_t i = 0;

    // End of the full 8-nucleotide chunks.
    std::size_t const words_end = seq_len - (seq_len % 8);

    // The main work for encoders with more than one lane: all full 8-nucleotide chunks of sequences
    // of at least one step, `lanes` of them at a time, and of shorter ones with the narrower
    // encoders, see pack_steps(). What they leave is at most the last nucleotides that do not fill
    // a chunk.
    if constexpr (Encoder::lanes > 1) {
        i = pack_steps<WithValidity>(seq, encoder, out_bytes, valid);
    }

    // Full 8-nucleotide chunks one at a time: all of them for encoders on SimdScalar, and those of
    // sequences shorter than one step of the narrowest encoder for the others. As the remainder
    // below, this is scalar code for the codes as well as the validity.
    for (; i < words_end; i += 8) {
        std::uint64_t const word = read_chunk(i);
        write_two_bit_chunk<layout>(out_bytes + i / 4, encoder(word));
        if constexpr (WithValidity) {
            valid[i / 8] = static_cast<std::uint8_t>(valid_nucleotide_bits<SimdScalar>(word));
        }
    }

    // Remaining < 8 nucleotides: the last 8 bytes of the sequence, shifted down to the nucleotides
    // that remain, with zeros above them. If the sequence is shorter than that, they are copied
    // instead. A remainder of at most 4 nucleotides writes only its one byte of codes, as the byte
    // after it is not part of `codes`. Zero gets code 0 and is not a valid nucleotide, which keeps
    // the bits beyond the end zero.
    if (i < seq_len) {
        std::size_t const remaining = seq_len - i;
        std::uint64_t word = 0;
        if (seq_len >= 8) {
            word = read_chunk(seq_len - 8) >> (8 * (8 - remaining));
        } else {
            std::memcpy(&word, data + i, remaining);
        }
        if (remaining <= 4) {
            write_two_bit_chunk<layout, 1>(out_bytes + i / 4, encoder(word));
        } else {
            write_two_bit_chunk<layout, 2>(out_bytes + i / 4, encoder(word));
        }
        if constexpr (WithValidity) {
            valid[i / 8] = static_cast<std::uint8_t>(valid_nucleotide_bits<SimdScalar>(word));
        }
    }
}

} // namespace detail

// -----------------------------------------------------------------------------
//     Pack Sequence Unchecked
// -----------------------------------------------------------------------------

/**
 * @brief Pack a whole ASCII sequence into a PackedSequence, reusing existing storage.
 *
 * Processes the sequence in 8-byte chunks via `encoder` (see word_encoder.hpp), writing
 * each chunk's 16-bit result to its 2 sequential output bytes at `out.codes()[i/4 .. i/4+1]`, where
 * `i` is the chunk's starting byte offset into `seq` (see write_two_bit_chunk() for the per-byte
 * ordering). Encoders with more than one lane process `lanes` chunks at once, including the last
 * full chunks, in a step that overlaps the previous one. Encoders with a narrower encoder pack
 * short sequences and that last step with it, see NarrowerWordEncoder.
 *
 * `Encoder::encoding` and `Encoder::layout` (see Encoding and Layout in core/types.hpp) select
 * the out type. Passing an encoder whose encoding or layout differs from `out`'s is a compile
 * error. A PackedSequenceWithValidity is not taken, so that its validity cannot go stale; see
 * pack_sequence_checked() for it.
 *
 * Forced inline, as the compilers otherwise tend to keep this out of line, where they optimize
 * the loops less well for the given encoder.
 */
template <WordEncoder Encoder>
FISK_ALWAYS_INLINE
inline void pack_sequence_unchecked(
    std::string_view seq,
    Encoder const& encoder,
    PackedSequence<Encoder::encoding, Encoder::layout>& out
) {
    // The storage of `out` is reused, without clearing the codes, which are all written below.
    out.resize(seq.size());
    detail::pack_sequence_loop<false>(seq, encoder, out.codes().data(), nullptr);
}

/**
 * @brief Pack a whole ASCII sequence into a freshly allocated PackedSequence.
 *
 * Convenience wrapper around the in-place overload above. Prefer that overload directly when
 * packing many sequences in a loop (e.g. in a benchmark), reusing one PackedSequence across
 * calls, to avoid attributing repeated heap allocation to whatever is being measured.
 */
template <WordEncoder Encoder>
inline PackedSequence<Encoder::encoding, Encoder::layout> pack_sequence_unchecked(
    std::string_view seq,
    Encoder const& encoder
) {
    PackedSequence<Encoder::encoding, Encoder::layout> out;
    pack_sequence_unchecked(seq, encoder, out);
    return out;
}

// -----------------------------------------------------------------------------
//     Pack Sequence Checked
// -----------------------------------------------------------------------------

/**
 * @brief Pack a whole ASCII sequence into a PackedSequenceWithValidity, reusing existing storage.
 *
 * As pack_sequence_unchecked(), and also records which characters are valid nucleotides, from the
 * same loads of the input, see `store_valid_bits()` of the word encoders.
 */
template <WordEncoder Encoder>
FISK_ALWAYS_INLINE
inline void pack_sequence_checked(
    std::string_view seq,
    Encoder const& encoder,
    PackedSequenceWithValidity<Encoder::encoding, Encoder::layout>& out
) {
    out.resize(seq.size());
    detail::pack_sequence_loop<true>(seq, encoder, out.codes().data(), out.validity().data());
}

/**
 * @brief Pack a whole ASCII sequence into a freshly allocated PackedSequenceWithValidity.
 *
 * Convenience wrapper around the in-place overload above, see pack_sequence_unchecked().
 */
template <WordEncoder Encoder>
inline PackedSequenceWithValidity<Encoder::encoding, Encoder::layout> pack_sequence_checked(
    std::string_view seq,
    Encoder const& encoder
) {
    PackedSequenceWithValidity<Encoder::encoding, Encoder::layout> out;
    pack_sequence_checked(seq, encoder, out);
    return out;
}

// -----------------------------------------------------------------------------
//     Pack Sequence with the Default Word Encoder
// -----------------------------------------------------------------------------

/**
 * @brief Pack a whole ASCII sequence into a PackedSequence, with DefaultWordEncoder, reusing
 * existing storage.
 */
template <Encoding E, Layout L>
inline void pack_sequence_unchecked(std::string_view seq, PackedSequence<E, L>& out)
{
    pack_sequence_unchecked(seq, DefaultWordEncoder<E, L>{}, out);
}

/**
 * @brief Pack a whole ASCII sequence into a freshly allocated PackedSequence, with
 * DefaultWordEncoder.
 */
template <Encoding E, Layout L>
inline PackedSequence<E, L> pack_sequence_unchecked(std::string_view seq)
{
    return pack_sequence_unchecked(seq, DefaultWordEncoder<E, L>{});
}

/**
 * @brief Pack a whole ASCII sequence into a PackedSequenceWithValidity, with DefaultWordEncoder,
 * reusing existing storage.
 */
template <Encoding E, Layout L>
inline void pack_sequence_checked(std::string_view seq, PackedSequenceWithValidity<E, L>& out)
{
    pack_sequence_checked(seq, DefaultWordEncoder<E, L>{}, out);
}

/**
 * @brief Pack a whole ASCII sequence into a freshly allocated PackedSequenceWithValidity, with
 * DefaultWordEncoder.
 */
template <Encoding E, Layout L>
inline PackedSequenceWithValidity<E, L> pack_sequence_checked(std::string_view seq)
{
    return pack_sequence_checked(seq, DefaultWordEncoder<E, L>{});
}

// -----------------------------------------------------------------------------
//     Pack Sequence
// -----------------------------------------------------------------------------

/**
 * @brief Pack a whole ASCII sequence into a freshly allocated PackedSequence or
 * PackedSequenceWithValidity, with DefaultWordEncoder.
 *
 * The InputCheck is a template argument, as for for_each_kmer(): kUnchecked returns a
 * PackedSequence, via pack_sequence_unchecked(), and kChecked a PackedSequenceWithValidity, via
 * pack_sequence_checked():
 *
 *     using namespace fisk;
 *     auto const packed = pack_sequence<InputCheck::kChecked, Encoding::kACGT, Layout::kMSB>(seq);
 *
 * @tparam C InputCheck: kChecked also records which characters are valid nucleotides; kUnchecked
 *         leaves the codes of characters other than ACGT unspecified.
 * @tparam E Encoding of the codes.
 * @tparam L Layout of the codes.
 */
template <InputCheck C, Encoding E, Layout L>
inline auto pack_sequence(std::string_view seq)
{
    if constexpr (C == InputCheck::kUnchecked) {
        return pack_sequence_unchecked<E, L>(seq);
    } else if constexpr (C == InputCheck::kChecked) {
        return pack_sequence_checked<E, L>(seq);
    } else {
        static_assert(detail::dependent_false_v<C>, "Unhandled InputCheck in pack_sequence()");
    }
}

/**
 * @brief Pack a whole ASCII sequence into a PackedSequence, with DefaultWordEncoder, reusing
 * existing storage.
 *
 * As for for_each_kmer(), the type of `out` gives the InputCheck, which can be left out.
 */
template <InputCheck C = InputCheck::kUnchecked, Encoding E, Layout L>
inline void pack_sequence(std::string_view seq, PackedSequence<E, L>& out)
{
    detail::packed_sequence_unchecked_assert<C>();
    pack_sequence_unchecked(seq, out);
}

/**
 * @brief Pack a whole ASCII sequence into a PackedSequenceWithValidity, with DefaultWordEncoder,
 * reusing existing storage.
 *
 * As for for_each_kmer(), the type of `out` gives the InputCheck, which can be left out.
 */
template <InputCheck C = InputCheck::kChecked, Encoding E, Layout L>
inline void pack_sequence(std::string_view seq, PackedSequenceWithValidity<E, L>& out)
{
    detail::packed_sequence_checked_assert<C>();
    pack_sequence_checked(seq, out);
}

} // namespace fisk
