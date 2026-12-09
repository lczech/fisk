#pragma once

#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

#include "fisk/util/intrinsics.hpp"
#include "fisk/simd/simd.hpp"
#include "fisk/core/kmer.hpp"
#include "fisk/core/types.hpp"

namespace fisk {

// =================================================================================================
//     Complement Buffer
// =================================================================================================

// The extraction of the k-mers of both strands runs the forward extraction on two packed buffers at
// the same positions: the forward codes, and their complement buffer. The complement buffer of a
// range of a packed sequence holds the complement of each of its nucleotides at the position of
// the nucleotide, in the opposite Layout: each byte is the byte of the forward codes, with its four
// codes in reverse order and complemented. Read in the opposite Layout, the k-mer at `q` of the
// complement buffer then is the reverse complement of the forward k-mer at `q`, bit for bit: for
// kMSB, the reverse complement has the complement of nucleotide `q + i` at bits `2 * i`, which is
// where the kLSB k-mer at `q` of the complement buffer has nucleotide `q + i` of it, and the other
// way round for kLSB.

// -----------------------------------------------------------------------------
//     Bytes of the Complement Buffer
// -----------------------------------------------------------------------------

namespace detail {

/**
 * @brief The Layout of the complement buffer of a sequence of Layout `L`: the opposite one.
 */
template <Layout L>
inline constexpr Layout complement_buffer_layout = [] {
    if constexpr (L == Layout::kMSB) {
        return Layout::kLSB;
    } else if constexpr (L == Layout::kLSB) {
        return Layout::kMSB;
    } else {
        static_assert(dependent_false_v<L>, "Unhandled Layout in complement_buffer_layout");
        return L;
    }
}();

/**
 * @brief The bytes of the complement buffer of the eight bytes of codes of Encoding `E` in `word`:
 * the four codes of each byte in reverse order, and complemented.
 *
 * Swaps the nibbles of each byte, then the two codes within each nibble. Works for both Layouts,
 * as it only reverses the order of the codes within each byte.
 */
template <Encoding E>
inline constexpr std::uint64_t complement_buffer_word(std::uint64_t word) noexcept
{
    constexpr std::uint64_t nibbles = 0x0F0F0F0F0F0F0F0FULL;
    constexpr std::uint64_t codes = 0x3333333333333333ULL;
    word = ((word >> 4) & nibbles) | ((word & nibbles) << 4);
    word = ((word >> 2) & codes) | ((word & codes) << 2);
    return word ^ complement_xor<E>();
}

// The two tables of the lookup of build_complement_buffer(): for each value of the low nibble of a
// byte of codes, the high nibble of its byte of the complement buffer, and for each value of the
// high nibble, the low one.
template <Encoding E>
inline constexpr std::array<std::uint8_t, 16> complement_buffer_low_nibble_table = [] {
    std::array<std::uint8_t, 16> table{};
    for (std::uint64_t nibble = 0; nibble < table.size(); ++nibble) {
        table[nibble] = static_cast<std::uint8_t>(complement_buffer_word<E>(nibble) & 0xF0);
    }
    return table;
}();

template <Encoding E>
inline constexpr std::array<std::uint8_t, 16> complement_buffer_high_nibble_table = [] {
    std::array<std::uint8_t, 16> table{};
    for (std::uint64_t nibble = 0; nibble < table.size(); ++nibble) {
        table[nibble] = static_cast<std::uint8_t>(complement_buffer_word<E>(nibble << 4) & 0x0F);
    }
    return table;
}();

} // namespace detail

// -----------------------------------------------------------------------------
//     Build the Complement Buffer
// -----------------------------------------------------------------------------

namespace detail {

/**
 * @brief Build the complement buffer of the `len` nucleotides from nucleotide `start` of `seq` into
 * `out`, see above.
 *
 * `start` has to be a multiple of 4, so that the range starts at a byte of the codes, and the range
 * has to be within `seq`. `out` is resized to `len`, with the unused bits of its last byte zero,
 * also where the codes of `seq` go on after the range.
 *
 * Archs with a byte shuffle, see SimdArchWithByteShuffle, look up the two nibbles of each byte in
 * a table each, which places their codes in reverse order and complemented into the other nibble.
 * The other archs, and the bytes after the last full vector, use shifts and masks on 64-bit words,
 * see complement_buffer_word().
 *
 * Out of line, as it runs once per chunk, as pack_ascii_chunk() (kmer_extract/ascii_chunked.hpp).
 */
template <SimdArch Simd, PackedSequenceType Seq>
FISK_NOINLINE
inline void build_complement_buffer(
    Seq const& seq, std::size_t start, std::size_t len,
    PackedSequence<Seq::encoding, complement_buffer_layout<Seq::layout>>& out
) {
    constexpr Encoding E = Seq::encoding;
    assert(start % 4 == 0);
    assert(start <= seq.length() && len <= seq.length() - start);

    out.resize(len);
    std::size_t const bytes = (len + 3) / 4;
    std::uint8_t const* const codes = seq.codes().data() + start / 4;
    std::uint8_t* const dest = out.codes().data();
    std::size_t i = 0;

    // The codes of a PackedSequence start at a multiple of 64 bytes, so that the stores of whole
    // vectors from its start are aligned.
    if constexpr (SimdArchWithByteShuffle<Simd>) {
        constexpr std::size_t vector_bytes = Simd::lanes * 8;
        auto const nibbles = Simd::broadcast(0x0F0F0F0F0F0F0F0FULL);
        for (; i + vector_bytes <= bytes; i += vector_bytes) {
            auto const v = Simd::load_unaligned(codes + i);
            auto const low = Simd::lookup_low_nibbles(
                Simd::bitwise_and(v, nibbles), complement_buffer_low_nibble_table<E>
            );
            auto const high = Simd::lookup_low_nibbles(
                Simd::bitwise_and(Simd::template shift_right<4>(v), nibbles),
                complement_buffer_high_nibble_table<E>
            );
            Simd::store_aligned(
                Simd::bitwise_or(low, high), reinterpret_cast<std::uint64_t*>(dest + i)
            );
        }
    }
    for (; i + 8 <= bytes; i += 8) {
        std::uint64_t word;
        std::memcpy(&word, codes + i, 8);
        word = complement_buffer_word<E>(word);
        std::memcpy(dest + i, &word, 8);
    }

    // The last bytes, fewer than 8, which are all that the range has of `seq`, and of `out`, whose
    // padding stays zero.
    if (i < bytes) {
        std::uint64_t word = 0;
        std::memcpy(&word, codes + i, bytes - i);
        word = complement_buffer_word<E>(word);
        std::memcpy(dest + i, &word, bytes - i);
    }

    // Resizing to the same length zeros the unused bits of the last byte again, which hold the
    // complement of the codes after the range, or of the zero bits at the end of `seq`.
    out.resize(len);
}

} // namespace detail

// -----------------------------------------------------------------------------
//     Thread-Local Complement Buffer
// -----------------------------------------------------------------------------

namespace detail {

// One reused complement buffer per thread and Encoding and Layout of the forward sequence, shared
// by all functions on the thread that use it, for ASCII as well as packed input. A callback of
// these hence must not call any of them again with the same Encoding and Layout. It is not the
// buffer of ascii_chunked_buffer() (kmer_extract/ascii_chunked.hpp) of the same type, so that a
// callback may run the chunked extraction from ASCII in the opposite Layout with that one.
template <Encoding E, Layout L>
inline PackedSequence<E, complement_buffer_layout<L>>& complement_chunk_buffer()
{
    thread_local PackedSequence<E, complement_buffer_layout<L>> buffer;
    return buffer;
}

} // namespace detail

// -----------------------------------------------------------------------------
//     Packed Sequence with Complement Buffer
// -----------------------------------------------------------------------------

namespace detail {

/**
 * @brief A packed sequence together with its complement buffer, without owning either.
 *
 * The forward sequence is `Seq`, and the view is a PackedSequenceType with its encoding, layout,
 * codes() and length(). For a `Seq` with validity bits, it also has validity() and sequence() of
 * `Seq`, so that it is a PackedSequenceWithValidityType exactly then. The validity of the k-mers of
 * the complement buffer is that of the forward k-mers at the same positions. The complement buffer
 * holds the same number of nucleotides, see build_complement_buffer(), and complement_codes() its
 * codes, in the Layout complement_buffer_layout of the forward one.
 */
template <PackedSequenceType Seq>
class PackedSequenceWithComplement
{
public:

    static constexpr Encoding encoding = Seq::encoding;
    static constexpr Layout layout = Seq::layout;

    PackedSequenceWithComplement(
        Seq const& seq,
        PackedSequence<encoding, complement_buffer_layout<layout>> const& complement
    ) noexcept
        : seq_(&seq)
        , complement_codes_(complement.codes())
    {
        assert(complement.length() == seq.length());
    }

    std::size_t length() const noexcept
    {
        return seq_->length();
    }

    std::span<std::uint8_t const> codes() const noexcept
    {
        return seq_->codes();
    }

    std::span<std::uint8_t const> validity() const noexcept
        requires PackedSequenceWithValidityType<Seq>
    {
        return seq_->validity();
    }

    auto const& sequence() const noexcept
        requires PackedSequenceWithValidityType<Seq>
    {
        return seq_->sequence();
    }

    std::span<std::uint8_t const> complement_codes() const noexcept
    {
        return complement_codes_;
    }

private:

    Seq const* seq_;
    std::span<std::uint8_t const> complement_codes_;
};

/**
 * @brief A packed sequence with a complement buffer, such as PackedSequenceWithComplement.
 *
 * The extraction of the k-mers of both strands tests for this, to also extract the k-mers of the
 * complement buffer at the positions of the forward ones.
 */
template <typename T>
concept PackedSequenceWithComplementType = PackedSequenceType<T> && requires(T const& seq) {
    { seq.complement_codes() } -> std::convertible_to<std::span<std::uint8_t const>>;
};

} // namespace detail

} // namespace fisk
