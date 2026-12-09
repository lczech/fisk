#pragma once

#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <type_traits>

#include "fisk/util/aligned_allocator.hpp"
#include "fisk/util/intrinsics.hpp"
#include "fisk/simd/simd.hpp"
#include "fisk/simd/scalar.hpp"
#include "fisk/simd/sse2.hpp"
#include "fisk/simd/avx2.hpp"
#include "fisk/simd/avx512.hpp"
#include "fisk/simd/neon.hpp"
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

/**
 * @brief The SIMD arch with which the extraction of the k-mers of both strands builds the
 * complement buffers, also for its scalar loops: the widest arch of the build of AVX512, AVX2,
 * SSE2, and Neon, else SimdScalar, as for DefaultWordEncoder (sequence_pack/word_encoder.hpp).
 */
#if defined(FISK_HAS_AVX512)
using ComplementBufferSimd = SimdAVX512;
#elif defined(FISK_HAS_AVX2)
using ComplementBufferSimd = SimdAVX2;
#elif defined(FISK_HAS_SSE2)
using ComplementBufferSimd = SimdSSE2;
#elif defined(FISK_HAS_NEON)
using ComplementBufferSimd = SimdNEON;
#else
using ComplementBufferSimd = SimdScalar;
#endif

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

// One reused buffer per thread and Encoding and Layout of the forward sequence for the validity
// bits of the chunks of checked packed input, see copy_validity_range(), shared as the complement
// buffer above is. The copy exists only because the checked loops rely on the validity bits being
// zero past length(), see run_packed_bytewise_blocks() (kmer_extract/internal.hpp); with a length
// mask in those loops, the chunks could read the validity bits of the sequence in place.
template <Encoding E, Layout L>
inline AlignedVector<std::uint8_t>& complement_chunk_validity_buffer()
{
    thread_local AlignedVector<std::uint8_t> buffer;
    return buffer;
}

} // namespace detail

// -----------------------------------------------------------------------------
//     Ranges of a Packed Sequence
// -----------------------------------------------------------------------------

namespace detail {

/**
 * @brief The `length` nucleotides from nucleotide `start` of a packed sequence, as a packed
 * sequence of their own, without owning them.
 *
 * `start` has to be a multiple of 4, so that the codes start at a byte, and the range has to be
 * within the sequence. codes() are those of the sequence from there on: the unused bits of their
 * last byte and the padding after them hold the codes that follow in the sequence, if any, which
 * the loops of the extraction read as they read the zeros at the end of a sequence, and leave out
 * the k-mers there, see run_packed_bytewise_blocks() (kmer_extract/internal.hpp). The sequence has
 * to outlive the range.
 */
template <Encoding E, Layout L>
class PackedSequenceRange
{
public:

    static constexpr Encoding encoding = E;
    static constexpr Layout layout = L;

    template <PackedSequenceType Seq>
        requires (Seq::encoding == E) && (Seq::layout == L)
    PackedSequenceRange(Seq const& seq, std::size_t start, std::size_t length) noexcept
        : codes_(seq.codes().data() + start / 4, (length + 3) / 4)
        , length_(length)
    {
        assert(start % 4 == 0);
        assert(start <= seq.length() && length <= seq.length() - start);
    }

    // The range of a temporary would dangle.
    template <PackedSequenceType Seq>
    PackedSequenceRange(Seq const&& seq, std::size_t start, std::size_t length) = delete;

    std::size_t length() const noexcept
    {
        return length_;
    }

    std::span<std::uint8_t const> codes() const noexcept
    {
        return codes_;
    }

private:

    std::span<std::uint8_t const> codes_;
    std::size_t length_;
};

/**
 * @brief A PackedSequenceRange with the validity bits of its nucleotides, as a packed sequence with
 * validity of its own, without owning them.
 *
 * `validity` holds the validity bits of the range, as validity() of a PackedSequenceWithValidity
 * of its length: the bits after the length are zero, and followed by `validity_padding` zero
 * bytes, see copy_validity_range(). sequence() is the range without them.
 */
template <Encoding E, Layout L>
class PackedSequenceRangeWithValidity
{
public:

    static constexpr Encoding encoding = E;
    static constexpr Layout layout = L;

    template <PackedSequenceType Seq>
        requires (Seq::encoding == E) && (Seq::layout == L)
    PackedSequenceRangeWithValidity(
        Seq const& seq, std::size_t start, std::size_t length,
        std::span<std::uint8_t const> validity
    ) noexcept
        : sequence_(seq, start, length)
        , validity_(validity)
    {
        assert(validity.size() == (length + 7) / 8);
    }

    // The range of a temporary would dangle.
    template <PackedSequenceType Seq>
    PackedSequenceRangeWithValidity(
        Seq const&& seq, std::size_t start, std::size_t length,
        std::span<std::uint8_t const> validity
    ) = delete;

    std::size_t length() const noexcept
    {
        return sequence_.length();
    }

    std::span<std::uint8_t const> codes() const noexcept
    {
        return sequence_.codes();
    }

    std::span<std::uint8_t const> validity() const noexcept
    {
        return validity_;
    }

    PackedSequenceRange<E, L> const& sequence() const noexcept
    {
        return sequence_;
    }

private:

    PackedSequenceRange<E, L> sequence_;
    std::span<std::uint8_t const> validity_;
};

/**
 * @brief Copy the validity bits of the `len` nucleotides from nucleotide `start` of `seq` into
 * `out`, and return them, `ceil(len / 8)` bytes, for a PackedSequenceRangeWithValidity.
 *
 * `start` has to be a multiple of 8, so that the bits start at a byte, and the range has to be
 * within `seq`. As in a PackedSequenceWithValidity of length `len`, the bits after `len` are zero,
 * also where `seq` has valid nucleotides after the range, and so are the `validity_padding` bytes
 * after them. `out` only grows, and is reused as it is.
 *
 * Out of line, as it runs once per chunk, as build_complement_buffer().
 */
template <PackedSequenceWithValidityType Seq>
FISK_NOINLINE
inline std::span<std::uint8_t const> copy_validity_range(
    Seq const& seq, std::size_t start, std::size_t len, AlignedVector<std::uint8_t>& out
) {
    constexpr std::size_t padding
        = PackedSequenceWithValidity<Seq::encoding, Seq::layout>::validity_padding;
    assert(start % 8 == 0);
    assert(start <= seq.length() && len <= seq.length() - start);

    std::size_t const bytes = (len + 7) / 8;
    if (out.size() < bytes + padding) {
        out.resize(bytes + padding);
    }
    if (bytes > 0) {
        std::memcpy(out.data(), seq.validity().data() + start / 8, bytes);
    }
    if (len % 8 != 0) {
        out[bytes - 1] &= static_cast<std::uint8_t>((1u << (len % 8)) - 1u);
    }
    std::memset(out.data() + bytes, 0, padding);
    return {out.data(), bytes};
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
 * codes() and length(). For a `Seq` with validity bits, it also has validity() of `Seq`, so that it
 * is a PackedSequenceWithValidityType exactly then, and sequence(), the view of the sequence of
 * `Seq` without them, with the same complement buffer. The validity of the k-mers of the complement
 * buffer is that of the forward k-mers at the same positions. The complement buffer holds the same
 * number of nucleotides, see build_complement_buffer(), and complement_codes() its codes, in the
 * Layout complement_buffer_layout of the forward one.
 *
 * `seq` has to be the sequence of the range that the complement buffer was built from, such as a
 * PackedSequenceRange of it, so that the positions of both line up. The view keeps a pointer to
 * `seq` and the span of the codes of `complement`: both have to outlive it, and any resize() of
 * `complement` ends the span, as it can move the codes.
 */
template <PackedSequenceType Seq>
class PackedSequenceWithComplement
{
public:

    static constexpr Encoding encoding = Seq::encoding;
    static constexpr Layout layout = Seq::layout;

    using complement_type = PackedSequence<encoding, complement_buffer_layout<layout>>;

    PackedSequenceWithComplement(Seq const& seq, complement_type const& complement) noexcept
        : PackedSequenceWithComplement(seq, complement.codes())
    {
        assert(complement.length() == seq.length());
    }

    // The view of a temporary would dangle.
    PackedSequenceWithComplement(Seq const&& seq, complement_type const& complement) = delete;
    PackedSequenceWithComplement(Seq const& seq, complement_type const&& complement) = delete;
    PackedSequenceWithComplement(Seq const&& seq, complement_type const&& complement) = delete;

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

    // A view of its own, by value, so that the extraction of all k-mers of both strands from a
    // sequence with validity bits keeps the complement buffer, see without_validity()
    // (kmer_extract/internal.hpp).
    auto sequence() const noexcept
        requires PackedSequenceWithValidityType<Seq>
    {
        using Sequence = std::remove_cvref_t<decltype(seq_->sequence())>;
        return PackedSequenceWithComplement<Sequence>(seq_->sequence(), complement_codes_);
    }

    std::span<std::uint8_t const> complement_codes() const noexcept
    {
        return complement_codes_;
    }

private:

    template <PackedSequenceType>
    friend class PackedSequenceWithComplement;

    PackedSequenceWithComplement(
        Seq const& seq, std::span<std::uint8_t const> complement_codes
    ) noexcept
        : seq_(&seq)
        , complement_codes_(complement_codes)
    {}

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
