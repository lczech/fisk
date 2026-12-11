#pragma once

#include <compare>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "fisk/util/aligned_allocator.hpp"
#include "fisk/util/platform.hpp"
#include "fisk/simd/simd.hpp"

namespace fisk {

// =================================================================================================
//     Conventions
// =================================================================================================

// Packed 2-bit data can differ along two independent axes: which nucleotide each 2-bit code stands
// for (Encoding), and in which order nucleotides are laid out within a word (Layout). Both are
// tracked as template parameters on the types that carry such data, so that the compiler can
// enforce consistency between producer and consumer.

/**
 * @brief Encoding for which nucleotide each 2-bit code stands for.
 *
 * `kACGT`: A=0, C=1, G=2, T=3 (alphabetical). Complementary nucleotides are bitwise complements of
 * each other, which makes reverse-complement handling cheap. Use this if you need to compute
 * reverse complements, or if you need lexicographic string order to match integer order.
 *
 * `kACTG`: A=0, C=1, T=2, G=3. Falls out directly of bits 1-2 of the ASCII code, making it cheaper
 * to encode, at the cost of the cheap-complement property. Use this if performance matters, but
 * lexicographically ordered encoding and reverse-complement handling are not required.
 */
enum class Encoding
{
    kACGT,
    kACTG
};

/**
 * @brief Layout in which order nucleotides are stored within the bits of a packed word.
 *
 * `kMSB`: earlier nucleotides of the input sequence occupy the most significant bits, matching the
 * left-rolling k-mer convention `kmer = (kmer << 2) | code`, and hence preserving lexicographic
 * string order as integer order.
 *
 * `kLSB`: earlier nucleotides of the input sequence occupy the least significant bits, matching the
 * right-rolling k-mer convention `kmer = (kmer >> 2) | (code << (2 * (k - 1)))`. This is the order
 * that falls out directly of a little-endian bit extraction via batch encode of 8 bytes treated
 * as one 64 bit word with no extra transformation, and is therefore cheaper to produce with PEXT,
 * at the cost of not preserving lexicographic order.
 */
enum class Layout
{
    kMSB,
    kLSB
};

/**
 * @brief Whether the input is checked for characters that are not nucleotides, or trusted to have
 * none.
 *
 * Used by the per-character encoders, see CharEncoderAscii, and by the extraction with the
 * estimate, see for_each_kmer().
 */
enum class InputCheck
{
    /**
     * @brief Check every character: the encoders return kInvalidNucleotide for anything not a
     * nucleotide, and the extraction skips the k-mers that contain one.
     */
    kChecked,

    /**
     * @brief Trust the caller that every character is already a valid nucleotide; skip the check.
     */
    kUnchecked
};

/**
 * @brief The input of the extraction with the estimate, see for_each_kmer(): ASCII characters, as
 * a `std::string_view`, or a packed sequence, as a PackedSequence or PackedSequenceWithValidity.
 */
enum class InputFormat
{
    kAscii,
    kPacked
};

namespace detail {

// Code that branches on these conventions does so with an `if constexpr` chain, and ends it in a
// static_assert rather than an unguarded `else`, so that adding a third Encoding or Layout later
// fails to compile at every site that has to be updated, instead of silently falling into whichever
// branch happened to be last. The condition has to be made dependent on the template parameter:
// a plain `static_assert(false)` in a discarded if-constexpr branch is ill-formed in C++20
// (only C++23 fixed that), and would fire even when never taken. A function with several plain
// ternaries on them instead starts with a static_assert of the values that they handle.
template <auto V>
inline constexpr bool dependent_false_v = false;

} // namespace detail

// =================================================================================================
//     Packed Sequence
// =================================================================================================

/**
 * @brief A nucleotide sequence, densely packed at 2 bits per nucleotide.
 *
 * codes() holds exactly `ceil(length() / 4)` bytes of 4 codes each. When the length is not a
 * multiple of 4, the unused bits of the last byte are zero. For a length above 0, the codes are
 * followed by `codes_padding` zero bytes, which codes() does not include, so that loops can read
 * whole words up to the end of the codes without testing for it. The codes start at a multiple of
 * 64 bytes, see AlignedAllocator.
 *
 * `E` states which nucleotide each 2-bit code stands for (see Encoding), and `L` how the 4 codes
 * are arranged within each byte (see Layout). Both are also exposed as the `encoding` and `layout`
 * static members.
 *
 * The codes can be written through codes(), for example to pack a sequence by other means than
 * pack_sequence(). Writers keep the unused bits of the last byte zero. The size of the
 * codes and the padding after them only change with resize(), which keeps both intact.
 */
template <Encoding E, Layout L>
class PackedSequence
{
public:

    static constexpr Encoding encoding = E;
    static constexpr Layout layout = L;

    /**
     * @brief The number of zero bytes after the codes, for a length above 0.
     */
    static constexpr std::size_t codes_padding = 16;

    /**
     * @brief An empty sequence, without storage.
     */
    PackedSequence() = default;

    /**
     * @brief A sequence of `length` nucleotides, all with code 0.
     */
    explicit PackedSequence(std::size_t length)
    {
        resize(length);
    }

    PackedSequence(PackedSequence const&) = default;
    PackedSequence& operator=(PackedSequence const&) = default;

    // A move takes the storage along, and leaves the moved-from sequence empty.
    PackedSequence(PackedSequence&& other) noexcept
        : storage_(std::move(other.storage_))
        , length_(std::exchange(other.length_, 0))
    {
        other.storage_.clear();
    }
    PackedSequence& operator=(PackedSequence&& other) noexcept
    {
        storage_ = std::move(other.storage_);
        length_ = std::exchange(other.length_, 0);
        other.storage_.clear();
        return *this;
    }

    ~PackedSequence() = default;

    /**
     * @brief The number of nucleotides.
     */
    std::size_t length() const noexcept
    {
        return length_;
    }

    /**
     * @brief The bytes of codes, `ceil(length() / 4)` of them, without the padding.
     */
    std::span<std::uint8_t> codes() noexcept
    {
        return {storage_.data(), code_bytes_(length_)};
    }

    /**
     * @brief The bytes of codes, `ceil(length() / 4)` of them, without the padding.
     */
    std::span<std::uint8_t const> codes() const noexcept
    {
        return {storage_.data(), code_bytes_(length_)};
    }

    /**
     * @brief Change the length to `length` nucleotides, reusing the storage where possible.
     *
     * As std::vector::resize(): the codes up to the new length keep their values, and new ones are
     * 0. The unused bits of the last byte and the padding after it are zero again afterwards, also
     * where they held codes before. A length of 0 keeps the storage, as it is never read.
     */
    void resize(std::size_t length)
    {
        length_ = length;
        if (length == 0) {
            return;
        }
        std::size_t const bytes = code_bytes_(length);
        storage_.resize(bytes + codes_padding);
        std::memset(storage_.data() + bytes, 0, codes_padding);

        // The codes beyond the length in the last byte, at its low bits for kMSB and at its high
        // bits for kLSB, see Layout.
        std::size_t const used = length % 4;
        if (used != 0) {
            if constexpr (L == Layout::kMSB) {
                storage_[bytes - 1] &= static_cast<std::uint8_t>(0xFF00u >> (2 * used));
            } else if constexpr (L == Layout::kLSB) {
                storage_[bytes - 1] &= static_cast<std::uint8_t>((1u << (2 * used)) - 1u);
            } else {
                static_assert(
                    detail::dependent_false_v<L>, "Unhandled Layout in PackedSequence::resize()"
                );
            }
        }
    }

private:

    static constexpr std::size_t code_bytes_(std::size_t length) noexcept
    {
        return (length + 3) / 4;
    }

    // The codes and the padding after them, aligned for the SIMD algorithms.
    AlignedVector<std::uint8_t> storage_;
    std::size_t length_ = 0;
};

/**
 * @brief A PackedSequence that also records which of its nucleotides are valid.
 *
 * Bit `j` of byte `b` of validity() is set if nucleotide `8 * b + j` was one of `ACGTacgt` in the
 * input, for both layouts. The 2-bit code of an invalid nucleotide is unspecified. The codes follow
 * the Layout, so that a window of them is a k-mer as it is. The validity bits are only ever tested
 * against masks, such as the validity_mask of a SpacedKmerMask, and hence keep the order of the
 * sequence for both layouts.
 *
 * validity() holds exactly `ceil(length() / 8)` bytes, and its bits beyond the length are zero.
 * For a length above 0, they are followed by `validity_padding` zero bytes, as the codes are by
 * theirs, see PackedSequence. Writers of the validity bits keep the bits beyond the length zero.
 *
 * The codes and the length are those of sequence(), which can be passed on to everything that
 * reads a PackedSequence, and ignores the validity. The extraction functions that do not check
 * the validity take a PackedSequenceWithValidity as well, see PackedSequenceType.
 */
template <Encoding E, Layout L>
class PackedSequenceWithValidity
{
public:

    static constexpr Encoding encoding = E;
    static constexpr Layout layout = L;

    /**
     * @brief The number of zero bytes after the codes, for a length above 0.
     */
    static constexpr std::size_t codes_padding = PackedSequence<E, L>::codes_padding;

    /**
     * @brief The number of zero bytes after the validity bits, for a length above 0.
     *
     * The loops whose steps cover 8 bytes of codes load validity words up to 31 positions past
     * the last k-mer, see run_packed_bytewise_blocks() (kmer_extract/internal.hpp).
     */
    static constexpr std::size_t validity_padding = 16;

    /**
     * @brief An empty sequence, without storage.
     */
    PackedSequenceWithValidity() = default;

    /**
     * @brief A sequence of `length` nucleotides, all with code 0, and all invalid.
     */
    explicit PackedSequenceWithValidity(std::size_t length)
    {
        resize(length);
    }

    /**
     * @brief The number of nucleotides.
     */
    std::size_t length() const noexcept
    {
        return sequence_.length();
    }

    /**
     * @brief The bytes of codes, see PackedSequence::codes().
     */
    std::span<std::uint8_t> codes() noexcept
    {
        return sequence_.codes();
    }

    /**
     * @brief The bytes of codes, see PackedSequence::codes().
     */
    std::span<std::uint8_t const> codes() const noexcept
    {
        return sequence_.codes();
    }

    /**
     * @brief The bytes of validity bits, `ceil(length() / 8)` of them, without the padding.
     */
    std::span<std::uint8_t> validity() noexcept
    {
        return {validity_.data(), validity_bytes_(length())};
    }

    /**
     * @brief The bytes of validity bits, `ceil(length() / 8)` of them, without the padding.
     */
    std::span<std::uint8_t const> validity() const noexcept
    {
        return {validity_.data(), validity_bytes_(length())};
    }

    /**
     * @brief The sequence without its validity bits.
     */
    PackedSequence<E, L> const& sequence() const noexcept
    {
        return sequence_;
    }

    /**
     * @brief Change the length to `length` nucleotides, of the codes and of the validity bits.
     *
     * As PackedSequence::resize(), where new nucleotides are invalid, and the validity bits beyond
     * the length and the padding after them are zero again afterwards.
     */
    void resize(std::size_t length)
    {
        sequence_.resize(length);
        if (length == 0) {
            return;
        }
        std::size_t const bytes = validity_bytes_(length);
        validity_.resize(bytes + validity_padding);
        std::memset(validity_.data() + bytes, 0, validity_padding);
        if (length % 8 != 0) {
            validity_[bytes - 1] &= static_cast<std::uint8_t>((1u << (length % 8)) - 1u);
        }
    }

private:

    static constexpr std::size_t validity_bytes_(std::size_t length) noexcept
    {
        return (length + 7) / 8;
    }

    // The moves of the members leave a moved-from sequence empty, see PackedSequence.
    PackedSequence<E, L> sequence_;
    AlignedVector<std::uint8_t> validity_;
};

/**
 * @brief Anything shaped like a PackedSequence: convention tags, packed codes and a length.
 *
 * The packed k-mer extraction is written against this, so that it takes both PackedSequence and
 * PackedSequenceWithValidity. Its loops read whole words past the end of codes() without testing
 * for it, so a type of its own needs, as PackedSequence has, `codes_padding` bytes after its codes
 * that can be read. The concept cannot check that.
 */
template <typename T>
concept PackedSequenceType = requires(T const& seq) {
    { T::encoding }    -> std::convertible_to<Encoding>;
    { T::layout }      -> std::convertible_to<Layout>;
    { seq.codes() }    -> std::convertible_to<std::span<std::uint8_t const>>;
    { seq.length() }   -> std::convertible_to<std::size_t>;
};

/**
 * @brief A packed sequence with validity bits, such as PackedSequenceWithValidity, and the
 * sequence without them.
 *
 * The internal loops of the packed k-mer extraction check the validity of the nucleotides of
 * these, and extract all k-mers of the others. They read whole words past the end of validity()
 * as well, so a type of its own needs, as PackedSequenceWithValidity has, `validity_padding` bytes
 * after its validity bits that can be read, see PackedSequenceType.
 */
template <typename T>
concept PackedSequenceWithValidityType = PackedSequenceType<T> && requires(T const& seq) {
    { seq.validity() } -> std::convertible_to<std::span<std::uint8_t const>>;
    requires PackedSequenceType<std::remove_cvref_t<decltype(seq.sequence())>>;
};

namespace detail {

// The checks of the InputCheck of the functions that take a packed sequence, whose type gives the
// check: a PackedSequence is unchecked, a PackedSequenceWithValidity checked. The functions then
// run with the check that their sequence requires, so that a failed check is the only error.
template <InputCheck C>
inline constexpr void packed_sequence_unchecked_assert()
{
    static_assert(
        C == InputCheck::kUnchecked,
        "A PackedSequence has no validity to check. Use InputCheck::kUnchecked, or a "
        "PackedSequenceWithValidity for checked input, see pack_sequence()."
    );
}

template <InputCheck C>
inline constexpr void packed_sequence_checked_assert()
{
    static_assert(
        C == InputCheck::kChecked,
        "A PackedSequenceWithValidity is for checked input. Use InputCheck::kChecked, or a "
        "PackedSequence for unchecked input, see pack_sequence()."
    );
}

} // namespace detail

// =================================================================================================
//     K-mer
// =================================================================================================

/**
 * @brief A single k-mer, densely encoded at 2 bits per nucleotide, tagged with its conventions.
 *
 * The 2-bit codes occupy the lowest `2 * width` bits of `value`; all higher bits are zero.
 * `E` states which nucleotide each code stands for (see Encoding), `L` in which order the
 * nucleotides are laid out within the word (see Layout). Both are also exposed as the `encoding`
 * and `layout` static members, and as the `rebind` alias for expressing a change of convention.
 *
 * Deliberately an aggregate with a public member and no user-declared constructors: that keeps it
 * trivially copyable and standard layout, which is what makes the ABI pass it in a register
 * exactly like a bare `std::uint64_t`. The tags therefore cost nothing at runtime; they exist
 * purely so that the compiler can reject mixing k-mers of different conventions.
 *
 * `value` is public on purpose, as the sanctioned way out of the type for binary IO or for
 * interoperating with code that needs raw words; kmer_value() is the same thing under a name that
 * can be grepped for. To convert from raw words into typed k-mers, use kmer_cast().
 *
 * Note that the number of nucleotides (`k`), here more generally called the `width`, is not part of
 * the type. It is a runtime parameter of the extraction loops, and templating on it would force
 * every caller that takes k at runtime to template its own code and dispatch 32 ways. It is
 * therefore passed alongside the k-mer to every operation that needs it.
 */
template <Encoding E, Layout L>
struct Kmer
{
    static constexpr Encoding encoding = E;
    static constexpr Layout layout = L;

    /**
     * @brief The same k-mer type under different conventions.
     *
     * Used by kmer_convert() to name its result without hard-coding this template, so that other
     * k-mer-like types (see SpacedKmer) get the same conversions for free. Named as in the
     * standard library's allocator rebinding, which likewise re-instantiates a template with
     * different arguments rather than naming the type itself.
     */
    template <Encoding E2, Layout L2>
    using rebind = Kmer<E2, L2>;

    std::uint64_t value;

    /**
     * @brief Compare two k-mers of the same conventions, by their raw word.
     *
     * Defaulting the three-way comparison also implicitly defaults `operator==`, so equality and
     * all four relational operators come from this one declaration.
     *
     * The resulting order matches lexicographic order of the decoded string for Encoding::kACGT
     * combined with Layout::kMSB only. Under the other conventions, the order is still total and
     * deterministic, and so perfectly usable as a container key, just not alphabetical.
     */
    auto operator<=>(Kmer const&) const = default;
};

// -------------------------------------------------------------------------------------------------
//     Type Traits and Helpers
// -------------------------------------------------------------------------------------------------

/**
 * @brief A k-mer with A=0, C=1, G=2, T=3, earliest nucleotide in the most significant bits.
 *
 * The only combination whose integer order matches lexicographic order of the decoded string.
 */
using KmerAcgtMsb = Kmer<Encoding::kACGT, Layout::kMSB>;

/**
 * @brief A k-mer with A=0, C=1, G=2, T=3, earliest nucleotide in the least significant bits.
 *
 * Keeps the cheap complement of the ACGT encoding, and allows to use the more performant extraction
 * from (little-endian) bit packed sequences in PackedSequence.
 */
using KmerAcgtLsb = Kmer<Encoding::kACGT, Layout::kLSB>;

/**
 * @brief A k-mer with A=0, C=1, T=2, G=3, earliest nucleotide in the most significant bits.
 *
 * The ACTG encoding is cheaper to produce from ASCII, at the cost of no longer ordering
 * lexicographically.
 */
using KmerActgMsb = Kmer<Encoding::kACTG, Layout::kMSB>;

/**
 * @brief A k-mer with A=0, C=1, T=2, G=3, earliest nucleotide in the least significant bits.
 *
 * The cheapest combination to produce: both the encoding and the layout fall directly out of a
 * little-endian batch encode from ASCII with no further transformation.
 */
using KmerActgLsb = Kmer<Encoding::kACTG, Layout::kLSB>;

/**
 * @brief Anything shaped like a k-mer: convention tags plus a 2-bit-packed word.
 *
 * The operations of core/kmer.hpp are written against this rather than against Kmer directly, so
 * that SpacedKmer (a spaced k-mer, where `width` is the mask weight rather than k) shares the
 * entire op set without any of it being duplicated. A vector of k-mers, see KmerVector, is not
 * one, also not with the single word of SimdScalar.
 */
template <typename T>
concept KmerType = requires(T kmer) {
    { T::encoding } -> std::convertible_to<Encoding>;
    { T::layout }   -> std::convertible_to<Layout>;
    { kmer.value }  -> std::convertible_to<std::uint64_t>;
} && !requires { T::lanes; };

/**
 * @brief A contiguous k-mer, i.e. a Kmer itself and not a look-alike such as SpacedKmer.
 *
 * Used to constrain the operations that depend on the nucleotides being contiguous: reverse(), and
 * everything built on it, only mean something for a contiguous k-mer. The exact-type check is what
 * separates the two, as their shape is the same and so KmerType cannot.
 */
template <typename K>
concept ContiguousKmerType = KmerType<K> && std::same_as<K, Kmer<K::encoding, K::layout>>;

/**
 * @brief The k-mer type that a convention-tagged container yields, such as a PackedSequence.
 *
 * Anything exposing an `encoding` and a `layout` gets its matching k-mer type from this.
 */
template <typename Tagged>
using kmer_type_of = Kmer<Tagged::encoding, Tagged::layout>;

// =================================================================================================
//     Spaced K-mer
// =================================================================================================

/**
 * @brief A spaced k-mer: the nucleotides kept as selected by a spaced seed mask, densely packed,
 * tagged with its Encoding and Layout conventions.
 *
 * Same representation and conventions as Kmer. Operations that depend only on the nucleotides
 * themselves (complement, decoding, convention conversion, comparison, hashing) apply unchanged.
 * The mask weight, i.e. the number of kept nucleotides, takes the place of Kmer's width. The
 * operations that would need the mask (reverse, reverse_complement, canonical) are not available
 * for it, see ContiguousKmerType.
 */
template <Encoding E, Layout L>
struct SpacedKmer
{
    static constexpr Encoding encoding = E;
    static constexpr Layout layout = L;

    template <Encoding E2, Layout L2>
    using rebind = SpacedKmer<E2, L2>;

    std::uint64_t value;

    auto operator<=>(SpacedKmer const&) const = default;
};

// -------------------------------------------------------------------------------------------------
//     Type Traits and Helpers
// -------------------------------------------------------------------------------------------------

/**
 * @brief A spaced k-mer under the conventions of KmerAcgtMsb.
 */
using SpacedKmerAcgtMsb = SpacedKmer<Encoding::kACGT, Layout::kMSB>;

/**
 * @brief A spaced k-mer under the conventions of KmerAcgtLsb.
 */
using SpacedKmerAcgtLsb = SpacedKmer<Encoding::kACGT, Layout::kLSB>;

/**
 * @brief A spaced k-mer under the conventions of KmerActgMsb.
 */
using SpacedKmerActgMsb = SpacedKmer<Encoding::kACTG, Layout::kMSB>;

/**
 * @brief A spaced k-mer under the conventions of KmerActgLsb.
 */
using SpacedKmerActgLsb = SpacedKmer<Encoding::kACTG, Layout::kLSB>;

/**
 * @brief A spaced k-mer, i.e. a SpacedKmer itself and not a look-alike such as Kmer.
 *
 * The spaced counterpart of ContiguousKmerType, for the operations that only make sense for spaced
 * k-mers, such as encoding one from a window and its mask.
 */
template <typename K>
concept SpacedKmerType = KmerType<K> && std::same_as<K, SpacedKmer<K::encoding, K::layout>>;

// =================================================================================================
//     Spaced K-mer Mask
// =================================================================================================

// The default largest span of a spaced k-mer mask, see SpacedKmerMask. Masks of a span above 32 are
// cut into pieces, and the extraction loops have a copy for each number of pieces up to
// kDefaultMaxCompiledPieces (spaced_kmer_extract/internal.hpp), and a loop over the pieces at
// runtime for more, so that a smaller maximum span shortens the compile time; code that needs wider
// masks passes a larger bound as the template parameter, or raises this default. The CMake cache
// variable of the same name sets it for all code that uses the fisk target alike.
#ifndef FISK_DEFAULT_MAX_SPAN
#define FISK_DEFAULT_MAX_SPAN 64
#endif

inline constexpr std::size_t kDefaultMaxSpan = FISK_DEFAULT_MAX_SPAN;

namespace detail {

/**
 * @brief The number of pieces of a spaced k-mer mask of span @p span_k, see SpacedKmerMask.
 */
inline constexpr std::size_t spaced_kmer_mask_piece_count(std::size_t span_k) noexcept
{
    return span_k <= 32 ? 1 : 1 + (span_k - 29 + 27) / 28;
}

/**
 * @brief The span of the last piece, the tail, of a spaced k-mer mask of span @p span_k, see
 * SpacedKmerMask.
 */
inline constexpr std::size_t spaced_kmer_mask_tail_span(std::size_t span_k) noexcept
{
    return span_k - 28 * (spaced_kmer_mask_piece_count(span_k) - 1);
}

} // namespace detail

/**
 * @brief A spaced k-mer mask with its pieces in the form `BitExtractForm` of some bit extraction
 * algorithm, tagged with the Layout of the spaced k-mers that it extracts, and with its span.
 *
 * The form is a bit extraction mask, for the scalar loops, such as BitExtractMask or
 * BitExtractButterflyMask, or a bit extraction kernel of a SIMD arch, for the SIMD loops, such as
 * BitExtractKernelButterfly<SimdAVX2>, see BitExtractKernel. The spaced k-mer extraction
 * functions only accept masks tagged this way, and use the tag as the Layout of the window and of
 * the emitted spaced k-mers. Hence, the bits of the mask have to be arranged for that Layout.
 *
 * The span is at most `MaxSpan`, and the weight, i.e., the number of kept positions, at most 32. A
 * span of up to 32 is one piece. A longer span is cut into leading pieces of 28 positions and a
 * tail of the remaining 1 to 29, see spaced_kmer_mask_piece_count() and
 * spaced_kmer_mask_tail_span(). Each piece has a bit extraction mask of its own, in the format of a
 * spaced k-mer mask of its span, and the spaced k-mer is the OR of the bits extracted with each
 * piece, each shifted to its place by its `mask_shifts`, so that the first kept position is in the
 * highest bits for kMSB, and in the lowest bits for kLSB, as for a single piece.
 *
 * Create via make_spaced_kmer_mask() and the related functions, which take care of this.
 */
// For a SIMD kernel as `BitExtractForm`, MSVC pads the members below to the alignment of its
// vectors, and warns about that (C4324). The padding is intended.
#if defined(_MSC_VER)
    #pragma warning(push)
    #pragma warning(disable: 4324)
#endif
template <Layout L, typename BitExtractForm, std::size_t MaxSpan = kDefaultMaxSpan>
struct SpacedKmerMask
{
    static_assert(MaxSpan >= 1 && MaxSpan <= 0xFFFF, "MaxSpan must be in [1, 65535]");

    static constexpr Layout layout = L;
    static constexpr std::size_t max_span = MaxSpan;
    static constexpr std::size_t max_pieces = detail::spaced_kmer_mask_piece_count(MaxSpan);

    // The form of each piece, such as BitExtractMask.
    using bit_extract_form = BitExtractForm;

    // Declared so that this is not an aggregate, as setting the members by hand is not safe.
    SpacedKmerMask() = default;

    // Per piece, in the order of the span: the piece in the form `BitExtractForm`.
    std::array<BitExtractForm, max_pieces> mask_pieces{};

    // Per piece: the positions of the piece that the mask keeps, in the order of the sequence for
    // both layouts: bit `i` is set if position `i` of the piece is kept. This is the order of the
    // validity bits of a PackedSequenceWithValidity, so that a piece at `pos` is valid if the
    // validity bits from `pos` on have all bits of its validity piece set.
    std::array<std::uint32_t, max_pieces> validity_pieces{};

    // Per piece: the shift of the bits extracted with it to their place in the spaced k-mer.
    std::array<std::uint8_t, max_pieces> mask_shifts{};

    // Number of positions that the mask spans, i.e., the k of the window.
    std::uint16_t span_k = 0;
};
#if defined(_MSC_VER)
    #pragma warning(pop)
#endif

namespace detail {

template <typename T>
struct is_spaced_kmer_mask : std::false_type {};

template <Layout L, typename BitExtractForm, std::size_t MaxSpan>
struct is_spaced_kmer_mask<SpacedKmerMask<L, BitExtractForm, MaxSpan>> : std::true_type {};

} // namespace detail

/**
 * @brief A spaced k-mer mask, i.e., a SpacedKmerMask, and not an untagged bit extraction mask.
 */
template <typename T>
concept SpacedKmerMaskType = detail::is_spaced_kmer_mask<T>::value;

/**
 * @brief The positions of the window that the reverse complement (rc) spaced k-mer of a
 * SpacedKmerMask keeps, for the validity of the spaced k-mers of both strands from checked input,
 * see StrandValidity.
 *
 * The rc spaced k-mer keeps the mirrored positions of the window, those of the mask read backwards.
 * These are its validity pieces, cut into pieces as those of the mask, see SpacedKmerMask: bit `i`
 * of piece `j` is set if the mask keeps position `span_k - 1 - (28 * j + i)` of the window, so that
 * the rc spaced k-mer of a window at `pos` is valid if the validity bits from `pos + 28 * j` on
 * have all bits of piece `j` set, as for the forward spaced k-mer and the validity pieces of its
 * mask. Independent of the Layout, as the validity pieces of the mask are.
 *
 * Create via make_spaced_kmer_rc_validity() (spaced_kmer_extract/mask.hpp).
 */
template <std::size_t MaxSpan = kDefaultMaxSpan>
struct SpacedKmerRcValidity
{
    static constexpr std::size_t max_span = MaxSpan;
    static constexpr std::size_t max_pieces = detail::spaced_kmer_mask_piece_count(MaxSpan);

    // Per piece, in the order of the window: the positions of the piece that the rc spaced k-mer
    // keeps.
    std::array<std::uint32_t, max_pieces> validity_pieces{};
};

// =================================================================================================
//     K-mer Vectors
// =================================================================================================

/**
 * @brief A SIMD vector of k-mers, one per 64-bit lane, each encoded as in Kmer, tagged with their
 * conventions and the SIMD arch.
 *
 * The vector counterpart of Kmer, as handed out by the SIMD extraction functions, such as
 * for_each_kmer_packed_unchecked_bytewise_simd(). As for Kmer, this is an aggregate with the vector
 * as its public `value`, so that it is passed exactly like the bare vector. Use
 * for_each_valid_lane() or store_valid_lanes() to get the single k-mers, and `value` or
 * kmer_value() for the vector, for example for the operations of the arch.
 *
 * The template takes the arch rather than its vector type, as GCC warns about vector types that
 * are spelled out as template arguments.
 */
template <Encoding E, Layout L, SimdArch Simd>
struct KmerVector
{
    static constexpr Encoding encoding = E;
    static constexpr Layout layout = L;
    static constexpr std::size_t lanes = Simd::lanes;
    using simd = Simd;

    // The type of the single k-mers in the lanes.
    using kmer_type = Kmer<E, L>;

    typename Simd::simd_vector value;
};

/**
 * @brief A vector of contiguous k-mers, i.e. a KmerVector and not a SpacedKmerVector.
 */
template <typename T>
concept ContiguousKmerVectorType = std::same_as<
    T, KmerVector<T::encoding, T::layout, typename T::simd>
>;

/**
 * @brief A SIMD vector of spaced k-mers of one mask, one per 64-bit lane, each encoded as in
 * SpacedKmer, tagged with their conventions and the SIMD arch.
 *
 * The vector counterpart of SpacedKmer, as handed out by the SIMD spaced k-mer extraction
 * functions, such as for_each_spaced_kmer_packed_unchecked_bytewise_simd(), and otherwise the same
 * as KmerVector.
 */
template <Encoding E, Layout L, SimdArch Simd>
struct SpacedKmerVector
{
    static constexpr Encoding encoding = E;
    static constexpr Layout layout = L;
    static constexpr std::size_t lanes = Simd::lanes;
    using simd = Simd;

    // The type of the single spaced k-mers in the lanes.
    using kmer_type = SpacedKmer<E, L>;

    typename Simd::simd_vector value;
};

/**
 * @brief A vector of spaced k-mers, i.e. a SpacedKmerVector.
 */
template <typename T>
concept SpacedKmerVectorType = std::same_as<
    T, SpacedKmerVector<T::encoding, T::layout, typename T::simd>
>;

/**
 * @brief A vector of k-mers of either kind, i.e. a KmerVector or a SpacedKmerVector, as KmerType
 * is for single k-mers.
 */
template <typename T>
concept KmerVectorType = ContiguousKmerVectorType<T> || SpacedKmerVectorType<T>;

/**
 * @brief The lanes of a SIMD vector of k-mers or spaced k-mers that hold valid ones, for the
 * extraction functions that check the validity of the nucleotides, such as
 * for_each_kmer_packed_checked_bytewise_simd().
 *
 * `bits` has bit `j` set for a valid lane `j`, and no bits above the lanes. lane_mask() gives the
 * lane mask in the form native to the arch, see SimdArch: a vector with all bits set in the valid
 * lanes and zero in the others, for blends and other vector operations, or the mask register of
 * AVX512, which holds the bits as they are.
 */
template <SimdArch Simd>
struct SimdVectorValidLanes
{
    std::uint64_t bits;

    typename Simd::lane_mask lane_mask() const noexcept
    {
        return Simd::lane_mask_from_bits(bits);
    }
};

// =================================================================================================
//     Strands
// =================================================================================================

// The extraction of forward and reverse complement (fw_rc) k-mers calls back, for each forward
// position, with the k-mer of the forward strand and the k-mer of the reverse complement (rc)
// strand of the same window, each strand read 5' to 3'. The canonical extraction calls back with
// the smaller of the two. For a spaced k-mer under a mask, the rc spaced k-mer is the mask applied
// to the rc strand of the window, which keeps the mirrored positions of the window.

/**
 * @brief Which strands of a position hold a valid spaced k-mer, for the fw_rc extraction of spaced
 * k-mers from checked input.
 *
 * The rc spaced k-mer keeps the mirrored positions of the window, see above, so that one strand
 * can be valid without the other, see CanonicalValidity. That extraction calls back where at
 * least one strand is valid, with the bits of the valid ones; the spaced k-mer of an invalid
 * strand is then unspecified. Contiguous k-mers need none of this, as both strands cover the same
 * nucleotides, and are valid together.
 */
struct StrandValidity
{
    static constexpr std::uint8_t kFwStrandValid = 1;
    static constexpr std::uint8_t kRcStrandValid = 2;

    std::uint8_t bits;

    constexpr bool fw_strand_valid() const noexcept
    {
        return (bits & kFwStrandValid) != 0;
    }

    constexpr bool rc_strand_valid() const noexcept
    {
        return (bits & kRcStrandValid) != 0;
    }

    constexpr bool both_strands_valid() const noexcept
    {
        return bits == (kFwStrandValid | kRcStrandValid);
    }
};

/**
 * @brief Which positions the canonical extraction of spaced k-mers from checked input calls back
 * for, where exactly one strand holds a valid spaced k-mer.
 *
 * A spaced k-mer is valid if the positions that its mask keeps hold valid nucleotides. On the rc
 * strand, the mask keeps the mirrored positions of the window, see StrandValidity. For a mask
 * that is its own mirror image, such as `11011`, both strands keep the same positions, and are
 * valid together. For an asymmetric mask, such as `1101`, whose mirror image is `1011`, they keep
 * different positions, and an invalid nucleotide at a position that only one of them keeps makes
 * that strand invalid alone.
 * Where both strands are valid, the canonical spaced k-mer is the smaller of the two, and where
 * neither is, there is none.
 *
 * Only for spaced k-mers from checked input: unchecked, all spaced k-mers are valid, and contiguous
 * k-mers cover the same nucleotides on both strands.
 */
enum class CanonicalValidity
{
    /**
     * @brief Skip the positions where only one strand is valid.
     */
    kBothStrands,

    /**
     * @brief Call back with the spaced k-mer of the valid strand where only one strand is valid.
     */
    kEitherStrand
};

} // namespace fisk
