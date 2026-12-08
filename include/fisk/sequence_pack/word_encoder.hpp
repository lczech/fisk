#pragma once

#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>

#include "fisk/util/intrinsics.hpp"
#include "fisk/simd/simd.hpp"
#include "fisk/simd/scalar.hpp"
#include "fisk/simd/sse2.hpp"
#include "fisk/simd/avx2.hpp"
#include "fisk/simd/avx512.hpp"
#include "fisk/simd/neon.hpp"
#include "fisk/core/types.hpp"
#include "fisk/bit_extract/bit_extract.hpp"
#include "fisk/bit_extract/simd.hpp"

namespace fisk {

// =================================================================================================
//     Word Encoders
// =================================================================================================

// Each of these encodes 8 ASCII characters, loaded as one little-endian word, into their packed
// 2-bit codes, for use with pack_sequence_unchecked(). They assume valid input: an invalid
// character is packed as an arbitrary code at its own position, without affecting any other
// position.
//
// WordEncoderPext and WordEncoderButterfly gather the code bits under a mask, via hardware PEXT
// or the software butterfly network. WordEncoderFold and WordEncoderDirect instead move the codes
// of each word together: the former with shifts and masks, the latter with instructions specific
// to the SIMD arch, which makes it the fastest of them. All are templated on a SIMD arch
// (simd/simd.hpp), with which they encode `lanes` words at once; WordEncoderPext still uses one
// PEXT per word. WordEncoderDirect can process several vectors of the arch per step.
//
// For pack_sequence_checked(), they also store which characters are valid nucleotides, one
// bit each, see valid_nucleotide_bits(). That only depends on the loaded characters, so that their
// store_valid_bits() takes those, not the codes.

// -----------------------------------------------------------------------------
//     Helper Functions
// -----------------------------------------------------------------------------

/**
 * @brief Concept for anything usable as a word encoder for pack_sequence_unchecked().
 *
 * Requires the encoder to state both conventions its output is in, from which
 * pack_sequence_unchecked() derives the type of the PackedSequence it fills, and to encode one
 * 8-character word at a time.
 *
 * It also states the number of `lanes`, that is, words that it encodes at once. With more than one,
 * pack_sequence_unchecked() additionally uses `simd_vector`, `load_unaligned()`, `store_packed()`,
 * and the call operator on a whole vector, as provided by the encoders that take a SIMD arch, and
 * pack_sequence_checked() also `store_valid_bits()`.
 */
template <typename T>
concept WordEncoder = requires(T const encoder, std::uint64_t word) {
    { T::encoding } -> std::convertible_to<Encoding>;
    { T::layout }   -> std::convertible_to<Layout>;
    { T::lanes }    -> std::convertible_to<std::size_t>;
    { encoder(word) } -> std::convertible_to<std::uint64_t>;
};

namespace detail {

/**
 * @brief Mask selecting the two code-bearing bits of every ASCII byte, for a given encoding.
 *
 * This is where the two bits end up after pack_prepare_codes(): bits 0-1 of every byte for ACGT,
 * which it computes explicitly; bits 1-2 for ACTG, which sit there in the raw byte already.
 */
template <Encoding E>
inline constexpr std::uint64_t pack_mask() noexcept
{
    if constexpr (E == Encoding::kACGT) {
        return 0x0303030303030303ULL;
    } else if constexpr (E == Encoding::kACTG) {
        return 0x0606060606060606ULL;
    } else {
        static_assert(dependent_false_v<E>, "Unhandled Encoding in pack_mask()");
        return 0;
    }
}

template <Encoding E>
inline constexpr std::uint64_t pack_mask_v = pack_mask<E>();

/**
 * @brief Apply the per-encoding pre-transform that puts the 2-bit codes under pack_mask_v.
 *
 * A no-op for ACTG, whose codes already sit under its mask; a SWAR bit trick for ACGT. ACTG needs
 * no shift down to bits 0-1 either: the extraction step (PEXT or the butterfly network) that
 * gathers the bits under pack_mask_v does that implicitly, as part of packing the gathered bits
 * together.
 */
template <Encoding E>
inline constexpr std::uint64_t pack_prepare_codes(std::uint64_t word) noexcept
{
    if constexpr (E == Encoding::kACGT) {
        return ((word >> 1) ^ (word >> 2)) & pack_mask_v<E>;
    } else if constexpr (E == Encoding::kACTG) {
        return word;
    } else {
        static_assert(dependent_false_v<E>, "Unhandled Encoding in pack_prepare_codes()");
        return 0;
    }
}

/**
 * @brief Prepare a chunk for extraction under a given layout.
 *
 * Byte-swaps for MSB, so that the chunk's first character ends up in the high bits; a no-op for
 * LSB, which is the order a little-endian load already gives.
 */
template <Layout L>
inline constexpr std::uint64_t pack_orient_chunk(std::uint64_t word) noexcept
{
    if constexpr (L == Layout::kMSB) {
        return byte_swap_64(word);
    } else if constexpr (L == Layout::kLSB) {
        return word;
    } else {
        static_assert(dependent_false_v<L>, "Unhandled Layout in pack_orient_chunk()");
        return 0;
    }
}

} // namespace detail

// -----------------------------------------------------------------------------
//     Nucleotide Validity
// -----------------------------------------------------------------------------

namespace detail {

// For each value of the low four bits of a character, the one valid nucleotide with these bits,
// in lower case, or zero if there is none. Setting bit 5 of a character, which turns upper case
// into lower case, does not change its low four bits, so that a character is valid if it equals
// its entry here after setting bit 5. Zero never equals a character with bit 5 set.
inline constexpr std::array<std::uint8_t, 16> valid_nucleotide_table = [] {
    std::array<std::uint8_t, 16> table{};
    for (char const c : {'a', 'c', 'g', 't'}) {
        table[static_cast<std::uint8_t>(c) & 0x0F] = static_cast<std::uint8_t>(c);
    }
    return table;
}();

// Form of valid_nucleotide_bits() for archs with a byte shuffle: compare each character, set to
// lower case, to its entry in valid_nucleotide_table. Several vectors, where the arch compares
// them at once, see SimdArchWithByteCompare, give the bits of their bytes one after the other.
template <SimdArchWithByteShuffle Simd, std::same_as<typename Simd::simd_vector>... V>
FISK_ALWAYS_INLINE
inline std::uint64_t valid_nucleotide_bits_lookup(V... v) noexcept
{
    typename Simd::simd_vector const lower_bit = Simd::broadcast(0x2020202020202020ULL);
    return Simd::compare_eq_bytes_to_bits(
        Simd::bitwise_or(v, lower_bit)...,
        Simd::lookup_low_nibbles(Simd::bitwise_or(v, lower_bit), valid_nucleotide_table)...
    );
}

// Form of valid_nucleotide_bits() for any arch: compare each character, set to lower case, to
// each of the four nucleotides.
template <SimdArch Simd>
FISK_ALWAYS_INLINE
inline std::uint64_t valid_nucleotide_bits_compare(typename Simd::simd_vector v) noexcept
{
    typename Simd::simd_vector const lower = Simd::bitwise_or(
        v, Simd::broadcast(0x2020202020202020ULL)
    );
    auto const equal = [lower](char nucleotide) {
        auto const n = static_cast<std::uint64_t>(static_cast<std::uint8_t>(nucleotide));
        return Simd::compare_eq_bytes_to_bits(lower, Simd::broadcast(n * 0x0101010101010101ULL));
    };
    return equal('a') | equal('c') | equal('g') | equal('t');
}

// SWAR form of valid_nucleotide_bits() for one word. A byte of `x = c ^ n` is zero if c equals n.
// The sum within its low seven bits then has no carry into bit 7, which keeps the test exact, and
// it combines the four nucleotides with one AND before gathering the eight bits by multiplication.
FISK_ALWAYS_INLINE
inline std::uint64_t valid_nucleotide_bits_swar(std::uint64_t word) noexcept
{
    constexpr std::uint64_t low7 = 0x7F7F7F7F7F7F7F7FULL;
    std::uint64_t const lower = word | 0x2020202020202020ULL;
    auto const nonzero = [lower](std::uint64_t nucleotide) {
        std::uint64_t const x = lower ^ (nucleotide * 0x0101010101010101ULL);
        return ((x & low7) + low7) | x;
    };
    std::uint64_t const invalid = nonzero('a') & nonzero('c') & nonzero('g') & nonzero('t');
    std::uint64_t const valid_high = ~(invalid | low7);
    return ((valid_high >> 7) * 0x0102040810204080ULL) >> 56;
}

/**
 * @brief Bit `j` is set if byte `j` of `v` is a valid nucleotide, that is, one of `ACGTacgt`.
 *
 * Validity is a property of the characters alone, so that this is the same for every Encoding and
 * Layout. Archs with a byte shuffle look up the one valid character for the low four bits of each
 * byte, the other vector archs compare to each of the four nucleotides, and SimdScalar uses SWAR.
 */
template <SimdArch Simd>
FISK_ALWAYS_INLINE
inline std::uint64_t valid_nucleotide_bits(typename Simd::simd_vector v) noexcept
{
    if constexpr (SimdArchWithByteShuffle<Simd>) {
        return valid_nucleotide_bits_lookup<Simd>(v);
    } else if constexpr (Simd::lanes > 1) {
        return valid_nucleotide_bits_compare<Simd>(v);
    } else {
        static_assert(std::same_as<Simd, SimdScalar>, "Unhandled SIMD arch with a single lane");
        return valid_nucleotide_bits_swar(v);
    }
}

// Store the validity bits of the `Simd::lanes` words of `v`, one byte per word, see the
// `store_valid_bits()` of the word encoders.
template <SimdArch Simd>
FISK_ALWAYS_INLINE
inline void store_valid_nucleotide_bits(typename Simd::simd_vector v, std::uint8_t* out) noexcept
{
    std::uint64_t const bits = valid_nucleotide_bits<Simd>(v);
    std::memcpy(out, &bits, Simd::lanes);
}

} // namespace detail

// -----------------------------------------------------------------------------
//     Nucleotide Codes
// -----------------------------------------------------------------------------

namespace detail {

// The code of Encoding `E` of a character, for each value of its low four bits, which are all that
// the code depends on.
template <Encoding E>
inline constexpr std::array<std::uint8_t, 16> nucleotide_code_table = [] {
    std::array<std::uint8_t, 16> table{};
    for (std::uint64_t nibble = 0; nibble < table.size(); ++nibble) {
        std::uint64_t const code = pack_prepare_codes<E>(nibble) & pack_mask_v<E>;
        table[nibble] = static_cast<std::uint8_t>(code >> std::countr_zero(pack_mask_v<E>));
    }
    return table;
}();

/**
 * @brief Reduce each byte of `v` to the 2-bit code of Encoding `E` of its character, in the two
 * lowest bits of the byte, with the other bits zero.
 *
 * Archs with a byte shuffle look up the code in a table, the others compute it with shifts. The
 * shifts are per lane, but what they move across byte boundaries is masked out. Invalid characters
 * get an arbitrary code, which is also within 0-3; for characters of 128 and above, it can differ
 * between the two forms.
 */
template <Encoding E, SimdArch Simd>
FISK_ALWAYS_INLINE
inline typename Simd::simd_vector nucleotide_code_bytes(typename Simd::simd_vector v) noexcept
{
    if constexpr (SimdArchWithByteShuffle<Simd>) {
        return Simd::lookup_low_nibbles(v, nucleotide_code_table<E>);
    } else {
        if constexpr (E == Encoding::kACGT) {
            v = Simd::bitwise_xor(
                Simd::template shift_right<1>(v), Simd::template shift_right<2>(v)
            );
        } else if constexpr (E == Encoding::kACTG) {
            v = Simd::template shift_right<1>(v);
        } else {
            static_assert(dependent_false_v<E>, "Unhandled Encoding in nucleotide_code_bytes()");
        }
        return Simd::bitwise_and(v, Simd::broadcast(0x0303030303030303ULL));
    }
}

} // namespace detail

// =================================================================================================
//     Word Encoder Pext
// =================================================================================================

#if defined(FISK_HAS_BMI2)

/**
 * @brief Encode 8 ASCII characters into packed 2-bit codes via a single hardware PEXT call.
 *
 * PEXT has no vector form, so that the SIMD arch serves to process `lanes` words per step: the
 * steps before the PEXT of each word, and their validity for pack_sequence_checked(), see
 * store_valid_bits(), are done on all of them at once.
 */
template <Encoding E, Layout L, SimdArch Simd = SimdScalar>
struct WordEncoderPext
{
    static constexpr Encoding encoding = E;
    static constexpr Layout layout = L;
    static constexpr std::size_t lanes = Simd::lanes;

    // The words of one step twice: as words for their PEXT, and as a vector for the steps before it
    // and for their validity. Loading the words directly saves moving them out of the vector where
    // they need no steps before their PEXT.
    struct simd_vector
    {
        std::array<std::uint64_t, lanes> words;
        typename Simd::simd_vector vector;
    };

    static simd_vector load_unaligned(void const* a) noexcept
    {
        simd_vector x;
        std::memcpy(x.words.data(), a, sizeof(x.words));
        x.vector = Simd::load_unaligned(a);
        return x;
    }

    // Each code holds the 8 nucleotides of its word in its low 16 bits, see write_two_bit_chunk().
    // Two or four of them make up one store. For MSB, the two bytes of each code have to be
    // swapped: putting the codes together in reverse order and swapping all bytes does that at
    // once.
    static void store_packed(std::array<std::uint64_t, lanes> const& codes, char* out) noexcept
    {
        constexpr std::size_t group = lanes < 4 ? lanes : 4;
        static_assert(group == 2 || group == 4);
        for (std::size_t i = 0; i < lanes; i += group) {
            std::uint64_t packed = 0;
            if constexpr (L == Layout::kMSB) {
                for (std::size_t j = 0; j < group; ++j) {
                    packed |= codes[i + j] << (16 * (group - 1 - j));
                }
                if constexpr (group == 4) {
                    packed = detail::byte_swap_64(packed);
                } else {
                    packed = detail::byte_swap_32(static_cast<std::uint32_t>(packed));
                }
            } else if constexpr (L == Layout::kLSB) {
                for (std::size_t j = 0; j < group; ++j) {
                    packed |= codes[i + j] << (16 * j);
                }
            } else {
                static_assert(
                    detail::dependent_false_v<L>,
                    "Unhandled Layout in WordEncoderPext::store_packed()"
                );
            }
            std::memcpy(out + 2 * i, &packed, 2 * group);
        }
    }

    static void store_valid_bits(simd_vector const& x, std::uint8_t* out) noexcept
    {
        detail::store_valid_nucleotide_bits<Simd>(x.vector, out);
    }

    // The steps of pack_orient_chunk() and pack_prepare_codes() are done for all words at once,
    // and then replace the loaded words. The store forwards to the loads of the words.
    FISK_ALWAYS_INLINE
    std::array<std::uint64_t, lanes> operator()(simd_vector const& x) const noexcept
    requires (lanes > 1)
    {
        alignas(64) std::array<std::uint64_t, lanes> words = x.words;
        if constexpr (L == Layout::kMSB || E == Encoding::kACGT) {
            typename Simd::simd_vector v = x.vector;
            if constexpr (L == Layout::kMSB) {
                v = Simd::byte_swap_lanes(v);
            }
            if constexpr (E == Encoding::kACGT) {
                v = Simd::bitwise_and(
                    Simd::bitwise_xor(
                        Simd::template shift_right<1>(v), Simd::template shift_right<2>(v)
                    ),
                    Simd::broadcast(detail::pack_mask_v<E>)
                );
            }
            Simd::store_aligned(v, words.data());
        }
        std::array<std::uint64_t, lanes> codes;
        for (std::size_t i = 0; i < lanes; ++i) {
            codes[i] = bit_extract_pext(words[i], BitExtractMask(detail::pack_mask_v<E>));
        }
        return codes;
    }

    inline std::uint64_t operator()(std::uint64_t word) const noexcept
    {
        word = detail::pack_prepare_codes<E>(detail::pack_orient_chunk<L>(word));
        return bit_extract_pext(word, BitExtractMask(detail::pack_mask_v<E>));
    }
};

#endif // FISK_HAS_BMI2

// =================================================================================================
//     Word Encoder Butterfly
// =================================================================================================

/**
 * @brief Same as WordEncoderPext, via the software butterfly network instead of PEXT.
 *
 * The fallback tier for hardware without fast PEXT (e.g. pre-Zen3 AMD, where PEXT/PDEP are
 * microcoded and slow), or without PEXT at all.
 *
 * With a SIMD arch other than SimdScalar (see simd/simd.hpp), the call operator on a whole
 * `simd_vector` encodes `lanes` words at once, applying the same steps to each lane. The call
 * operator on a single word remains, for sequences shorter than a vector, and for the last
 * nucleotides of a sequence that do not fill a whole word.
 *
 * The encoder is stateless: its butterfly mask is a compile-time constant, so that the compiler
 * can keep it in registers. A mask in the encoder object instead would have to be reloaded after
 * each store of packed bytes, which might alias it. For the same reason, the call operators are
 * forced inline, as otherwise the constants would be rebuilt on each call.
 */
template <Encoding E, Layout L, SimdArch Simd = SimdScalar>
struct WordEncoderButterfly
{
    static constexpr Encoding encoding = E;
    static constexpr Layout layout = L;
    static constexpr std::size_t lanes = Simd::lanes;
    using simd_vector = typename Simd::simd_vector;

    static constexpr BitExtractButterflyMask table =
        make_bit_extract_butterfly_mask(detail::pack_mask_v<E>);

    static simd_vector load_unaligned(void const* a) noexcept
    {
        return Simd::load_unaligned(a);
    }

    // Each lane holds its 8 nucleotides in its low 16 bits, see write_two_bit_chunk().
    static void store_packed(simd_vector const& v, char* out) noexcept
    {
        if constexpr (L == Layout::kMSB) {
            Simd::template store_truncated_u16<true>(v, out);
        } else if constexpr (L == Layout::kLSB) {
            Simd::template store_truncated_u16<false>(v, out);
        } else {
            static_assert(
                detail::dependent_false_v<L>,
                "Unhandled Layout in WordEncoderButterfly::store_packed()"
            );
        }
    }

    static void store_valid_bits(simd_vector const& v, std::uint8_t* out) noexcept
    {
        detail::store_valid_nucleotide_bits<Simd>(v, out);
    }

    // For SimdScalar, the vector is a single word, which is encoded by the call operator below.
    FISK_ALWAYS_INLINE
    simd_vector operator()(simd_vector x) const noexcept
    requires (lanes > 1)
    {
        if constexpr (L == Layout::kMSB) {
            x = Simd::byte_swap_lanes(x);
        } else if constexpr (L == Layout::kLSB) {
            // A little-endian load already has the nucleotides in order.
        } else {
            static_assert(
                detail::dependent_false_v<L>, "Unhandled Layout in WordEncoderButterfly::operator()"
            );
        }
        if constexpr (E == Encoding::kACGT) {
            simd_vector const s1 = Simd::template shift_right<1>(x);
            simd_vector const s2 = Simd::template shift_right<2>(x);
            simd_vector const acgt_mask = Simd::broadcast(detail::pack_mask_v<Encoding::kACGT>);
            x = Simd::bitwise_and(Simd::bitwise_xor(s1, s2), acgt_mask);
        } else if constexpr (E == Encoding::kACTG) {
            // The codes already sit in bits 1-2 of each byte, see pack_prepare_codes().
        } else {
            static_assert(
                detail::dependent_false_v<E>,
                "Unhandled Encoding in WordEncoderButterfly::operator()"
            );
        }
        return BitExtractKernelButterfly<Simd>::bit_extract(x, table);
    }

    FISK_ALWAYS_INLINE
    std::uint64_t operator()(std::uint64_t word) const noexcept
    {
        return bit_extract_butterfly(
            detail::pack_prepare_codes<E>(detail::pack_orient_chunk<L>(word)), table
        );
    }
};

// =================================================================================================
//     Word Encoder Fold
// =================================================================================================

/**
 * @brief Encode ASCII characters into packed 2-bit codes by folding them together pairwise.
 *
 * Three rounds of shifting and masking move the codes next to each other: first the two codes of
 * each two bytes, then the resulting pairs, and then the two halves of each word. This only uses
 * the operations that every SIMD arch provides (see simd/simd.hpp), without any code specific to
 * an arch. It is faster than WordEncoderButterfly, but slower than WordEncoderDirect on all archs
 * measured, and is kept as a simple reference to compare against.
 *
 * As for WordEncoderButterfly, the call operator on a whole `simd_vector` processes `lanes` words
 * at once, and the one on a single word the rest.
 */
template <Encoding E, Layout L, SimdArch Simd = SimdScalar>
struct WordEncoderFold
{
    static constexpr Encoding encoding = E;
    static constexpr Layout layout = L;
    static constexpr std::size_t lanes = Simd::lanes;
    using simd_vector = typename Simd::simd_vector;

    static simd_vector load_unaligned(void const* a) noexcept
    {
        return Simd::load_unaligned(a);
    }

    // Each lane holds its 8 nucleotides in its low 16 bits, see write_two_bit_chunk().
    static void store_packed(simd_vector const& v, char* out) noexcept
    {
        if constexpr (L == Layout::kMSB) {
            Simd::template store_truncated_u16<true>(v, out);
        } else if constexpr (L == Layout::kLSB) {
            Simd::template store_truncated_u16<false>(v, out);
        } else {
            static_assert(
                detail::dependent_false_v<L>, "Unhandled Layout in WordEncoderFold::store_packed()"
            );
        }
    }

    static void store_valid_bits(simd_vector const& v, std::uint8_t* out) noexcept
    {
        detail::store_valid_nucleotide_bits<Simd>(v, out);
    }

    // For SimdScalar, the vector is a single word, which is encoded by the call operator below.
    FISK_ALWAYS_INLINE
    simd_vector operator()(simd_vector x) const noexcept
    requires (lanes > 1)
    {
        return fold_<Simd>(x);
    }

    FISK_ALWAYS_INLINE
    std::uint64_t operator()(std::uint64_t word) const noexcept
    {
        return fold_<SimdScalar>(word) & 0xFFFF;
    }

private:

    // The result is in the low 16 bits of each lane; the bits above them are not cleared.
    template <SimdArch S>
    FISK_ALWAYS_INLINE
    static typename S::simd_vector fold_(typename S::simd_vector x) noexcept
    {
        if constexpr (L == Layout::kMSB) {
            x = S::byte_swap_lanes(x);
        } else if constexpr (L == Layout::kLSB) {
            // A little-endian load already has the nucleotides in order.
        } else {
            static_assert(detail::dependent_false_v<L>, "Unhandled Layout in WordEncoderFold");
        }
        if constexpr (E == Encoding::kACGT) {
            x = S::bitwise_xor(S::template shift_right<1>(x), S::template shift_right<2>(x));
        } else if constexpr (E == Encoding::kACTG) {
            // The codes already sit in bits 1-2 of each byte, see pack_prepare_codes().
        } else {
            static_assert(detail::dependent_false_v<E>, "Unhandled Encoding in WordEncoderFold");
        }

        // Bit offset of the codes within their bytes, which the folded codes keep until the end.
        constexpr int offset = std::countr_zero(detail::pack_mask_v<E>);
        x = S::bitwise_and(x, S::broadcast(detail::pack_mask_v<E>));
        x = S::bitwise_and(
            S::bitwise_or(x, S::template shift_right<6>(x)),
            S::broadcast(0x000F000F000F000FULL << offset)
        );
        x = S::bitwise_and(
            S::bitwise_or(x, S::template shift_right<12>(x)),
            S::broadcast(0x000000FF000000FFULL << offset)
        );
        x = S::bitwise_or(x, S::template shift_right<24>(x));
        if constexpr (offset != 0) {
            x = S::template shift_right<offset>(x);
        }
        return x;
    }
};

// =================================================================================================
//     Word Encoder Direct
// =================================================================================================

/**
 * @brief Encode ASCII characters into packed 2-bit codes via the direct code packing of the arch.
 *
 * Instead of gathering bits under a mask, this reduces each character to its 2-bit code, and then
 * packs each four codes into a byte with a few instructions that are specific to the SIMD arch,
 * see `store_two_bit_codes()` in simd/simd.hpp. This is the fastest word encoder on every arch.
 *
 * The codes are those of nucleotide_code_bytes(): where the arch has a byte shuffle, they are
 * looked up in a table. For invalid characters of 128 and above, this can give a different code
 * than the other word encoders do.
 *
 * Each step processes `Vectors` vectors of the arch, and `lanes` is accordingly that many times
 * the lanes of the arch. Storing the packed bytes of several vectors together takes fewer
 * instructions per vector than storing them one after the other, see SimdArchWithTwoBitStore,
 * for the archs that can. The packing uses the encoders of shorter steps for the end of a
 * sequence and for short sequences, see NarrowerWordEncoder.
 *
 * As for WordEncoderButterfly, the call operator on a whole `simd_vector` processes `lanes` words
 * at once, and the one on a single word the rest.
 */
template <Encoding E, Layout L, SimdArch Simd = SimdScalar, std::size_t Vectors = 1>
requires SimdArchWithTwoBitStore<Simd, Vectors>
struct WordEncoderDirect
{
    static constexpr Encoding encoding = E;
    static constexpr Layout layout = L;
    static constexpr std::size_t vectors = Vectors;
    static constexpr std::size_t lanes = Vectors * Simd::lanes;

    // The vectors of one step. Not a std::array, as GCC warns about vector types as template
    // arguments.
    struct simd_vector
    {
        typename Simd::simd_vector v[Vectors];
    };

    static simd_vector load_unaligned(void const* a) noexcept
    {
        simd_vector x;
        for (std::size_t i = 0; i < Vectors; ++i) {
            x.v[i] = Simd::load_unaligned(static_cast<char const*>(a) + 8 * Simd::lanes * i);
        }
        return x;
    }

    // Each byte holds the code of its nucleotide, see the call operator below.
    static void store_packed(simd_vector const& x, char* out) noexcept
    {
        static_assert(
            L == Layout::kMSB || L == Layout::kLSB,
            "Unhandled Layout in WordEncoderDirect::store_packed()"
        );
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            Simd::template store_two_bit_codes<L == Layout::kMSB>(x.v[I]..., out);
        }(std::make_index_sequence<Vectors>{});
    }

    // Where the arch compares the bytes of all vectors at once, see SimdArchWithByteCompare, their
    // validity bits are gathered together, and otherwise per vector.
    static void store_valid_bits(simd_vector const& x, std::uint8_t* out) noexcept
    {
        if constexpr (Vectors > 1 && SimdArchWithByteCompare<Simd, Vectors>) {
            std::uint64_t const bits = [&]<std::size_t... I>(std::index_sequence<I...>) {
                return detail::valid_nucleotide_bits_lookup<Simd>(x.v[I]...);
            }(std::make_index_sequence<Vectors>{});
            std::memcpy(out, &bits, lanes);
        } else {
            for (std::size_t i = 0; i < Vectors; ++i) {
                detail::store_valid_nucleotide_bits<Simd>(x.v[i], out + Simd::lanes * i);
            }
        }
    }

    // For SimdScalar, the vector is a single word, which is encoded by the call operator below.
    FISK_ALWAYS_INLINE
    simd_vector operator()(simd_vector const& x) const noexcept
    requires (lanes > 1)
    {
        simd_vector codes;
        for (std::size_t i = 0; i < Vectors; ++i) {
            codes.v[i] = detail::nucleotide_code_bytes<E, Simd>(x.v[i]);
        }
        return codes;
    }

    FISK_ALWAYS_INLINE
    std::uint64_t operator()(std::uint64_t word) const noexcept
    {
        return SimdScalar::pack_two_bit_codes_(
            detail::nucleotide_code_bytes<E, SimdScalar>(detail::pack_orient_chunk<L>(word))
        );
    }
};

// =================================================================================================
//     Narrower Word Encoder
// =================================================================================================

namespace detail {

// The arch of the build whose vectors are half as wide as those of `Simd`, as `type`, if any.
template <typename Simd>
struct NarrowerSimdArch
{};

#if defined(FISK_HAS_AVX512) && defined(FISK_HAS_AVX2)
template <>
struct NarrowerSimdArch<SimdAVX512>
{
    using type = SimdAVX2;
};
#endif

#if defined(FISK_HAS_AVX2) && defined(FISK_HAS_SSE2)
template <>
struct NarrowerSimdArch<SimdAVX2>
{
    using type = SimdSSE2;
};
#endif

} // namespace detail

/**
 * @brief The word encoder whose steps are half as long as those of `Encoder`, as `type`, if any.
 *
 * For WordEncoderDirect, that is the same encoder with half as many vectors per step, and after a
 * single vector, the one of a single vector of the arch whose vectors are half as wide, such as
 * AVX2 after AVX512, and SSE2 after AVX2.
 *
 * pack_sequence_unchecked() and pack_sequence_checked() pack a sequence that is shorter than one
 * step with the narrower encoder, and so on, so that only sequences shorter than one vector of the
 * narrowest encoder are packed one word at a time. After the full steps, they pack the rest of a
 * sequence with one step of the encoder of the fewest vectors of the same arch whose step covers
 * it.
 */
template <typename Encoder>
struct NarrowerWordEncoder
{};

template <Encoding E, Layout L, SimdArch Simd, std::size_t Vectors>
requires (Vectors > 1)
struct NarrowerWordEncoder<WordEncoderDirect<E, L, Simd, Vectors>>
{
    using type = WordEncoderDirect<E, L, Simd, Vectors / 2>;
};

template <Encoding E, Layout L, SimdArch Simd>
requires requires { typename detail::NarrowerSimdArch<Simd>::type; }
struct NarrowerWordEncoder<WordEncoderDirect<E, L, Simd, 1>>
{
    using type = WordEncoderDirect<E, L, typename detail::NarrowerSimdArch<Simd>::type, 1>;
};

// =================================================================================================
//     Default Word Encoder
// =================================================================================================

/**
 * @brief The fastest word encoder of the build for long sequences: WordEncoderDirect with four
 * vectors per step of the widest arch of the build of AVX512, AVX2, SSE2 (whose stores of several
 * vectors need SSSE3), and Neon, else WordEncoderButterfly.
 *
 * The packing functions without an encoder argument and for_each_kmer() and
 * for_each_spaced_kmer() pack with it. Short sequences and the end of each one are packed with
 * fewer vectors, see NarrowerWordEncoder.
 */
#if defined(FISK_HAS_AVX512)
template <Encoding E, Layout L>
using DefaultWordEncoder = WordEncoderDirect<E, L, SimdAVX512, 4>;
#elif defined(FISK_HAS_AVX2)
template <Encoding E, Layout L>
using DefaultWordEncoder = WordEncoderDirect<E, L, SimdAVX2, 4>;
#elif defined(FISK_HAS_SSSE3)
template <Encoding E, Layout L>
using DefaultWordEncoder = WordEncoderDirect<E, L, SimdSSE2, 4>;
#elif defined(FISK_HAS_NEON)
template <Encoding E, Layout L>
using DefaultWordEncoder = WordEncoderDirect<E, L, SimdNEON, 4>;
#else
template <Encoding E, Layout L>
using DefaultWordEncoder = WordEncoderButterfly<E, L>;
#endif

} // namespace fisk
