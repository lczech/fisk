#pragma once

#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace fisk {

// =================================================================================================
//     SIMD Arch Concept
// =================================================================================================

// A SIMD arch is a stateless set of vector operations for one instruction set, operating on
// vectors of 64-bit lanes. They are the building blocks of the kernels, such as the bit extraction
// kernels in bit_extract/simd.hpp, which implement an algorithm for a given arch. SimdScalar is
// the trivial arch with a single lane, for the scalar variants of these kernels.
//
// Aligned loads and stores expect their memory to be aligned to the vector size, and take it as
// 64-bit words. Unaligned loads take any address, as raw memory, so that callers never need to form
// a misaligned pointer to a 64-bit word, whose value is unspecified. To build a vector
// from lane values that are held in registers instead, use from_values(): going through memory
// with several scalar stores and one vector load stalls the CPU on store forwarding. Conversely,
// for data in memory, a vector load is a single instruction, and preferable to from_values().
//
// Some operations only exist for some of the archs, and hence are not part of the SimdArch
// concept. Each of them has its own concept that refines SimdArch, to select an implementation
// by. The archs with a byte shuffle offer lookup_low_nibbles(), which SimdScalar and plain SSE2
// lack. The overloads of store_two_bit_codes() that take several vectors store them together, in
// fewer instructions per vector than one after the other, see SimdArchWithTwoBitStore. Likewise,
// the overloads of compare_eq_bytes_to_bits() that take several pairs of vectors compare them
// together, see SimdArchWithByteCompare.
// All archs but SSE2 can shift each lane by its own count, with shift_right_lanes() and
// shift_left_lanes(). SimdSSE2 has interleave_low() and interleave_high() instead, to pick lanes
// from vectors that were shifted as a whole.
//
// A `lane_mask` selects lanes in the form native to the arch: a vector with all bits set in the
// selected lanes and zero in the others, or the mask register of AVX512. lane_mask_from_bits()
// makes one from bit `j` for lane `j`, the form of compare_eq_bytes_to_bits() for the bytes of two
// vectors, see SimdVectorValidLanes::lane_mask() (core/types.hpp). select_lanes() takes the
// selected lanes from one vector and the others from a second one. min_lanes() takes the minimum
// of each lane of two vectors, as unsigned 64-bit values.

/**
 * @brief Concept for a SIMD arch, such as SimdAVX2.
 */
template <typename Simd>
concept SimdArch = requires(
    typename Simd::simd_vector const v,
    typename Simd::shift_count const count,
    std::uint64_t const* in,
    void const* raw,
    std::uint64_t* out,
    char* bytes,
    std::uint64_t value,
    std::array<std::uint64_t, Simd::lanes> values,
    typename Simd::lane_mask const mask
) {
    { Simd::lanes } -> std::convertible_to<std::size_t>;
    Simd::load_aligned(in);
    Simd::load_unaligned(raw);
    Simd::store_aligned(v, out);
    Simd::from_values(values);
    Simd::broadcast(value);
    Simd::zero();
    Simd::bitwise_and(v, v);
    Simd::bitwise_or(v, v);
    Simd::bitwise_xor(v, v);
    Simd::template shift_right<1>(v);
    Simd::make_shift_count(value);
    Simd::shift_right(v, count);
    Simd::byte_swap_lanes(v);
    Simd::template store_truncated_u16<false>(v, bytes);
    Simd::template store_truncated_u16<true>(v, bytes);
    Simd::template store_two_bit_codes<false>(v, bytes);
    Simd::template store_two_bit_codes<true>(v, bytes);
    { Simd::lane_mask_from_bits(value) } -> std::same_as<typename Simd::lane_mask>;
    Simd::select_lanes(mask, v, v);
    Simd::min_lanes(v, v);
    { Simd::compare_eq_bytes_to_bits(v, v) } -> std::same_as<std::uint64_t>;
};

/**
 * @brief Concept for a SIMD arch with a byte shuffle instruction.
 *
 * These archs offer lookup_low_nibbles(), which the concept checks for, and their
 * byte_swap_lanes() is a single instruction.
 */
template <typename Simd>
concept SimdArchWithByteShuffle = SimdArch<Simd> && requires(
    typename Simd::simd_vector const v,
    std::array<std::uint8_t, 16> const& table
) {
    Simd::lookup_low_nibbles(v, table);
};

namespace detail {

// The overload of store_two_bit_codes() for as many vectors as there are indices `I`.
template <typename Simd, std::size_t... I>
concept SimdArchWithTwoBitStoreOf = requires(typename Simd::simd_vector const v, char* bytes) {
    Simd::template store_two_bit_codes<false>((static_cast<void>(I), v)..., bytes);
    Simd::template store_two_bit_codes<true>((static_cast<void>(I), v)..., bytes);
};

template <typename Simd, std::size_t... I>
constexpr bool has_two_bit_store(std::index_sequence<I...>) noexcept
{
    return SimdArchWithTwoBitStoreOf<Simd, I...>;
}

} // namespace detail

/**
 * @brief Concept for a SIMD arch that can store the 2-bit codes of `Vectors` vectors at once, see
 * the overloads of store_two_bit_codes() for several vectors.
 *
 * `Vectors` has to be a power of two. Every arch stores a single vector.
 */
template <typename Simd, std::size_t Vectors>
concept SimdArchWithTwoBitStore = SimdArch<Simd> && std::has_single_bit(Vectors) &&
    detail::has_two_bit_store<Simd>(std::make_index_sequence<Vectors>{});

namespace detail {

// The overload of compare_eq_bytes_to_bits() for as many pairs of vectors as there are indices `I`.
template <typename Simd, std::size_t... I>
concept SimdArchWithByteCompareOf = requires(typename Simd::simd_vector const v) {
    {
        Simd::compare_eq_bytes_to_bits((static_cast<void>(I), v)..., (static_cast<void>(I), v)...)
    } -> std::same_as<std::uint64_t>;
};

template <typename Simd, std::size_t... I>
constexpr bool has_byte_compare(std::index_sequence<I...>) noexcept
{
    return SimdArchWithByteCompareOf<Simd, I...>;
}

} // namespace detail

/**
 * @brief Concept for a SIMD arch that can compare the bytes of `Vectors` pairs of vectors at once,
 * see the overloads of compare_eq_bytes_to_bits() for several vectors.
 *
 * These take the `Vectors` vectors `a` first, and then as many vectors `b`. Bit `j` of the result
 * is set if byte `j` of the vectors `a` equals the one of the vectors `b`, with the bytes numbered
 * through the vectors in order, so that all of them have to fit into the 64 bits of the result.
 * `Vectors` has to be a power of two. Every arch compares a single pair of vectors.
 */
template <typename Simd, std::size_t Vectors>
concept SimdArchWithByteCompare = SimdArch<Simd> && std::has_single_bit(Vectors) &&
    detail::has_byte_compare<Simd>(std::make_index_sequence<Vectors>{});

/**
 * @brief Concept for a SIMD arch that can shift each lane by its own count, see
 * shift_right_lanes() and shift_left_lanes().
 */
template <typename Simd>
concept SimdArchWithLaneShifts = SimdArch<Simd> && requires(typename Simd::simd_vector const v) {
    Simd::shift_right_lanes(v, v);
    Simd::shift_left_lanes(v, v);
};

} // namespace fisk
