#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "fisk/util/intrinsics.hpp"
#include "fisk/simd/simd.hpp"

namespace fisk {

// =================================================================================================
//     Neon
// =================================================================================================

#if defined(FISK_HAS_NEON)

/**
 * @brief Arm Neon SIMD arch, with two lanes.
 */
struct SimdNEON
{
    using simd_vector = uint64x2_t;
    using shift_count = int64x2_t;
    using lane_mask = uint64x2_t;
    static constexpr std::size_t lanes = 2;

    // -------------------------------------------
    //     Memory
    // -------------------------------------------

    static simd_vector load_aligned(std::uint64_t const* a) noexcept
    {
        return vld1q_u64(a);
    }

    static simd_vector load_unaligned(void const* a) noexcept
    {
        // Byte loads have no alignment requirement, unlike the 64-bit lane loads above.
        return vreinterpretq_u64_u8(vld1q_u8(static_cast<std::uint8_t const*>(a)));
    }

    static void store_aligned(simd_vector v, std::uint64_t* out) noexcept
    {
        vst1q_u64(out, v);
    }

    // -------------------------------------------
    //     Construction
    // -------------------------------------------

    static simd_vector from_values(std::array<std::uint64_t, lanes> values) noexcept
    {
        return vcombine_u64(
            vcreate_u64(values[0]),
            vcreate_u64(values[1])
        );
    }

    static simd_vector broadcast(std::uint64_t value) noexcept
    {
        return vdupq_n_u64(value);
    }

    static simd_vector zero() noexcept
    {
        return vdupq_n_u64(0);
    }

    // -------------------------------------------
    //     Bitwise
    // -------------------------------------------

    static simd_vector bitwise_and(simd_vector a, simd_vector b) noexcept
    {
        return vandq_u64(a, b);
    }

    static simd_vector bitwise_or(simd_vector a, simd_vector b) noexcept
    {
        return vorrq_u64(a, b);
    }

    static simd_vector bitwise_xor(simd_vector a, simd_vector b) noexcept
    {
        return veorq_u64(a, b);
    }

    // -------------------------------------------
    //     Shifts
    // -------------------------------------------

    // vshrq_n_u64() needs a compile time constant shift in [1, 64].
    template <int S>
    static simd_vector shift_right(simd_vector v) noexcept
    {
        return vshrq_n_u64(v, S);
    }

    // vshlq_u64() shifts left for positive counts, and right for negative ones.
    static shift_count make_shift_count(std::uint64_t n) noexcept
    {
        return vdupq_n_s64(-static_cast<std::int64_t>(n));
    }

    static simd_vector shift_right(simd_vector v, shift_count count) noexcept
    {
        return vshlq_u64(v, count);
    }

    // Shift each lane by its own count, which needs to be below 64. As above, vshlq_u64() shifts
    // right for negative counts.
    static simd_vector shift_right_lanes(simd_vector v, simd_vector counts) noexcept
    {
        return vshlq_u64(v, vnegq_s64(vreinterpretq_s64_u64(counts)));
    }

    static simd_vector shift_left_lanes(simd_vector v, simd_vector counts) noexcept
    {
        return vshlq_u64(v, vreinterpretq_s64_u64(counts));
    }

    // -------------------------------------------
    //     Compare
    // -------------------------------------------

    // Lane j keeps bit j and compares it to itself.
    static lane_mask lane_mask_from_bits(std::uint64_t bits) noexcept
    {
        uint64x2_t const select = vcombine_u64(vcreate_u64(1), vcreate_u64(2));
        return vceqq_u64(vandq_u64(vdupq_n_u64(bits), select), select);
    }

    static simd_vector select_lanes(lane_mask mask, simd_vector a, simd_vector b) noexcept
    {
        return vbslq_u64(mask, a, b);
    }

    // Neon has no 64-bit minimum, but an unsigned 64-bit compare.
    static simd_vector min_lanes(simd_vector a, simd_vector b) noexcept
    {
        return select_lanes(vcltq_u64(a, b), a, b);
    }

    // Bit j is set if byte j of `a` equals byte j of `b`. The forms for two and four vectors take
    // as many vectors `a`, followed by as many vectors `b`, and compare them at once, with the
    // bytes numbered through the vectors in order, as if they were one vector of 32 or 64 bytes,
    // see SimdArchWithByteCompare. Each equal byte j keeps bit j % 8, and pairwise additions sum
    // up each eight bytes, see store_two_bit_codes(): first of the vectors with each other, until
    // one is left, and then of that one with itself, until the sums are in its lowest bytes.
    template <std::same_as<simd_vector>... V>
    requires (sizeof...(V) == 2 || sizeof...(V) == 4 || sizeof...(V) == 8)
    static std::uint64_t compare_eq_bytes_to_bits(V... a_then_b) noexcept
    {
        constexpr std::size_t n = sizeof...(V) / 2;
        simd_vector const vectors[] = {a_then_b...};
        uint8x16_t const weights = vreinterpretq_u8_u64(vdupq_n_u64(0x8040201008040201ULL));
        uint8x16_t sums[n];
        for (std::size_t i = 0; i < n; ++i) {
            uint8x16_t const equal = vceqq_u8(
                vreinterpretq_u8_u64(vectors[i]), vreinterpretq_u8_u64(vectors[n + i])
            );
            sums[i] = vandq_u8(equal, weights);
        }
        for (std::size_t m = n; m > 1; m /= 2) {
            for (std::size_t i = 0; i < m / 2; ++i) {
                sums[i] = vpaddq_u8(sums[2 * i], sums[2 * i + 1]);
            }
        }
        for (std::size_t m = n; m < 8; m *= 2) {
            sums[0] = vpaddq_u8(sums[0], sums[0]);
        }

        // Two bytes of bits per vector.
        std::uint64_t bits = 0;
        std::memcpy(&bits, &sums[0], 2 * n);
        return bits;
    }

    // -------------------------------------------
    //     Bytes
    // -------------------------------------------

    static simd_vector byte_swap_lanes(simd_vector v) noexcept
    {
        return vreinterpretq_u64_u8(vrev64q_u8(vreinterpretq_u8_u64(v)));
    }

    // For each byte, look up its low four bits in the table. The table lookup of Neon indexes by
    // the whole byte, so that the other bits are masked out first.
    static simd_vector lookup_low_nibbles(
        simd_vector v, std::array<std::uint8_t, 16> const& table
    ) noexcept
    {
        uint8x16_t const nibbles = vandq_u8(vreinterpretq_u8_u64(v), vdupq_n_u8(0x0F));
        return vreinterpretq_u64_u8(vqtbl1q_u8(vld1q_u8(table.data()), nibbles));
    }

    // Store the low 16 bits of each lane contiguously.
    template <bool ByteSwap>
    static void store_truncated_u16(simd_vector v, char* out) noexcept
    {
        uint16x8_t low = vandq_u16(vreinterpretq_u16_u64(v), vdupq_n_u16(0xFFFF));
        if constexpr (ByteSwap) {
            low = vorrq_u16(vshlq_n_u16(low, 8), vshrq_n_u16(low, 8));
        }
        std::uint32_t const packed =
            static_cast<std::uint32_t>(vget_lane_u16(vget_low_u16(low), 0))
            | (static_cast<std::uint32_t>(vget_lane_u16(vget_high_u16(low), 0)) << 16);
        std::memcpy(out, &packed, sizeof(packed));
    }

    // Each byte holds a 2-bit code. Store them packed, four codes per byte, see SimdScalar. Each
    // code is first shifted to its place in its packed byte, see shift_two_bit_codes_(). The bits
    // of each four bytes then do not overlap, so that their sum is the packed byte. Pairwise
    // additions sum them up: vpaddq_u8() gives the sums of the adjacent bytes of its first
    // vector, followed by those of its second one. Adding the vector to itself twice leaves the
    // four packed bytes in its lowest bytes.
    template <bool MsbFirst>
    static void store_two_bit_codes(simd_vector v, char* out) noexcept
    {
        uint8x16_t const codes = shift_two_bit_codes_<MsbFirst>(v);
        uint8x16_t const pairs = vpaddq_u8(codes, codes);
        uint8x16_t const quads = vpaddq_u8(pairs, pairs);
        std::uint32_t const packed = vgetq_lane_u32(vreinterpretq_u32_u8(quads), 0);
        std::memcpy(out, &packed, sizeof(packed));
    }

    // Same as store_two_bit_codes() for one vector, but for two at once. The first pairwise
    // addition merges both vectors into one, and adding that to itself leaves the eight packed
    // bytes in its low half.
    template <bool MsbFirst>
    static void store_two_bit_codes(simd_vector v0, simd_vector v1, char* out) noexcept
    {
        uint8x16_t const pairs = vpaddq_u8(
            shift_two_bit_codes_<MsbFirst>(v0), shift_two_bit_codes_<MsbFirst>(v1)
        );
        vst1_u8(reinterpret_cast<std::uint8_t*>(out), vget_low_u8(vpaddq_u8(pairs, pairs)));
    }

    // Same as store_two_bit_codes() for one vector, but for four at once. The pairwise additions
    // merge the vectors in two pairs, and then both pairs into the sixteen packed bytes.
    template <bool MsbFirst>
    static void store_two_bit_codes(
        simd_vector v0, simd_vector v1, simd_vector v2, simd_vector v3, char* out
    ) noexcept
    {
        vst1q_u8(
            reinterpret_cast<std::uint8_t*>(out),
            vpaddq_u8(
                vpaddq_u8(shift_two_bit_codes_<MsbFirst>(v0), shift_two_bit_codes_<MsbFirst>(v1)),
                vpaddq_u8(shift_two_bit_codes_<MsbFirst>(v2), shift_two_bit_codes_<MsbFirst>(v3))
            )
        );
    }

    // Shift the 2-bit code of each byte to its place in the packed byte of its four bytes, see
    // store_two_bit_codes(): by 0, 2, 4, and 6 bits, or by 6, 4, 2, and 0 bits for MsbFirst.
    // vshlq_u8() shifts each byte by the count in the same byte of its second argument, here the
    // bytes of a 32-bit element, in little-endian order.
    template <bool MsbFirst>
    static uint8x16_t shift_two_bit_codes_(simd_vector v) noexcept
    {
        std::uint32_t const counts = MsbFirst ? 0x00020406 : 0x06040200;
        return vshlq_u8(vreinterpretq_u8_u64(v), vreinterpretq_s8_u32(vdupq_n_u32(counts)));
    }
};

static_assert(SimdArch<SimdNEON>);
static_assert(SimdArchWithLaneShifts<SimdNEON>);
static_assert(SimdArchWithByteShuffle<SimdNEON>);
static_assert(SimdArchWithTwoBitStore<SimdNEON, 2>);
static_assert(SimdArchWithTwoBitStore<SimdNEON, 4>);
static_assert(SimdArchWithByteCompare<SimdNEON, 2>);
static_assert(SimdArchWithByteCompare<SimdNEON, 4>);

#endif // FISK_HAS_NEON

} // namespace fisk
