#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

#include "fisk/core/cast.hpp"
#include "fisk/core/kmer.hpp"
#include "fisk/core/kmer_callback.hpp"
#include "fisk/core/types.hpp"
#include "fisk/simd/avx2.hpp"
#include "fisk/simd/avx512.hpp"
#include "fisk/simd/neon.hpp"
#include "fisk/simd/scalar.hpp"
#include "fisk/simd/sse2.hpp"
#include "fisk/util/random.hpp"
#include "testing.hpp"

using namespace fisk;

// The callbacks of the canonical extraction in core/kmer_callback.hpp, which take the k-mers of
// both strands from the fw_rc extraction and call the callback of the caller with the canonical
// one, against a scalar reference: the smaller of the two values where both strands are valid,
// and the value of the valid strand where only one is. For the spaced k-mers from checked input,
// with both CanonicalValidity values, for all pairs of valid lanes of the two strands, on every
// arch. The callbacks of the spaced k-mers for a single mask, `SingleMask`, also in the shorthand
// forms of the caller's callback without `mask_idx`.

// =================================================================================================
//     Helpers
// =================================================================================================

constexpr Encoding E = Encoding::kACGT;
constexpr Layout L = Layout::kMSB;

template <SimdArch Simd>
using LaneValues = std::array<std::uint64_t, Simd::lanes>;

// Random values of the lanes of the two strands, with the top bit set in some, as in the k-mers of
// k = 32, so that the minimum has to compare them as unsigned, and with `tie`, with the same value
// on both strands in the last lane.
template <SimdArch Simd>
static std::array<LaneValues<Simd>, 2> random_strand_values(Splitmix64& rng, bool tie)
{
    std::array<LaneValues<Simd>, 2> out{};
    for (auto& values : out) {
        for (std::size_t j = 0; j < Simd::lanes; ++j) {
            std::uint64_t const x = rng.get_uint64();
            values[j] = rng.get_uint64() % 2 ? x | (std::uint64_t{1} << 63) : x >> 1;
        }
    }
    if (tie) {
        out[1][Simd::lanes - 1] = out[0][Simd::lanes - 1];
    }
    return out;
}

template <SimdArch Simd>
static typename Simd::simd_vector load_lanes(LaneValues<Simd> const& values)
{
    alignas(64) std::uint64_t buf[Simd::lanes];
    std::copy(values.begin(), values.end(), buf);
    return Simd::load_aligned(buf);
}

template <SimdArch Simd>
static LaneValues<Simd> store_lanes(typename Simd::simd_vector vec)
{
    alignas(64) std::uint64_t buf[Simd::lanes];
    Simd::store_aligned(vec, buf);
    LaneValues<Simd> out{};
    std::copy(buf, buf + Simd::lanes, out.begin());
    return out;
}

// The scalar reference of a canonical value with `Validity`: whether there is one for strands
// that are valid as given, and its value.
template <CanonicalValidity Validity>
static bool canonical_reference(
    std::uint64_t fw, std::uint64_t rc, bool fw_valid, bool rc_valid, std::uint64_t& value
) {
    if (fw_valid && rc_valid) {
        value = fw < rc ? fw : rc;
        return true;
    }
    if (Validity == CanonicalValidity::kEitherStrand && (fw_valid || rc_valid)) {
        value = fw_valid ? fw : rc;
        return true;
    }
    return false;
}

// =================================================================================================
//     Vectors of Spaced K-mers, Checked
// =================================================================================================

// The callback of the vectors of spaced k-mers from checked input with `Validity`, for every pair
// of valid lanes of the two strands, given as SimdVectorValidLanes as the fw_rc extraction does:
// one call, with `pos` and `mask_idx` as they come, the valid lanes of the reference, and in each,
// the value of the reference. For a single mask, `SingleMask`, with mask 0, through the shorthand
// `callback(pos, kmers, lanes)`.
template <SimdArch Simd, CanonicalValidity Validity, bool SingleMask>
static void check_spaced_vector_valid_lanes()
{
    using V = SpacedKmerVector<E, L, Simd>;
    using Lanes = SimdVectorValidLanes<Simd>;
    constexpr std::uint64_t all_bits = std::uint64_t{1} << Simd::lanes;
    Splitmix64 rng(14241);
    for (std::size_t round = 0; round < 4; ++round) {
        auto const [fw, rc] = random_strand_values<Simd>(rng, round % 2 == 1);
        V const fw_kmers = spaced_kmer_vector_cast_unchecked<E, L, Simd>(load_lanes<Simd>(fw));
        V const rc_kmers = spaced_kmer_vector_cast_unchecked<E, L, Simd>(load_lanes<Simd>(rc));
        std::size_t mismatches = 0;
        for (std::uint64_t fw_bits = 0; fw_bits < all_bits; ++fw_bits) {
            for (std::uint64_t rc_bits = 0; rc_bits < all_bits; ++rc_bits) {
                std::size_t calls = 0;
                LaneValues<Simd> got{};
                std::uint64_t got_bits = 0;
                auto record = [&](std::size_t pos, std::size_t mask_idx, V kmers, Lanes lanes) {
                    ++calls;
                    mismatches += pos != 5 || mask_idx != (SingleMask ? 0 : 2);
                    got = store_lanes<Simd>(kmers.value);
                    got_bits = lanes.bits;
                };
                if constexpr (SingleMask) {
                    auto callback = [&](std::size_t pos, V kmers, Lanes lanes) {
                        record(pos, 0, kmers, lanes);
                    };
                    detail::spaced_kmer_canonical_vector_valid_lanes_callback<
                        E, L, Simd, true, Validity
                    >(callback)(5, 0, fw_kmers, rc_kmers, Lanes{fw_bits}, Lanes{rc_bits});
                } else {
                    detail::spaced_kmer_canonical_vector_valid_lanes_callback<
                        E, L, Simd, false, Validity
                    >(record)(5, 2, fw_kmers, rc_kmers, Lanes{fw_bits}, Lanes{rc_bits});
                }
                mismatches += calls != 1;
                std::uint64_t expected_bits = 0;
                for (std::size_t j = 0; j < Simd::lanes; ++j) {
                    std::uint64_t value = 0;
                    bool const valid = canonical_reference<Validity>(
                        fw[j], rc[j], (fw_bits >> j) & 1u, (rc_bits >> j) & 1u, value
                    );
                    expected_bits |= std::uint64_t{valid} << j;
                    mismatches += valid && got[j] != value;
                }
                mismatches += got_bits != expected_bits;
            }
        }
        EXPECT_EQ(mismatches, std::size_t{0});
    }
}

// The callbacks of the vectors without validity per strand, of contiguous k-mers in both forms and
// of spaced k-mers from unchecked input, also for a single mask through the shorthand
// `callback(pos, kmers, valid_count)`: one call with the minimum of each lane, and the count or
// the valid lanes as they come.
template <SimdArch Simd>
static void check_vectors_min()
{
    using KV = KmerVector<E, L, Simd>;
    using SV = SpacedKmerVector<E, L, Simd>;
    using Lanes = SimdVectorValidLanes<Simd>;
    Splitmix64 rng(14242);
    for (std::size_t round = 0; round < 8; ++round) {
        auto const [fw, rc] = random_strand_values<Simd>(rng, round % 2 == 1);
        LaneValues<Simd> expected{};
        for (std::size_t j = 0; j < Simd::lanes; ++j) {
            expected[j] = std::min(fw[j], rc[j]);
        }
        auto const fw_vec = load_lanes<Simd>(fw);
        auto const rc_vec = load_lanes<Simd>(rc);
        std::size_t const count = 1 + round % Simd::lanes;
        std::uint64_t const bits = round % (std::uint64_t{1} << Simd::lanes);
        std::size_t calls = 0;

        auto count_callback = [&](std::size_t pos, KV kmers, std::size_t valid_count) {
            ++calls;
            EXPECT_EQ(pos, std::size_t{7});
            EXPECT_TRUE(store_lanes<Simd>(kmers.value) == expected);
            EXPECT_EQ(valid_count, count);
        };
        detail::kmer_canonical_vector_callback<E, L, Simd>(count_callback)(
            7, kmer_vector_cast_unchecked<E, L, Simd>(fw_vec),
            kmer_vector_cast_unchecked<E, L, Simd>(rc_vec), count
        );

        auto lanes_callback = [&](std::size_t pos, KV kmers, Lanes lanes) {
            ++calls;
            EXPECT_EQ(pos, std::size_t{7});
            EXPECT_TRUE(store_lanes<Simd>(kmers.value) == expected);
            EXPECT_EQ(lanes.bits, bits);
        };
        detail::kmer_canonical_vector_callback<E, L, Simd>(lanes_callback)(
            7, kmer_vector_cast_unchecked<E, L, Simd>(fw_vec),
            kmer_vector_cast_unchecked<E, L, Simd>(rc_vec), Lanes{bits}
        );

        auto spaced_callback = [&](
            std::size_t pos, std::size_t mask_idx, SV kmers, std::size_t valid_count
        ) {
            ++calls;
            EXPECT_EQ(pos, std::size_t{7});
            EXPECT_EQ(mask_idx, std::size_t{1});
            EXPECT_TRUE(store_lanes<Simd>(kmers.value) == expected);
            EXPECT_EQ(valid_count, count);
        };
        detail::spaced_kmer_canonical_vector_callback<E, L, Simd, false>(spaced_callback)(
            7, 1, spaced_kmer_vector_cast_unchecked<E, L, Simd>(fw_vec),
            spaced_kmer_vector_cast_unchecked<E, L, Simd>(rc_vec), count
        );

        auto single_mask_callback = [&](std::size_t pos, SV kmers, std::size_t valid_count) {
            ++calls;
            EXPECT_EQ(pos, std::size_t{7});
            EXPECT_TRUE(store_lanes<Simd>(kmers.value) == expected);
            EXPECT_EQ(valid_count, count);
        };
        detail::spaced_kmer_canonical_vector_callback<E, L, Simd, true>(single_mask_callback)(
            7, 0, spaced_kmer_vector_cast_unchecked<E, L, Simd>(fw_vec),
            spaced_kmer_vector_cast_unchecked<E, L, Simd>(rc_vec), count
        );
        EXPECT_EQ(calls, std::size_t{4});
    }
}

template <SimdArch Simd>
static void check_arch()
{
    check_spaced_vector_valid_lanes<Simd, CanonicalValidity::kBothStrands, false>();
    check_spaced_vector_valid_lanes<Simd, CanonicalValidity::kEitherStrand, false>();
    check_spaced_vector_valid_lanes<Simd, CanonicalValidity::kBothStrands, true>();
    check_spaced_vector_valid_lanes<Simd, CanonicalValidity::kEitherStrand, true>();
    check_vectors_min<Simd>();
}

TEST(CoreKmerCallbackCanonical, VectorsScalar)
{
    check_arch<SimdScalar>();
}

#if defined(FISK_HAS_SSE2)
TEST(CoreKmerCallbackCanonical, VectorsSse2)
{
    check_arch<SimdSSE2>();
}
#endif

#if defined(FISK_HAS_AVX2)
TEST(CoreKmerCallbackCanonical, VectorsAvx2)
{
    check_arch<SimdAVX2>();
}
#endif

#if defined(FISK_HAS_AVX512)
TEST(CoreKmerCallbackCanonical, VectorsAvx512)
{
    check_arch<SimdAVX512>();
}
#endif

#if defined(FISK_HAS_NEON)
TEST(CoreKmerCallbackCanonical, VectorsNeon)
{
    check_arch<SimdNEON>();
}
#endif

// =================================================================================================
//     Single K-mers
// =================================================================================================

// The callback of single spaced k-mers from checked input with `Validity`, for each StrandValidity
// that the fw_rc extraction calls back with: one call with the value of the reference, with `pos`
// and `mask_idx` as they come, or none. For a single mask, `SingleMask`, with mask 0, through the
// shorthands `callback(pos, spaced_kmer)` and `callback(spaced_kmer)`, one call each.
template <CanonicalValidity Validity, bool SingleMask>
static void check_spaced_strand_validity()
{
    using S = SpacedKmer<E, L>;
    std::uint64_t const top = std::uint64_t{1} << 63;
    std::array<std::array<std::uint64_t, 2>, 5> const pairs{{
        {5, 9}, {9, 5}, {7, 7}, {top | 3, 4}, {4, top | 3}
    }};
    for (auto const& pair : pairs) {
        std::uint64_t const fw = pair[0];
        std::uint64_t const rc = pair[1];
        for (std::uint8_t bits = 1; bits <= 3; ++bits) {
            std::size_t calls = 0;
            auto record = [&](std::size_t pos, std::size_t mask_idx, S const& spaced_kmer) {
                ++calls;
                EXPECT_EQ(pos, std::size_t{3});
                EXPECT_EQ(mask_idx, std::size_t{SingleMask ? 0 : 1});
                std::uint64_t value = 0;
                canonical_reference<Validity>(fw, rc, bits & 1u, bits & 2u, value);
                EXPECT_EQ(spaced_kmer.value, value);
            };
            auto const run = [&](auto& callback, std::size_t mask_idx) {
                detail::spaced_kmer_canonical_strand_validity_callback<
                    E, L, SingleMask, Validity
                >(callback)(
                    3, mask_idx, spaced_kmer_cast_unchecked<E, L>(fw),
                    spaced_kmer_cast_unchecked<E, L>(rc), StrandValidity{bits}
                );
            };
            if constexpr (SingleMask) {
                auto with_pos = [&](std::size_t pos, S const& spaced_kmer) {
                    record(pos, 0, spaced_kmer);
                };
                auto without_pos = [&](S const& spaced_kmer) { record(3, 0, spaced_kmer); };
                run(with_pos, 0);
                run(without_pos, 0);
            } else {
                run(record, 1);
            }
            std::uint64_t value = 0;
            EXPECT_EQ(calls, (SingleMask ? 2 : 1) * std::size_t{
                canonical_reference<Validity>(fw, rc, bits & 1u, bits & 2u, value)
            });
        }
    }
}

TEST(CoreKmerCallbackCanonical, SpacedStrandValidity)
{
    check_spaced_strand_validity<CanonicalValidity::kBothStrands, false>();
    check_spaced_strand_validity<CanonicalValidity::kEitherStrand, false>();
    check_spaced_strand_validity<CanonicalValidity::kBothStrands, true>();
    check_spaced_strand_validity<CanonicalValidity::kEitherStrand, true>();
}

// The callbacks of single k-mers without validity per strand, of contiguous k-mers and of spaced
// k-mers from unchecked input, in the forms with `pos`, and of spaced k-mers for a single mask
// also through the shorthands without `mask_idx`: one call with the smaller value.
TEST(CoreKmerCallbackCanonical, SingleMin)
{
    using K = Kmer<E, L>;
    using S = SpacedKmer<E, L>;
    std::uint64_t const top = std::uint64_t{1} << 63;
    std::array<std::array<std::uint64_t, 2>, 4> const pairs{{
        {5, 9}, {9, 5}, {7, 7}, {top | 3, 4}
    }};
    for (auto const& pair : pairs) {
        std::uint64_t const fw = pair[0];
        std::uint64_t const rc = pair[1];
        std::size_t calls = 0;
        auto kmer_callback = [&](std::size_t pos, K const& kmer) {
            ++calls;
            EXPECT_EQ(pos, std::size_t{4});
            EXPECT_EQ(kmer.value, std::min(fw, rc));
        };
        detail::kmer_canonical_callback<E, L>(kmer_callback)(
            4, kmer_cast_unchecked<E, L>(fw), kmer_cast_unchecked<E, L>(rc)
        );
        auto spaced_callback = [&](std::size_t pos, std::size_t mask_idx, S const& spaced_kmer) {
            ++calls;
            EXPECT_EQ(pos, std::size_t{4});
            EXPECT_EQ(mask_idx, std::size_t{2});
            EXPECT_EQ(spaced_kmer.value, std::min(fw, rc));
        };
        detail::spaced_kmer_canonical_callback<E, L, false>(spaced_callback)(
            4, 2, spaced_kmer_cast_unchecked<E, L>(fw), spaced_kmer_cast_unchecked<E, L>(rc)
        );
        auto single_mask_callback = [&](std::size_t pos, S const& spaced_kmer) {
            ++calls;
            EXPECT_EQ(pos, std::size_t{4});
            EXPECT_EQ(spaced_kmer.value, std::min(fw, rc));
        };
        detail::spaced_kmer_canonical_callback<E, L, true>(single_mask_callback)(
            4, 0, spaced_kmer_cast_unchecked<E, L>(fw), spaced_kmer_cast_unchecked<E, L>(rc)
        );
        auto value_callback = [&](S const& spaced_kmer) {
            ++calls;
            EXPECT_EQ(spaced_kmer.value, std::min(fw, rc));
        };
        detail::spaced_kmer_canonical_callback<E, L, true>(value_callback)(
            4, 0, spaced_kmer_cast_unchecked<E, L>(fw), spaced_kmer_cast_unchecked<E, L>(rc)
        );
        EXPECT_EQ(calls, std::size_t{4});
    }
}
