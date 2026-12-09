#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

#include "fisk/core/cast.hpp"
#include "fisk/core/kmer.hpp"
#include "fisk/core/kmer_callback.hpp"
#include "fisk/simd/simd.hpp"
#include "fisk/simd/avx2.hpp"
#include "fisk/simd/avx512.hpp"
#include "fisk/simd/neon.hpp"
#include "fisk/simd/scalar.hpp"
#include "fisk/simd/sse2.hpp"
#include "fisk/core/types.hpp"
#include "fisk/kmer_extract/packed_bytewise_simd.hpp"
#include "kmer_extract/common.hpp"
#include "testing.hpp"

using namespace fisk;

// The extraction of the k-mers of both strands by the loops of packed_bytewise_simd.hpp, see
// test_packed_bytewise_simd.cpp for the forward k-mers. A file of its own, as its checks compile
// the loops once more for each arch.

// =================================================================================================
//     Helpers
// =================================================================================================

// Appends the k-mers of both strands of the vectors `fw` and `rc` from `pos` on to `out`: the
// first `validity` lanes for a count, or the lanes set in `validity` for valid lanes. Also checks
// the vectors as the checks of the forward loops do: they cover the positions in order,
// `Simd::lanes` at a time from `next_pos` on, only the last one has fewer than all lanes for a
// count, and none has a valid lane beyond the last of the `num_kmers` k-mers.
template <SimdArch Simd, typename Validity>
static void append_fw_rc_lanes(
    FwRcKmers& out, std::size_t& next_pos, std::size_t num_kmers, std::size_t pos,
    typename Simd::simd_vector fw, typename Simd::simd_vector rc, Validity validity
) {
    constexpr std::size_t lanes = Simd::lanes;
    EXPECT_EQ(pos, next_pos);
    next_pos = pos + lanes;

    alignas(64) std::uint64_t fw_buf[lanes];
    alignas(64) std::uint64_t rc_buf[lanes];
    Simd::store_aligned(fw, fw_buf);
    Simd::store_aligned(rc, rc_buf);
    std::uint64_t bits = 0;
    if constexpr (std::is_same_v<Validity, SimdVectorValidLanes<Simd>>) {
        bits = validity.bits;
        EXPECT_EQ(bits >> lanes, std::uint64_t{0});
    } else {
        EXPECT_TRUE(pos < num_kmers);
        std::size_t const remaining = pos < num_kmers ? num_kmers - pos : 0;
        std::size_t const count = remaining < lanes ? remaining : lanes;
        EXPECT_EQ(validity, count);
        bits = (std::uint64_t{1} << (validity < lanes ? validity : lanes)) - 1u;
    }
    for (std::size_t j = 0; j < lanes; ++j) {
        if ((bits >> j) & 1u) {
            EXPECT_TRUE(pos + j < num_kmers);
            out.positions.push_back(pos + j);
            out.fw_values.push_back(fw_buf[j]);
            out.rc_values.push_back(rc_buf[j]);
        }
    }
}

// The loops of the k-mers of both strands of the arch `Simd`, with a sequence and its complement
// buffer, see kmer_extract/common.hpp: the dispatch, with the vectors of both strands, and with the
// pairs of single k-mers from for_each_valid_lane_fw_rc() in both callback forms, and the
// narrow-width (k up to 29) and full-width loops, with their vectors as they emit them.
template <SimdArch Simd>
static constexpr auto fw_rc_simd = [](auto const& seq, std::size_t k) {
    using Seq = std::remove_cvref_t<decltype(seq)>;
    constexpr Encoding E = Seq::encoding;
    constexpr Layout L = Seq::layout;
    using Validity = std::conditional_t<
        PackedSequenceWithValidityType<Seq>, SimdVectorValidLanes<Simd>, std::size_t
    >;
    std::size_t const num_kmers = seq.length() >= k ? seq.length() - k + 1 : 0;
    std::vector<FwRcKmers> runs(3);
    runs.reserve(5);

    std::size_t next_pos = 0;
    detail::for_each_kmer_fw_rc_packed_bytewise_simd<Simd>(
        seq, k, [&](
            std::size_t pos, KmerVector<E, L, Simd> fw_kmers, KmerVector<E, L, Simd> rc_kmers,
            Validity validity
        ) {
            append_fw_rc_lanes<Simd>(
                runs[0], next_pos, num_kmers, pos, kmer_value(fw_kmers), kmer_value(rc_kmers),
                validity
            );
        }
    );
    EXPECT_TRUE(next_pos >= num_kmers);

    detail::for_each_kmer_fw_rc_packed_bytewise_simd<Simd>(
        seq, k, [&](std::size_t pos, auto fw_kmers, auto rc_kmers, Validity validity) {
            for_each_valid_lane_fw_rc(
                pos, fw_kmers, rc_kmers, validity,
                FwRcKmerCollector<E, L>{&runs[1]}
            );
        }
    );
    runs[2].with_positions = false;
    detail::for_each_kmer_fw_rc_packed_bytewise_simd<Simd>(
        seq, k, [&](std::size_t pos, auto fw_kmers, auto rc_kmers, Validity validity) {
            for_each_valid_lane_fw_rc(
                pos, fw_kmers, rc_kmers, validity,
                FwRcKmerValueCollector<E, L>{&runs[2]}
            );
        }
    );

    // The loops as the dispatch calls them, and the full-width loop also for k up to 29.
    auto const emit_into = [&](FwRcKmers& out) {
        next_pos = 0;
        return [&out, &next_pos, num_kmers](
            std::size_t pos, detail::SimdVectorSet<Simd, 2> const& vecs, Validity validity
        ) {
            append_fw_rc_lanes<Simd>(
                out, next_pos, num_kmers, pos, vecs.at[0], vecs.at[1], validity
            );
        };
    };
    if (k <= 29) {
        detail::for_each_kmer_packed_bytewise_simd_narrow_width<Simd>(
            seq, k, emit_into(runs.emplace_back())
        );
    }
    detail::for_each_kmer_packed_bytewise_simd_full_width<Simd>(
        seq, k, emit_into(runs.emplace_back())
    );
    return runs;
};

// The forward loops of the arch `Simd`, on the forward sequence alone.
template <SimdArch Simd>
static constexpr auto fw_rc_forward_simd = [](auto const& packed, std::size_t k) {
    using Seq = std::remove_cvref_t<decltype(packed)>;
    FwRcKmers out;
    auto const single = [&](std::size_t pos, Kmer<Seq::encoding, Seq::layout> kmer) {
        out.positions.push_back(pos);
        out.fw_values.push_back(kmer_value(kmer));
    };
    if constexpr (PackedSequenceWithValidityType<Seq>) {
        for_each_kmer_packed_checked_bytewise_simd<Simd>(
            packed, k, [&](std::size_t pos, auto kmers, auto valid_lanes) {
                for_each_valid_lane(pos, kmers, valid_lanes, single);
            }
        );
    } else {
        for_each_kmer_packed_unchecked_bytewise_simd<Simd>(
            packed, k, [&](std::size_t pos, auto kmers, std::size_t valid_count) {
                for_each_valid_lane(pos, kmers, valid_count, single);
            }
        );
    }
    return out;
};

// All checks of kmer_extract/common.hpp for the arch `Simd` and the Layout `L`, unchecked and
// checked: the oracle, the other Encoding, ranges, symmetry, the forward k-mers, and an invalid k.
template <SimdArch Simd, Layout L>
static void check_fw_rc_simd_arch()
{
    auto const& collect = fw_rc_simd<Simd>;
    auto const& forward = fw_rc_forward_simd<Simd>;
    check_fw_rc_oracle<Encoding::kACGT, L, false>(collect);
    check_fw_rc_oracle<Encoding::kACGT, L, true>(collect);
    check_fw_rc_oracle_short<Encoding::kACTG, L, false>(collect);
    check_fw_rc_oracle_short<Encoding::kACTG, L, true>(collect);
    check_fw_rc_ranges<Encoding::kACGT, L, false>(collect);
    check_fw_rc_ranges<Encoding::kACGT, L, true>(collect);
    check_fw_rc_symmetry<Encoding::kACGT, L, false>(collect);
    check_fw_rc_symmetry<Encoding::kACGT, L, true>(collect);
    check_fw_rc_forward_unchanged<Encoding::kACGT, L, false>(collect, forward);
    check_fw_rc_forward_unchanged<Encoding::kACGT, L, true>(collect, forward);
    check_fw_rc_throws<Encoding::kACGT, L, false>(collect);
    check_fw_rc_throws<Encoding::kACGT, L, true>(collect);
}

// =================================================================================================
//     Archs
// =================================================================================================

TEST(KmerExtractPackedBytewiseSimdFwRc, ScalarMsb)
{
    check_fw_rc_simd_arch<SimdScalar, Layout::kMSB>();
}

TEST(KmerExtractPackedBytewiseSimdFwRc, ScalarLsb)
{
    check_fw_rc_simd_arch<SimdScalar, Layout::kLSB>();
}

#if defined(FISK_HAS_SSE2)

TEST(KmerExtractPackedBytewiseSimdFwRc, Sse2Msb)
{
    check_fw_rc_simd_arch<SimdSSE2, Layout::kMSB>();
}

TEST(KmerExtractPackedBytewiseSimdFwRc, Sse2Lsb)
{
    check_fw_rc_simd_arch<SimdSSE2, Layout::kLSB>();
}

#endif

#if defined(FISK_HAS_AVX2)

TEST(KmerExtractPackedBytewiseSimdFwRc, Avx2Msb)
{
    check_fw_rc_simd_arch<SimdAVX2, Layout::kMSB>();
}

TEST(KmerExtractPackedBytewiseSimdFwRc, Avx2Lsb)
{
    check_fw_rc_simd_arch<SimdAVX2, Layout::kLSB>();
}

#endif

#if defined(FISK_HAS_AVX512)

TEST(KmerExtractPackedBytewiseSimdFwRc, Avx512Msb)
{
    check_fw_rc_simd_arch<SimdAVX512, Layout::kMSB>();
}

TEST(KmerExtractPackedBytewiseSimdFwRc, Avx512Lsb)
{
    check_fw_rc_simd_arch<SimdAVX512, Layout::kLSB>();
}

#endif

#if defined(FISK_HAS_NEON)

TEST(KmerExtractPackedBytewiseSimdFwRc, NeonMsb)
{
    check_fw_rc_simd_arch<SimdNEON, Layout::kMSB>();
}

TEST(KmerExtractPackedBytewiseSimdFwRc, NeonLsb)
{
    check_fw_rc_simd_arch<SimdNEON, Layout::kLSB>();
}

#endif
