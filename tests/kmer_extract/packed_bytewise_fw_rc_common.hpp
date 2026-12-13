#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

#include "fisk/core/kmer.hpp"
#include "fisk/core/kmer_callback.hpp"
#include "fisk/core/types.hpp"
#include "fisk/kmer_extract/packed_bytewise_scalar.hpp"
#include "fisk/kmer_extract/packed_bytewise_simd.hpp"
#include "fisk/simd/simd.hpp"
#include "kmer_extract/common.hpp"
#include "testing.hpp"

// =================================================================================================
//     K-mer Extraction of Both Strands from a PackedSequence: Shared Test Helpers
// =================================================================================================

// The loops of the k-mers of both strands of packed_bytewise_scalar.hpp and
// packed_bytewise_simd.hpp, see kmer_extract/common.hpp for the checks. The tests are split into
// test_packed_bytewise_{scalar,simd}_fw_rc_msb.cpp and _lsb.cpp, as their checks compile the loops
// once more for each Layout, and for each arch.

// -------------------------------------------------------------------------------------------------
//     Scalar
// -------------------------------------------------------------------------------------------------

// The loops of the k-mers of both strands, through the dispatch of the forward loops, with a
// sequence and its complement buffer, see kmer_extract/common.hpp, in both callback forms.
inline constexpr auto fw_rc_packed_scalar = [](auto const& seq, std::size_t k) {
    using namespace fisk;
    using Seq = std::remove_cvref_t<decltype(seq)>;
    constexpr Encoding E = Seq::encoding;
    constexpr Layout L = Seq::layout;
    std::vector<FwRcKmers> runs(2);
    detail::for_each_kmer_packed_bytewise_scalar(seq, k, FwRcKmerCollector<E, L>{&runs[0]});
    runs[1].with_positions = false;
    detail::for_each_kmer_packed_bytewise_scalar(seq, k, FwRcKmerValueCollector<E, L>{&runs[1]});
    return runs;
};

// The same in the callback form with positions only, for the checks of the ranges, whose views
// compile the loops once more.
inline constexpr auto fw_rc_packed_scalar_positions = [](auto const& seq, std::size_t k) {
    using namespace fisk;
    using Seq = std::remove_cvref_t<decltype(seq)>;
    std::vector<FwRcKmers> runs(1);
    detail::for_each_kmer_packed_bytewise_scalar(
        seq, k, FwRcKmerCollector<Seq::encoding, Seq::layout>{&runs[0]}
    );
    return runs;
};

// The forward loops, on the forward sequence alone.
inline constexpr auto fw_rc_packed_scalar_forward = [](auto const& packed, std::size_t k) {
    using namespace fisk;
    using Seq = std::remove_cvref_t<decltype(packed)>;
    FwRcKmers out;
    detail::for_each_kmer_packed_bytewise_scalar(
        packed, k, [&](std::size_t pos, Kmer<Seq::encoding, Seq::layout> kmer) {
            out.positions.push_back(pos);
            out.fw_values.push_back(kmer_value(kmer));
        }
    );
    return out;
};

// -------------------------------------------------------------------------------------------------
//     SIMD
// -------------------------------------------------------------------------------------------------

// The loops of the k-mers of both strands of the arch `Simd`, with a sequence and its complement
// buffer, see kmer_extract/common.hpp: the dispatch, with the vectors of both strands, and with the
// pairs of single k-mers from for_each_valid_lane_fw_rc() in both callback forms, and the
// narrow-width (k up to 29) and full-width loops, with their vectors as they emit them.
template <fisk::SimdArch Simd>
inline constexpr auto fw_rc_packed_simd = [](auto const& seq, std::size_t k) {
    using namespace fisk;
    using Seq = std::remove_cvref_t<decltype(seq)>;
    // The members of `Seq` rather than constexpr locals, which MSVC reports as unused when only the
    // lambdas below use them.
    using Kmers = KmerVector<Seq::encoding, Seq::layout, Simd>;
    using Validity = std::conditional_t<
        PackedSequenceWithValidityType<Seq>, SimdVectorValidLanes<Simd>, std::size_t
    >;
    std::size_t const num_kmers = seq.length() >= k ? seq.length() - k + 1 : 0;
    std::vector<FwRcKmers> runs(3);
    runs.reserve(5);

    std::size_t next_pos = 0;
    detail::for_each_kmer_fw_rc_packed_bytewise_simd<Simd>(
        seq, k, [&](std::size_t pos, Kmers fw_kmers, Kmers rc_kmers, Validity validity) {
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
                FwRcKmerCollector<Seq::encoding, Seq::layout>{&runs[1]}
            );
        }
    );
    runs[2].with_positions = false;
    detail::for_each_kmer_fw_rc_packed_bytewise_simd<Simd>(
        seq, k, [&](std::size_t pos, auto fw_kmers, auto rc_kmers, Validity validity) {
            for_each_valid_lane_fw_rc(
                pos, fw_kmers, rc_kmers, validity,
                FwRcKmerValueCollector<Seq::encoding, Seq::layout>{&runs[2]}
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

// The dispatch of the arch `Simd` with the vectors of both strands only, for the checks of the
// ranges, whose views compile the loops once more.
template <fisk::SimdArch Simd>
inline constexpr auto fw_rc_packed_simd_vectors = [](auto const& seq, std::size_t k) {
    using namespace fisk;
    std::size_t const num_kmers = seq.length() >= k ? seq.length() - k + 1 : 0;
    std::size_t next_pos = 0;
    std::vector<FwRcKmers> runs(1);
    detail::for_each_kmer_fw_rc_packed_bytewise_simd<Simd>(
        seq, k, FwRcVectorCollector<Simd>{&runs[0], &next_pos, num_kmers, true}
    );
    EXPECT_TRUE(next_pos >= num_kmers);
    return runs;
};

// The forward loops of the arch `Simd`, on the forward sequence alone.
template <fisk::SimdArch Simd>
inline constexpr auto fw_rc_packed_simd_forward = [](auto const& packed, std::size_t k) {
    using namespace fisk;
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
// checked: the oracle, the other Encoding, ranges, with the vectors only, and symmetry for both
// Encodings, the forward k-mers, and an invalid k.
template <fisk::SimdArch Simd, fisk::Layout L>
inline void check_fw_rc_packed_simd_arch()
{
    using namespace fisk;
    auto const& collect = fw_rc_packed_simd<Simd>;
    auto const& forward = fw_rc_packed_simd_forward<Simd>;
    check_fw_rc_oracle<Encoding::kACGT, L, false>(collect);
    check_fw_rc_oracle<Encoding::kACGT, L, true>(collect);
    check_fw_rc_oracle_short<Encoding::kACTG, L, false>(collect);
    check_fw_rc_oracle_short<Encoding::kACTG, L, true>(collect);
    check_fw_rc_ranges<Encoding::kACGT, L, false>(fw_rc_packed_simd_vectors<Simd>);
    check_fw_rc_ranges<Encoding::kACGT, L, true>(fw_rc_packed_simd_vectors<Simd>);
    check_fw_rc_ranges<Encoding::kACTG, L, false>(fw_rc_packed_simd_vectors<Simd>);
    check_fw_rc_ranges<Encoding::kACTG, L, true>(fw_rc_packed_simd_vectors<Simd>);
    check_fw_rc_symmetry<Encoding::kACGT, L, false>(collect);
    check_fw_rc_symmetry<Encoding::kACGT, L, true>(collect);
    check_fw_rc_symmetry<Encoding::kACTG, L, false>(collect);
    check_fw_rc_symmetry<Encoding::kACTG, L, true>(collect);
    check_fw_rc_forward_unchanged<Encoding::kACGT, L, false>(collect, forward);
    check_fw_rc_forward_unchanged<Encoding::kACGT, L, true>(collect, forward);
    check_fw_rc_throws<Encoding::kACGT, L, false>(collect);
    check_fw_rc_throws<Encoding::kACGT, L, true>(collect);
}
