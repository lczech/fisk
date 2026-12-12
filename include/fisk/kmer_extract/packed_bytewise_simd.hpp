#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <type_traits>

#include "fisk/core/cast.hpp"
#include "fisk/util/intrinsics.hpp"
#include "fisk/core/kmer.hpp"
#include "fisk/core/kmer_callback.hpp"
#include "fisk/simd/simd.hpp"
#include "fisk/simd/avx2.hpp"
#include "fisk/core/types.hpp"
#include "fisk/kmer_extract/internal.hpp"
#include "fisk/kmer_extract/packed_chunked.hpp"
#include "fisk/sequence_pack/complement.hpp"

namespace fisk {

// =================================================================================================
//     K-mer Extraction from a PackedSequence, Bytewise, SIMD
// =================================================================================================

// Extractors for PackedSequence values, generic over the SIMD arch, see simd/simd.hpp, and
// packed_bytewise_scalar.hpp for an overview of the extraction from a PackedSequence.
// for_each_kmer_packed_unchecked_bytewise_simd() accepts k in [1, 32] and calls `func(pos, kmers,
// valid_count)` with consecutive k-mers in a KmerVector of the arch: `pos` is the start position of
// the k-mer in lane 0, and lane `j` holds the one starting at `pos + j`, for `j < valid_count`.
// Only the last vector of a sequence can have a `valid_count` below `Simd::lanes`, and its other
// lanes are unspecified. for_each_kmer_packed_checked_bytewise_simd() extracts from a
// PackedSequenceWithValidity, and calls `func(pos, kmers, valid_lanes)` instead.
// for_each_valid_lane() and store_valid_lanes() take the single k-mers out of the vectors.
//
// The loops below work on the raw vectors of the arch, which the dispatchers at the end hand on as
// a KmerVector with the conventions of the PackedSequence.
//
// The loops also extract the k-mers of both strands, the forward k-mers and their reverse
// complements, from a sequence with a complement buffer, see PackedSequenceWithComplementType
// (sequence_pack/complement.hpp), which detail::for_each_kmer_fw_rc_packed_bytewise_simd() hands
// on as pairs of vectors. for_each_kmer_fw_rc_packed_unchecked_bytewise_simd() and
// for_each_kmer_fw_rc_packed_checked_bytewise_simd() run it chunk by chunk, see
// for_each_packed_chunk_with_complement() (kmer_extract/packed_chunked.hpp).
// for_each_kmer_canonical_packed_unchecked_bytewise_simd() and
// for_each_kmer_canonical_packed_checked_bytewise_simd() run those, and call back with the vectors
// of the canonical k-mers, see kmer_canonical_vector_callback() (core/kmer_callback.hpp).

// -------------------------------------------------------------------------------------------------
//     Helpers
// -------------------------------------------------------------------------------------------------

// Four k-mers start in each byte of a packed sequence, at the positions 0 to 3 of that starting
// byte, and are extracted from the word of 8 bytes loaded there. Archs with shifts per lane, see
// SimdArchWithLaneShifts, hold consecutive k-mers in their lanes: the word of a starting byte is
// in four lanes, each shifted by the position of its k-mer. SSE2 can only shift all lanes by the
// same count. Its lanes hold the words of two consecutive starting bytes instead, which are
// shifted once per position, and then interleaved into the order of the k-mers.

namespace detail {

// Number of lanes that hold k-mers of the same starting byte, as far as the arch has that many.
template <SimdArch Simd>
inline constexpr std::size_t packed_bytewise_simd_lanes_per_byte_v
    = SimdArchWithLaneShifts<Simd> ? 4 : 1;

// Number of starting bytes that an iteration of the extraction loops consumes, and number of
// vectors that it emits.
template <SimdArch Simd>
inline constexpr std::size_t packed_bytewise_simd_step_bytes_v
    = (Simd::lanes + packed_bytewise_simd_lanes_per_byte_v<Simd> - 1)
    / packed_bytewise_simd_lanes_per_byte_v<Simd>;
template <SimdArch Simd>
inline constexpr std::size_t packed_bytewise_simd_step_vectors_v
    = 4 * packed_bytewise_simd_step_bytes_v<Simd> / Simd::lanes;

// The words of the starting bytes of an iteration, see load_packed_word() (internal.hpp): lane `j`
// has the word that starts `j / packed_bytewise_simd_lanes_per_byte_v` bytes after `p`.
template <SimdArch Simd, Layout L>
FISK_ALWAYS_INLINE
inline typename Simd::simd_vector load_packed_words(std::uint8_t const* p) noexcept
{
    constexpr std::size_t lanes_per_byte = packed_bytewise_simd_lanes_per_byte_v<Simd>;

    // With a byte shuffle, swapping the bytes for kMSB is a single instruction on the vector, and
    // leaves the words to be loaded from memory as they are. Otherwise, swap each word on its own.
    constexpr Layout load_layout = SimdArchWithByteShuffle<Simd> ? Layout::kLSB : L;

    typename Simd::simd_vector words;
    if constexpr (Simd::lanes <= lanes_per_byte) {
        words = Simd::broadcast(load_packed_word<load_layout>(p));
        #if defined(FISK_HAS_AVX2) && (defined(__GNUC__) || defined(__clang__))
        if constexpr (std::is_same_v<Simd, SimdAVX2> && load_layout != L) {
            // Hides that the lanes are equal: otherwise, the compiler may swap the bytes of one
            // word and broadcast it, which takes a second shuffle instead of a broadcast load.
            __asm__("" : "+x"(words));
        }
        #endif
    } else {
        std::array<std::uint64_t, Simd::lanes> lane_words;
        for (std::size_t j = 0; j < Simd::lanes; ++j) {
            lane_words[j] = load_packed_word<load_layout>(p + j / lanes_per_byte);
        }
        words = Simd::from_values(lane_words);
    }
    if constexpr (load_layout != L) {
        words = Simd::byte_swap_lanes(words);
    }
    return words;
}

// Shift counts for the vectors of an iteration, from the count for each position `local` in
// [0, 4) of a starting byte. With shifts per lane, `at[v]` has the counts for the lanes of vector
// `v` of the iteration. Otherwise, `at[local]` is the count for all lanes at that position.
template <SimdArch Simd, typename CountOf>
FISK_ALWAYS_INLINE
inline auto make_packed_bytewise_simd_counts(CountOf&& count_of)
{
    constexpr std::size_t vectors = packed_bytewise_simd_step_vectors_v<Simd>;
    if constexpr (SimdArchWithLaneShifts<Simd>) {
        // Not a std::array, as GCC warns about vector types as template arguments.
        struct Counts { typename Simd::simd_vector at[vectors]; } counts;
        for (std::size_t v = 0; v < vectors; ++v) {
            std::array<std::uint64_t, Simd::lanes> lane_counts;
            for (std::size_t j = 0; j < Simd::lanes; ++j) {
                lane_counts[j] = count_of((v * Simd::lanes + j) % 4);
            }
            counts.at[v] = Simd::from_values(lane_counts);
        }
        return counts;
    } else {
        static_assert(vectors == 4, "Without shifts per lane, each vector is one position.");
        struct Counts { typename Simd::shift_count at[vectors]; } counts;
        for (std::size_t local = 0; local < vectors; ++local) {
            counts.at[local] = Simd::make_shift_count(count_of(local));
        }
        return counts;
    }
}

// Shift by a count of make_packed_bytewise_simd_counts().
template <SimdArch Simd, typename Count>
FISK_ALWAYS_INLINE
inline typename Simd::simd_vector packed_bytewise_simd_shift_right(
    typename Simd::simd_vector v, Count const& count
) noexcept {
    if constexpr (SimdArchWithLaneShifts<Simd>) {
        return Simd::shift_right_lanes(v, count);
    } else {
        return Simd::shift_right(v, count);
    }
}

template <SimdArch Simd, typename Count>
FISK_ALWAYS_INLINE
inline typename Simd::simd_vector packed_bytewise_simd_shift_left(
    typename Simd::simd_vector v, Count const& count
) noexcept {
    if constexpr (SimdArchWithLaneShifts<Simd>) {
        return Simd::shift_left_lanes(v, count);
    } else {
        return Simd::shift_left(v, count);
    }
}

// A set of vectors of the same positions, which the steps below handle like a single vector, see
// emit_packed_bytewise_simd_step(), such as the windows of the pieces of spaced k-mer masks. Not
// a std::array, as GCC warns about vector types as template arguments.
template <SimdArch Simd, std::size_t N>
struct SimdVectorSet
{
    typename Simd::simd_vector at[N];
};

// Interleave the vectors `a` and `b`, or each vector of two SimdVectorSet, with the low or the
// `High` lanes, for the archs without shifts per lane, see emit_packed_bytewise_simd_step(). The
// set is told by its member, as GCC warns about vector types as template arguments.
template <SimdArch Simd, bool High, typename Vector>
FISK_ALWAYS_INLINE
inline Vector interleave_packed_bytewise_simd(Vector const& a, Vector const& b) noexcept
{
    if constexpr (requires { a.at; }) {
        Vector out;
        for (std::size_t j = 0; j < std::size(a.at); ++j) {
            out.at[j] = interleave_packed_bytewise_simd<Simd, High>(a.at[j], b.at[j]);
        }
        return out;
    } else {
        return High ? Simd::interleave_high(a, b) : Simd::interleave_low(a, b);
    }
}

// Emit the vectors of the iteration that starts at position `pos` as `emit(pos, vec, validity)`,
// where `kmers(i)` computes them from the shift counts at index `i`, see
// make_packed_bytewise_simd_counts(), and `validity_at(pos)` gives the validity of the k-mer in
// lane 0, see run_packed_bytewise_blocks() (internal.hpp). With shifts per lane, `kmers(i)` is
// vector `i` of the iteration. Otherwise, it has position `i` of two starting bytes, and is
// interleaved with the next position to get consecutive k-mers. `kmers(i)` can also be a
// SimdVectorSet, whose vectors are interleaved each.
template <SimdArch Simd, typename Kmers, typename ValidityAt, typename Emit>
FISK_ALWAYS_INLINE
inline void emit_packed_bytewise_simd_step(
    std::size_t pos, Kmers&& kmers, ValidityAt const& validity_at, Emit&& emit
) {
    constexpr std::size_t lanes = Simd::lanes;
    auto const emit_at_ = [&](std::size_t at, auto const& vec) FISK_ALWAYS_INLINE_LAMBDA {
        emit(at, vec, validity_at(at));
    };
    if constexpr (SimdArchWithLaneShifts<Simd>) {
        for (std::size_t v = 0; v < packed_bytewise_simd_step_vectors_v<Simd>; ++v) {
            emit_at_(pos + v * lanes, kmers(v));
        }
    } else {
        static_assert(lanes == 2, "Interleaving the positions needs an arch with two lanes.");
        auto const k0 = kmers(0);
        auto const k1 = kmers(1);
        auto const k2 = kmers(2);
        auto const k3 = kmers(3);
        emit_at_(pos + 0, interleave_packed_bytewise_simd<Simd, false>(k0, k1));
        emit_at_(pos + 2, interleave_packed_bytewise_simd<Simd, false>(k2, k3));
        emit_at_(pos + 4, interleave_packed_bytewise_simd<Simd, true>(k0, k1));
        emit_at_(pos + 6, interleave_packed_bytewise_simd<Simd, true>(k2, k3));
    }
}

// The emit of the steps of the loops below, see emit_packed_bytewise_simd_step(), which passes
// each vector of the k-mers from `pos` on to `emit` with the validity of the k-mers from `pos` on.
// With validity bits, the vector goes on with its valid lanes: all of them in a block of valid
// nucleotides, and otherwise the low bits of the valid starts, see run_packed_bytewise_blocks()
// (internal.hpp). With PackedValidity::kNucleotides, the vector goes on with the validity as it is
// instead, AllValid or the validity window from `pos` on, for the caller to test its lanes against.
// Without validity bits, it goes on with its count of k-mers, which is below all lanes only in the
// step after the k-mers within the sequence. There, the count comes from the length, and the
// vectors after the last k-mer are left out.
template <
    SimdArch Simd, PackedValidity Form = PackedValidity::kStarts,
    PackedSequenceType Seq, typename Emit
>
FISK_ALWAYS_INLINE
inline auto packed_bytewise_simd_emit(Seq const& seq, std::size_t k, Emit& emit)
{
    std::size_t const p_max = seq.length() - k;
    return [&emit, p_max](
        std::size_t pos, auto const& vec, auto validity
    ) FISK_ALWAYS_INLINE_LAMBDA {
        (void) p_max;
        if constexpr (PackedSequenceWithValidityType<Seq> && Form != PackedValidity::kStarts) {
            // The validity window as it is, for the spaced k-mer extraction, which tests the lanes
            // of each mask against it.
            emit(pos, vec, validity);
        } else if constexpr (PackedSequenceWithValidityType<Seq>) {
            std::uint64_t const all_lanes = (std::uint64_t{1} << Simd::lanes) - 1u;
            if constexpr (std::is_same_v<decltype(validity), AllValid>) {
                emit(pos, vec, SimdVectorValidLanes<Simd>{all_lanes});
            } else {
                emit(pos, vec, SimdVectorValidLanes<Simd>{validity & all_lanes});
            }
        } else if constexpr (std::is_same_v<decltype(validity), AllValid>) {
            emit(pos, vec, Simd::lanes);
        } else if (pos <= p_max) {
            std::size_t const count = std::min(Simd::lanes, p_max + 1 - pos);

            emit(pos, vec, count);
        }
    };
}

} // namespace detail

// -------------------------------------------------------------------------------------------------
//     Narrow Width
// -------------------------------------------------------------------------------------------------

namespace detail {

/**
 * @brief Extracts k in [1, 29] as vectors of k-mers.
 *
 * Any such k-mer is within the word of its starting byte, which needs one shift and a mask.
 *
 * The vectors are emitted as `emit(pos, vec, valid_count)`, as for
 * for_each_kmer_packed_unchecked_bytewise_simd(). For a sequence with validity bits, see
 * PackedSequenceWithValidityType (core/types.hpp), they are emitted as `emit(pos, vec,
 * valid_lanes)` instead, as for for_each_kmer_packed_checked_bytewise_simd().
 *
 * For a sequence with a complement buffer, see PackedSequenceWithComplementType
 * (sequence_pack/complement.hpp), the loop extracts the k-mers of both strands: the k-mers at the
 * same positions of the complement buffer, read in its Layout, are the reverse complements of the
 * forward ones. `vec` is then a SimdVectorSet of two vectors, the forward k-mers and their reverse
 * complements, which cover the same nucleotides, and hence share their count or valid lanes.
 */
template <SimdArch Simd, PackedSequenceType Seq, typename Emit>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_kmer_packed_bytewise_simd_narrow_width(
    Seq const& seq, std::size_t k, Emit&& emit
) {
    if (k == 0 || k > 29) {
        throw_invalid_kmer_k(29);
    }
    if (seq.length() < k) {
        return;
    }

    // A step covers the k-mers that start in `step_bytes` bytes, see
    // packed_bytewise_simd_step_bytes_v.
    using simd_vector = typename Simd::simd_vector;
    constexpr std::size_t step_bytes = packed_bytewise_simd_step_bytes_v<Simd>;

    // The 2k bits of a k-mer in the codes. The codes are read up into their padding, see
    // run_packed_bytewise_blocks() (internal.hpp).
    constexpr Layout L = Seq::layout;
    std::uint64_t const mask = width_mask(k);
    unsigned const k32 = static_cast<unsigned>(k);
    std::uint8_t const* const fw_codes = seq.codes().data();
    auto const emit_ = packed_bytewise_simd_emit<Simd>(seq, k, emit);

    // Right shift that moves the k-mer at position `local` of a starting byte to the low bits, for
    // the codes of Layout `X`. `X` is passed as a std::integral_constant, not as a template
    // parameter, as Clang 13 fails on lambdas with template parameters that are called from nested
    // lambdas.
    simd_vector const mask_v = Simd::broadcast(mask);
    auto const counts_of_ = [&](auto x) FISK_ALWAYS_INLINE_LAMBDA {
        constexpr Layout X = decltype(x)::value;
        // A conditional expression rather than `if constexpr`, for which GCC warns of a missing
        // return in a lambda within a generic lambda.
        static_assert(
            X == Layout::kMSB || X == Layout::kLSB,
            "Unhandled Layout in for_each_kmer_packed_bytewise_simd_narrow_width()"
        );
        return make_packed_bytewise_simd_counts<Simd>(
            [&](std::size_t local) -> std::uint64_t {
                return X == Layout::kMSB ? (64u - 2u * k32) - 2u * local : 2u * local;
            }
        );
    };
    auto const fw_counts = counts_of_(std::integral_constant<Layout, L>{});

    // For the k-mers of both strands, the codes of the complement buffer, and the counts of its
    // Layout. The counts are not computed otherwise: even unused, they change how the compilers lay
    // out the loop.
    constexpr Layout Lc = complement_buffer_layout<L>;
    [[maybe_unused]] auto const rc_counts = [&] {
        if constexpr (PackedSequenceWithComplementType<Seq>) {
            return counts_of_(std::integral_constant<Layout, Lc>{});
        } else {
            return 0;
        }
    }();
    [[maybe_unused]] std::uint8_t const* rc_codes = nullptr;
    if constexpr (PackedSequenceWithComplementType<Seq>) {
        rc_codes = seq.complement_codes().data();
    }

    // Vector `i` of a step, from the `words` of its starting bytes, with the counts `counts_x` of
    // their Layout.
    auto const kmers_ = [&](
        simd_vector words, auto const& counts_x, std::size_t i
    ) FISK_ALWAYS_INLINE_LAMBDA {
        return Simd::bitwise_and(
            packed_bytewise_simd_shift_right<Simd>(words, counts_x.at[i]), mask_v
        );
    };

    // One step: the k-mers that start in the `step_bytes` bytes from `b`, as vectors of consecutive
    // k-mers, each with the validity of its k-mer in lane 0, see packed_bytewise_simd_emit(). For
    // the k-mers of both strands, also those of the complement buffer, in its Layout.
    auto const step_ = [&](std::size_t b, auto const& validity_at) FISK_ALWAYS_INLINE_LAMBDA {
        simd_vector const fw_words = load_packed_words<Simd, L>(fw_codes + b);
        [[maybe_unused]] simd_vector rc_words;
        if constexpr (PackedSequenceWithComplementType<Seq>) {
            rc_words = load_packed_words<Simd, Lc>(rc_codes + b);
        }
        emit_packed_bytewise_simd_step<Simd>(4 * b, [&](std::size_t i) FISK_ALWAYS_INLINE_LAMBDA {
            if constexpr (PackedSequenceWithComplementType<Seq>) {
                return SimdVectorSet<Simd, 2>{{
                    kmers_(fw_words, fw_counts, i), kmers_(rc_words, rc_counts, i)
                }};
            } else {
                return kmers_(fw_words, fw_counts, i);
            }
        }, validity_at, emit_);
    };

    // The steps over all bytes in which a k-mer starts, see run_packed_bytewise_blocks()
    // (internal.hpp). Without validity bits in blocks as well, so that the compiler can combine
    // the work of the steps, such as the sums of a callback over the lanes of their vectors.
    run_packed_bytewise_blocks<step_bytes, PackedValidity::kStarts, false, 0, true>(
        seq, k, step_
    );
}

} // namespace detail

// -------------------------------------------------------------------------------------------------
//     Full Width
// -------------------------------------------------------------------------------------------------

namespace detail {

/**
 * @brief Extracts k in [1, 32] as vectors of k-mers.
 *
 * A k-mer of more than 29 nucleotides can reach into a ninth byte, so that this combines two words.
 * `emit` is as for for_each_kmer_packed_bytewise_simd_narrow_width(), also for the k-mers of both
 * strands.
 *
 * For kMSB, `K` is k for k in [30, 32], known at compile time, so that the k-mers are moved down
 * by a shift by a constant: per-lane variable shifts are slow on some CPUs. Otherwise, `K` is 0,
 * and the loop hands these k on to its copy for their `K`, and runs the others with k at runtime.
 * The complement buffer has the opposite Layout, so that for the k-mers of both strands, one of
 * the two is always kMSB, and these k always go to the copy for their `K`.
 */
template <SimdArch Simd, unsigned K = 0, PackedSequenceType Seq, typename Emit>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_kmer_packed_bytewise_simd_full_width(
    Seq const& seq, std::size_t k, Emit&& emit
) {
    constexpr Layout L = Seq::layout;
    static_assert(
        L == Layout::kMSB || L == Layout::kLSB,
        "Unhandled Layout in for_each_kmer_packed_bytewise_simd_full_width()"
    );
    constexpr bool any_msb = L == Layout::kMSB || PackedSequenceWithComplementType<Seq>;
    static_assert(
        K == 0 || (any_msb && K >= 30 && K <= 32), "K must be 0, or in [30, 32] with kMSB"
    );
    if (k == 0 || k > 32) {
        throw_invalid_kmer_k(32);
    }
    if constexpr (K == 0 && any_msb) {
        // Tested before the switch, so that the compiler leaves out the loop of the other k where
        // the caller has excluded them, as the dispatch below does.
        if (k >= 30) {
            switch (k) {
                case 30: {
                    for_each_kmer_packed_bytewise_simd_full_width<Simd, 30>(seq, k, emit);
                    break;
                }
                case 31: {
                    for_each_kmer_packed_bytewise_simd_full_width<Simd, 31>(seq, k, emit);
                    break;
                }
                case 32: {
                    for_each_kmer_packed_bytewise_simd_full_width<Simd, 32>(seq, k, emit);
                    break;
                }
            }
            return;
        }
    }
    if (seq.length() < k) {
        return;
    }

    // As in the narrow-width loop.
    using simd_vector = typename Simd::simd_vector;
    constexpr std::size_t step_bytes = packed_bytewise_simd_step_bytes_v<Simd>;

    std::uint64_t const mask = width_mask(k);
    unsigned const k32 = static_cast<unsigned>(k);
    std::uint8_t const* const fw_codes = seq.codes().data();
    auto const emit_ = packed_bytewise_simd_emit<Simd>(seq, k, emit);

    // The k-mer at position `local` of a starting byte spans up to nine bytes: the word at the
    // starting byte, and a ninth byte, for which we take the word `step_bytes` after it. That is
    // the word of the same lane in the next iteration, so that each iteration only loads one
    // vector of words. The word is shifted by `2 * local`, so that the k-mer starts at the first
    // nucleotide, and the next word by the remaining `8 * step_bytes - 2 * local` in the other
    // direction, which fills in the nucleotides that the first shift made room for. Where the two
    // overlap, they hold the same nucleotides.
    //
    // kLSB has the first nucleotide in the lowest bits, and masks what exceeds the k-mer. kMSB has
    // it in the highest bits, and moves the k-mer down by `64 - 2k`, which leaves nothing above it:
    // by a constant with `K`, and otherwise by a count for all lanes.
    simd_vector const mask_v = Simd::broadcast(mask);
    auto const word_counts = make_packed_bytewise_simd_counts<Simd>(
        [](std::size_t local) -> std::uint64_t { return 2 * local; }
    );
    auto const next_counts = make_packed_bytewise_simd_counts<Simd>(
        [](std::size_t local) -> std::uint64_t { return 8 * step_bytes - 2 * local; }
    );
    auto const down_counts = make_packed_bytewise_simd_counts<Simd>(
        [&](std::size_t) -> std::uint64_t { return 64u - 2u * k32; }
    );

    // For the k-mers of both strands, the codes of the complement buffer, see the narrow-width
    // loop.
    constexpr Layout Lc = complement_buffer_layout<L>;
    [[maybe_unused]] std::uint8_t const* rc_codes = nullptr;
    if constexpr (PackedSequenceWithComplementType<Seq>) {
        rc_codes = seq.complement_codes().data();
    }

    // Vector `i` of a step of Layout `X`, from the `words` of its starting bytes and the words
    // `next_words` of the next step. `X` is passed as in the narrow-width loop.
    auto const kmers_ = [&](
        auto x, simd_vector words, simd_vector next_words, std::size_t i
    ) FISK_ALWAYS_INLINE_LAMBDA {
        constexpr Layout X = decltype(x)::value;
        // Without shifts per lane, the first vector has position 0 of the starting bytes
        // in all lanes, where the words hold the whole k-mer already.
        bool const whole = !SimdArchWithLaneShifts<Simd> && i == 0;
        if constexpr (X == Layout::kMSB) {
            simd_vector const kmers = whole ? words : Simd::bitwise_or(
                packed_bytewise_simd_shift_left<Simd>(words, word_counts.at[i]),
                packed_bytewise_simd_shift_right<Simd>(next_words, next_counts.at[i])
            );
            if constexpr (K == 0) {
                return packed_bytewise_simd_shift_right<Simd>(kmers, down_counts.at[i]);
            } else if constexpr (K < 32) {
                return Simd::template shift_right<64 - 2 * K>(kmers);
            } else {
                return kmers;
            }
        } else if constexpr (X == Layout::kLSB) {
            simd_vector const kmers = whole ? words : Simd::bitwise_or(
                packed_bytewise_simd_shift_right<Simd>(words, word_counts.at[i]),
                packed_bytewise_simd_shift_left<Simd>(next_words, next_counts.at[i])
            );
            return Simd::bitwise_and(kmers, mask_v);
        } else {
            static_assert(
                dependent_false_v<X>,
                "Unhandled Layout in for_each_kmer_packed_bytewise_simd_full_width()"
            );
        }
    };

    // One step, as in the narrow-width loop. `fw_next` holds the words of the next step, which
    // the step loads for its ninth bytes, and which the next step then starts with, and `rc_next`
    // those of the complement buffer.
    simd_vector fw_next = load_packed_words<Simd, L>(fw_codes);
    [[maybe_unused]] simd_vector rc_next;
    if constexpr (PackedSequenceWithComplementType<Seq>) {
        rc_next = load_packed_words<Simd, Lc>(rc_codes);
    }
    auto const step_ = [&](std::size_t b, auto const& validity_at) FISK_ALWAYS_INLINE_LAMBDA {
        simd_vector const fw_words = fw_next;
        fw_next = load_packed_words<Simd, L>(fw_codes + b + step_bytes);
        [[maybe_unused]] simd_vector rc_words;
        if constexpr (PackedSequenceWithComplementType<Seq>) {
            rc_words = rc_next;
            rc_next = load_packed_words<Simd, Lc>(rc_codes + b + step_bytes);
        }
        emit_packed_bytewise_simd_step<Simd>(4 * b, [&](std::size_t i) FISK_ALWAYS_INLINE_LAMBDA {
            if constexpr (PackedSequenceWithComplementType<Seq>) {
                return SimdVectorSet<Simd, 2>{{
                    kmers_(std::integral_constant<Layout, L>{}, fw_words, fw_next, i),
                    kmers_(std::integral_constant<Layout, Lc>{}, rc_words, rc_next, i)
                }};
            } else {
                return kmers_(std::integral_constant<Layout, L>{}, fw_words, fw_next, i);
            }
        }, validity_at, emit_);
    };

    // As in the narrow-width loop.
    run_packed_bytewise_blocks<step_bytes, PackedValidity::kStarts, false, 0, true>(
        seq, k, step_
    );
}

} // namespace detail

// -------------------------------------------------------------------------------------------------
//     Dispatch
// -------------------------------------------------------------------------------------------------

namespace detail {

// The dispatch of the extraction of the k-mers of both strands from a sequence with a complement
// buffer, see PackedSequenceWithComplementType (sequence_pack/complement.hpp), to the loops above,
// as the functions below do for the forward k-mers. `func` takes the vectors of the forward k-mers
// and of their reverse complements: without validity bits with their count of k-mers, see
// KmerFwRcVectorCallback, and with validity bits with their valid lanes, see
// KmerFwRcVectorValidLanesCallback. A function of its own, so that the dispatch of the forward
// k-mers below keeps its emit, with which the compilers lay out the loops as they are.
template <SimdArch Simd, PackedSequenceWithComplementType Seq, typename Func>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_kmer_fw_rc_packed_bytewise_simd(Seq const& seq, std::size_t k, Func&& func)
{
    constexpr Encoding E = Seq::encoding;
    constexpr Layout L = Seq::layout;
    if (k == 0 || k > 32) {
        throw_invalid_kmer_k(32);
    }
    using Validity = std::conditional_t<
        PackedSequenceWithValidityType<Seq>, SimdVectorValidLanes<Simd>, std::size_t
    >;
    auto const emit = [&](
        std::size_t pos, SimdVectorSet<Simd, 2> const& vecs, Validity validity
    ) FISK_ALWAYS_INLINE_LAMBDA {
        auto const fw_kmers = kmer_vector_cast_unchecked<E, L, Simd>(vecs.at[0]);
        auto const rc_kmers = kmer_vector_cast_unchecked<E, L, Simd>(vecs.at[1]);
        if constexpr (PackedSequenceWithValidityType<Seq>) {
            invoke_kmer_fw_rc_vector_valid_lanes_callback(func, pos, fw_kmers, rc_kmers, validity);
        } else {
            invoke_kmer_fw_rc_vector_callback(func, pos, fw_kmers, rc_kmers, validity);
        }
    };
    if (k <= 29) {
        for_each_kmer_packed_bytewise_simd_narrow_width<Simd>(seq, k, emit);
    } else {
        for_each_kmer_packed_bytewise_simd_full_width<Simd>(seq, k, emit);
    }
}

} // namespace detail

/**
 * @brief Extracts all k-mers for k in [1, 32] from a PackedSequence with the given SIMD arch,
 * yielding consecutive k-mers in the vectors of that arch.
 *
 * Func is called as `func(pos, kmers, valid_count)`, with a KmerVector<E, L, Simd>: lane `j` of
 * `kmers` holds the k-mer starting at `pos + j`, for `j < valid_count`. The single k-mers can be
 * taken out with for_each_valid_lane() or store_valid_lanes().
 *
 * A PackedSequenceWithValidity is taken as well, ignoring its validity bits, see
 * for_each_kmer_packed_checked_bytewise_simd() for its valid k-mers only.
 *
 * @tparam Simd  SIMD arch, such as SimdAVX2, to be given explicitly.
 */
template <SimdArch Simd, PackedSequenceType Seq, typename Func>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_kmer_packed_unchecked_bytewise_simd(Seq const& seq, std::size_t k, Func&& func)
{
    constexpr Encoding E = Seq::encoding;
    constexpr Layout L = Seq::layout;
    if (k == 0 || k > 32) {
        detail::throw_invalid_kmer_k(32);
    }
    // Unchecked, all k-mers are valid, and the vectors go to `func` with their count of k-mers.
    auto const emit = [&](
        std::size_t pos, typename Simd::simd_vector vec, std::size_t valid_count
    ) FISK_ALWAYS_INLINE_LAMBDA {
        detail::invoke_kmer_vector_callback(
            func, pos, kmer_vector_cast_unchecked<E, L, Simd>(vec), valid_count
        );
    };
    if (k <= 29) {
        detail::for_each_kmer_packed_bytewise_simd_narrow_width<Simd>(
            detail::without_validity(seq), k, emit
        );
    } else {
        detail::for_each_kmer_packed_bytewise_simd_full_width<Simd>(
            detail::without_validity(seq), k, emit
        );
    }
}

/**
 * @brief Extracts the valid k-mers for k in [1, 32] from a PackedSequenceWithValidity with the
 * given SIMD arch, yielding consecutive k-mers in the vectors of that arch, with their valid lanes.
 *
 * As for_each_kmer_packed_unchecked_bytewise_simd(), checking the validity of the nucleotides by
 * the validity bits of `seq`, see pack_sequence(). Func is called as `func(pos, kmers,
 * valid_lanes)`, with a KmerVector<E, L, Simd>: lane `j` of `kmers` holds the k-mer starting at
 * `pos + j`, and is valid if it is set in `valid_lanes`, see SimdVectorValidLanes. That covers the
 * end of the sequence as well, where the last vector can have lanes beyond it. The valid k-mers can
 * be taken out with for_each_valid_lane() or store_valid_lanes(), or, for example with AVX512,
 * stored contiguously with
 *
 *     _mm512_mask_compressstoreu_epi64(out, valid_lanes.lane_mask(), kmers.value);
 *
 * For single k-mers, use for_each_kmer_packed_checked_bytewise_scalar(), which extracts them
 * directly, instead of taking them out of the vectors one at a time.
 *
 * The loop tests a block of 32 positions at once, and the blocks whose nucleotides are all valid
 * get a constant `valid_lanes`, as do most blocks of sequences whose invalid nucleotides come in
 * runs, such as assemblies.
 *
 * @tparam Simd  SIMD arch, such as SimdAVX2, to be given explicitly.
 */
template <SimdArch Simd, PackedSequenceWithValidityType Seq, typename Func>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_kmer_packed_checked_bytewise_simd(
    Seq const& seq, std::size_t k, Func&& func
) {
    constexpr Encoding E = Seq::encoding;
    constexpr Layout L = Seq::layout;
    if (k == 0 || k > 32) {
        detail::throw_invalid_kmer_k(32);
    }
    auto const emit = [&](
        std::size_t pos, typename Simd::simd_vector vec, SimdVectorValidLanes<Simd> valid_lanes
    ) FISK_ALWAYS_INLINE_LAMBDA {
        detail::invoke_kmer_vector_valid_lanes_callback(
            func, pos, kmer_vector_cast_unchecked<E, L, Simd>(vec), valid_lanes
        );
    };
    if (k <= 29) {
        detail::for_each_kmer_packed_bytewise_simd_narrow_width<Simd>(seq, k, emit);
    } else {
        detail::for_each_kmer_packed_bytewise_simd_full_width<Simd>(seq, k, emit);
    }
}

// -------------------------------------------------------------------------------------------------
//     Forward and Reverse Complement
// -------------------------------------------------------------------------------------------------

/**
 * @brief Extracts all k-mers for k in [1, 32] from a PackedSequence with the given SIMD arch, with
 * their reverse complements, yielding consecutive k-mers in the vectors of that arch, using
 * caller-provided temporary storage.
 *
 * As for_each_kmer_packed_unchecked_bytewise_simd(), with the k-mers of both strands, from the
 * complement buffer of each chunk of `ChunkSize` nucleotides, built into `complement_scratch`, as
 * for for_each_kmer_fw_rc_packed_unchecked_bytewise_scalar(). Func is called as `func(pos,
 * fw_kmers, rc_kmers, valid_count)`, see KmerFwRcVectorCallback, with two KmerVector<E, L, Simd>:
 * lane `j` of `fw_kmers` holds the k-mer starting at `pos + j`, and lane `j` of `rc_kmers` its
 * reverse complement, for `j < valid_count`. The single pairs can be taken out with
 * for_each_valid_lane_fw_rc().
 *
 * As each chunk ends a run of the loop, the last vector of every chunk could have fewer valid lanes
 * than the arch has lanes. As `ChunkSize` is a multiple of 32, each chunk ends on a whole vector,
 * so that the vectors are those of the loop on the whole sequence: in order, and full except the
 * last. `complement_scratch` is as for for_each_kmer_fw_rc_packed_unchecked_bytewise_scalar().
 *
 * @tparam Simd      SIMD arch, such as SimdAVX2, to be given explicitly.
 * @tparam ChunkSize Number of nucleotides per complement buffer; a multiple of 32.
 */
template <
    SimdArch Simd, std::size_t ChunkSize = kDefaultPackedChunkSize, PackedSequenceType Seq,
    typename Func
>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_kmer_fw_rc_packed_unchecked_bytewise_simd(
    Seq const& seq, std::size_t k,
    ComplementScratch<Seq::encoding, Seq::layout>& complement_scratch, Func&& func
) {
    if (k == 0 || k > 32) {
        detail::throw_invalid_kmer_k(32);
    }
    // `func` is called from every chunk, so it is passed on as an lvalue, never forwarded.
    detail::for_each_packed_chunk_with_complement<ChunkSize>(
        detail::without_validity(seq), k, complement_scratch, func,
        [k](auto const& chunk, auto const& chunk_func) FISK_ALWAYS_INLINE_LAMBDA {
            detail::for_each_kmer_fw_rc_packed_bytewise_simd<Simd>(chunk, k, chunk_func);
        }
    );
}

/**
 * @brief Same as above, using a thread-local buffer.
 *
 * The complement buffers are built into the one shared by all functions for the k-mers of both
 * strands on the same thread with the same Encoding and Layout, see complement_chunk_buffer(). The
 * callback hence must not call any of them again with the thread-local buffer. Use the overload
 * taking `complement_scratch` for nested calls.
 */
template <
    SimdArch Simd, std::size_t ChunkSize = kDefaultPackedChunkSize, PackedSequenceType Seq,
    typename Func
>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_kmer_fw_rc_packed_unchecked_bytewise_simd(
    Seq const& seq, std::size_t k, Func&& func
) {
    for_each_kmer_fw_rc_packed_unchecked_bytewise_simd<Simd, ChunkSize>(
        seq, k, detail::complement_chunk_buffer<Seq::encoding, Seq::layout>(),
        std::forward<Func>(func)
    );
}

/**
 * @brief Extracts the valid k-mers for k in [1, 32] from a PackedSequenceWithValidity with the
 * given SIMD arch, with their reverse complements, yielding consecutive k-mers in the vectors of
 * that arch, with their valid lanes, using caller-provided temporary storage.
 *
 * As for_each_kmer_fw_rc_packed_unchecked_bytewise_simd(), checking the validity of the
 * nucleotides as for_each_kmer_packed_checked_bytewise_simd() does. Func is called as `func(pos,
 * fw_kmers, rc_kmers, valid_lanes)`, see KmerFwRcVectorValidLanesCallback: lane `j` of both
 * vectors is valid if it is set in `valid_lanes`. A k-mer and its reverse complement cover the same
 * nucleotides, so that both are valid or neither. The lanes beyond the last k-mer of a chunk are
 * never valid.
 */
template <
    SimdArch Simd, std::size_t ChunkSize = kDefaultPackedChunkSize,
    PackedSequenceWithValidityType Seq, typename Func
>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_kmer_fw_rc_packed_checked_bytewise_simd(
    Seq const& seq, std::size_t k,
    ComplementScratch<Seq::encoding, Seq::layout>& complement_scratch, Func&& func
) {
    if (k == 0 || k > 32) {
        detail::throw_invalid_kmer_k(32);
    }
    // `func` is called from every chunk, so it is passed on as an lvalue, never forwarded.
    detail::for_each_packed_chunk_with_complement<ChunkSize>(
        seq, k, complement_scratch, func,
        [k](auto const& chunk, auto const& chunk_func) FISK_ALWAYS_INLINE_LAMBDA {
            detail::for_each_kmer_fw_rc_packed_bytewise_simd<Simd>(chunk, k, chunk_func);
        }
    );
}

/**
 * @brief Same as above, using a thread-local buffer, see the thread-local overload of
 * for_each_kmer_fw_rc_packed_unchecked_bytewise_simd().
 */
template <
    SimdArch Simd, std::size_t ChunkSize = kDefaultPackedChunkSize,
    PackedSequenceWithValidityType Seq, typename Func
>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_kmer_fw_rc_packed_checked_bytewise_simd(
    Seq const& seq, std::size_t k, Func&& func
) {
    for_each_kmer_fw_rc_packed_checked_bytewise_simd<Simd, ChunkSize>(
        seq, k, detail::complement_chunk_buffer<Seq::encoding, Seq::layout>(),
        std::forward<Func>(func)
    );
}

// -------------------------------------------------------------------------------------------------
//     Canonical
// -------------------------------------------------------------------------------------------------

/**
 * @brief Extracts all canonical k-mers for k in [1, 32] from a PackedSequence with the given SIMD
 * arch, yielding consecutive canonical k-mers in the vectors of that arch, using caller-provided
 * temporary storage.
 *
 * As for_each_kmer_fw_rc_packed_unchecked_bytewise_simd(), calling back with the vector of the
 * canonical k-mers, the minimum of each lane of the forward vector and the reverse complement
 * vector as unsigned 64-bit values, see kmer_canonical_vector_callback() (core/kmer_callback.hpp),
 * instead of the pair of vectors. Func is called as `func(pos, kmers, valid_count)`, as for
 * for_each_kmer_packed_unchecked_bytewise_simd(), see KmerVectorCallback: lane `j` of `kmers` holds
 * the canonical k-mer of the k-mer starting at `pos + j`, for `j < valid_count`. The vectors are as
 * for for_each_kmer_fw_rc_packed_unchecked_bytewise_simd(), and `complement_scratch` as for
 * for_each_kmer_fw_rc_packed_unchecked_bytewise_scalar().
 *
 * @tparam Simd      SIMD arch, such as SimdAVX2, to be given explicitly.
 * @tparam ChunkSize Number of nucleotides per complement buffer; a multiple of 32.
 */
template <
    SimdArch Simd, std::size_t ChunkSize = kDefaultPackedChunkSize, PackedSequenceType Seq,
    typename Func
>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_kmer_canonical_packed_unchecked_bytewise_simd(
    Seq const& seq, std::size_t k,
    ComplementScratch<Seq::encoding, Seq::layout>& complement_scratch, Func&& func
) {
    for_each_kmer_fw_rc_packed_unchecked_bytewise_simd<Simd, ChunkSize>(
        seq, k, complement_scratch,
        detail::kmer_canonical_vector_callback<Seq::encoding, Seq::layout, Simd>(func)
    );
}

/**
 * @brief Same as above, using a thread-local buffer, see the thread-local overload of
 * for_each_kmer_fw_rc_packed_unchecked_bytewise_simd().
 */
template <
    SimdArch Simd, std::size_t ChunkSize = kDefaultPackedChunkSize, PackedSequenceType Seq,
    typename Func
>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_kmer_canonical_packed_unchecked_bytewise_simd(
    Seq const& seq, std::size_t k, Func&& func
) {
    for_each_kmer_canonical_packed_unchecked_bytewise_simd<Simd, ChunkSize>(
        seq, k, detail::complement_chunk_buffer<Seq::encoding, Seq::layout>(),
        std::forward<Func>(func)
    );
}

/**
 * @brief Extracts the valid canonical k-mers for k in [1, 32] from a PackedSequenceWithValidity
 * with the given SIMD arch, yielding consecutive canonical k-mers in the vectors of that arch, with
 * their valid lanes, using caller-provided temporary storage.
 *
 * As for_each_kmer_canonical_packed_unchecked_bytewise_simd(), checking the validity of the
 * nucleotides as for_each_kmer_fw_rc_packed_checked_bytewise_simd() does. Func is called as
 * `func(pos, kmers, valid_lanes)`, as for for_each_kmer_packed_checked_bytewise_simd(), see
 * KmerVectorValidLanesCallback: lane `j` of `kmers` is valid if it is set in `valid_lanes`. A k-mer
 * and its reverse complement cover the same nucleotides, so that both are valid or neither. The
 * lanes beyond the last k-mer of a chunk are never valid.
 */
template <
    SimdArch Simd, std::size_t ChunkSize = kDefaultPackedChunkSize,
    PackedSequenceWithValidityType Seq, typename Func
>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_kmer_canonical_packed_checked_bytewise_simd(
    Seq const& seq, std::size_t k,
    ComplementScratch<Seq::encoding, Seq::layout>& complement_scratch, Func&& func
) {
    for_each_kmer_fw_rc_packed_checked_bytewise_simd<Simd, ChunkSize>(
        seq, k, complement_scratch,
        detail::kmer_canonical_vector_callback<Seq::encoding, Seq::layout, Simd>(func)
    );
}

/**
 * @brief Same as above, using a thread-local buffer, see the thread-local overload of
 * for_each_kmer_fw_rc_packed_unchecked_bytewise_simd().
 */
template <
    SimdArch Simd, std::size_t ChunkSize = kDefaultPackedChunkSize,
    PackedSequenceWithValidityType Seq, typename Func
>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_kmer_canonical_packed_checked_bytewise_simd(
    Seq const& seq, std::size_t k, Func&& func
) {
    for_each_kmer_canonical_packed_checked_bytewise_simd<Simd, ChunkSize>(
        seq, k, detail::complement_chunk_buffer<Seq::encoding, Seq::layout>(),
        std::forward<Func>(func)
    );
}

} // namespace fisk
