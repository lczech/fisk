#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <utility>

#include "fisk/bit_extract/simd.hpp"
#include "fisk/util/intrinsics.hpp"
#include "fisk/core/kmer_callback.hpp"
#include "fisk/core/kmer_spaced.hpp"
#include "fisk/core/types.hpp"
#include "fisk/simd/scalar.hpp"
#include "fisk/kmer_extract/internal.hpp"
#include "fisk/kmer_extract/packed_bytewise_simd.hpp"
#include "fisk/spaced_kmer_extract/ascii_rolling_simd.hpp"
#include "fisk/spaced_kmer_extract/internal.hpp"

namespace fisk {

// =================================================================================================
//     Spaced K-mer Extraction from a PackedSequence, Bytewise, SIMD
// =================================================================================================

// The SIMD counterpart of for_each_spaced_kmer_packed_unchecked_bytewise_scalar()
// (packed_bytewise_scalar.hpp), for spaced k-mer masks in the form of a bit extraction kernel of a
// SIMD arch (bit_extract/simd.hpp), such as BitExtractKernelButterfly<SimdAVX2>, created via
// make_spaced_kmer_kernel(). Here, and in ascii_chunked_simd.hpp and ascii_rolling_simd.hpp, a
// "kernel" of the extraction is such a spaced k-mer mask, the KernelMask of the functions, which
// holds the bit extraction kernel of each of its pieces. The loop below holds the windows of
// consecutive spans in the lanes of its vectors, as the k-mer extraction from packed sequences
// holds its k-mers, see kmer_extract/packed_bytewise_simd.hpp, and each kernel extracts its spaced
// k-mers from all of them at once. As in the scalar extraction, a span is taken in the pieces of
// its mask, see SpacedKmerMask (core/types.hpp): piece `j` of the spans in a vector is taken from
// the words loaded `7 * j` bytes after those of the first piece, and the spaced k-mer is the OR of
// the bits extracted from each piece, shifted to its place by the mask shift of the piece. The
// windows still hold the neighboring nucleotides above each piece, which the bit extraction does
// not take.
//
// The callback is called with vectors, as `callback(pos, mask_idx, spaced_kmers, valid_count)`,
// or, for a single kernel, also as `callback(pos, spaced_kmers, valid_count)`: lane `j` of the
// SpacedKmerVector `spaced_kmers` holds the spaced k-mer of mask `mask_idx` at position `pos + j`,
// for the first `valid_count` lanes, and the remaining lanes are unspecified. Per vector of
// positions, the masks are emitted in their order. The spaced k-mers have the Encoding and Layout
// of the sequence. For single spaced k-mers, use for_each_valid_lane() in the callback.
//
// The checked counterpart, for_each_spaced_kmer_packed_checked_bytewise_simd(), takes a
// PackedSequenceWithValidity, and calls back with the valid lanes of each vector instead of a
// count, as `callback(pos, mask_idx, spaced_kmers, valid_lanes)`, or, for a single kernel, also as
// `callback(pos, spaced_kmers, valid_lanes)`, as for_each_spaced_kmer_ascii_checked_rolling_simd()
// (ascii_rolling_simd.hpp): lane `j` is valid if all positions that mask `mask_idx` keeps are valid
// nucleotides in the span at `pos + j`. The vectors cover all positions in their order, and those
// after the last spaced k-mer, up to the end of the last step of the loop, have no valid lanes.
//
// As in the scalar extraction, the loop has a copy of its own for each number of pieces up to
// `MaxCompiledPieces`, see kDefaultMaxCompiledPieces (internal.hpp), and masks with more pieces
// run in one loop over the pieces at runtime.

// -------------------------------------------------------------------------------------------------
//     Loop
// -------------------------------------------------------------------------------------------------

namespace detail {

// The loop over the spans of `Count` pieces, or of the piece count of the kernels at runtime if
// `Count` is 0, see above. The windows of a vector of positions are a SimdVectorSet, one vector per
// piece: the leading pieces of 28 nucleotides are within the words loaded at their byte, which a
// shift per lane moves to the lowest bits, and so is a tail of up to 29. With `Full`, a single
// piece of 30 to 32 can reach into a ninth byte, whose nucleotides are shifted in from the words of
// the next step, which that step starts with, as in
// for_each_kmer_packed_bytewise_simd_full_width(). For kMSB, `Tail` is then the span of that piece,
// known at compile time, so that the spans are moved down by a shift by a constant; otherwise it is
// 0. Checked, a lane is valid if each piece is valid by the validity window at its own start.
template <
    std::size_t Count, bool Full, unsigned Tail, PackedSequenceType Seq, typename KernelMask,
    std::size_t N, typename Callback
>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_packed_bytewise_simd_loop(
    Seq const& seq, std::size_t span_k, std::span<KernelMask, N> kernels, Callback& callback
) {
    using Simd = typename KernelMask::bit_extract_form::simd_arch;
    using Mask = std::remove_const_t<KernelMask>;
    using simd_vector = typename Simd::simd_vector;
    static_assert(!Full || Count == 1);
    constexpr Encoding E = Seq::encoding;
    constexpr Layout L = Seq::layout;
    static_assert(
        L == Layout::kMSB || L == Layout::kLSB,
        "Unhandled Layout in for_each_spaced_kmer_packed_bytewise_simd_loop()"
    );
    static_assert(Full && L == Layout::kMSB ? Tail >= 30 && Tail <= 32 : Tail == 0);
    constexpr bool Checked = PackedSequenceWithValidityType<Seq>;
    constexpr std::size_t lanes = Simd::lanes;
    constexpr std::size_t step_bytes = packed_bytewise_simd_step_bytes_v<Simd>;
    constexpr std::size_t Pieces = Count != 0 ? Count : Mask::max_pieces;
    using Windows = SimdVectorSet<Simd, Pieces>;
    std::size_t const count = Count != 0 ? Count : spaced_kmer_mask_piece_count(span_k);
    std::size_t const lead = count - 1;
    assert(count == spaced_kmer_mask_piece_count(span_k) && count <= Pieces);
    assert(!Full || (span_k >= 30 && span_k <= 32));
    assert(Tail == 0 || span_k == Tail);
    unsigned const tail = static_cast<unsigned>(spaced_kmer_mask_tail_span(span_k));
    std::uint8_t const* const codes = seq.codes().data();

    // The mask shift of each piece of each kernel, as a count for all lanes.
    auto const uniform_count_ = [](std::uint64_t value) {
        if constexpr (SimdArchWithLaneShifts<Simd>) {
            return Simd::broadcast(value);
        } else {
            return Simd::make_shift_count(value);
        }
    };
    struct Shifts { decltype(uniform_count_(0)) at[N][Pieces]; } shifts{};
    if constexpr (Count != 1) {
        for (std::size_t m = 0; m < N; ++m) {
            for (std::size_t j = 0; j < Pieces; ++j) {
                shifts.at[m][j] = uniform_count_(kernels[m].mask_shifts[j]);
            }
        }
    }

    // The spaced k-mers of kernel `m` from the `windows`: the bits of its single piece, or the OR
    // of those of each piece, shifted to their place. The loops over the pieces here and below run
    // to `Pieces`, known at compile time, and skip those past the count, so that the windows are
    // indexed by constants and stay in registers.
    auto const extract_ = [&](std::size_t m, Windows const& windows) FISK_ALWAYS_INLINE_LAMBDA {
        auto const& kernel = kernels[m];
        if constexpr (Count == 1) {
            return spaced_kmer_vector_cast_unchecked<E, L, Simd>(
                kernel.mask_pieces[0].bit_extract(windows.at[0])
            );
        } else {
            simd_vector out = Simd::zero();
            for (std::size_t j = 0; j < Pieces; ++j) {
                if (j < count) {
                    out = Simd::bitwise_or(out, packed_bytewise_simd_shift_left<Simd>(
                        kernel.mask_pieces[j].bit_extract(windows.at[j]), shifts.at[m][j]
                    ));
                }
            }
            return spaced_kmer_vector_cast_unchecked<E, L, Simd>(out);
        }
    };

    // The valid lanes of kernel `m` from the validity windows at the start of each piece, see
    // `piece_validity_` below: AllValid, or a window per piece, against which each lane tests the
    // positions of the piece that the mask keeps.
    auto const valid_lanes_ = [&](std::size_t m, auto const& validity) FISK_ALWAYS_INLINE_LAMBDA {
        std::uint64_t bits = (std::uint64_t{1} << lanes) - 1u;
        if constexpr (!std::is_same_v<std::remove_cvref_t<decltype(validity)>, AllValid>) {
            for (std::size_t j = 0; j < Pieces; ++j) {
                if (j < count) {
                    std::uint64_t const vm = kernels[m].validity_pieces[j];
                    std::uint64_t piece_bits = 0;
                    for (std::size_t l = 0; l < lanes; ++l) {
                        piece_bits |= static_cast<std::uint64_t>(
                            ((validity[j] >> l) & vm) == vm
                        ) << l;
                    }
                    bits &= piece_bits;
                }
            }
        } else {
            (void) m;
        }
        return SimdVectorValidLanes<Simd>{bits};
    };

    // Extract and emit the spaced k-mers of all kernels from the `windows` of the spans at `pos`
    // and after, with their count or validity, see packed_bytewise_simd_emit(), one kernel after
    // the other: a loop with the compile-time trip count N, which the compiler unrolls where the
    // kernels are cheap, as for_each_mask() (internal.hpp).
    auto const emit = [&](
        std::size_t pos, Windows const& windows, auto validity
    ) FISK_ALWAYS_INLINE_LAMBDA {
        for (std::size_t m = 0; m < N; ++m) {
            if constexpr (Checked) {
                invoke_spaced_kmer_vector_valid_lanes_callback<E, L, Simd, N == 1>(
                    callback, m, pos, extract_(m, windows), valid_lanes_(m, validity)
                );
            } else {
                invoke_spaced_kmer_vector_callback<E, L, Simd, N == 1>(
                    callback, m, pos, extract_(m, windows), validity
                );
            }
        }
    };
    auto const emit_ = packed_bytewise_simd_emit<Simd, PackedValidity::kNucleotides>(
        seq, span_k, emit
    );

    // Checked, the validity windows at the start of each piece of the spans from `pos` on, from
    // `validity_at`, see run_packed_bytewise_blocks() (kmer_extract/internal.hpp), or AllValid.
    auto const piece_validity_ = [&](auto const& validity_at) FISK_ALWAYS_INLINE_LAMBDA {
        return [&](std::size_t pos) FISK_ALWAYS_INLINE_LAMBDA {
            using Validity = decltype(validity_at(pos));
            if constexpr (!Checked || std::is_same_v<Validity, AllValid>) {
                return validity_at(pos);
            } else {
                std::array<std::uint64_t, Pieces> windows{};
                for (std::size_t j = 0; j < Pieces; ++j) {
                    if (j < count) {
                        windows[j] = validity_at(pos + 28 * j);
                    }
                }
                return windows;
            }
        };
    };

    // The steps over all bytes in which a span starts, see run_packed_bytewise_blocks()
    // (kmer_extract/internal.hpp). Without validity bits in blocks as well, so that the compiler
    // can combine the work of the steps, such as the sums of a callback over the lanes of their
    // vectors; not on the scalar arch, whose loops are slower in blocks.
    constexpr bool UncheckedBlocks = !std::is_same_v<Simd, SimdScalar>;

    if constexpr (!Full) {
        // Right shifts that move the piece at position `local` of a starting byte to the low bits:
        // for the tail, as for a span of its length, and for the leading pieces of 28, the same
        // for all spans, from bit `8 - 2 * local` for kMSB and from bit `2 * local` for kLSB.
        auto const tail_counts = make_packed_bytewise_simd_counts<Simd>(
            [&](std::size_t local) -> std::uint64_t {
                return L == Layout::kMSB ? (64u - 2u * tail) - 2u * local : 2u * local;
            }
        );
        auto const lead_counts = make_packed_bytewise_simd_counts<Simd>(
            [](std::size_t local) -> std::uint64_t {
                return L == Layout::kMSB ? 8u - 2u * local : 2u * local;
            }
        );
        auto const step_ = [&](std::size_t b, auto const& validity_at) FISK_ALWAYS_INLINE_LAMBDA {
            // Not FISK_ALWAYS_INLINE_LAMBDA: forced inline, GCC compiles the SSE2 loops slower.
            emit_packed_bytewise_simd_step<Simd>(4 * b, [&](std::size_t i) {
                Windows windows{};
                for (std::size_t j = 0; j < Pieces; ++j) {
                    if (j < count) {
                        windows.at[j] = packed_bytewise_simd_shift_right<Simd>(
                            load_packed_words<Simd, L>(codes + b + 7 * j),
                            j == lead ? tail_counts.at[i] : lead_counts.at[i]
                        );
                    }
                }
                return windows;
            }, piece_validity_(validity_at), emit_);
        };

        // For more than one piece, the block test covers the longest span of `Count` pieces in a
        // number of validity words that is known at compile time, see
        // for_each_spaced_kmer_packed_bytewise_scalar_loop().
        constexpr std::size_t BlockWords = Count <= 1 ? 0 : (31 + 28 * Count + 1 + 63) / 64;
        run_packed_bytewise_blocks<
            step_bytes, PackedValidity::kNucleotides, Count != 1, BlockWords, UncheckedBlocks
        >(seq, span_k, step_);
    } else {
        // The word of the starting byte, shifted by `2 * local` so that the span starts at its
        // first nucleotide, and the word `step_bytes` after it, shifted the other way, as in
        // for_each_kmer_packed_bytewise_simd_full_width(). kMSB then moves the span down by
        // `64 - 2 * Tail`.
        auto const word_counts = make_packed_bytewise_simd_counts<Simd>(
            [](std::size_t local) -> std::uint64_t { return 2 * local; }
        );
        auto const next_counts = make_packed_bytewise_simd_counts<Simd>(
            [](std::size_t local) -> std::uint64_t { return 8 * step_bytes - 2 * local; }
        );
        simd_vector next = load_packed_words<Simd, L>(codes);
        auto const step_ = [&](std::size_t b, auto const& validity_at) FISK_ALWAYS_INLINE_LAMBDA {
            simd_vector const words = next;
            next = load_packed_words<Simd, L>(codes + b + step_bytes);
            // Not FISK_ALWAYS_INLINE_LAMBDA: forced inline, GCC compiles the SSE2 loops slower.
            emit_packed_bytewise_simd_step<Simd>(4 * b, [&](std::size_t i) {
                // Without shifts per lane, the first vector has position 0 of the starting bytes
                // in all lanes, where the words hold the whole span already.
                bool const whole = !SimdArchWithLaneShifts<Simd> && i == 0;
                Windows windows;
                if constexpr (L == Layout::kMSB) {
                    simd_vector const span_words = whole ? words : Simd::bitwise_or(
                        packed_bytewise_simd_shift_left<Simd>(words, word_counts.at[i]),
                        packed_bytewise_simd_shift_right<Simd>(next, next_counts.at[i])
                    );
                    if constexpr (Tail < 32) {
                        windows.at[0] = Simd::template shift_right<64 - 2 * Tail>(span_words);
                    } else {
                        windows.at[0] = span_words;
                    }
                } else {
                    windows.at[0] = whole ? words : Simd::bitwise_or(
                        packed_bytewise_simd_shift_right<Simd>(words, word_counts.at[i]),
                        packed_bytewise_simd_shift_left<Simd>(next, next_counts.at[i])
                    );
                }
                return windows;
            }, piece_validity_(validity_at), emit_);
        };
        run_packed_bytewise_blocks<
            step_bytes, PackedValidity::kNucleotides, false, 0, UncheckedBlocks
        >(seq, span_k, step_);
    }
}

} // namespace detail

// -------------------------------------------------------------------------------------------------
//     Dispatch
// -------------------------------------------------------------------------------------------------

namespace detail {

// The loop for the piece count of the kernels, whose common span is `span_k`, see above: a copy
// for each piece count up to `MaxCompiledPieces`, and one for spans of 30 to 32, which can reach
// past the word of their starting byte, for kMSB one per span, and the loop over the pieces at
// runtime above.
template <
    std::size_t MaxCompiledPieces, PackedSequenceType Seq, typename KernelMask, std::size_t N,
    typename Callback
>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_packed_bytewise_simd(
    Seq const& seq, std::size_t span_k, std::span<KernelMask, N> kernels, Callback& callback
) {
    using Mask = std::remove_const_t<KernelMask>;
    static_assert(MaxCompiledPieces >= 1, "MaxCompiledPieces must be at least 1");
    for ([[maybe_unused]] auto const& kernel : kernels) {
        assert(is_valid_spaced_kmer_mask(kernel));
    }
    if (seq.length() < span_k) {
        return;
    }

    std::size_t const count = spaced_kmer_mask_piece_count(span_k);
    if (count == 1) {
        if (span_k <= 29) {
            for_each_spaced_kmer_packed_bytewise_simd_loop<1, false, 0>(
                seq, span_k, kernels, callback
            );
        } else if constexpr (Seq::layout == Layout::kMSB) {
            switch (span_k) {
                case 30: {
                    for_each_spaced_kmer_packed_bytewise_simd_loop<1, true, 30>(
                        seq, span_k, kernels, callback
                    );
                    break;
                }
                case 31: {
                    for_each_spaced_kmer_packed_bytewise_simd_loop<1, true, 31>(
                        seq, span_k, kernels, callback
                    );
                    break;
                }
                case 32: {
                    for_each_spaced_kmer_packed_bytewise_simd_loop<1, true, 32>(
                        seq, span_k, kernels, callback
                    );
                    break;
                }
            }
        } else if constexpr (Seq::layout == Layout::kLSB) {
            for_each_spaced_kmer_packed_bytewise_simd_loop<1, true, 0>(
                seq, span_k, kernels, callback
            );
        } else {
            static_assert(
                dependent_false_v<Seq::layout>,
                "Unhandled Layout in for_each_spaced_kmer_packed_bytewise_simd()"
            );
        }
        return;
    }
    constexpr std::size_t Compiled = std::min(MaxCompiledPieces, Mask::max_pieces);
    // Forced inline, as it takes the callback: out of line, the callback would keep its state in
    // memory in every caller into which the extraction inlines, such as the extractors.
    bool const done = [&]<std::size_t... Is>(std::index_sequence<Is...>) FISK_ALWAYS_INLINE_LAMBDA {
        return ((
            count == Is + 2 && (
                for_each_spaced_kmer_packed_bytewise_simd_loop<Is + 2, false, 0>(
                    seq, span_k, kernels, callback
                ), true
            )
        ) || ...);
    }(std::make_index_sequence<Compiled - 1>{});
    if constexpr (Compiled < Mask::max_pieces) {
        if (!done) {
            for_each_spaced_kmer_packed_bytewise_simd_loop<0, false, 0>(
                seq, span_k, kernels, callback
            );
        }
    } else {
        (void) done;
        assert(done);
    }
}

} // namespace detail

// -------------------------------------------------------------------------------------------------
//     Extraction
// -------------------------------------------------------------------------------------------------

/**
 * @brief Iterate a PackedSequence, extract all spaced k-mers from it with SIMD bit extraction, and
 * call a callback on them, for a set of kernels.
 *
 * As the sequence holds only valid nucleotides, a spaced k-mer is emitted at every position, for
 * every kernel. It has the Encoding and Layout of the sequence. See above for the form of the
 * callback. A PackedSequenceWithValidity is taken as well, ignoring its validity bits.
 *
 * @tparam MaxCompiledPieces Largest number of pieces of the kernels, see SpacedKmerMask, for which
 *                  the loop has a copy of its own, see kDefaultMaxCompiledPieces.
 * @tparam KernelMask Spaced k-mer mask with a bit extraction kernel of a SIMD arch as its form,
 *                  see BitExtractKernel and make_spaced_kmer_kernel(), with the Layout of the
 *                  sequence, and possibly const. The spans of all kernels must be the same, and in
 *                  [1, KernelMask::max_span].
 * @tparam N        Number of kernels, fixed at compile time; see dispatch_static_span() for a
 *                  std::vector of kernels.
 * @tparam Callback Callback function, called with vectors of spaced k-mers, see above.
 */
template <
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces,
    PackedSequenceType Seq, typename KernelMask, std::size_t N, typename Callback
>
    requires SpacedKmerMaskType<std::remove_const_t<KernelMask>>
        && BitExtractKernel<typename KernelMask::bit_extract_form>
        && (KernelMask::layout == Seq::layout) && (N != std::dynamic_extent)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_packed_unchecked_bytewise_simd(
    Seq const& seq,
    std::span<KernelMask, N> kernels,
    Callback&& callback
) {
    static_assert(N > 0, "Need at least one kernel.");
    using Simd = typename KernelMask::bit_extract_form::simd_arch;
    static_assert(
        SpacedKmerVectorCallback<Callback&, Seq::encoding, Seq::layout, Simd, N == 1>,
        "Callback must be callable as callback(pos, mask_idx, spaced_kmers, valid_count), or, "
        "for a single kernel, as callback(pos, spaced_kmers, valid_count)."
    );
    detail::for_each_spaced_kmer_packed_bytewise_simd<MaxCompiledPieces>(
        detail::without_validity(seq),
        detail::common_spaced_kmer_span<std::remove_const_t<KernelMask>::max_span>(kernels),
        kernels, callback
    );
}

/**
 * @brief Iterate a PackedSequence, extract all spaced k-mers from it with SIMD bit extraction, and
 * call a callback on them, for a single kernel.
 *
 * Same as the overload above, for a single kernel, with `mask_idx` always 0. The callback can also
 * be called without it, as callback(pos, spaced_kmers, valid_count).
 */
template <
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces,
    PackedSequenceType Seq, Layout L, typename Kernel, std::size_t MaxSpan, typename Callback
>
    requires BitExtractKernel<Kernel> && (L == Seq::layout)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_packed_unchecked_bytewise_simd(
    Seq const& seq,
    SpacedKmerMask<L, Kernel, MaxSpan> const& kernel,
    Callback&& callback
) {
    // A copy of the kernel of the caller, so that the loop can keep its values in registers: with
    // a reference, it would have to reload them after each store, which might change them.
    std::array<SpacedKmerMask<L, Kernel, MaxSpan>, 1> const kernels{{kernel}};
    for_each_spaced_kmer_packed_unchecked_bytewise_simd<MaxCompiledPieces>(
        seq, std::span{kernels}, std::forward<Callback>(callback)
    );
}

/**
 * @brief Iterate a PackedSequenceWithValidity, extract its spaced k-mers with SIMD bit extraction,
 * and call a callback on them with their valid lanes, for a set of kernels.
 *
 * As for_each_spaced_kmer_packed_unchecked_bytewise_simd(), with the valid lanes of each vector
 * instead of its count, see above: a spaced k-mer is valid if the positions that its mask keeps are
 * valid by the validity bits of `seq`, see pack_sequence(). As in
 * for_each_spaced_kmer_packed_checked_bytewise_scalar(), the loop tests a block of 32 positions at
 * once, and the blocks whose nucleotides are all valid run without a test per lane.
 *
 * @tparam MaxCompiledPieces Largest number of pieces of the kernels, see SpacedKmerMask, for which
 *                  the loop has a copy of its own, see kDefaultMaxCompiledPieces.
 * @tparam KernelMask Spaced k-mer mask with a bit extraction kernel of a SIMD arch as its form,
 *                  see BitExtractKernel and make_spaced_kmer_kernel(), with the Layout of the
 *                  sequence, and possibly const. The spans of all kernels must be the same, and in
 *                  [1, KernelMask::max_span].
 * @tparam N        Number of kernels, fixed at compile time; see dispatch_static_span() for a
 *                  std::vector of kernels.
 * @tparam Callback Callback function, called with vectors of spaced k-mers, see above.
 */
template <
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces,
    PackedSequenceWithValidityType Seq, typename KernelMask, std::size_t N, typename Callback
>
    requires SpacedKmerMaskType<std::remove_const_t<KernelMask>>
        && BitExtractKernel<typename KernelMask::bit_extract_form>
        && (KernelMask::layout == Seq::layout) && (N != std::dynamic_extent)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_packed_checked_bytewise_simd(
    Seq const& seq,
    std::span<KernelMask, N> kernels,
    Callback&& callback
) {
    static_assert(N > 0, "Need at least one kernel.");
    constexpr Encoding E = Seq::encoding;
    constexpr Layout L = Seq::layout;
    using Simd = typename KernelMask::bit_extract_form::simd_arch;
    static_assert(
        SpacedKmerVectorValidLanesCallback<Callback&, E, L, Simd, N == 1>,
        "Callback must be callable as callback(pos, mask_idx, spaced_kmers, valid_lanes), or, "
        "for a single kernel, as callback(pos, spaced_kmers, valid_lanes)."
    );
    detail::for_each_spaced_kmer_packed_bytewise_simd<MaxCompiledPieces>(
        seq, detail::common_spaced_kmer_span<std::remove_const_t<KernelMask>::max_span>(kernels),
        kernels, callback
    );
}

/**
 * @brief Iterate a PackedSequenceWithValidity, extract its spaced k-mers with SIMD bit extraction,
 * and call a callback on them with their valid lanes, for a single kernel.
 *
 * Same as the overload above, for a single kernel, with `mask_idx` always 0. The callback can also
 * be called without it, as callback(pos, spaced_kmers, valid_lanes).
 */
template <
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces,
    PackedSequenceWithValidityType Seq, Layout L, typename Kernel, std::size_t MaxSpan,
    typename Callback
>
    requires BitExtractKernel<Kernel> && (L == Seq::layout)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_packed_checked_bytewise_simd(
    Seq const& seq,
    SpacedKmerMask<L, Kernel, MaxSpan> const& kernel,
    Callback&& callback
) {
    // A copy of the kernel of the caller, so that the loop can keep its values in registers: with
    // a reference, it would have to reload them after each store, which might change them.
    std::array<SpacedKmerMask<L, Kernel, MaxSpan>, 1> const kernels{{kernel}};
    for_each_spaced_kmer_packed_checked_bytewise_simd<MaxCompiledPieces>(
        seq, std::span{kernels}, std::forward<Callback>(callback)
    );
}

} // namespace fisk
