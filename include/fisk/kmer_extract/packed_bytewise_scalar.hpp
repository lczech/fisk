#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "fisk/core/cast.hpp"
#include "fisk/util/intrinsics.hpp"
#include "fisk/core/kmer.hpp"
#include "fisk/core/kmer_callback.hpp"
#include "fisk/core/types.hpp"
#include "fisk/kmer_extract/internal.hpp"
#include "fisk/kmer_extract/packed_chunked.hpp"
#include "fisk/sequence_pack/complement.hpp"

namespace fisk {

// =================================================================================================
//     K-mer Extraction from a PackedSequence, Bytewise, Scalar
// =================================================================================================

// Unlike the extraction from ASCII input (ascii_*.hpp), which checks character validity, the
// extraction from a PackedSequence (sequence_pack/pack_sequence.hpp), in packed_*.hpp, reads the
// already-encoded nucleotides directly. Unchecked, it assumes that `seq` holds only valid
// nucleotides, allowing for higher performance.
//
// `L` (see Layout in core/types.hpp) selects both which packed layout is read and the
// resulting k-mer's own bit convention. `kMSB` produces the left-rolling convention
// (`kmer = (kmer << 2) | code`), preserving lexicographic string order as integer order.
// `kLSB` produces the mirrored right-rolling convention (newest nucleotide in the high bits), which
// does not preserve lexicographic order but is cheaper to produce from LSB-packed data.
//
// `E` (see Encoding in core/types.hpp) is carried through unchanged: extraction only moves
// 2-bit codes around and never depends on which nucleotide a code stands for, but keeping it in the
// type prevents a sequence packed under one encoding from reaching code that expects another.
//
// Both conventions are handed on to the callback, which receives a Kmer<E, L> (core/kmer.hpp)
// rather than a bare word, so a k-mer cannot be read under conventions other than those it was
// produced with. The loops themselves compute in raw std::uint64_t throughout and only adopt the
// type at the point of emission, so that tagging costs no instructions.
//
// Two public functions cover the full documented k in [1, 32]:
// for_each_kmer_packed_unchecked_bytewise_scalar() (the fast path, below) and
// for_each_kmer_packed_unchecked_rolling_scalar() (a simpler reference baseline, not recommended
// for production, packed_rolling_scalar.hpp). The SIMD extraction is in packed_bytewise_simd.hpp.
// Both internally specialize for k <= 29 (where a single 64-bit accumulator suffices) vs k > 29
// (needing an extra byte for spilling).
//
// Their checked counterparts, for_each_kmer_packed_checked_bytewise_scalar() and
// for_each_kmer_packed_checked_rolling_scalar(), take a PackedSequenceWithValidity instead, and
// emit only the k-mers whose nucleotides are all valid by its validity bits.
//
// The bytewise loops also extract the k-mers of both strands, the forward k-mers and their reverse
// complements, from a sequence with a complement buffer, see PackedSequenceWithComplementType
// (sequence_pack/complement.hpp), and emit them as pairs, see run_packed_bytewise_scalar_steps().
// for_each_kmer_fw_rc_packed_unchecked_bytewise_scalar() and
// for_each_kmer_fw_rc_packed_checked_bytewise_scalar() run them chunk by chunk, see
// for_each_packed_chunk_with_complement() (kmer_extract/packed_chunked.hpp).
// for_each_kmer_canonical_packed_unchecked_bytewise_scalar() and
// for_each_kmer_canonical_packed_checked_bytewise_scalar() run those, and call back with the
// canonical k-mer of each pair, see kmer_canonical_callback() (core/kmer_callback.hpp).

namespace detail {

// Emit the k-mer `fw_kmer` of length `K` at `pos`, if it is valid by its `validity`, see
// packed_kmer_is_valid(). With `rc_kmer`, for the k-mers of both strands, emit the k-mer together
// with its reverse complement `rc_kmer` instead, see invoke_kmer_fw_rc_callback().
template <unsigned K, Encoding E, Layout L, typename Func, typename Validity, typename... RcKmer>
FISK_ALWAYS_INLINE
inline void invoke_kmer_callback_if_valid(
    Func& func, std::size_t pos, Validity validity, std::uint64_t fw_kmer, RcKmer... rc_kmer
) {
    static_assert(sizeof...(RcKmer) <= 1, "There is at most one reverse complement k-mer.");
    assert_fits_width(fw_kmer, K);
    (assert_fits_width(rc_kmer, K), ...);
    if (packed_kmer_is_valid(validity)) {
        if constexpr (sizeof...(RcKmer) == 0) {
            invoke_kmer_callback<E, L>(func, pos, fw_kmer);
        } else {
            invoke_kmer_fw_rc_callback<E, L>(func, pos, fw_kmer, rc_kmer...);
        }
    }
}

// The steps of the loops below over all bytes in which a k-mer of length `K` starts, see
// run_packed_bytewise_blocks(). `kmers_at(x, p, b)`, with a Layout `X` as the
// std::integral_constant `x`, gives the 4 k-mers that start in byte `b` of the codes `p` of Layout
// `X`, in the order of their positions. Each step emits those of the codes of `seq` that are valid
// by `validity_at`, see run_packed_bytewise_blocks().
//
// For the k-mers of both strands, see PackedSequenceWithComplementType
// (sequence_pack/complement.hpp), each step also reads the complement buffer at the same byte, in
// its Layout, which gives the reverse complements of the k-mers there, and emits both. A k-mer and
// its reverse complement cover the same nucleotides, so that they share their validity.
template <unsigned K, PackedSequenceType Seq, typename Func, typename KmersAt>
FISK_ALWAYS_INLINE
inline void run_packed_bytewise_scalar_steps(Seq const& seq, Func& func, KmersAt const& kmers_at)
{
    constexpr Encoding E = Seq::encoding;
    constexpr Layout L = Seq::layout;

    // The codes, read up into their padding, see run_packed_bytewise_blocks(), and for the k-mers
    // of both strands, those of the complement buffer.
    std::uint8_t const* const fw_codes = seq.codes().data();
    [[maybe_unused]] std::uint8_t const* rc_codes = nullptr;
    if constexpr (PackedSequenceWithComplementType<Seq>) {
        rc_codes = seq.complement_codes().data();
    }

    // Emit the k-mers `v` of the step at `b`, with their reverse complements `r`, if given.
    auto const emit_ = [&](
        std::size_t b, auto const& validity_at, auto const& v, auto const&... r
    ) FISK_ALWAYS_INLINE_LAMBDA {
        // Prevent the compiler from optimizing away the values in the benchmarks,
        // as otherwise the compiler can reduce the sum sink computation too much,
        // leaving us with no true measurement. We need the barriers here instead
        // of in the benchmark itself, so that the compiler can reorder instructions
        // within the function; otherwise, we'd nuke benchmark performance too much,
        // leaving us with an unrealistically bad measurement.
        #if defined(FISK_BENCHMARK_SINK_MODE)
        do_not_optimize(v[0]);
        do_not_optimize(v[1]);
        do_not_optimize(v[2]);
        do_not_optimize(v[3]);
        (do_not_optimize(r[0]), ...);
        (do_not_optimize(r[1]), ...);
        (do_not_optimize(r[2]), ...);
        (do_not_optimize(r[3]), ...);
        #endif

        invoke_kmer_callback_if_valid<K, E, L>(
            func, 4 * b + 0, validity_at(4 * b + 0), v[0], r[0]...
        );
        invoke_kmer_callback_if_valid<K, E, L>(
            func, 4 * b + 1, validity_at(4 * b + 1), v[1], r[1]...
        );
        invoke_kmer_callback_if_valid<K, E, L>(
            func, 4 * b + 2, validity_at(4 * b + 2), v[2], r[2]...
        );
        invoke_kmer_callback_if_valid<K, E, L>(
            func, 4 * b + 3, validity_at(4 * b + 3), v[3], r[3]...
        );
    };

    // One step: the k-mers that start in byte `b`, and for both strands, those of the complement
    // buffer at the same byte.
    auto const step_ = [&](std::size_t b, auto const& validity_at) FISK_ALWAYS_INLINE_LAMBDA {
        auto const v = kmers_at(std::integral_constant<Layout, L>{}, fw_codes, b);
        if constexpr (PackedSequenceWithComplementType<Seq>) {
            auto const r = kmers_at(
                std::integral_constant<Layout, complement_buffer_layout<L>>{}, rc_codes, b
            );
            emit_(b, validity_at, v, r);
        } else {
            emit_(b, validity_at, v);
        }

        // GCC only: with a callback without stores, such as one that keeps its state in registers,
        // GCC loads the codes of all steps of an unrolled block up front, and spills them. The
        // barrier keeps the loads of each step in it, as the stores of a callback would.
        #if defined(__GNUC__) && !defined(__clang__)
        clobber_memory(fw_codes + b);
        #endif
    };

    run_packed_bytewise_blocks<1>(seq, K, step_);
}

// k <= 29 fits in a single 8-byte load, independently of which of the four nucleotides within
// a byte we are starting with. This "narrow-width" case can thus be optimized compared to the
// "full-width" case below (k <= 32), which needs to read an extra byte.
//
// K is a template parameter, so that all shifts and masks are compile-time constants regardless of
// the call site, with one instantiation per K in for_each_kmer_packed_unchecked_bytewise_scalar()'s
// dispatch.
//
// For a sequence with validity bits, see run_packed_bytewise_blocks(), only the valid k-mers are
// emitted. For a sequence with a complement buffer, the k-mers of both strands are, see
// run_packed_bytewise_scalar_steps().
template <unsigned K, PackedSequenceType Seq, typename Func>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_kmer_packed_bytewise_scalar_narrow_width(Seq const& seq, Func&& func)
{
    static_assert(K >= 1 && K <= 29, "K must be in [1, 29]");

    // The 2k bits of a k-mer in the codes.
    std::uint64_t const mask = width_mask(K);

    // The 4 k-mers that start in byte `b` of the codes `p` of Layout `X`, from one 8-byte load,
    // each shifted to the low bits and masked. `X` is passed as a std::integral_constant, not as a
    // template parameter, as Clang 13 fails on lambdas with template parameters that are called
    // from nested lambdas.
    auto const kmers_at_ = [&](
        auto x, std::uint8_t const* p, std::size_t b
    ) FISK_ALWAYS_INLINE_LAMBDA {
        constexpr Layout X = decltype(x)::value;
        std::uint64_t word = load_packed_word<X>(p + b);
        std::array<std::uint64_t, 4> v;
        if constexpr (X == Layout::kMSB) {
            // 58-2K is in [0,56]; adding the local shift recovers 64-2K-2*local.
            word >>= 58 - 2 * K;
            v[0] = (word >> 6) & mask;
            v[1] = (word >> 4) & mask;
            v[2] = (word >> 2) & mask;
            v[3] = (word >> 0) & mask;
        } else if constexpr (X == Layout::kLSB) {
            v[0] = (word >> 0) & mask;
            v[1] = (word >> 2) & mask;
            v[2] = (word >> 4) & mask;
            v[3] = (word >> 6) & mask;
        } else {
            static_assert(
                dependent_false_v<X>,
                "Unhandled Layout in for_each_kmer_packed_bytewise_scalar_narrow_width()"
            );
        }
        return v;
    };

    run_packed_bytewise_scalar_steps<K>(seq, func, kmers_at_);
}

// k in [30, 32] needs a 9th margin byte beyond the main 8-byte word, which breaks the narrow-width
// single-shift exploit above. These three cases instead get their own specializations, where every
// shift is a compile-time constant via the K template parameter for best optimization potential.
template <Layout L, unsigned K>
inline std::uint64_t kmer_packed_bytewise_boundary_window(
    std::uint64_t hi, std::uint64_t lo, unsigned local, std::uint64_t mask
) {
    // Shift values are compile-time constants.
    unsigned start;
    if constexpr (L == Layout::kMSB) {
        start = 128 - 2 * local - 2 * K;
    } else if constexpr (L == Layout::kLSB) {
        start = 2 * local;
    } else {
        static_assert(
            dependent_false_v<L>, "Unhandled Layout in kmer_packed_bytewise_boundary_window()"
        );
    }
    std::uint64_t bits;
    if (start >= 64) {
        bits = hi >> (start - 64);
    } else if (start + 2 * K <= 64) {
        bits = lo >> start;
    } else {
        bits = (lo >> start) | (hi << (64 - start));
    }
    return bits & mask;
}

// As for_each_kmer_packed_bytewise_scalar_narrow_width(), for k in [30, 32].
template <unsigned K, PackedSequenceType Seq, typename Func>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_kmer_packed_bytewise_scalar_full_width(Seq const& seq, Func&& func)
{
    static_assert(K >= 30 && K <= 32, "K must be in [30, 32]");

    // As in the narrow-width loop.
    std::uint64_t const mask = width_mask(K);

    // The 4 k-mers that start in byte `b` of the codes `p` of Layout `X`, from an 8-byte load and
    // the byte after it, combined by kmer_packed_bytewise_boundary_window(). `X` is passed as in
    // the narrow-width loop.
    auto const kmers_at_ = [&](
        auto x, std::uint8_t const* p, std::size_t b
    ) FISK_ALWAYS_INLINE_LAMBDA {
        constexpr Layout X = decltype(x)::value;
        std::uint64_t const word = load_packed_word<X>(p + b);
        std::uint64_t const ninth = p[b + 8];
        std::uint64_t hi;
        std::uint64_t lo;
        if constexpr (X == Layout::kMSB) {
            hi = word;
            lo = ninth << 56;
        } else if constexpr (X == Layout::kLSB) {
            hi = ninth;
            lo = word;
        } else {
            static_assert(
                dependent_false_v<X>,
                "Unhandled Layout in for_each_kmer_packed_bytewise_scalar_full_width()"
            );
        }
        return std::array<std::uint64_t, 4>{
            kmer_packed_bytewise_boundary_window<X, K>(hi, lo, 0, mask),
            kmer_packed_bytewise_boundary_window<X, K>(hi, lo, 1, mask),
            kmer_packed_bytewise_boundary_window<X, K>(hi, lo, 2, mask),
            kmer_packed_bytewise_boundary_window<X, K>(hi, lo, 3, mask)
        };
    };

    // As in the narrow-width loop.
    run_packed_bytewise_scalar_steps<K>(seq, func, kmers_at_);
}

// The dispatch of for_each_kmer_packed_unchecked_bytewise_scalar() and
// for_each_kmer_packed_checked_bytewise_scalar() to the loops of each k.
template <PackedSequenceType Seq, typename Func>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_kmer_packed_bytewise_scalar(Seq const& seq, std::size_t k, Func&& func)
{
    if (k == 0 || k > 32) {
        throw_invalid_kmer_k(32);
    }
    if (seq.length() < k) {
        return;
    }

    // Local X-macro, undefined right below: the 29 narrow-width cases are otherwise identical aside
    // from their K, and spelling each out longhand would bury that in repetition.
    #define FISK_KMER_PACKED_BYTEWISE_SCALAR_NARROW_WIDTH_CASE_(K_) \
        case K_: \
            for_each_kmer_packed_bytewise_scalar_narrow_width<K_>(seq, func); \
            break;

    switch (k) {
        FISK_KMER_PACKED_BYTEWISE_SCALAR_NARROW_WIDTH_CASE_(1)
        FISK_KMER_PACKED_BYTEWISE_SCALAR_NARROW_WIDTH_CASE_(2)
        FISK_KMER_PACKED_BYTEWISE_SCALAR_NARROW_WIDTH_CASE_(3)
        FISK_KMER_PACKED_BYTEWISE_SCALAR_NARROW_WIDTH_CASE_(4)
        FISK_KMER_PACKED_BYTEWISE_SCALAR_NARROW_WIDTH_CASE_(5)
        FISK_KMER_PACKED_BYTEWISE_SCALAR_NARROW_WIDTH_CASE_(6)
        FISK_KMER_PACKED_BYTEWISE_SCALAR_NARROW_WIDTH_CASE_(7)
        FISK_KMER_PACKED_BYTEWISE_SCALAR_NARROW_WIDTH_CASE_(8)
        FISK_KMER_PACKED_BYTEWISE_SCALAR_NARROW_WIDTH_CASE_(9)
        FISK_KMER_PACKED_BYTEWISE_SCALAR_NARROW_WIDTH_CASE_(10)
        FISK_KMER_PACKED_BYTEWISE_SCALAR_NARROW_WIDTH_CASE_(11)
        FISK_KMER_PACKED_BYTEWISE_SCALAR_NARROW_WIDTH_CASE_(12)
        FISK_KMER_PACKED_BYTEWISE_SCALAR_NARROW_WIDTH_CASE_(13)
        FISK_KMER_PACKED_BYTEWISE_SCALAR_NARROW_WIDTH_CASE_(14)
        FISK_KMER_PACKED_BYTEWISE_SCALAR_NARROW_WIDTH_CASE_(15)
        FISK_KMER_PACKED_BYTEWISE_SCALAR_NARROW_WIDTH_CASE_(16)
        FISK_KMER_PACKED_BYTEWISE_SCALAR_NARROW_WIDTH_CASE_(17)
        FISK_KMER_PACKED_BYTEWISE_SCALAR_NARROW_WIDTH_CASE_(18)
        FISK_KMER_PACKED_BYTEWISE_SCALAR_NARROW_WIDTH_CASE_(19)
        FISK_KMER_PACKED_BYTEWISE_SCALAR_NARROW_WIDTH_CASE_(20)
        FISK_KMER_PACKED_BYTEWISE_SCALAR_NARROW_WIDTH_CASE_(21)
        FISK_KMER_PACKED_BYTEWISE_SCALAR_NARROW_WIDTH_CASE_(22)
        FISK_KMER_PACKED_BYTEWISE_SCALAR_NARROW_WIDTH_CASE_(23)
        FISK_KMER_PACKED_BYTEWISE_SCALAR_NARROW_WIDTH_CASE_(24)
        FISK_KMER_PACKED_BYTEWISE_SCALAR_NARROW_WIDTH_CASE_(25)
        FISK_KMER_PACKED_BYTEWISE_SCALAR_NARROW_WIDTH_CASE_(26)
        FISK_KMER_PACKED_BYTEWISE_SCALAR_NARROW_WIDTH_CASE_(27)
        FISK_KMER_PACKED_BYTEWISE_SCALAR_NARROW_WIDTH_CASE_(28)
        FISK_KMER_PACKED_BYTEWISE_SCALAR_NARROW_WIDTH_CASE_(29)
        case 30: {
            for_each_kmer_packed_bytewise_scalar_full_width<30>(seq, func);
            break;
        }
        case 31: {
            for_each_kmer_packed_bytewise_scalar_full_width<31>(seq, func);
            break;
        }
        case 32: {
            for_each_kmer_packed_bytewise_scalar_full_width<32>(seq, func);
            break;
        }
    }

    #undef FISK_KMER_PACKED_BYTEWISE_SCALAR_NARROW_WIDTH_CASE_
}

} // namespace detail

/**
 * @brief Extract all k-mers for k in [1, 32] directly from a PackedSequence, and call a
 * callback on each. The recommended, fastest variant in this file.
 *
 * A PackedSequenceWithValidity is taken as well, ignoring its validity bits, see
 * for_each_kmer_packed_checked_bytewise_scalar() for its valid k-mers only.
 *
 * Internally dispatches to a separate implementation for each k, so that the extraction loop is
 * fully specialized for whichever k is used at runtime.
 *
 * Func may be called either as `func(pos, kmer)` or as `func(kmer)`, where `pos` is the start
 * position of the k-mer in the sequence. See invoke_kmer_callback().
 */
template <PackedSequenceType Seq, typename Func>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_kmer_packed_unchecked_bytewise_scalar(
    Seq const& seq, std::size_t k, Func&& func
) {
    detail::for_each_kmer_packed_bytewise_scalar(detail::without_validity(seq), k, func);
}

/**
 * @brief Extract the valid k-mers for k in [1, 32] directly from a PackedSequenceWithValidity, and
 * call a callback on each.
 *
 * As for_each_kmer_packed_unchecked_bytewise_scalar(), emitting only the k-mers whose nucleotides
 * are all valid by the validity bits of `seq`, see pack_sequence(). The loop tests a block
 * of 32 positions at once, and the blocks whose nucleotides are all valid run without a test per
 * k-mer, as do most blocks of sequences whose invalid nucleotides come in runs, such as assemblies.
 */
template <PackedSequenceWithValidityType Seq, typename Func>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_kmer_packed_checked_bytewise_scalar(
    Seq const& seq, std::size_t k, Func&& func
) {
    detail::for_each_kmer_packed_bytewise_scalar(seq, k, func);
}

// -------------------------------------------------------------------------------------------------
//     Forward and Reverse Complement
// -------------------------------------------------------------------------------------------------

/**
 * @brief Extract all k-mers for k in [1, 32] directly from a PackedSequence, each with its reverse
 * complement, and call a callback on each pair, using caller-provided temporary storage.
 *
 * As for_each_kmer_packed_unchecked_bytewise_scalar(), with the k-mers of both strands: the
 * complement buffer of the sequence, see sequence_pack/complement.hpp, is built chunk by chunk of
 * `ChunkSize` nucleotides into `complement_scratch`, and the k-mers of each chunk are read from the
 * codes of `seq` and from the complement buffer at the same positions, which gives their reverse
 * complements. A PackedSequenceWithValidity is taken as well, ignoring its validity bits.
 *
 * The callback receives two `Kmer<E, L>`, the forward k-mer and its reverse complement, in the
 * order of the forward k-mers. It may be called either as `func(pos, fw_kmer, rc_kmer)` or as
 * `func(fw_kmer, rc_kmer)`, where `pos` is the start position of the forward k-mer in `seq`; see
 * KmerFwRcCallback. `complement_scratch` is reusable temporary storage; its contents after the
 * call are unspecified. Overlapping, nested, or concurrent calls must use distinct scratch
 * buffers.
 *
 * @tparam ChunkSize Number of nucleotides per complement buffer; a multiple of 32.
 */
template <std::size_t ChunkSize = kDefaultPackedChunkSize, PackedSequenceType Seq, typename Func>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_kmer_fw_rc_packed_unchecked_bytewise_scalar(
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
            detail::for_each_kmer_packed_bytewise_scalar(chunk, k, chunk_func);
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
template <std::size_t ChunkSize = kDefaultPackedChunkSize, PackedSequenceType Seq, typename Func>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_kmer_fw_rc_packed_unchecked_bytewise_scalar(
    Seq const& seq, std::size_t k, Func&& func
) {
    for_each_kmer_fw_rc_packed_unchecked_bytewise_scalar<ChunkSize>(
        seq, k, detail::complement_chunk_buffer<Seq::encoding, Seq::layout>(),
        std::forward<Func>(func)
    );
}

/**
 * @brief Extract the valid k-mers for k in [1, 32] directly from a PackedSequenceWithValidity,
 * each with its reverse complement, and call a callback on each pair, using caller-provided
 * temporary storage.
 *
 * As for_each_kmer_fw_rc_packed_unchecked_bytewise_scalar(), emitting only the k-mers whose
 * nucleotides are all valid by the validity bits of `seq`, as
 * for_each_kmer_packed_checked_bytewise_scalar() does. A k-mer and its reverse complement cover the
 * same nucleotides, so that both are valid or neither.
 */
template <
    std::size_t ChunkSize = kDefaultPackedChunkSize, PackedSequenceWithValidityType Seq,
    typename Func
>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_kmer_fw_rc_packed_checked_bytewise_scalar(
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
            detail::for_each_kmer_packed_bytewise_scalar(chunk, k, chunk_func);
        }
    );
}

/**
 * @brief Same as above, using a thread-local buffer, see the thread-local overload of
 * for_each_kmer_fw_rc_packed_unchecked_bytewise_scalar().
 */
template <
    std::size_t ChunkSize = kDefaultPackedChunkSize, PackedSequenceWithValidityType Seq,
    typename Func
>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_kmer_fw_rc_packed_checked_bytewise_scalar(
    Seq const& seq, std::size_t k, Func&& func
) {
    for_each_kmer_fw_rc_packed_checked_bytewise_scalar<ChunkSize>(
        seq, k, detail::complement_chunk_buffer<Seq::encoding, Seq::layout>(),
        std::forward<Func>(func)
    );
}

// -------------------------------------------------------------------------------------------------
//     Canonical
// -------------------------------------------------------------------------------------------------

/**
 * @brief Extract all canonical k-mers for k in [1, 32] directly from a PackedSequence, and call a
 * callback on each, using caller-provided temporary storage.
 *
 * As for_each_kmer_fw_rc_packed_unchecked_bytewise_scalar(), calling back with the canonical k-mer
 * of each pair, the smaller of the forward k-mer and its reverse complement as unsigned 64-bit
 * values, see kmer_canonical_callback() (core/kmer_callback.hpp), instead of the pair. The
 * canonical k-mers of a sequence and of its reverse complement are the same, at mirrored
 * positions. A PackedSequenceWithValidity is taken as well, ignoring its validity bits.
 *
 * The callback receives a `Kmer<E, L>`, in the order of the forward k-mers, as for
 * for_each_kmer_packed_unchecked_bytewise_scalar(): it may be called either as `func(pos, kmer)` or
 * as `func(kmer)`, where `pos` is the start position of the forward k-mer in `seq`; see
 * KmerCallback. `complement_scratch` is as for
 * for_each_kmer_fw_rc_packed_unchecked_bytewise_scalar().
 *
 * @tparam ChunkSize Number of nucleotides per complement buffer; a multiple of 32.
 */
template <std::size_t ChunkSize = kDefaultPackedChunkSize, PackedSequenceType Seq, typename Func>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_kmer_canonical_packed_unchecked_bytewise_scalar(
    Seq const& seq, std::size_t k,
    ComplementScratch<Seq::encoding, Seq::layout>& complement_scratch, Func&& func
) {
    for_each_kmer_fw_rc_packed_unchecked_bytewise_scalar<ChunkSize>(
        seq, k, complement_scratch,
        detail::kmer_canonical_callback<Seq::encoding, Seq::layout>(func)
    );
}

/**
 * @brief Same as above, using a thread-local buffer, see the thread-local overload of
 * for_each_kmer_fw_rc_packed_unchecked_bytewise_scalar().
 */
template <std::size_t ChunkSize = kDefaultPackedChunkSize, PackedSequenceType Seq, typename Func>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_kmer_canonical_packed_unchecked_bytewise_scalar(
    Seq const& seq, std::size_t k, Func&& func
) {
    for_each_kmer_canonical_packed_unchecked_bytewise_scalar<ChunkSize>(
        seq, k, detail::complement_chunk_buffer<Seq::encoding, Seq::layout>(),
        std::forward<Func>(func)
    );
}

/**
 * @brief Extract the valid canonical k-mers for k in [1, 32] directly from a
 * PackedSequenceWithValidity, and call a callback on each, using caller-provided temporary
 * storage.
 *
 * As for_each_kmer_canonical_packed_unchecked_bytewise_scalar(), emitting only the k-mers whose
 * nucleotides are all valid by the validity bits of `seq`, as
 * for_each_kmer_fw_rc_packed_checked_bytewise_scalar() does. A k-mer and its reverse complement
 * cover the same nucleotides, so that both are valid or neither.
 */
template <
    std::size_t ChunkSize = kDefaultPackedChunkSize, PackedSequenceWithValidityType Seq,
    typename Func
>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_kmer_canonical_packed_checked_bytewise_scalar(
    Seq const& seq, std::size_t k,
    ComplementScratch<Seq::encoding, Seq::layout>& complement_scratch, Func&& func
) {
    for_each_kmer_fw_rc_packed_checked_bytewise_scalar<ChunkSize>(
        seq, k, complement_scratch,
        detail::kmer_canonical_callback<Seq::encoding, Seq::layout>(func)
    );
}

/**
 * @brief Same as above, using a thread-local buffer, see the thread-local overload of
 * for_each_kmer_fw_rc_packed_unchecked_bytewise_scalar().
 */
template <
    std::size_t ChunkSize = kDefaultPackedChunkSize, PackedSequenceWithValidityType Seq,
    typename Func
>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_kmer_canonical_packed_checked_bytewise_scalar(
    Seq const& seq, std::size_t k, Func&& func
) {
    for_each_kmer_canonical_packed_checked_bytewise_scalar<ChunkSize>(
        seq, k, detail::complement_chunk_buffer<Seq::encoding, Seq::layout>(),
        std::forward<Func>(func)
    );
}

} // namespace fisk
