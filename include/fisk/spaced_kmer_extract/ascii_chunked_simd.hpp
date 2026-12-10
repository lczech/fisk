#pragma once

#include <array>
#include <cstddef>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>

#include "fisk/util/intrinsics.hpp"
#include "fisk/bit_extract/simd.hpp"
#include "fisk/core/kmer_callback.hpp"
#include "fisk/core/kmer_spaced.hpp"
#include "fisk/core/types.hpp"
#include "fisk/kmer_extract/ascii_chunked.hpp"
#include "fisk/sequence_pack/complement.hpp"
#include "fisk/sequence_pack/pack_sequence.hpp"
#include "fisk/spaced_kmer_extract/internal.hpp"
#include "fisk/spaced_kmer_extract/mask.hpp"
#include "fisk/spaced_kmer_extract/packed_bytewise_simd.hpp"

namespace fisk {

// =================================================================================================
//     Spaced K-mer Extraction from ASCII, Chunked, SIMD
// =================================================================================================

// The SIMD counterparts of the functions in ascii_chunked_scalar.hpp: each chunk is packed into the
// scratch, and its spaced k-mers are extracted with the spaced k-mer masks in the form of a bit
// extraction kernel, the "kernels" of packed_bytewise_simd.hpp, whose arch is that of the kernels.
// The kernels need to have the Layout
// of the encoder, and the encoder is independent of their arch. The callback forms are those of
// for_each_spaced_kmer_packed_unchecked_bytewise_simd() and
// for_each_spaced_kmer_packed_checked_bytewise_simd(), with `pos` the start position of the
// spaced k-mers' spans in the whole sequence. As each chunk ends a run of that extraction, the
// last vector of every chunk, not only of the sequence, can have fewer valid lanes than the arch
// has lanes. See ascii_chunked_scalar.hpp for the scratch, the chunk size, and
// `MaxCompiledPieces`, which here is that of packed_bytewise_simd.hpp, and for the functions of
// both strands, for_each_spaced_kmer_fw_rc_ascii_*, whose callback forms are those of
// for_each_spaced_kmer_fw_rc_packed_unchecked_bytewise_simd() and
// for_each_spaced_kmer_fw_rc_packed_checked_bytewise_simd(), and for the canonical functions,
// for_each_spaced_kmer_canonical_ascii_*, whose callback forms are those of the functions of the
// forward spaced k-mers.

// -------------------------------------------------------------------------------------------------
//     Internal Helpers
// -------------------------------------------------------------------------------------------------

namespace detail {

// The shared implementation of the functions below, see
// for_each_spaced_kmer_ascii_chunked_scalar() (ascii_chunked_scalar.hpp).
template <
    std::size_t ChunkSize, std::size_t MaxCompiledPieces, WordEncoder Encoder,
    PackedSequenceType PackedSequenceChunk, typename KernelMask, std::size_t N, typename Callback
>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_ascii_chunked_simd(
    std::string_view seq, std::span<KernelMask, N> kernels, Encoder const& encoder,
    PackedSequenceChunk& scratch, Callback& callback
) {
    static_assert(N > 0, "Need at least one kernel.");
    for_each_ascii_chunk<ChunkSize>(
        seq, common_spaced_kmer_span<std::remove_const_t<KernelMask>::max_span>(kernels),
        encoder, scratch, callback,
        [&](auto const& chunk, auto const& chunk_func) FISK_ALWAYS_INLINE_LAMBDA {
            if constexpr (PackedSequenceWithValidityType<PackedSequenceChunk>) {
                for_each_spaced_kmer_packed_checked_bytewise_simd<MaxCompiledPieces>(
                    chunk, kernels, chunk_func
                );
            } else {
                for_each_spaced_kmer_packed_unchecked_bytewise_simd<MaxCompiledPieces>(
                    chunk, kernels, chunk_func
                );
            }
        }
    );
}

// The same for the spaced k-mers of both strands, see
// for_each_spaced_kmer_fw_rc_ascii_chunked_scalar() (ascii_chunked_scalar.hpp), also for the
// `precomputed` SpacedKmerRcValidity.
template <
    std::size_t ChunkSize, std::size_t MaxCompiledPieces, WordEncoder Encoder,
    PackedSequenceType PackedSequenceChunk, typename KernelMask, std::size_t N, typename Callback,
    typename... RcValidity
>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_fw_rc_ascii_chunked_simd(
    std::string_view seq, std::span<KernelMask, N> kernels, Encoder const& encoder,
    PackedSequenceChunk& scratch,
    ComplementScratch<Encoder::encoding, Encoder::layout>& complement_scratch, Callback& callback,
    RcValidity const&... precomputed
) {
    static_assert(N > 0, "Need at least one kernel.");
    std::size_t const span_k
        = common_spaced_kmer_span<std::remove_const_t<KernelMask>::max_span>(kernels);
    with_spaced_kmer_rc_validity<PackedSequenceWithValidityType<PackedSequenceChunk>>(
        kernels, [&](auto const&... rc_validity) FISK_ALWAYS_INLINE_LAMBDA {
            for_each_ascii_chunk<ChunkSize>(
                seq, span_k, encoder, scratch, callback,
                [&](auto const& chunk, auto const& chunk_func) FISK_ALWAYS_INLINE_LAMBDA {
                    for_each_spaced_kmer_packed_bytewise_simd<MaxCompiledPieces>(
                        chunk, span_k, kernels, chunk_func, rc_validity...
                    );
                },
                complement_scratch
            );
        },
        precomputed...
    );
}

} // namespace detail

// -------------------------------------------------------------------------------------------------
//     for_each_spaced_kmer_ascii_unchecked_chunked_simd()
// -------------------------------------------------------------------------------------------------

/**
 * @brief Extract all spaced k-mers from an ASCII sequence that is known to contain only valid
 * nucleotides with SIMD bit extraction, and call a callback on them, for a set of kernels, using
 * caller-provided temporary storage.
 *
 * Each chunk is packed into `scratch`, and its spaced k-mers are extracted with
 * for_each_spaced_kmer_packed_unchecked_bytewise_simd(), which calls back as
 * `callback(pos, mask_idx, spaced_kmers, valid_count)`. As for
 * for_each_kmer_ascii_unchecked_chunked_scalar(), the input should only consist of the characters
 * `ACGT` (upper or lower case); any other character is silently encoded as one of the four
 * nucleotides.
 *
 * @tparam KernelMask Spaced k-mer mask with a bit extraction kernel of a SIMD arch as its form,
 *                  see BitExtractKernel and make_spaced_kmer_kernel(), with the Layout of the
 *                  encoder, and possibly const. The spans of all kernels must be the same, and in
 *                  [1, KernelMask::max_span].
 * @tparam N        Number of kernels, fixed at compile time; see dispatch_static_span() for a
 *                  std::vector of kernels.
 */
template <
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder,
    typename KernelMask, std::size_t N, typename Callback
>
    requires SpacedKmerMaskType<std::remove_const_t<KernelMask>>
        && BitExtractKernel<typename KernelMask::bit_extract_form>
        && (KernelMask::layout == Encoder::layout) && (N != std::dynamic_extent)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_ascii_unchecked_chunked_simd(
    std::string_view seq, std::span<KernelMask, N> kernels, Encoder const& encoder,
    PackedSequence<Encoder::encoding, Encoder::layout>& scratch, Callback&& callback
) {
    detail::for_each_spaced_kmer_ascii_chunked_simd<ChunkSize, MaxCompiledPieces>(
        seq, kernels, encoder, scratch, callback
    );
}

/**
 * @brief Same as above, for a single kernel, with `mask_idx` always 0. The callback can also be
 * called without it, as callback(pos, spaced_kmers, valid_count).
 */
template <
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder, Layout L,
    typename Kernel, std::size_t MaxSpan, typename Callback
>
    requires BitExtractKernel<Kernel> && (L == Encoder::layout)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_ascii_unchecked_chunked_simd(
    std::string_view seq, SpacedKmerMask<L, Kernel, MaxSpan> const& kernel, Encoder const& encoder,
    PackedSequence<Encoder::encoding, Encoder::layout>& scratch, Callback&& callback
) {
    // A copy of the kernel of the caller, so that the loop can keep its values in registers: with
    // a reference, it would have to reload them after each store, which might change them.
    std::array<SpacedKmerMask<L, Kernel, MaxSpan>, 1> const kernels{{kernel}};
    detail::for_each_spaced_kmer_ascii_chunked_simd<ChunkSize, MaxCompiledPieces>(
        seq, std::span{kernels}, encoder, scratch, callback
    );
}

/**
 * @brief Same as the overload for a set of kernels above, using a thread-local buffer.
 */
template <
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder,
    typename KernelMask, std::size_t N, typename Callback
>
    requires SpacedKmerMaskType<std::remove_const_t<KernelMask>>
        && BitExtractKernel<typename KernelMask::bit_extract_form>
        && (KernelMask::layout == Encoder::layout) && (N != std::dynamic_extent)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_ascii_unchecked_chunked_simd(
    std::string_view seq, std::span<KernelMask, N> kernels, Encoder const& encoder,
    Callback&& callback
) {
    for_each_spaced_kmer_ascii_unchecked_chunked_simd<ChunkSize, MaxCompiledPieces>(
        seq, kernels, encoder,
        detail::ascii_chunked_buffer<PackedSequence<Encoder::encoding, Encoder::layout>>(),
        std::forward<Callback>(callback)
    );
}

/**
 * @brief Same as the overload for a single kernel above, using a thread-local buffer.
 */
template <
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder, Layout L,
    typename Kernel, std::size_t MaxSpan, typename Callback
>
    requires BitExtractKernel<Kernel> && (L == Encoder::layout)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_ascii_unchecked_chunked_simd(
    std::string_view seq, SpacedKmerMask<L, Kernel, MaxSpan> const& kernel, Encoder const& encoder,
    Callback&& callback
) {
    for_each_spaced_kmer_ascii_unchecked_chunked_simd<ChunkSize, MaxCompiledPieces>(
        seq, kernel, encoder,
        detail::ascii_chunked_buffer<PackedSequence<Encoder::encoding, Encoder::layout>>(),
        std::forward<Callback>(callback)
    );
}

// -------------------------------------------------------------------------------------------------
//     for_each_spaced_kmer_ascii_checked_chunked_simd()
// -------------------------------------------------------------------------------------------------

/**
 * @brief Extract the valid spaced k-mers from an ASCII sequence with SIMD bit extraction, and call
 * a callback on them, for a set of kernels, using caller-provided temporary storage.
 *
 * As for_each_spaced_kmer_ascii_unchecked_chunked_simd(), packing each chunk with its validity,
 * see pack_sequence_checked(), and extracting its spaced k-mers with
 * for_each_spaced_kmer_packed_checked_bytewise_simd(), which calls back with the valid lanes of
 * each vector, as `callback(pos, mask_idx, spaced_kmers, valid_lanes)`: lane `j` is valid if all
 * positions that mask `mask_idx` keeps are valid nucleotides in the span at `pos + j`.
 */
template <
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder,
    typename KernelMask, std::size_t N, typename Callback
>
    requires SpacedKmerMaskType<std::remove_const_t<KernelMask>>
        && BitExtractKernel<typename KernelMask::bit_extract_form>
        && (KernelMask::layout == Encoder::layout) && (N != std::dynamic_extent)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_ascii_checked_chunked_simd(
    std::string_view seq, std::span<KernelMask, N> kernels, Encoder const& encoder,
    PackedSequenceWithValidity<Encoder::encoding, Encoder::layout>& scratch, Callback&& callback
) {
    detail::for_each_spaced_kmer_ascii_chunked_simd<ChunkSize, MaxCompiledPieces>(
        seq, kernels, encoder, scratch, callback
    );
}

/**
 * @brief Same as above, for a single kernel, with `mask_idx` always 0. The callback can also be
 * called without it, as callback(pos, spaced_kmers, valid_lanes).
 */
template <
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder, Layout L,
    typename Kernel, std::size_t MaxSpan, typename Callback
>
    requires BitExtractKernel<Kernel> && (L == Encoder::layout)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_ascii_checked_chunked_simd(
    std::string_view seq, SpacedKmerMask<L, Kernel, MaxSpan> const& kernel, Encoder const& encoder,
    PackedSequenceWithValidity<Encoder::encoding, Encoder::layout>& scratch, Callback&& callback
) {
    // A copy of the kernel of the caller, so that the loop can keep its values in registers: with
    // a reference, it would have to reload them after each store, which might change them.
    std::array<SpacedKmerMask<L, Kernel, MaxSpan>, 1> const kernels{{kernel}};
    detail::for_each_spaced_kmer_ascii_chunked_simd<ChunkSize, MaxCompiledPieces>(
        seq, std::span{kernels}, encoder, scratch, callback
    );
}

/**
 * @brief Same as the overload for a set of kernels above, using a thread-local buffer.
 */
template <
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder,
    typename KernelMask, std::size_t N, typename Callback
>
    requires SpacedKmerMaskType<std::remove_const_t<KernelMask>>
        && BitExtractKernel<typename KernelMask::bit_extract_form>
        && (KernelMask::layout == Encoder::layout) && (N != std::dynamic_extent)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_ascii_checked_chunked_simd(
    std::string_view seq, std::span<KernelMask, N> kernels, Encoder const& encoder,
    Callback&& callback
) {
    for_each_spaced_kmer_ascii_checked_chunked_simd<ChunkSize, MaxCompiledPieces>(
        seq, kernels, encoder,
        detail::ascii_chunked_buffer<
            PackedSequenceWithValidity<Encoder::encoding, Encoder::layout>
        >(),
        std::forward<Callback>(callback)
    );
}

/**
 * @brief Same as the overload for a single kernel above, using a thread-local buffer.
 */
template <
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder, Layout L,
    typename Kernel, std::size_t MaxSpan, typename Callback
>
    requires BitExtractKernel<Kernel> && (L == Encoder::layout)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_ascii_checked_chunked_simd(
    std::string_view seq, SpacedKmerMask<L, Kernel, MaxSpan> const& kernel, Encoder const& encoder,
    Callback&& callback
) {
    for_each_spaced_kmer_ascii_checked_chunked_simd<ChunkSize, MaxCompiledPieces>(
        seq, kernel, encoder,
        detail::ascii_chunked_buffer<
            PackedSequenceWithValidity<Encoder::encoding, Encoder::layout>
        >(),
        std::forward<Callback>(callback)
    );
}

// -------------------------------------------------------------------------------------------------
//     for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_simd()
// -------------------------------------------------------------------------------------------------

/**
 * @brief Extract all spaced k-mers from an ASCII sequence that is known to contain only valid
 * nucleotides with SIMD bit extraction, each with its reverse complement, and call a callback on
 * them, for a set of kernels, using caller-provided temporary storage.
 *
 * As for_each_spaced_kmer_ascii_unchecked_chunked_simd(), with the spaced k-mers of both strands,
 * from the complement buffer of each packed chunk, built into `complement_scratch`, see
 * for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_scalar() (ascii_chunked_scalar.hpp). Each
 * chunk calls back as for_each_spaced_kmer_fw_rc_packed_unchecked_bytewise_simd() does, as
 * `callback(pos, mask_idx, fw_spaced_kmers, rc_spaced_kmers, valid_count)`, see
 * SpacedKmerFwRcVectorCallback.
 *
 * @tparam KernelMask Spaced k-mer mask with a bit extraction kernel of a SIMD arch as its form,
 *                  see BitExtractKernel and make_spaced_kmer_kernel(), with the Layout of the
 *                  encoder, and possibly const. The spans of all kernels must be the same, and in
 *                  [1, KernelMask::max_span].
 * @tparam N        Number of kernels, fixed at compile time; see dispatch_static_span() for a
 *                  std::vector of kernels.
 */
template <
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder,
    typename KernelMask, std::size_t N, typename Callback
>
    requires SpacedKmerMaskType<std::remove_const_t<KernelMask>>
        && BitExtractKernel<typename KernelMask::bit_extract_form>
        && (KernelMask::layout == Encoder::layout) && (N != std::dynamic_extent)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_simd(
    std::string_view seq, std::span<KernelMask, N> kernels, Encoder const& encoder,
    PackedSequence<Encoder::encoding, Encoder::layout>& scratch,
    ComplementScratch<Encoder::encoding, Encoder::layout>& complement_scratch, Callback&& callback
) {
    detail::for_each_spaced_kmer_fw_rc_ascii_chunked_simd<ChunkSize, MaxCompiledPieces>(
        seq, kernels, encoder, scratch, complement_scratch, callback
    );
}

/**
 * @brief Same as above, for a single kernel, with `mask_idx` always 0. The callback can also be
 * called without it, as callback(pos, fw_spaced_kmers, rc_spaced_kmers, valid_count).
 */
template <
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder, Layout L,
    typename Kernel, std::size_t MaxSpan, typename Callback
>
    requires BitExtractKernel<Kernel> && (L == Encoder::layout)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_simd(
    std::string_view seq, SpacedKmerMask<L, Kernel, MaxSpan> const& kernel, Encoder const& encoder,
    PackedSequence<Encoder::encoding, Encoder::layout>& scratch,
    ComplementScratch<Encoder::encoding, Encoder::layout>& complement_scratch, Callback&& callback
) {
    // A copy of the kernel of the caller, so that the loop can keep its values in registers: with
    // a reference, it would have to reload them after each store, which might change them.
    std::array<SpacedKmerMask<L, Kernel, MaxSpan>, 1> const kernels{{kernel}};
    detail::for_each_spaced_kmer_fw_rc_ascii_chunked_simd<ChunkSize, MaxCompiledPieces>(
        seq, std::span{kernels}, encoder, scratch, complement_scratch, callback
    );
}

/**
 * @brief Same as the overload for a set of kernels above, using thread-local buffers, see the
 * thread-local overloads of for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_scalar().
 */
template <
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder,
    typename KernelMask, std::size_t N, typename Callback
>
    requires SpacedKmerMaskType<std::remove_const_t<KernelMask>>
        && BitExtractKernel<typename KernelMask::bit_extract_form>
        && (KernelMask::layout == Encoder::layout) && (N != std::dynamic_extent)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_simd(
    std::string_view seq, std::span<KernelMask, N> kernels, Encoder const& encoder,
    Callback&& callback
) {
    for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_simd<ChunkSize, MaxCompiledPieces>(
        seq, kernels, encoder,
        detail::ascii_chunked_buffer<PackedSequence<Encoder::encoding, Encoder::layout>>(),
        detail::complement_chunk_buffer<Encoder::encoding, Encoder::layout>(),
        std::forward<Callback>(callback)
    );
}

/**
 * @brief Same as the overload for a single kernel above, using thread-local buffers, see the
 * thread-local overloads of for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_scalar().
 */
template <
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder, Layout L,
    typename Kernel, std::size_t MaxSpan, typename Callback
>
    requires BitExtractKernel<Kernel> && (L == Encoder::layout)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_simd(
    std::string_view seq, SpacedKmerMask<L, Kernel, MaxSpan> const& kernel, Encoder const& encoder,
    Callback&& callback
) {
    for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_simd<ChunkSize, MaxCompiledPieces>(
        seq, kernel, encoder,
        detail::ascii_chunked_buffer<PackedSequence<Encoder::encoding, Encoder::layout>>(),
        detail::complement_chunk_buffer<Encoder::encoding, Encoder::layout>(),
        std::forward<Callback>(callback)
    );
}

// -------------------------------------------------------------------------------------------------
//     for_each_spaced_kmer_fw_rc_ascii_checked_chunked_simd()
// -------------------------------------------------------------------------------------------------

/**
 * @brief Extract the spaced k-mers of an ASCII sequence with SIMD bit extraction, each with its
 * reverse complement, and call a callback on them with the valid lanes of each strand, for a set of
 * kernels, using caller-provided temporary storage.
 *
 * As for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_simd(), packing each chunk with its
 * validity, see pack_sequence_checked(), and calling back as
 * for_each_spaced_kmer_fw_rc_packed_checked_bytewise_simd() does, as `callback(pos, mask_idx,
 * fw_spaced_kmers, rc_spaced_kmers, fw_lanes, rc_lanes)`, see
 * SpacedKmerFwRcVectorValidLanesCallback: lane `j` of `fw_lanes` is set if all positions that mask
 * `mask_idx` keeps are valid nucleotides in the span at `pos + j`, and lane `j` of `rc_lanes` if
 * the mirrored positions are.
 */
template <
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder,
    typename KernelMask, std::size_t N, typename Callback
>
    requires SpacedKmerMaskType<std::remove_const_t<KernelMask>>
        && BitExtractKernel<typename KernelMask::bit_extract_form>
        && (KernelMask::layout == Encoder::layout) && (N != std::dynamic_extent)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_fw_rc_ascii_checked_chunked_simd(
    std::string_view seq, std::span<KernelMask, N> kernels, Encoder const& encoder,
    PackedSequenceWithValidity<Encoder::encoding, Encoder::layout>& scratch,
    ComplementScratch<Encoder::encoding, Encoder::layout>& complement_scratch, Callback&& callback
) {
    detail::for_each_spaced_kmer_fw_rc_ascii_chunked_simd<ChunkSize, MaxCompiledPieces>(
        seq, kernels, encoder, scratch, complement_scratch, callback
    );
}

/**
 * @brief Same as above, for a single kernel, with `mask_idx` always 0. The callback can also be
 * called without it, as callback(pos, fw_spaced_kmers, rc_spaced_kmers, fw_lanes, rc_lanes).
 */
template <
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder, Layout L,
    typename Kernel, std::size_t MaxSpan, typename Callback
>
    requires BitExtractKernel<Kernel> && (L == Encoder::layout)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_fw_rc_ascii_checked_chunked_simd(
    std::string_view seq, SpacedKmerMask<L, Kernel, MaxSpan> const& kernel, Encoder const& encoder,
    PackedSequenceWithValidity<Encoder::encoding, Encoder::layout>& scratch,
    ComplementScratch<Encoder::encoding, Encoder::layout>& complement_scratch, Callback&& callback
) {
    // A copy of the kernel of the caller, so that the loop can keep its values in registers: with
    // a reference, it would have to reload them after each store, which might change them.
    std::array<SpacedKmerMask<L, Kernel, MaxSpan>, 1> const kernels{{kernel}};
    detail::for_each_spaced_kmer_fw_rc_ascii_chunked_simd<ChunkSize, MaxCompiledPieces>(
        seq, std::span{kernels}, encoder, scratch, complement_scratch, callback
    );
}

/**
 * @brief Same as the overload for a set of kernels above, using thread-local buffers, see the
 * thread-local overloads of for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_scalar().
 */
template <
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder,
    typename KernelMask, std::size_t N, typename Callback
>
    requires SpacedKmerMaskType<std::remove_const_t<KernelMask>>
        && BitExtractKernel<typename KernelMask::bit_extract_form>
        && (KernelMask::layout == Encoder::layout) && (N != std::dynamic_extent)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_fw_rc_ascii_checked_chunked_simd(
    std::string_view seq, std::span<KernelMask, N> kernels, Encoder const& encoder,
    Callback&& callback
) {
    for_each_spaced_kmer_fw_rc_ascii_checked_chunked_simd<ChunkSize, MaxCompiledPieces>(
        seq, kernels, encoder,
        detail::ascii_chunked_buffer<
            PackedSequenceWithValidity<Encoder::encoding, Encoder::layout>
        >(),
        detail::complement_chunk_buffer<Encoder::encoding, Encoder::layout>(),
        std::forward<Callback>(callback)
    );
}

/**
 * @brief Same as the overload for a single kernel above, using thread-local buffers, see the
 * thread-local overloads of for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_scalar().
 */
template <
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder, Layout L,
    typename Kernel, std::size_t MaxSpan, typename Callback
>
    requires BitExtractKernel<Kernel> && (L == Encoder::layout)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_fw_rc_ascii_checked_chunked_simd(
    std::string_view seq, SpacedKmerMask<L, Kernel, MaxSpan> const& kernel, Encoder const& encoder,
    Callback&& callback
) {
    for_each_spaced_kmer_fw_rc_ascii_checked_chunked_simd<ChunkSize, MaxCompiledPieces>(
        seq, kernel, encoder,
        detail::ascii_chunked_buffer<
            PackedSequenceWithValidity<Encoder::encoding, Encoder::layout>
        >(),
        detail::complement_chunk_buffer<Encoder::encoding, Encoder::layout>(),
        std::forward<Callback>(callback)
    );
}

// -------------------------------------------------------------------------------------------------
//     for_each_spaced_kmer_canonical_ascii_unchecked_chunked_simd()
// -------------------------------------------------------------------------------------------------

/**
 * @brief Extract all canonical spaced k-mers from an ASCII sequence that is known to contain only
 * valid nucleotides with SIMD bit extraction, and call a callback on them, for a set of kernels,
 * using caller-provided temporary storage.
 *
 * As for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_simd(), calling back with the vector of
 * the canonical spaced k-mers instead of the pair of vectors, as
 * for_each_spaced_kmer_canonical_packed_unchecked_bytewise_simd() does, as `callback(pos, mask_idx,
 * spaced_kmers, valid_count)`, see SpacedKmerVectorCallback.
 *
 * @tparam KernelMask Spaced k-mer mask with a bit extraction kernel of a SIMD arch as its form,
 *                  see BitExtractKernel and make_spaced_kmer_kernel(), with the Layout of the
 *                  encoder, and possibly const. The spans of all kernels must be the same, and in
 *                  [1, KernelMask::max_span].
 * @tparam N        Number of kernels, fixed at compile time; see dispatch_static_span() for a
 *                  std::vector of kernels.
 */
template <
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder,
    typename KernelMask, std::size_t N, typename Callback
>
    requires SpacedKmerMaskType<std::remove_const_t<KernelMask>>
        && BitExtractKernel<typename KernelMask::bit_extract_form>
        && (KernelMask::layout == Encoder::layout) && (N != std::dynamic_extent)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_canonical_ascii_unchecked_chunked_simd(
    std::string_view seq, std::span<KernelMask, N> kernels, Encoder const& encoder,
    PackedSequence<Encoder::encoding, Encoder::layout>& scratch,
    ComplementScratch<Encoder::encoding, Encoder::layout>& complement_scratch, Callback&& callback
) {
    using Simd = typename KernelMask::bit_extract_form::simd_arch;
    for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_simd<ChunkSize, MaxCompiledPieces>(
        seq, kernels, encoder, scratch, complement_scratch,
        detail::spaced_kmer_canonical_vector_callback<
            Encoder::encoding, Encoder::layout, Simd, N == 1
        >(callback)
    );
}

/**
 * @brief Same as above, for a single kernel, with `mask_idx` always 0. The callback can also be
 * called without it, as callback(pos, spaced_kmers, valid_count).
 */
template <
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder, Layout L,
    typename Kernel, std::size_t MaxSpan, typename Callback
>
    requires BitExtractKernel<Kernel> && (L == Encoder::layout)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_canonical_ascii_unchecked_chunked_simd(
    std::string_view seq, SpacedKmerMask<L, Kernel, MaxSpan> const& kernel, Encoder const& encoder,
    PackedSequence<Encoder::encoding, Encoder::layout>& scratch,
    ComplementScratch<Encoder::encoding, Encoder::layout>& complement_scratch, Callback&& callback
) {
    // A copy of the kernel of the caller, so that the loop can keep its values in registers: with
    // a reference, it would have to reload them after each store, which might change them.
    std::array<SpacedKmerMask<L, Kernel, MaxSpan>, 1> const kernels{{kernel}};
    for_each_spaced_kmer_canonical_ascii_unchecked_chunked_simd<ChunkSize, MaxCompiledPieces>(
        seq, std::span{kernels}, encoder, scratch, complement_scratch,
        std::forward<Callback>(callback)
    );
}

/**
 * @brief Same as the overload for a set of kernels above, using thread-local buffers, see the
 * thread-local overloads of for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_scalar().
 */
template <
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder,
    typename KernelMask, std::size_t N, typename Callback
>
    requires SpacedKmerMaskType<std::remove_const_t<KernelMask>>
        && BitExtractKernel<typename KernelMask::bit_extract_form>
        && (KernelMask::layout == Encoder::layout) && (N != std::dynamic_extent)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_canonical_ascii_unchecked_chunked_simd(
    std::string_view seq, std::span<KernelMask, N> kernels, Encoder const& encoder,
    Callback&& callback
) {
    for_each_spaced_kmer_canonical_ascii_unchecked_chunked_simd<ChunkSize, MaxCompiledPieces>(
        seq, kernels, encoder,
        detail::ascii_chunked_buffer<PackedSequence<Encoder::encoding, Encoder::layout>>(),
        detail::complement_chunk_buffer<Encoder::encoding, Encoder::layout>(),
        std::forward<Callback>(callback)
    );
}

/**
 * @brief Same as the overload for a single kernel above, using thread-local buffers, see the
 * thread-local overloads of for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_scalar().
 */
template <
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder, Layout L,
    typename Kernel, std::size_t MaxSpan, typename Callback
>
    requires BitExtractKernel<Kernel> && (L == Encoder::layout)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_canonical_ascii_unchecked_chunked_simd(
    std::string_view seq, SpacedKmerMask<L, Kernel, MaxSpan> const& kernel, Encoder const& encoder,
    Callback&& callback
) {
    for_each_spaced_kmer_canonical_ascii_unchecked_chunked_simd<ChunkSize, MaxCompiledPieces>(
        seq, kernel, encoder,
        detail::ascii_chunked_buffer<PackedSequence<Encoder::encoding, Encoder::layout>>(),
        detail::complement_chunk_buffer<Encoder::encoding, Encoder::layout>(),
        std::forward<Callback>(callback)
    );
}

// -------------------------------------------------------------------------------------------------
//     for_each_spaced_kmer_canonical_ascii_checked_chunked_simd()
// -------------------------------------------------------------------------------------------------

/**
 * @brief Extract the canonical spaced k-mers of an ASCII sequence with SIMD bit extraction, and
 * call a callback on them with the lanes whose strands are valid as `Validity` asks, for a set of
 * kernels, using caller-provided temporary storage.
 *
 * As for_each_spaced_kmer_canonical_ascii_unchecked_chunked_simd(), packing each chunk with its
 * validity, see pack_sequence_checked(), with the validity of each strand as for
 * for_each_spaced_kmer_fw_rc_ascii_checked_chunked_simd(), and calling back as
 * for_each_spaced_kmer_canonical_packed_checked_bytewise_simd() does, as `callback(pos, mask_idx,
 * spaced_kmers, valid_lanes)`, see SpacedKmerVectorValidLanesCallback: with
 * CanonicalValidity::kBothStrands, lane `j` is valid if both strands of the spaced k-mer at
 * `pos + j` are, and with CanonicalValidity::kEitherStrand, if at least one is.
 *
 * @tparam Validity  Which lanes are valid, where only one strand is valid, see CanonicalValidity;
 *                   to be given explicitly.
 */
template <
    CanonicalValidity Validity,
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder,
    typename KernelMask, std::size_t N, typename Callback
>
    requires SpacedKmerMaskType<std::remove_const_t<KernelMask>>
        && BitExtractKernel<typename KernelMask::bit_extract_form>
        && (KernelMask::layout == Encoder::layout) && (N != std::dynamic_extent)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_canonical_ascii_checked_chunked_simd(
    std::string_view seq, std::span<KernelMask, N> kernels, Encoder const& encoder,
    PackedSequenceWithValidity<Encoder::encoding, Encoder::layout>& scratch,
    ComplementScratch<Encoder::encoding, Encoder::layout>& complement_scratch, Callback&& callback
) {
    using Simd = typename KernelMask::bit_extract_form::simd_arch;
    for_each_spaced_kmer_fw_rc_ascii_checked_chunked_simd<ChunkSize, MaxCompiledPieces>(
        seq, kernels, encoder, scratch, complement_scratch,
        detail::spaced_kmer_canonical_vector_valid_lanes_callback<
            Encoder::encoding, Encoder::layout, Simd, N == 1, Validity
        >(callback)
    );
}

/**
 * @brief Same as above, for a single kernel, with `mask_idx` always 0. The callback can also be
 * called without it, as callback(pos, spaced_kmers, valid_lanes).
 */
template <
    CanonicalValidity Validity,
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder, Layout L,
    typename Kernel, std::size_t MaxSpan, typename Callback
>
    requires BitExtractKernel<Kernel> && (L == Encoder::layout)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_canonical_ascii_checked_chunked_simd(
    std::string_view seq, SpacedKmerMask<L, Kernel, MaxSpan> const& kernel, Encoder const& encoder,
    PackedSequenceWithValidity<Encoder::encoding, Encoder::layout>& scratch,
    ComplementScratch<Encoder::encoding, Encoder::layout>& complement_scratch, Callback&& callback
) {
    // A copy of the kernel of the caller, so that the loop can keep its values in registers: with
    // a reference, it would have to reload them after each store, which might change them.
    std::array<SpacedKmerMask<L, Kernel, MaxSpan>, 1> const kernels{{kernel}};
    for_each_spaced_kmer_canonical_ascii_checked_chunked_simd<
        Validity, ChunkSize, MaxCompiledPieces
    >(
        seq, std::span{kernels}, encoder, scratch, complement_scratch,
        std::forward<Callback>(callback)
    );
}

/**
 * @brief Same as the overload for a set of kernels above, using thread-local buffers, see the
 * thread-local overloads of for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_scalar().
 */
template <
    CanonicalValidity Validity,
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder,
    typename KernelMask, std::size_t N, typename Callback
>
    requires SpacedKmerMaskType<std::remove_const_t<KernelMask>>
        && BitExtractKernel<typename KernelMask::bit_extract_form>
        && (KernelMask::layout == Encoder::layout) && (N != std::dynamic_extent)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_canonical_ascii_checked_chunked_simd(
    std::string_view seq, std::span<KernelMask, N> kernels, Encoder const& encoder,
    Callback&& callback
) {
    for_each_spaced_kmer_canonical_ascii_checked_chunked_simd<
        Validity, ChunkSize, MaxCompiledPieces
    >(
        seq, kernels, encoder,
        detail::ascii_chunked_buffer<
            PackedSequenceWithValidity<Encoder::encoding, Encoder::layout>
        >(),
        detail::complement_chunk_buffer<Encoder::encoding, Encoder::layout>(),
        std::forward<Callback>(callback)
    );
}

/**
 * @brief Same as the overload for a single kernel above, using thread-local buffers, see the
 * thread-local overloads of for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_scalar().
 */
template <
    CanonicalValidity Validity,
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder, Layout L,
    typename Kernel, std::size_t MaxSpan, typename Callback
>
    requires BitExtractKernel<Kernel> && (L == Encoder::layout)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_canonical_ascii_checked_chunked_simd(
    std::string_view seq, SpacedKmerMask<L, Kernel, MaxSpan> const& kernel, Encoder const& encoder,
    Callback&& callback
) {
    for_each_spaced_kmer_canonical_ascii_checked_chunked_simd<
        Validity, ChunkSize, MaxCompiledPieces
    >(
        seq, kernel, encoder,
        detail::ascii_chunked_buffer<
            PackedSequenceWithValidity<Encoder::encoding, Encoder::layout>
        >(),
        detail::complement_chunk_buffer<Encoder::encoding, Encoder::layout>(),
        std::forward<Callback>(callback)
    );
}

} // namespace fisk
