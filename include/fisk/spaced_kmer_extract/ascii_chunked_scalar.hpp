#pragma once

#include <cstddef>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>

#include "fisk/util/intrinsics.hpp"
#include "fisk/core/kmer_callback.hpp"
#include "fisk/core/kmer_spaced.hpp"
#include "fisk/core/types.hpp"
#include "fisk/kmer_extract/ascii_chunked.hpp"
#include "fisk/sequence_pack/complement.hpp"
#include "fisk/sequence_pack/pack_sequence.hpp"
#include "fisk/spaced_kmer_extract/internal.hpp"
#include "fisk/spaced_kmer_extract/mask.hpp"
#include "fisk/spaced_kmer_extract/packed_bytewise_scalar.hpp"

namespace fisk {

// =================================================================================================
//     Spaced K-mer Extraction from ASCII, Chunked, Scalar
// =================================================================================================

// The spaced counterparts of the chunked extraction of k-mers from ASCII, see
// kmer_extract/ascii_chunked_scalar.hpp: each chunk is packed into the scratch, and its spaced
// k-mers are extracted with the extraction from packed sequences, see packed_bytewise_scalar.hpp.
// The masks and the bit extraction are those of that extraction, and the masks need to have the
// Layout of the encoder. The callback forms are those of
// for_each_spaced_kmer_packed_unchecked_bytewise_scalar(), with `pos` the start position of the
// spaced k-mer's span in the whole sequence.
//
// The scratch is reusable temporary packed storage; its contents after the call are unspecified.
// Overlapping, nested, or concurrent calls must use distinct scratch buffers. The overloads without
// a scratch use a thread-local buffer, which is shared by all chunked functions on the same thread
// that use the same type of scratch, see ascii_chunked_buffer(); their callback hence must not
// call any of them again with the thread-local buffer.
//
// `ChunkSize` is the number of nucleotides processed per chunk, and must be > 0. A multiple of 32,
// such as a power of two, keeps each chunk in whole blocks of the packed loops, see
// run_packed_bytewise_blocks() (kmer_extract/internal.hpp).
// `MaxCompiledPieces` is that of the extraction from packed sequences, for spans above 32, see
// packed_bytewise_scalar.hpp. The spans of the masks can be up to their maximum span.
//
// The functions of both strands, for_each_spaced_kmer_fw_rc_ascii_*, also build the complement
// buffer of each packed chunk, see sequence_pack/complement.hpp, into a `complement_scratch`, and
// extract the spaced k-mers of both strands from the chunk with it, as the functions of both
// strands from packed sequences do, see
// for_each_spaced_kmer_fw_rc_packed_unchecked_bytewise_scalar(). Their overloads without a scratch
// also use the thread-local complement buffer, see complement_chunk_buffer(). The canonical
// functions, for_each_spaced_kmer_canonical_ascii_*, run those, and call back with the canonical
// spaced k-mer of each pair, as the canonical functions from packed sequences do, see
// for_each_spaced_kmer_canonical_packed_unchecked_bytewise_scalar().

// -------------------------------------------------------------------------------------------------
//     Internal Helpers
// -------------------------------------------------------------------------------------------------

namespace detail {

// The shared implementation of the functions below, for a single mask or a span of masks: with a
// PackedSequenceWithValidity as `scratch`, the chunks are packed with their validity, and only
// their valid spaced k-mers are emitted, see for_each_ascii_chunk().
template <
    std::size_t ChunkSize, std::size_t MaxCompiledPieces, WordEncoder Encoder,
    PackedSequenceType PackedSequenceChunk, typename MaskOrMasks, typename BitExtract,
    typename Callback
>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_ascii_chunked_scalar(
    std::string_view seq, std::size_t span_k, MaskOrMasks const& masks, Encoder const& encoder,
    BitExtract& bit_ext, PackedSequenceChunk& scratch, Callback& callback
) {
    for_each_ascii_chunk<ChunkSize>(
        seq, span_k, encoder, scratch, callback,
        [&](auto const& chunk, auto const& chunk_func) FISK_ALWAYS_INLINE_LAMBDA {
            if constexpr (PackedSequenceWithValidityType<PackedSequenceChunk>) {
                for_each_spaced_kmer_packed_checked_bytewise_scalar<MaxCompiledPieces>(
                    chunk, masks, bit_ext, chunk_func
                );
            } else {
                for_each_spaced_kmer_packed_unchecked_bytewise_scalar<MaxCompiledPieces>(
                    chunk, masks, bit_ext, chunk_func
                );
            }
        }
    );
}

// The same for the spaced k-mers of both strands, from each chunk with its complement buffer, built
// into `complement_scratch`, and with validity, with the SpacedKmerRcValidity of each mask, see
// with_spaced_kmer_rc_validity() (mask.hpp), computed here, or given as `precomputed`, as
// for_each_spaced_kmer_fw_rc() (extraction/for_each.hpp) gives it.
template <
    std::size_t ChunkSize, std::size_t MaxCompiledPieces, WordEncoder Encoder,
    PackedSequenceType PackedSequenceChunk, typename MaskOrMasks, typename BitExtract,
    typename Callback, typename... RcValidity
>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_fw_rc_ascii_chunked_scalar(
    std::string_view seq, std::size_t span_k, MaskOrMasks const& masks, Encoder const& encoder,
    BitExtract& bit_ext, PackedSequenceChunk& scratch,
    ComplementScratch<Encoder::encoding, Encoder::layout>& complement_scratch, Callback& callback,
    RcValidity const&... precomputed
) {
    with_spaced_kmer_rc_validity<PackedSequenceWithValidityType<PackedSequenceChunk>>(
        masks, [&](auto const&... rc_validity) FISK_ALWAYS_INLINE_LAMBDA {
            for_each_ascii_chunk<ChunkSize>(
                seq, span_k, encoder, scratch, callback,
                [&](auto const& chunk, auto const& chunk_func) FISK_ALWAYS_INLINE_LAMBDA {
                    for_each_spaced_kmer_packed_bytewise_scalar<
                        MaxCompiledPieces, SpacedKmerMaskType<MaskOrMasks>
                    >(chunk, span_k, masks, bit_ext, chunk_func, rc_validity...);
                },
                complement_scratch
            );
        },
        precomputed...
    );
}

} // namespace detail

// -------------------------------------------------------------------------------------------------
//     for_each_spaced_kmer_ascii_unchecked_chunked_scalar()
// -------------------------------------------------------------------------------------------------

/**
 * @brief Extract all spaced k-mers from an ASCII sequence that is known to contain only valid
 * nucleotides, and call a callback on each, for a single mask, using caller-provided temporary
 * storage.
 *
 * Each chunk is packed into `scratch`, and its spaced k-mers are extracted with
 * for_each_spaced_kmer_packed_unchecked_bytewise_scalar(). As for
 * for_each_kmer_ascii_unchecked_chunked_scalar(), the input should only consist of the characters
 * `ACGT` (upper or lower case); any other character is silently encoded as one of the four
 * nucleotides. See above for the scratch and the chunk size.
 *
 * @param seq       Input sequence.
 * @param mask      Spaced k-mer mask, in the form that `bit_ext` expects, see
 *                  for_each_spaced_kmer_packed_unchecked_bytewise_scalar(). Its span must be in
 *                  [1, Mask::max_span].
 * @param encoder   Word encoder selecting the Encoding and Layout, e.g. WordEncoderButterfly
 *                  or WordEncoderPext (sequence_pack/word_encoder.hpp).
 * @param bit_ext   Bit extraction functor, called as bit_ext(word, piece) with the bit extraction
 *                  mask of each piece of `mask`.
 * @param scratch   Reusable temporary packed storage for this call.
 * @param callback  Callback functor, called as callback(pos, mask_idx, spaced_kmer), or as
 *                  callback(pos, spaced_kmer) or callback(spaced_kmer). See
 *                  invoke_spaced_kmer_callback().
 */
template <
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder, typename Mask,
    typename BitExtract, typename Callback
>
    requires SpacedKmerMaskType<Mask> && (Mask::layout == Encoder::layout)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_ascii_unchecked_chunked_scalar(
    std::string_view seq, Mask const& mask, Encoder const& encoder, BitExtract&& bit_ext,
    PackedSequence<Encoder::encoding, Encoder::layout>& scratch, Callback&& callback
) {
    detail::for_each_spaced_kmer_ascii_chunked_scalar<ChunkSize, MaxCompiledPieces>(
        seq, detail::check_spaced_kmer_span<Mask::max_span>(mask.span_k), mask, encoder, bit_ext,
        scratch, callback
    );
}

/**
 * @brief Same as above, for a set of masks, which all need to have the same span, as a std::span
 * of compile-time size, see the multi-mask overload of
 * for_each_spaced_kmer_packed_unchecked_bytewise_scalar(). The callback must be callable as
 * callback(pos, mask_idx, spaced_kmer).
 */
template <
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder, typename Mask,
    std::size_t N, typename BitExtract, typename Callback
>
    requires SpacedKmerMaskType<std::remove_const_t<Mask>> && (Mask::layout == Encoder::layout)
        && (N != std::dynamic_extent)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_ascii_unchecked_chunked_scalar(
    std::string_view seq, std::span<Mask, N> masks, Encoder const& encoder, BitExtract&& bit_ext,
    PackedSequence<Encoder::encoding, Encoder::layout>& scratch, Callback&& callback
) {
    static_assert(N > 0, "Need at least one mask.");
    detail::for_each_spaced_kmer_ascii_chunked_scalar<ChunkSize, MaxCompiledPieces>(
        seq, detail::common_spaced_kmer_span<Mask::max_span>(masks), masks, encoder, bit_ext,
        scratch, callback
    );
}

/**
 * @brief Same as the single-mask overload above, using a thread-local buffer.
 */
template <
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder, typename Mask,
    typename BitExtract, typename Callback
>
    requires SpacedKmerMaskType<Mask> && (Mask::layout == Encoder::layout)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_ascii_unchecked_chunked_scalar(
    std::string_view seq, Mask const& mask, Encoder const& encoder, BitExtract&& bit_ext,
    Callback&& callback
) {
    for_each_spaced_kmer_ascii_unchecked_chunked_scalar<ChunkSize, MaxCompiledPieces>(
        seq, mask, encoder, std::forward<BitExtract>(bit_ext),
        detail::ascii_chunked_buffer<PackedSequence<Encoder::encoding, Encoder::layout>>(),
        std::forward<Callback>(callback)
    );
}

/**
 * @brief Same as the multi-mask overload above, using a thread-local buffer.
 */
template <
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder, typename Mask,
    std::size_t N, typename BitExtract, typename Callback
>
    requires SpacedKmerMaskType<std::remove_const_t<Mask>> && (Mask::layout == Encoder::layout)
        && (N != std::dynamic_extent)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_ascii_unchecked_chunked_scalar(
    std::string_view seq, std::span<Mask, N> masks, Encoder const& encoder, BitExtract&& bit_ext,
    Callback&& callback
) {
    for_each_spaced_kmer_ascii_unchecked_chunked_scalar<ChunkSize, MaxCompiledPieces>(
        seq, masks, encoder, std::forward<BitExtract>(bit_ext),
        detail::ascii_chunked_buffer<PackedSequence<Encoder::encoding, Encoder::layout>>(),
        std::forward<Callback>(callback)
    );
}

// -------------------------------------------------------------------------------------------------
//     for_each_spaced_kmer_ascii_checked_chunked_scalar()
// -------------------------------------------------------------------------------------------------

/**
 * @brief Extract the valid spaced k-mers from an ASCII sequence, and call a callback on each, for a
 * single mask, using caller-provided temporary storage.
 *
 * As for_each_spaced_kmer_ascii_unchecked_chunked_scalar(), packing each chunk with its validity,
 * see pack_sequence_checked(), and emitting only the spaced k-mers whose kept positions are valid
 * nucleotides, with for_each_spaced_kmer_packed_checked_bytewise_scalar(). Invalid characters at
 * the positions that the mask skips are allowed, as in
 * for_each_spaced_kmer_ascii_checked_rolling_scalar().
 */
template <
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder, typename Mask,
    typename BitExtract, typename Callback
>
    requires SpacedKmerMaskType<Mask> && (Mask::layout == Encoder::layout)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_ascii_checked_chunked_scalar(
    std::string_view seq, Mask const& mask, Encoder const& encoder, BitExtract&& bit_ext,
    PackedSequenceWithValidity<Encoder::encoding, Encoder::layout>& scratch, Callback&& callback
) {
    detail::for_each_spaced_kmer_ascii_chunked_scalar<ChunkSize, MaxCompiledPieces>(
        seq, detail::check_spaced_kmer_span<Mask::max_span>(mask.span_k), mask, encoder, bit_ext,
        scratch, callback
    );
}

/**
 * @brief Same as above, for a set of masks, as for the multi-mask overload of
 * for_each_spaced_kmer_ascii_unchecked_chunked_scalar(). The validity of each spaced k-mer is that
 * of the positions that its own mask keeps.
 */
template <
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder, typename Mask,
    std::size_t N, typename BitExtract, typename Callback
>
    requires SpacedKmerMaskType<std::remove_const_t<Mask>> && (Mask::layout == Encoder::layout)
        && (N != std::dynamic_extent)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_ascii_checked_chunked_scalar(
    std::string_view seq, std::span<Mask, N> masks, Encoder const& encoder, BitExtract&& bit_ext,
    PackedSequenceWithValidity<Encoder::encoding, Encoder::layout>& scratch, Callback&& callback
) {
    static_assert(N > 0, "Need at least one mask.");
    detail::for_each_spaced_kmer_ascii_chunked_scalar<ChunkSize, MaxCompiledPieces>(
        seq, detail::common_spaced_kmer_span<Mask::max_span>(masks), masks, encoder, bit_ext,
        scratch, callback
    );
}

/**
 * @brief Same as the single-mask overload above, using a thread-local buffer.
 */
template <
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder, typename Mask,
    typename BitExtract, typename Callback
>
    requires SpacedKmerMaskType<Mask> && (Mask::layout == Encoder::layout)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_ascii_checked_chunked_scalar(
    std::string_view seq, Mask const& mask, Encoder const& encoder, BitExtract&& bit_ext,
    Callback&& callback
) {
    for_each_spaced_kmer_ascii_checked_chunked_scalar<ChunkSize, MaxCompiledPieces>(
        seq, mask, encoder, std::forward<BitExtract>(bit_ext),
        detail::ascii_chunked_buffer<
            PackedSequenceWithValidity<Encoder::encoding, Encoder::layout>
        >(),
        std::forward<Callback>(callback)
    );
}

/**
 * @brief Same as the multi-mask overload above, using a thread-local buffer.
 */
template <
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder, typename Mask,
    std::size_t N, typename BitExtract, typename Callback
>
    requires SpacedKmerMaskType<std::remove_const_t<Mask>> && (Mask::layout == Encoder::layout)
        && (N != std::dynamic_extent)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_ascii_checked_chunked_scalar(
    std::string_view seq, std::span<Mask, N> masks, Encoder const& encoder, BitExtract&& bit_ext,
    Callback&& callback
) {
    for_each_spaced_kmer_ascii_checked_chunked_scalar<ChunkSize, MaxCompiledPieces>(
        seq, masks, encoder, std::forward<BitExtract>(bit_ext),
        detail::ascii_chunked_buffer<
            PackedSequenceWithValidity<Encoder::encoding, Encoder::layout>
        >(),
        std::forward<Callback>(callback)
    );
}

// -------------------------------------------------------------------------------------------------
//     for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_scalar()
// -------------------------------------------------------------------------------------------------

/**
 * @brief Extract all spaced k-mers from an ASCII sequence that is known to contain only valid
 * nucleotides, each with its reverse complement, and call a callback on each pair, for a single
 * mask, using caller-provided temporary storage.
 *
 * As for_each_spaced_kmer_ascii_unchecked_chunked_scalar(), with the spaced k-mers of both strands:
 * each chunk is packed into `scratch`, and the complement buffer of the packed chunk is built into
 * `complement_scratch`, from which the same mask at the positions of the forward spaced k-mers
 * gives their reverse complements, the rc spaced k-mers, see
 * for_each_spaced_kmer_fw_rc_packed_unchecked_bytewise_scalar(). See above for the scratch and the
 * chunk size.
 *
 * @param seq       Input sequence.
 * @param mask      Spaced k-mer mask, in the form that `bit_ext` expects, see
 *                  for_each_spaced_kmer_packed_unchecked_bytewise_scalar(). Its span must be in
 *                  [1, Mask::max_span].
 * @param encoder   Word encoder selecting the Encoding and Layout, e.g. WordEncoderButterfly
 *                  or WordEncoderPext (sequence_pack/word_encoder.hpp).
 * @param bit_ext   Bit extraction functor, called as bit_ext(word, piece) with the bit extraction
 *                  mask of each piece of `mask`.
 * @param scratch   Reusable temporary packed storage for this call.
 * @param complement_scratch Reusable temporary storage for the complement buffers of this call.
 * @param callback  Callback functor, called as callback(pos, mask_idx, fw_spaced_kmer,
 *                  rc_spaced_kmer), or as callback(pos, fw_spaced_kmer, rc_spaced_kmer) or
 *                  callback(fw_spaced_kmer, rc_spaced_kmer). See SpacedKmerFwRcCallback.
 */
template <
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder, typename Mask,
    typename BitExtract, typename Callback
>
    requires SpacedKmerMaskType<Mask> && (Mask::layout == Encoder::layout)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_scalar(
    std::string_view seq, Mask const& mask, Encoder const& encoder, BitExtract&& bit_ext,
    PackedSequence<Encoder::encoding, Encoder::layout>& scratch,
    ComplementScratch<Encoder::encoding, Encoder::layout>& complement_scratch, Callback&& callback
) {
    detail::for_each_spaced_kmer_fw_rc_ascii_chunked_scalar<ChunkSize, MaxCompiledPieces>(
        seq, detail::check_spaced_kmer_span<Mask::max_span>(mask.span_k), mask, encoder, bit_ext,
        scratch, complement_scratch, callback
    );
}

/**
 * @brief Same as above, for a set of masks, which all need to have the same span, as a std::span
 * of compile-time size, see the multi-mask overload of
 * for_each_spaced_kmer_packed_unchecked_bytewise_scalar(). The callback must be callable as
 * callback(pos, mask_idx, fw_spaced_kmer, rc_spaced_kmer).
 */
template <
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder, typename Mask,
    std::size_t N, typename BitExtract, typename Callback
>
    requires SpacedKmerMaskType<std::remove_const_t<Mask>> && (Mask::layout == Encoder::layout)
        && (N != std::dynamic_extent)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_scalar(
    std::string_view seq, std::span<Mask, N> masks, Encoder const& encoder, BitExtract&& bit_ext,
    PackedSequence<Encoder::encoding, Encoder::layout>& scratch,
    ComplementScratch<Encoder::encoding, Encoder::layout>& complement_scratch, Callback&& callback
) {
    static_assert(N > 0, "Need at least one mask.");
    detail::for_each_spaced_kmer_fw_rc_ascii_chunked_scalar<ChunkSize, MaxCompiledPieces>(
        seq, detail::common_spaced_kmer_span<Mask::max_span>(masks), masks, encoder, bit_ext,
        scratch, complement_scratch, callback
    );
}

/**
 * @brief Same as the single-mask overload above, using thread-local buffers: the scratch, see
 * above, and the complement buffer shared by all functions for the k-mers and spaced k-mers of
 * both strands on the same thread with the same Encoding and Layout, see complement_chunk_buffer().
 */
template <
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder, typename Mask,
    typename BitExtract, typename Callback
>
    requires SpacedKmerMaskType<Mask> && (Mask::layout == Encoder::layout)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_scalar(
    std::string_view seq, Mask const& mask, Encoder const& encoder, BitExtract&& bit_ext,
    Callback&& callback
) {
    for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_scalar<ChunkSize, MaxCompiledPieces>(
        seq, mask, encoder, std::forward<BitExtract>(bit_ext),
        detail::ascii_chunked_buffer<PackedSequence<Encoder::encoding, Encoder::layout>>(),
        detail::complement_chunk_buffer<Encoder::encoding, Encoder::layout>(),
        std::forward<Callback>(callback)
    );
}

/**
 * @brief Same as the multi-mask overload above, using thread-local buffers, see the single-mask
 * overload.
 */
template <
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder, typename Mask,
    std::size_t N, typename BitExtract, typename Callback
>
    requires SpacedKmerMaskType<std::remove_const_t<Mask>> && (Mask::layout == Encoder::layout)
        && (N != std::dynamic_extent)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_scalar(
    std::string_view seq, std::span<Mask, N> masks, Encoder const& encoder, BitExtract&& bit_ext,
    Callback&& callback
) {
    for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_scalar<ChunkSize, MaxCompiledPieces>(
        seq, masks, encoder, std::forward<BitExtract>(bit_ext),
        detail::ascii_chunked_buffer<PackedSequence<Encoder::encoding, Encoder::layout>>(),
        detail::complement_chunk_buffer<Encoder::encoding, Encoder::layout>(),
        std::forward<Callback>(callback)
    );
}

// -------------------------------------------------------------------------------------------------
//     for_each_spaced_kmer_fw_rc_ascii_checked_chunked_scalar()
// -------------------------------------------------------------------------------------------------

/**
 * @brief Extract the spaced k-mers of an ASCII sequence where at least one strand is valid, each
 * with its reverse complement, and call a callback on each pair with the strands that are valid,
 * for a single mask, using caller-provided temporary storage.
 *
 * As for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_scalar(), packing each chunk with its
 * validity, see pack_sequence_checked(), and emitting the pairs with the validity of each strand,
 * as for_each_spaced_kmer_fw_rc_packed_checked_bytewise_scalar() does: the forward spaced k-mer is
 * valid if the positions that the mask keeps are valid nucleotides, and the rc spaced k-mer if the
 * mirrored positions are. The callback is called as callback(pos, mask_idx, fw_spaced_kmer,
 * rc_spaced_kmer, strand_validity), or as callback(pos, fw_spaced_kmer, rc_spaced_kmer,
 * strand_validity) or callback(fw_spaced_kmer, rc_spaced_kmer, strand_validity), see
 * SpacedKmerFwRcStrandValidityCallback.
 */
template <
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder, typename Mask,
    typename BitExtract, typename Callback
>
    requires SpacedKmerMaskType<Mask> && (Mask::layout == Encoder::layout)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_fw_rc_ascii_checked_chunked_scalar(
    std::string_view seq, Mask const& mask, Encoder const& encoder, BitExtract&& bit_ext,
    PackedSequenceWithValidity<Encoder::encoding, Encoder::layout>& scratch,
    ComplementScratch<Encoder::encoding, Encoder::layout>& complement_scratch, Callback&& callback
) {
    detail::for_each_spaced_kmer_fw_rc_ascii_chunked_scalar<ChunkSize, MaxCompiledPieces>(
        seq, detail::check_spaced_kmer_span<Mask::max_span>(mask.span_k), mask, encoder, bit_ext,
        scratch, complement_scratch, callback
    );
}

/**
 * @brief Same as above, for a set of masks, as for the multi-mask overload of
 * for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_scalar(). The validity of each spaced k-mer is
 * that of the positions that its own mask keeps, and the callback must be callable as
 * callback(pos, mask_idx, fw_spaced_kmer, rc_spaced_kmer, strand_validity).
 */
template <
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder, typename Mask,
    std::size_t N, typename BitExtract, typename Callback
>
    requires SpacedKmerMaskType<std::remove_const_t<Mask>> && (Mask::layout == Encoder::layout)
        && (N != std::dynamic_extent)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_fw_rc_ascii_checked_chunked_scalar(
    std::string_view seq, std::span<Mask, N> masks, Encoder const& encoder, BitExtract&& bit_ext,
    PackedSequenceWithValidity<Encoder::encoding, Encoder::layout>& scratch,
    ComplementScratch<Encoder::encoding, Encoder::layout>& complement_scratch, Callback&& callback
) {
    static_assert(N > 0, "Need at least one mask.");
    detail::for_each_spaced_kmer_fw_rc_ascii_chunked_scalar<ChunkSize, MaxCompiledPieces>(
        seq, detail::common_spaced_kmer_span<Mask::max_span>(masks), masks, encoder, bit_ext,
        scratch, complement_scratch, callback
    );
}

/**
 * @brief Same as the single-mask overload above, using thread-local buffers, see the thread-local
 * overloads of for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_scalar().
 */
template <
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder, typename Mask,
    typename BitExtract, typename Callback
>
    requires SpacedKmerMaskType<Mask> && (Mask::layout == Encoder::layout)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_fw_rc_ascii_checked_chunked_scalar(
    std::string_view seq, Mask const& mask, Encoder const& encoder, BitExtract&& bit_ext,
    Callback&& callback
) {
    for_each_spaced_kmer_fw_rc_ascii_checked_chunked_scalar<ChunkSize, MaxCompiledPieces>(
        seq, mask, encoder, std::forward<BitExtract>(bit_ext),
        detail::ascii_chunked_buffer<
            PackedSequenceWithValidity<Encoder::encoding, Encoder::layout>
        >(),
        detail::complement_chunk_buffer<Encoder::encoding, Encoder::layout>(),
        std::forward<Callback>(callback)
    );
}

/**
 * @brief Same as the multi-mask overload above, using thread-local buffers, see the thread-local
 * overloads of for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_scalar().
 */
template <
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder, typename Mask,
    std::size_t N, typename BitExtract, typename Callback
>
    requires SpacedKmerMaskType<std::remove_const_t<Mask>> && (Mask::layout == Encoder::layout)
        && (N != std::dynamic_extent)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_fw_rc_ascii_checked_chunked_scalar(
    std::string_view seq, std::span<Mask, N> masks, Encoder const& encoder, BitExtract&& bit_ext,
    Callback&& callback
) {
    for_each_spaced_kmer_fw_rc_ascii_checked_chunked_scalar<ChunkSize, MaxCompiledPieces>(
        seq, masks, encoder, std::forward<BitExtract>(bit_ext),
        detail::ascii_chunked_buffer<
            PackedSequenceWithValidity<Encoder::encoding, Encoder::layout>
        >(),
        detail::complement_chunk_buffer<Encoder::encoding, Encoder::layout>(),
        std::forward<Callback>(callback)
    );
}

// -------------------------------------------------------------------------------------------------
//     for_each_spaced_kmer_canonical_ascii_unchecked_chunked_scalar()
// -------------------------------------------------------------------------------------------------

/**
 * @brief Extract all canonical spaced k-mers from an ASCII sequence that is known to contain only
 * valid nucleotides, and call a callback on each, for a single mask, using caller-provided
 * temporary storage.
 *
 * As for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_scalar(), calling back with the canonical
 * spaced k-mer of each pair, the smaller of the forward spaced k-mer and the rc spaced k-mer as
 * unsigned 64-bit values, instead of the pair, see
 * for_each_spaced_kmer_canonical_packed_unchecked_bytewise_scalar(). See above for the scratch and
 * the chunk size.
 *
 * @param seq       Input sequence.
 * @param mask      Spaced k-mer mask, in the form that `bit_ext` expects, see
 *                  for_each_spaced_kmer_packed_unchecked_bytewise_scalar(). Its span must be in
 *                  [1, Mask::max_span].
 * @param encoder   Word encoder selecting the Encoding and Layout, e.g. WordEncoderButterfly
 *                  or WordEncoderPext (sequence_pack/word_encoder.hpp).
 * @param bit_ext   Bit extraction functor, called as bit_ext(word, piece) with the bit extraction
 *                  mask of each piece of `mask`.
 * @param scratch   Reusable temporary packed storage for this call.
 * @param complement_scratch Reusable temporary storage for the complement buffers of this call.
 * @param callback  Callback functor, called as callback(pos, mask_idx, spaced_kmer), or as
 *                  callback(pos, spaced_kmer) or callback(spaced_kmer). See SpacedKmerCallback.
 */
template <
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder, typename Mask,
    typename BitExtract, typename Callback
>
    requires SpacedKmerMaskType<Mask> && (Mask::layout == Encoder::layout)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_canonical_ascii_unchecked_chunked_scalar(
    std::string_view seq, Mask const& mask, Encoder const& encoder, BitExtract&& bit_ext,
    PackedSequence<Encoder::encoding, Encoder::layout>& scratch,
    ComplementScratch<Encoder::encoding, Encoder::layout>& complement_scratch, Callback&& callback
) {
    for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_scalar<ChunkSize, MaxCompiledPieces>(
        seq, mask, encoder, std::forward<BitExtract>(bit_ext), scratch, complement_scratch,
        detail::spaced_kmer_canonical_callback<Encoder::encoding, Encoder::layout, true>(callback)
    );
}

/**
 * @brief Same as above, for a set of masks, which all need to have the same span, as a std::span
 * of compile-time size, see the multi-mask overload of
 * for_each_spaced_kmer_packed_unchecked_bytewise_scalar(). The callback must be callable as
 * callback(pos, mask_idx, spaced_kmer).
 */
template <
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder, typename Mask,
    std::size_t N, typename BitExtract, typename Callback
>
    requires SpacedKmerMaskType<std::remove_const_t<Mask>> && (Mask::layout == Encoder::layout)
        && (N != std::dynamic_extent)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_canonical_ascii_unchecked_chunked_scalar(
    std::string_view seq, std::span<Mask, N> masks, Encoder const& encoder, BitExtract&& bit_ext,
    PackedSequence<Encoder::encoding, Encoder::layout>& scratch,
    ComplementScratch<Encoder::encoding, Encoder::layout>& complement_scratch, Callback&& callback
) {
    for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_scalar<ChunkSize, MaxCompiledPieces>(
        seq, masks, encoder, std::forward<BitExtract>(bit_ext), scratch, complement_scratch,
        detail::spaced_kmer_canonical_callback<Encoder::encoding, Encoder::layout, false>(callback)
    );
}

/**
 * @brief Same as the single-mask overload above, using thread-local buffers, see the thread-local
 * overloads of for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_scalar().
 */
template <
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder, typename Mask,
    typename BitExtract, typename Callback
>
    requires SpacedKmerMaskType<Mask> && (Mask::layout == Encoder::layout)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_canonical_ascii_unchecked_chunked_scalar(
    std::string_view seq, Mask const& mask, Encoder const& encoder, BitExtract&& bit_ext,
    Callback&& callback
) {
    for_each_spaced_kmer_canonical_ascii_unchecked_chunked_scalar<ChunkSize, MaxCompiledPieces>(
        seq, mask, encoder, std::forward<BitExtract>(bit_ext),
        detail::ascii_chunked_buffer<PackedSequence<Encoder::encoding, Encoder::layout>>(),
        detail::complement_chunk_buffer<Encoder::encoding, Encoder::layout>(),
        std::forward<Callback>(callback)
    );
}

/**
 * @brief Same as the multi-mask overload above, using thread-local buffers, see the thread-local
 * overloads of for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_scalar().
 */
template <
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder, typename Mask,
    std::size_t N, typename BitExtract, typename Callback
>
    requires SpacedKmerMaskType<std::remove_const_t<Mask>> && (Mask::layout == Encoder::layout)
        && (N != std::dynamic_extent)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_canonical_ascii_unchecked_chunked_scalar(
    std::string_view seq, std::span<Mask, N> masks, Encoder const& encoder, BitExtract&& bit_ext,
    Callback&& callback
) {
    for_each_spaced_kmer_canonical_ascii_unchecked_chunked_scalar<ChunkSize, MaxCompiledPieces>(
        seq, masks, encoder, std::forward<BitExtract>(bit_ext),
        detail::ascii_chunked_buffer<PackedSequence<Encoder::encoding, Encoder::layout>>(),
        detail::complement_chunk_buffer<Encoder::encoding, Encoder::layout>(),
        std::forward<Callback>(callback)
    );
}

// -------------------------------------------------------------------------------------------------
//     for_each_spaced_kmer_canonical_ascii_checked_chunked_scalar()
// -------------------------------------------------------------------------------------------------

/**
 * @brief Extract the canonical spaced k-mers of an ASCII sequence where the strands are valid as
 * `Validity` asks, and call a callback on each, for a single mask, using caller-provided temporary
 * storage.
 *
 * As for_each_spaced_kmer_canonical_ascii_unchecked_chunked_scalar(), packing each chunk with its
 * validity, see pack_sequence_checked(), with the validity of each strand as for
 * for_each_spaced_kmer_fw_rc_ascii_checked_chunked_scalar(): the forward spaced k-mer is valid if
 * the positions that the mask keeps are valid nucleotides, and the rc spaced k-mer if the mirrored
 * positions are. With CanonicalValidity::kBothStrands, the callback is called where both strands
 * are valid, with the smaller of the two; with CanonicalValidity::kEitherStrand, where at least
 * one is, with the smaller of the valid ones, see
 * for_each_spaced_kmer_canonical_packed_checked_bytewise_scalar(). The callback forms are those of
 * the unchecked function.
 *
 * @tparam Validity  Which positions to call back for, where only one strand is valid, see
 *                   CanonicalValidity; to be given explicitly.
 */
template <
    CanonicalValidity Validity,
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder, typename Mask,
    typename BitExtract, typename Callback
>
    requires SpacedKmerMaskType<Mask> && (Mask::layout == Encoder::layout)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_canonical_ascii_checked_chunked_scalar(
    std::string_view seq, Mask const& mask, Encoder const& encoder, BitExtract&& bit_ext,
    PackedSequenceWithValidity<Encoder::encoding, Encoder::layout>& scratch,
    ComplementScratch<Encoder::encoding, Encoder::layout>& complement_scratch, Callback&& callback
) {
    for_each_spaced_kmer_fw_rc_ascii_checked_chunked_scalar<ChunkSize, MaxCompiledPieces>(
        seq, mask, encoder, std::forward<BitExtract>(bit_ext), scratch, complement_scratch,
        detail::spaced_kmer_canonical_strand_validity_callback<
            Encoder::encoding, Encoder::layout, true, Validity
        >(callback)
    );
}

/**
 * @brief Same as above, for a set of masks, as for the multi-mask overload of
 * for_each_spaced_kmer_canonical_ascii_unchecked_chunked_scalar(). The validity of each spaced
 * k-mer is that of the positions that its own mask keeps, and the callback must be callable as
 * callback(pos, mask_idx, spaced_kmer).
 */
template <
    CanonicalValidity Validity,
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder, typename Mask,
    std::size_t N, typename BitExtract, typename Callback
>
    requires SpacedKmerMaskType<std::remove_const_t<Mask>> && (Mask::layout == Encoder::layout)
        && (N != std::dynamic_extent)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_canonical_ascii_checked_chunked_scalar(
    std::string_view seq, std::span<Mask, N> masks, Encoder const& encoder, BitExtract&& bit_ext,
    PackedSequenceWithValidity<Encoder::encoding, Encoder::layout>& scratch,
    ComplementScratch<Encoder::encoding, Encoder::layout>& complement_scratch, Callback&& callback
) {
    for_each_spaced_kmer_fw_rc_ascii_checked_chunked_scalar<ChunkSize, MaxCompiledPieces>(
        seq, masks, encoder, std::forward<BitExtract>(bit_ext), scratch, complement_scratch,
        detail::spaced_kmer_canonical_strand_validity_callback<
            Encoder::encoding, Encoder::layout, false, Validity
        >(callback)
    );
}

/**
 * @brief Same as the single-mask overload above, using thread-local buffers, see the thread-local
 * overloads of for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_scalar().
 */
template <
    CanonicalValidity Validity,
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder, typename Mask,
    typename BitExtract, typename Callback
>
    requires SpacedKmerMaskType<Mask> && (Mask::layout == Encoder::layout)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_canonical_ascii_checked_chunked_scalar(
    std::string_view seq, Mask const& mask, Encoder const& encoder, BitExtract&& bit_ext,
    Callback&& callback
) {
    for_each_spaced_kmer_canonical_ascii_checked_chunked_scalar<
        Validity, ChunkSize, MaxCompiledPieces
    >(
        seq, mask, encoder, std::forward<BitExtract>(bit_ext),
        detail::ascii_chunked_buffer<
            PackedSequenceWithValidity<Encoder::encoding, Encoder::layout>
        >(),
        detail::complement_chunk_buffer<Encoder::encoding, Encoder::layout>(),
        std::forward<Callback>(callback)
    );
}

/**
 * @brief Same as the multi-mask overload above, using thread-local buffers, see the thread-local
 * overloads of for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_scalar().
 */
template <
    CanonicalValidity Validity,
    std::size_t ChunkSize = kDefaultAsciiChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces, WordEncoder Encoder, typename Mask,
    std::size_t N, typename BitExtract, typename Callback
>
    requires SpacedKmerMaskType<std::remove_const_t<Mask>> && (Mask::layout == Encoder::layout)
        && (N != std::dynamic_extent)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_canonical_ascii_checked_chunked_scalar(
    std::string_view seq, std::span<Mask, N> masks, Encoder const& encoder, BitExtract&& bit_ext,
    Callback&& callback
) {
    for_each_spaced_kmer_canonical_ascii_checked_chunked_scalar<
        Validity, ChunkSize, MaxCompiledPieces
    >(
        seq, masks, encoder, std::forward<BitExtract>(bit_ext),
        detail::ascii_chunked_buffer<
            PackedSequenceWithValidity<Encoder::encoding, Encoder::layout>
        >(),
        detail::complement_chunk_buffer<Encoder::encoding, Encoder::layout>(),
        std::forward<Callback>(callback)
    );
}

} // namespace fisk
