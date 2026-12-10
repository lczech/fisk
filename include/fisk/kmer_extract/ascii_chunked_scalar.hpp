#pragma once

#include <cstddef>
#include <string_view>
#include <utility>

#include "fisk/util/intrinsics.hpp"
#include "fisk/core/kmer.hpp"
#include "fisk/core/kmer_callback.hpp"
#include "fisk/core/types.hpp"
#include "fisk/kmer_extract/ascii_chunked.hpp"
#include "fisk/kmer_extract/internal.hpp"
#include "fisk/kmer_extract/packed_bytewise_scalar.hpp"
#include "fisk/sequence_pack/pack_sequence.hpp"

namespace fisk {

// =================================================================================================
//     K-mer Extraction from ASCII, Chunked, Scalar
// =================================================================================================

// -------------------------------------------------------------------------------------------------
//     Internal Helpers
// -------------------------------------------------------------------------------------------------

namespace detail {

// The shared implementation of the unchecked and checked functions below: with a
// PackedSequenceWithValidity as `scratch`, the chunks are packed with their validity, and the
// packed loops emit their valid k-mers only, see for_each_ascii_chunk(). With a `complement`
// buffer, they emit the k-mers of both strands.
template <
    std::size_t ChunkSize, WordEncoder Encoder, PackedSequenceType PackedSequenceChunk,
    typename Func, typename... Complement
>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_kmer_ascii_chunked_scalar(
    std::string_view seq, std::size_t k, Encoder const& encoder, PackedSequenceChunk& scratch,
    Func& func, Complement&... complement
) {
    if (k == 0 || k > 32) {
        throw_invalid_kmer_k(32);
    }

    // The dispatch on k is outside of the chunk loop, so that each k gets a chunk loop of its own,
    // compiled for that k, instead of one chunk loop that dispatches on k for each chunk.
    #define FISK_KMER_ASCII_CHUNKED_SCALAR_CASE_(K_) \
        case K_: \
            for_each_ascii_chunk<ChunkSize>( \
                seq, K_, encoder, scratch, func, \
                [](auto const& chunk, auto const& chunk_func) FISK_ALWAYS_INLINE_LAMBDA { \
                    if constexpr (K_ <= 29) { \
                        for_each_kmer_packed_bytewise_scalar_narrow_width<K_>(chunk, chunk_func); \
                    } else { \
                        for_each_kmer_packed_bytewise_scalar_full_width<K_>(chunk, chunk_func); \
                    } \
                }, \
                complement... \
            ); \
            break;

    switch (k) {
        FISK_KMER_ASCII_CHUNKED_SCALAR_CASE_(1)
        FISK_KMER_ASCII_CHUNKED_SCALAR_CASE_(2)
        FISK_KMER_ASCII_CHUNKED_SCALAR_CASE_(3)
        FISK_KMER_ASCII_CHUNKED_SCALAR_CASE_(4)
        FISK_KMER_ASCII_CHUNKED_SCALAR_CASE_(5)
        FISK_KMER_ASCII_CHUNKED_SCALAR_CASE_(6)
        FISK_KMER_ASCII_CHUNKED_SCALAR_CASE_(7)
        FISK_KMER_ASCII_CHUNKED_SCALAR_CASE_(8)
        FISK_KMER_ASCII_CHUNKED_SCALAR_CASE_(9)
        FISK_KMER_ASCII_CHUNKED_SCALAR_CASE_(10)
        FISK_KMER_ASCII_CHUNKED_SCALAR_CASE_(11)
        FISK_KMER_ASCII_CHUNKED_SCALAR_CASE_(12)
        FISK_KMER_ASCII_CHUNKED_SCALAR_CASE_(13)
        FISK_KMER_ASCII_CHUNKED_SCALAR_CASE_(14)
        FISK_KMER_ASCII_CHUNKED_SCALAR_CASE_(15)
        FISK_KMER_ASCII_CHUNKED_SCALAR_CASE_(16)
        FISK_KMER_ASCII_CHUNKED_SCALAR_CASE_(17)
        FISK_KMER_ASCII_CHUNKED_SCALAR_CASE_(18)
        FISK_KMER_ASCII_CHUNKED_SCALAR_CASE_(19)
        FISK_KMER_ASCII_CHUNKED_SCALAR_CASE_(20)
        FISK_KMER_ASCII_CHUNKED_SCALAR_CASE_(21)
        FISK_KMER_ASCII_CHUNKED_SCALAR_CASE_(22)
        FISK_KMER_ASCII_CHUNKED_SCALAR_CASE_(23)
        FISK_KMER_ASCII_CHUNKED_SCALAR_CASE_(24)
        FISK_KMER_ASCII_CHUNKED_SCALAR_CASE_(25)
        FISK_KMER_ASCII_CHUNKED_SCALAR_CASE_(26)
        FISK_KMER_ASCII_CHUNKED_SCALAR_CASE_(27)
        FISK_KMER_ASCII_CHUNKED_SCALAR_CASE_(28)
        FISK_KMER_ASCII_CHUNKED_SCALAR_CASE_(29)
        FISK_KMER_ASCII_CHUNKED_SCALAR_CASE_(30)
        FISK_KMER_ASCII_CHUNKED_SCALAR_CASE_(31)
        FISK_KMER_ASCII_CHUNKED_SCALAR_CASE_(32)
    }

    #undef FISK_KMER_ASCII_CHUNKED_SCALAR_CASE_
}

} // namespace detail

// -------------------------------------------------------------------------------------------------
//     for_each_kmer_ascii_unchecked_chunked_scalar()
// -------------------------------------------------------------------------------------------------

/**
 * @brief Extract all k-mers for k in [1, 32] from an ASCII sequence that is known to contain only
 * valid nucleotides, and call a callback on each, using caller-provided temporary storage.
 *
 * Faster than the checked extraction from text, such as
 * for_each_kmer_ascii_checked_rolling_scalar(), as it does no validity checking, and encodes the
 * input a whole word at a time. The sequence is processed in chunks of `ChunkSize` nucleotides, so
 * that memory use stays small and constant regardless of sequence length. Each chunk is packed into
 * `scratch`, and its k-mers are extracted with for_each_kmer_packed_unchecked_bytewise_scalar().
 *
 * The input should only consist of the characters `ACGT` (upper or lower case). Any other character
 * is silently encoded as one of the four nucleotides, changing every k-mer that overlaps it. If
 * this is acceptable (for instance for quick homology checks), this function is faster than the
 * checked alternatives.
 *
 * The callback receives a `Kmer<Encoder::encoding, Encoder::layout>`, in sequence order. It may be
 * called either as `func(pos, kmer)` or as `func(kmer)`, where `pos` is the start position of the
 * k-mer in `seq`; see invoke_kmer_callback(). `scratch` is reusable temporary packed storage; its
 * contents after the call are unspecified. Overlapping, nested, or concurrent calls must use
 * distinct scratch buffers.
 *
 * @tparam ChunkSize Number of nucleotides processed per chunk; must be > 0. A multiple of 32, such
 *                   as a power of two, keeps each chunk in whole blocks of the packed loops, see
 *                   run_packed_bytewise_blocks().
 *
 * @param seq        Input sequence.
 * @param k          K-mer size, in [1, 32].
 * @param encoder    Word encoder selecting the Encoding and Layout, e.g. WordEncoderButterfly
 *                   or WordEncoderPext (sequence_pack/word_encoder.hpp).
 * @param scratch    Reusable temporary packed storage for this call.
 * @param func       Callback function to be called for each k-mer.
 */
template <std::size_t ChunkSize = kDefaultAsciiChunkSize, WordEncoder Encoder, typename Func>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_kmer_ascii_unchecked_chunked_scalar(
    std::string_view seq, std::size_t k, Encoder const& encoder,
    PackedSequence<Encoder::encoding, Encoder::layout>& scratch,
    Func&& func
) {
    // `func` is called from every chunk, so it is passed on as an lvalue, never forwarded.
    detail::for_each_kmer_ascii_chunked_scalar<ChunkSize>(seq, k, encoder, scratch, func);
}

/**
 * @brief Same as above, using a thread-local buffer.
 *
 * The buffer is shared by all chunked functions on the same thread that use the same type of
 * scratch, see ascii_chunked_buffer(). The callback hence must not call any of them again with
 * the thread-local buffer. Use the overload taking `scratch` for nested calls.
 */
template <std::size_t ChunkSize = kDefaultAsciiChunkSize, WordEncoder Encoder, typename Func>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_kmer_ascii_unchecked_chunked_scalar(
    std::string_view seq, std::size_t k, Encoder const& encoder, Func&& func
) {
    for_each_kmer_ascii_unchecked_chunked_scalar<ChunkSize>(
        seq, k, encoder,
        detail::ascii_chunked_buffer<PackedSequence<Encoder::encoding, Encoder::layout>>(),
        std::forward<Func>(func)
    );
}

// -------------------------------------------------------------------------------------------------
//     for_each_kmer_ascii_checked_chunked_scalar()
// -------------------------------------------------------------------------------------------------

/**
 * @brief Extract the valid k-mers for k in [1, 32] from an ASCII sequence, and call a callback on
 * each, using caller-provided temporary storage.
 *
 * As for_each_kmer_ascii_unchecked_chunked_scalar(), packing each chunk with its validity, see
 * pack_sequence_checked(), and emitting only the k-mers that consist of valid nucleotides, with
 * for_each_kmer_packed_checked_bytewise_scalar(). The valid nucleotides are `ACGT`, in upper or
 * lower case, as the word encoders tell them apart; every k-mer that overlaps another character is
 * skipped, also across the ends of the chunks.
 *
 * The callback and `scratch` are as for for_each_kmer_ascii_unchecked_chunked_scalar(), with a
 * PackedSequenceWithValidity as `scratch`.
 */
template <std::size_t ChunkSize = kDefaultAsciiChunkSize, WordEncoder Encoder, typename Func>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_kmer_ascii_checked_chunked_scalar(
    std::string_view seq, std::size_t k, Encoder const& encoder,
    PackedSequenceWithValidity<Encoder::encoding, Encoder::layout>& scratch,
    Func&& func
) {
    // `func` is called from every chunk, so it is passed on as an lvalue, never forwarded.
    detail::for_each_kmer_ascii_chunked_scalar<ChunkSize>(seq, k, encoder, scratch, func);
}

/**
 * @brief Same as above, using a thread-local buffer, see the thread-local overload of
 * for_each_kmer_ascii_unchecked_chunked_scalar().
 */
template <std::size_t ChunkSize = kDefaultAsciiChunkSize, WordEncoder Encoder, typename Func>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_kmer_ascii_checked_chunked_scalar(
    std::string_view seq, std::size_t k, Encoder const& encoder, Func&& func
) {
    for_each_kmer_ascii_checked_chunked_scalar<ChunkSize>(
        seq, k, encoder,
        detail::ascii_chunked_buffer<
            PackedSequenceWithValidity<Encoder::encoding, Encoder::layout>
        >(),
        std::forward<Func>(func)
    );
}

// -------------------------------------------------------------------------------------------------
//     for_each_kmer_fw_rc_ascii_unchecked_chunked_scalar()
// -------------------------------------------------------------------------------------------------

/**
 * @brief Extract all k-mers for k in [1, 32] from an ASCII sequence that is known to contain only
 * valid nucleotides, each with its reverse complement, and call a callback on each pair, using
 * caller-provided temporary storage.
 *
 * As for_each_kmer_ascii_unchecked_chunked_scalar(), with the k-mers of both strands: each chunk is
 * packed into `scratch`, and the complement buffer of the packed chunk is built into
 * `complement_scratch`, see sequence_pack/complement.hpp, whose k-mers at the positions of the
 * forward ones are their reverse complements.
 *
 * The callback receives two `Kmer<Encoder::encoding, Encoder::layout>`, the forward k-mer and its
 * reverse complement, in the order of the forward k-mers. It may be called either as
 * `func(pos, fw_kmer, rc_kmer)` or as `func(fw_kmer, rc_kmer)`, where `pos` is the start position
 * of the forward k-mer in `seq`; see KmerFwRcCallback. `scratch` and `complement_scratch` are
 * reusable temporary storage; their contents after the call are unspecified. Overlapping, nested,
 * or concurrent calls must use distinct scratch buffers.
 *
 * @tparam ChunkSize         Number of nucleotides processed per chunk; must be > 0. A multiple of
 *                           32, such as a power of two, keeps each chunk in whole blocks of the
 *                           packed loops, see run_packed_bytewise_blocks().
 *
 * @param seq                Input sequence.
 * @param k                  K-mer size, in [1, 32].
 * @param encoder            Word encoder selecting the Encoding and Layout, e.g.
 *                           WordEncoderButterfly or WordEncoderPext
 *                           (sequence_pack/word_encoder.hpp).
 * @param scratch            Reusable temporary packed storage for this call.
 * @param complement_scratch Reusable temporary storage for the complement buffers of this call.
 * @param func               Callback function to be called for each k-mer and its reverse
 *                           complement.
 */
template <std::size_t ChunkSize = kDefaultAsciiChunkSize, WordEncoder Encoder, typename Func>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_kmer_fw_rc_ascii_unchecked_chunked_scalar(
    std::string_view seq, std::size_t k, Encoder const& encoder,
    PackedSequence<Encoder::encoding, Encoder::layout>& scratch,
    ComplementScratch<Encoder::encoding, Encoder::layout>& complement_scratch,
    Func&& func
) {
    // `func` is called from every chunk, so it is passed on as an lvalue, never forwarded.
    detail::for_each_kmer_ascii_chunked_scalar<ChunkSize>(
        seq, k, encoder, scratch, func, complement_scratch
    );
}

/**
 * @brief Same as above, using thread-local buffers.
 *
 * The chunks are packed into the buffer shared by all chunked functions on the same thread that
 * use the same type of scratch, see ascii_chunked_buffer(), and the complement buffers are built
 * into the one shared by all functions for the k-mers of both strands on the same thread with the
 * same Encoding and Layout, see complement_chunk_buffer(). The callback hence must not call any of
 * them again with the thread-local buffers. Use the overload taking `scratch` and
 * `complement_scratch` for nested calls.
 */
template <std::size_t ChunkSize = kDefaultAsciiChunkSize, WordEncoder Encoder, typename Func>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_kmer_fw_rc_ascii_unchecked_chunked_scalar(
    std::string_view seq, std::size_t k, Encoder const& encoder, Func&& func
) {
    for_each_kmer_fw_rc_ascii_unchecked_chunked_scalar<ChunkSize>(
        seq, k, encoder,
        detail::ascii_chunked_buffer<PackedSequence<Encoder::encoding, Encoder::layout>>(),
        detail::complement_chunk_buffer<Encoder::encoding, Encoder::layout>(),
        std::forward<Func>(func)
    );
}

// -------------------------------------------------------------------------------------------------
//     for_each_kmer_fw_rc_ascii_checked_chunked_scalar()
// -------------------------------------------------------------------------------------------------

/**
 * @brief Extract the valid k-mers for k in [1, 32] from an ASCII sequence, each with its reverse
 * complement, and call a callback on each pair, using caller-provided temporary storage.
 *
 * As for_each_kmer_fw_rc_ascii_unchecked_chunked_scalar(), packing each chunk with its validity,
 * and emitting only the k-mers that consist of valid nucleotides, as
 * for_each_kmer_ascii_checked_chunked_scalar() does. A k-mer and its reverse complement cover the
 * same nucleotides, so that both are valid or neither.
 *
 * The callback, `scratch`, and `complement_scratch` are as for
 * for_each_kmer_fw_rc_ascii_unchecked_chunked_scalar(), with a PackedSequenceWithValidity as
 * `scratch`.
 */
template <std::size_t ChunkSize = kDefaultAsciiChunkSize, WordEncoder Encoder, typename Func>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_kmer_fw_rc_ascii_checked_chunked_scalar(
    std::string_view seq, std::size_t k, Encoder const& encoder,
    PackedSequenceWithValidity<Encoder::encoding, Encoder::layout>& scratch,
    ComplementScratch<Encoder::encoding, Encoder::layout>& complement_scratch,
    Func&& func
) {
    // `func` is called from every chunk, so it is passed on as an lvalue, never forwarded.
    detail::for_each_kmer_ascii_chunked_scalar<ChunkSize>(
        seq, k, encoder, scratch, func, complement_scratch
    );
}

/**
 * @brief Same as above, using thread-local buffers, see the thread-local overload of
 * for_each_kmer_fw_rc_ascii_unchecked_chunked_scalar().
 */
template <std::size_t ChunkSize = kDefaultAsciiChunkSize, WordEncoder Encoder, typename Func>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_kmer_fw_rc_ascii_checked_chunked_scalar(
    std::string_view seq, std::size_t k, Encoder const& encoder, Func&& func
) {
    for_each_kmer_fw_rc_ascii_checked_chunked_scalar<ChunkSize>(
        seq, k, encoder,
        detail::ascii_chunked_buffer<
            PackedSequenceWithValidity<Encoder::encoding, Encoder::layout>
        >(),
        detail::complement_chunk_buffer<Encoder::encoding, Encoder::layout>(),
        std::forward<Func>(func)
    );
}

// -------------------------------------------------------------------------------------------------
//     for_each_kmer_canonical_ascii_unchecked_chunked_scalar()
// -------------------------------------------------------------------------------------------------

/**
 * @brief Extract all canonical k-mers for k in [1, 32] from an ASCII sequence that is known to
 * contain only valid nucleotides, and call a callback on each, using caller-provided temporary
 * storage.
 *
 * As for_each_kmer_fw_rc_ascii_unchecked_chunked_scalar(), calling back with the canonical k-mer
 * of each pair, the smaller of the forward k-mer and its reverse complement as unsigned 64-bit
 * values, see kmer_canonical_callback() (core/kmer_callback.hpp), instead of the pair. The
 * canonical k-mers of a sequence and of its reverse complement are the same, at mirrored positions.
 *
 * The callback receives a `Kmer<Encoder::encoding, Encoder::layout>`, in the order of the forward
 * k-mers, as for for_each_kmer_ascii_unchecked_chunked_scalar(): it may be called either as
 * `func(pos, kmer)` or as `func(kmer)`, where `pos` is the start position of the forward k-mer in
 * `seq`; see KmerCallback. `scratch` and `complement_scratch` are as for
 * for_each_kmer_fw_rc_ascii_unchecked_chunked_scalar().
 *
 * @tparam ChunkSize         Number of nucleotides processed per chunk; must be > 0. A multiple of
 *                           32, such as a power of two, keeps each chunk in whole blocks of the
 *                           packed loops, see run_packed_bytewise_blocks().
 *
 * @param seq                Input sequence.
 * @param k                  K-mer size, in [1, 32].
 * @param encoder            Word encoder selecting the Encoding and Layout, e.g.
 *                           WordEncoderButterfly or WordEncoderPext
 *                           (sequence_pack/word_encoder.hpp).
 * @param scratch            Reusable temporary packed storage for this call.
 * @param complement_scratch Reusable temporary storage for the complement buffers of this call.
 * @param func               Callback function to be called for each canonical k-mer.
 */
template <std::size_t ChunkSize = kDefaultAsciiChunkSize, WordEncoder Encoder, typename Func>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_kmer_canonical_ascii_unchecked_chunked_scalar(
    std::string_view seq, std::size_t k, Encoder const& encoder,
    PackedSequence<Encoder::encoding, Encoder::layout>& scratch,
    ComplementScratch<Encoder::encoding, Encoder::layout>& complement_scratch,
    Func&& func
) {
    for_each_kmer_fw_rc_ascii_unchecked_chunked_scalar<ChunkSize>(
        seq, k, encoder, scratch, complement_scratch,
        detail::kmer_canonical_callback<Encoder::encoding, Encoder::layout>(func)
    );
}

/**
 * @brief Same as above, using thread-local buffers, see the thread-local overload of
 * for_each_kmer_fw_rc_ascii_unchecked_chunked_scalar().
 */
template <std::size_t ChunkSize = kDefaultAsciiChunkSize, WordEncoder Encoder, typename Func>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_kmer_canonical_ascii_unchecked_chunked_scalar(
    std::string_view seq, std::size_t k, Encoder const& encoder, Func&& func
) {
    for_each_kmer_canonical_ascii_unchecked_chunked_scalar<ChunkSize>(
        seq, k, encoder,
        detail::ascii_chunked_buffer<PackedSequence<Encoder::encoding, Encoder::layout>>(),
        detail::complement_chunk_buffer<Encoder::encoding, Encoder::layout>(),
        std::forward<Func>(func)
    );
}

// -------------------------------------------------------------------------------------------------
//     for_each_kmer_canonical_ascii_checked_chunked_scalar()
// -------------------------------------------------------------------------------------------------

/**
 * @brief Extract the valid canonical k-mers for k in [1, 32] from an ASCII sequence, and call a
 * callback on each, using caller-provided temporary storage.
 *
 * As for_each_kmer_canonical_ascii_unchecked_chunked_scalar(), packing each chunk with its
 * validity, and emitting only the k-mers that consist of valid nucleotides, as
 * for_each_kmer_fw_rc_ascii_checked_chunked_scalar() does. A k-mer and its reverse complement cover
 * the same nucleotides, so that both are valid or neither.
 *
 * The callback, `scratch`, and `complement_scratch` are as for
 * for_each_kmer_canonical_ascii_unchecked_chunked_scalar(), with a PackedSequenceWithValidity as
 * `scratch`.
 */
template <std::size_t ChunkSize = kDefaultAsciiChunkSize, WordEncoder Encoder, typename Func>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_kmer_canonical_ascii_checked_chunked_scalar(
    std::string_view seq, std::size_t k, Encoder const& encoder,
    PackedSequenceWithValidity<Encoder::encoding, Encoder::layout>& scratch,
    ComplementScratch<Encoder::encoding, Encoder::layout>& complement_scratch,
    Func&& func
) {
    for_each_kmer_fw_rc_ascii_checked_chunked_scalar<ChunkSize>(
        seq, k, encoder, scratch, complement_scratch,
        detail::kmer_canonical_callback<Encoder::encoding, Encoder::layout>(func)
    );
}

/**
 * @brief Same as above, using thread-local buffers, see the thread-local overload of
 * for_each_kmer_fw_rc_ascii_unchecked_chunked_scalar().
 */
template <std::size_t ChunkSize = kDefaultAsciiChunkSize, WordEncoder Encoder, typename Func>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_kmer_canonical_ascii_checked_chunked_scalar(
    std::string_view seq, std::size_t k, Encoder const& encoder, Func&& func
) {
    for_each_kmer_canonical_ascii_checked_chunked_scalar<ChunkSize>(
        seq, k, encoder,
        detail::ascii_chunked_buffer<
            PackedSequenceWithValidity<Encoder::encoding, Encoder::layout>
        >(),
        detail::complement_chunk_buffer<Encoder::encoding, Encoder::layout>(),
        std::forward<Func>(func)
    );
}

} // namespace fisk
