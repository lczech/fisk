#pragma once

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <string_view>
#include <type_traits>
#include <utility>

#include "fisk/util/intrinsics.hpp"
#include "fisk/core/kmer_callback.hpp"
#include "fisk/core/types.hpp"
#include "fisk/sequence_pack/complement.hpp"
#include "fisk/sequence_pack/pack_sequence.hpp"

namespace fisk {

// =================================================================================================
//     K-mer Extraction from ASCII, Chunked
// =================================================================================================

// The chunked extraction from ASCII packs a sequence chunk by chunk into a reused PackedSequence,
// and runs the extraction from packed sequences on each chunk. The chunked functions of the
// contiguous and the spaced k-mers share the driver below, and differ only in the packed loop that
// they run on each chunk.
//
// The extraction of the k-mers of both strands builds the complement buffer of each chunk, see
// sequence_pack/complement.hpp, and runs the packed loop on the chunk with it. From packed input,
// it runs in chunks as well, for the complement buffer only: the chunks read the codes of the
// sequence in place, see for_each_packed_chunk_with_complement().

/**
 * @brief Default chunk size, in nucleotides, of the chunked k-mer extraction from ASCII.
 *
 * Packs down to a 16 KiB buffer, which fits comfortably in L1 cache.
 */
inline constexpr std::size_t kDefaultAsciiChunkSize = 65536;

// -------------------------------------------------------------------------------------------------
//     Internal Helpers
// -------------------------------------------------------------------------------------------------

namespace detail {

// One reused buffer per thread and type of scratch, shared by all chunked functions and callback
// types that use it.
template <PackedSequenceType PackedSequenceChunk>
inline PackedSequenceChunk& ascii_chunked_buffer()
{
    thread_local PackedSequenceChunk buffer;
    return buffer;
}

// The callback that the packed loops get for a chunk starting at `offset`, of ASCII input, or of
// packed input for the k-mers of both strands: it shifts the positions
// that they report, relative to the chunk, to positions in the whole sequence, and forwards
// everything else as it is. It is constrained to the forms that `func` accepts, so that the packed
// loops pick the same callback form for it as for `func` itself. In every form, an integer first
// argument is the position, which the loops pass as std::size_t; the forms without it start with
// a (spaced) k-mer. Made here rather than in the driver, so that its type depends on `Func` only,
// not on the chunk size, and the packed loops are compiled once per callback.
template <typename Func>
FISK_ALWAYS_INLINE
inline auto ascii_chunk_callback(Func& func, std::size_t offset)
{
    // `func` is checked here, as the packed loops see only this callback, see
    // check_callback_parameters() (core/kmer_callback.hpp).
    check_callback_parameters<Func>();
    return [&func, offset]<typename First, typename... Args>(
        First&& first, Args&&... args
    ) FISK_ALWAYS_INLINE_LAMBDA requires std::invocable<Func&, First, Args...> {
        if constexpr (std::integral<std::remove_cvref_t<First>>) {
            static_assert(
                std::same_as<std::remove_cvref_t<First>, std::size_t>,
                "The packed loops pass positions as std::size_t."
            );
            func(offset + first, std::forward<Args>(args)...);
        } else {
            func(std::forward<First>(first), std::forward<Args>(args)...);
        }
    };
}

// Pack one chunk into `scratch`: with validity, if it has that, else without. Out of line, as it
// runs once per chunk: its code is then compiled once per encoder and scratch, not into each
// chunked loop and callback, and the compiler optimizes the packed loops independently of it,
// whose SIMD arch can differ from that of the encoder.
template <WordEncoder Encoder, PackedSequenceType PackedSequenceChunk>
FISK_NOINLINE
inline void pack_ascii_chunk(
    std::string_view view, Encoder const& encoder, PackedSequenceChunk& scratch
) {
    if constexpr (PackedSequenceWithValidityType<PackedSequenceChunk>) {
        pack_sequence_checked(view, encoder, scratch);
    } else {
        pack_sequence_unchecked(view, encoder, scratch);
    }
}

} // namespace detail

// -------------------------------------------------------------------------------------------------
//     Driver
// -------------------------------------------------------------------------------------------------

namespace detail {

/**
 * @brief Pack `seq` chunk by chunk into `scratch`, and call `run(scratch, chunk_func)` for each
 * chunk, where `chunk_func` forwards to `func` with positions in `seq`.
 *
 * With a `complement` buffer, for the k-mers of both strands, the complement buffer of each packed
 * chunk is built into it, and `run` gets the chunk with it as a PackedSequenceWithComplement
 * (sequence_pack/complement.hpp) instead.
 *
 * Each chunk packs its `ChunkSize` new nucleotides plus the next `span - 1`, so that the packed
 * loop that `run` calls emits exactly the k-mers (or spaced k-mers of span `span`) that start
 * within its own new nucleotides: across chunks, every k-mer is emitted once, in order. To the
 * packed loop, the end of the scratch is the end of the sequence, so that it emits nothing that
 * starts after the new nucleotides of the chunk; with validity, the positions after them have no
 * valid lanes. The chunks after the last k-mer start are not packed.
 *
 * With a PackedSequenceWithValidity as `scratch`, the chunks are packed with
 * pack_sequence_checked(), and otherwise with pack_sequence_unchecked().
 */
template <
    std::size_t ChunkSize, WordEncoder Encoder, PackedSequenceType PackedSequenceChunk,
    typename Func, typename Run, typename... Complement
>
    requires (PackedSequenceChunk::encoding == Encoder::encoding)
        && (PackedSequenceChunk::layout == Encoder::layout)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_ascii_chunk(
    std::string_view seq, std::size_t span, Encoder const& encoder, PackedSequenceChunk& scratch,
    Func& func, Run&& run, Complement&... complement
) {
    static_assert(ChunkSize > 0, "The chunk size must be > 0.");
    static_assert(sizeof...(Complement) <= 1, "There is at most one complement buffer.");
    std::size_t const seq_len = seq.size();
    for (std::size_t chunk_start = 0; seq_len - chunk_start >= span; chunk_start += ChunkSize) {
        std::size_t const chunk_end = std::min(chunk_start + ChunkSize, seq_len);
        std::size_t const view_end  = std::min(chunk_end + span - 1, seq_len);
        std::string_view const view = seq.substr(chunk_start, view_end - chunk_start);

        pack_ascii_chunk(view, encoder, scratch);
        if constexpr (sizeof...(Complement) == 0) {
            run(scratch, ascii_chunk_callback(func, chunk_start));
        } else {
            build_complement_buffer<ComplementBufferSimd>(
                scratch, 0, scratch.length(), complement...
            );
            PackedSequenceWithComplement<PackedSequenceChunk> const chunk(scratch, complement...);
            run(chunk, ascii_chunk_callback(func, chunk_start));
        }

        if (chunk_end == seq_len) {
            break;
        }
    }
}

} // namespace detail

// -------------------------------------------------------------------------------------------------
//     Driver for Packed Input, with Complement Buffer
// -------------------------------------------------------------------------------------------------

/**
 * @brief Default chunk size, in nucleotides, of the extraction of the k-mers of both strands from
 * a PackedSequence, which builds the complement buffer chunk by chunk.
 *
 * Builds a complement buffer of 16 KiB, which fits comfortably in L1 cache, as for
 * kDefaultAsciiChunkSize.
 */
inline constexpr std::size_t kDefaultPackedChunkSize = 65536;

namespace detail {

/**
 * @brief Build the complement buffer of `seq` chunk by chunk into `complement`, and call
 * `run(chunk, chunk_func)` for each chunk, with the chunk and its complement buffer as a
 * PackedSequenceWithComplement (sequence_pack/complement.hpp), where `chunk_func` forwards to
 * `func` with positions in `seq`.
 *
 * The chunks are those of for_each_ascii_chunk(): `ChunkSize` new nucleotides plus the next
 * `span - 1`, so that the packed loop that `run` calls emits each k-mer once, in order. A chunk
 * is a PackedSequenceRange of `seq`, which reads its codes in place. With validity bits, it is a
 * PackedSequenceRangeWithValidity with a copy of its validity bits in the one `validity` buffer,
 * see copy_validity_range(), whose bits after the chunk are zero, so that the packed loop emits
 * nothing that starts after the new nucleotides of the chunk. Without validity bits, there is no
 * `validity` buffer. `ChunkSize` is a multiple of 32, so that the chunks start at a byte of the
 * validity bits, and fill whole blocks of the packed loops, see run_packed_bytewise_blocks()
 * (internal.hpp).
 */
template <
    std::size_t ChunkSize, PackedSequenceType Seq, typename Func, typename Run,
    typename... Validity
>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_packed_chunk_with_complement(
    Seq const& seq, std::size_t span,
    PackedSequence<Seq::encoding, complement_buffer_layout<Seq::layout>>& complement,
    Func& func, Run&& run, Validity&... validity
) {
    static_assert(ChunkSize > 0 && ChunkSize % 32 == 0, "The chunk size must be a multiple of 32.");
    static_assert(
        sizeof...(Validity) == (PackedSequenceWithValidityType<Seq> ? 1 : 0),
        "A sequence with validity bits needs a validity buffer, and only that."
    );
    constexpr Encoding E = Seq::encoding;
    constexpr Layout L = Seq::layout;
    std::size_t const seq_len = seq.length();
    for (std::size_t chunk_start = 0; seq_len - chunk_start >= span; chunk_start += ChunkSize) {
        std::size_t const chunk_end = std::min(chunk_start + ChunkSize, seq_len);
        std::size_t const view_end  = std::min(chunk_end + span - 1, seq_len);
        std::size_t const len = view_end - chunk_start;

        // The chunk with the complement buffer of its range.
        auto const run_ = [&](auto const& range) FISK_ALWAYS_INLINE_LAMBDA {
            build_complement_buffer<ComplementBufferSimd>(range, 0, len, complement);
            using Range = std::remove_cvref_t<decltype(range)>;
            PackedSequenceWithComplement<Range> const chunk(range, complement);
            run(chunk, ascii_chunk_callback(func, chunk_start));
        };
        if constexpr (PackedSequenceWithValidityType<Seq>) {
            run_(PackedSequenceRangeWithValidity<E, L>(
                seq, chunk_start, len, copy_validity_range(seq, chunk_start, len, validity...)
            ));
        } else {
            run_(PackedSequenceRange<E, L>(seq, chunk_start, len));
        }

        if (chunk_end == seq_len) {
            break;
        }
    }
}

} // namespace detail

} // namespace fisk
