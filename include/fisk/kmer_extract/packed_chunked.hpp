#pragma once

#include <algorithm>
#include <cstddef>
#include <type_traits>

#include "fisk/util/intrinsics.hpp"
#include "fisk/core/types.hpp"
#include "fisk/kmer_extract/ascii_chunked.hpp"
#include "fisk/sequence_pack/complement.hpp"

namespace fisk {

// =================================================================================================
//     K-mer Extraction from Packed Sequences, Chunked
// =================================================================================================

// The extraction of the k-mers of both strands from packed input runs in chunks, for the
// complement buffer only: the chunks read the codes and the validity bits of the sequence in
// place. They are the chunks of the extraction from ASCII, see kmer_extract/ascii_chunked.hpp.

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
 * is a PackedSequenceRange of `seq`, which reads its codes in place, and with validity bits a
 * PackedSequenceRangeWithValidity, which reads its validity bits in place as well. `ChunkSize` is
 * a multiple of 32, so that the chunks start at a byte of the validity bits.
 *
 * After a chunk, the codes and validity bits are those of the nucleotides that follow it in `seq`.
 * The packed loops leave out the codes there as they do at the end of a sequence. The checked
 * loops rely on the validity bits being zero after the length, see run_packed_bytewise_blocks()
 * (internal.hpp), which holds for the chunks all the same: each chunk ends either at the end of
 * `seq`, whose validity bits are zero after it, or after its `ChunkSize` starts, which fill whole
 * blocks of 32 starts of those loops. The loops then test no start after the chunk, and the test
 * of each block covers its 32 starts and the `span - 1` nucleotides after them, which end at the
 * end of the chunk. The same holds for the loops of the spaced k-mers, whose blocks are those of
 * the same loops, and which test the validity bits of each span within the span only, for both
 * strands, see spaced_kmer_extract/packed_bytewise_scalar.hpp.
 */
template <std::size_t ChunkSize, PackedSequenceType Seq, typename Func, typename Run>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_packed_chunk_with_complement(
    Seq const& seq, std::size_t span, ComplementScratch<Seq::encoding, Seq::layout>& complement,
    Func& func, Run&& run
) {
    static_assert(ChunkSize > 0 && ChunkSize % 32 == 0, "The chunk size must be a multiple of 32.");
    constexpr Encoding E = Seq::encoding;
    constexpr Layout L = Seq::layout;
    using Range = std::conditional_t<
        PackedSequenceWithValidityType<Seq>, PackedSequenceRangeWithValidity<E, L>,
        PackedSequenceRange<E, L>
    >;
    std::size_t const seq_len = seq.length();
    for (std::size_t chunk_start = 0; seq_len - chunk_start >= span; chunk_start += ChunkSize) {
        std::size_t const chunk_end = std::min(chunk_start + ChunkSize, seq_len);
        std::size_t const view_end  = std::min(chunk_end + span - 1, seq_len);
        std::size_t const len = view_end - chunk_start;

        Range const range(seq, chunk_start, len);
        build_complement_buffer<ComplementBufferSimd>(range, 0, len, complement);
        PackedSequenceWithComplement<Range> const chunk(range, complement);
        run(chunk, ascii_chunk_callback(func, chunk_start));

        if (chunk_end == seq_len) {
            break;
        }
    }
}

} // namespace detail

} // namespace fisk
