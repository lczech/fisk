#pragma once

#include <cstddef>
#include <string>
#include <type_traits>
#include <vector>

#include "fisk/simd/simd.hpp"
#include "fisk/simd/avx2.hpp"
#include "fisk/simd/avx512.hpp"
#include "fisk/simd/neon.hpp"
#include "fisk/simd/scalar.hpp"
#include "fisk/simd/sse2.hpp"
#include "fisk/core/types.hpp"
#include "fisk/kmer_extract/ascii_chunked_scalar.hpp"
#include "fisk/kmer_extract/ascii_chunked_simd.hpp"
#include "fisk/sequence_pack/word_encoder.hpp"
#include "kmer_extract/common.hpp"
#include "testing.hpp"

// =================================================================================================
//     K-mer Extraction of Both Strands from ASCII, Chunked: Shared Test Helpers
// =================================================================================================

// The helpers of the tests of the extraction of the k-mers of both strands by the functions of
// ascii_chunked_scalar.hpp and ascii_chunked_simd.hpp, which are split into
// test_ascii_chunked_{scalar,simd}_fw_rc_unchecked.cpp and _checked.cpp, as each compiles the loops
// of kmer_extract/packed_bytewise_fw_rc_common.hpp once more. See
// test_ascii_chunked_scalar_unchecked.cpp, test_ascii_chunked_scalar_checked.cpp, and
// test_ascii_chunked_simd.cpp for the forward k-mers.

// -------------------------------------------------------------------------------------------------
//     Scalar
// -------------------------------------------------------------------------------------------------

// The function for unchecked or checked input, `Checked`, called as `run(seq, k, encoder,
// callback, scratch...)`: the overload with the thread-local buffers without `scratch`, and the
// one that takes the scratch and the complement buffer otherwise.
template <bool Checked, std::size_t ChunkSize>
inline constexpr auto fw_rc_ascii_scalar_run = [](
    std::string const& seq, std::size_t k, auto const& encoder, auto const& callback,
    auto&... scratch
) {
    if constexpr (Checked) {
        fisk::for_each_kmer_fw_rc_ascii_checked_chunked_scalar<ChunkSize>(
            seq, k, encoder, scratch..., callback
        );
    } else {
        fisk::for_each_kmer_fw_rc_ascii_unchecked_chunked_scalar<ChunkSize>(
            seq, k, encoder, scratch..., callback
        );
    }
};

// The function for unchecked or checked input, `Checked`, as a `collect` for the checks of
// kmer_extract/common.hpp, in both callback forms. It also runs with a scratch and a complement
// buffer of its own, which all calls share, so that they are reused for sequences of every length
// and every k, and gives the k-mers of the thread-local ones, and the buffers hold its last chunk
// after, see FwRcChunkedBuffers (complement_views.hpp).
template <bool Checked>
inline constexpr auto fw_rc_ascii_scalar = []<
    fisk::Encoding E, fisk::Layout L, std::size_t ChunkSize
>(std::string const& seq, std::size_t k) {
    static FwRcChunkedBuffers<E, L, Checked, false> buffers;
    fisk::WordEncoderButterfly<E, L> const encoder;
    auto const& run = fw_rc_ascii_scalar_run<Checked, ChunkSize>;
    std::vector<FwRcKmers> runs(3);
    run(seq, k, encoder, FwRcKmerCollector<E, L>{&runs[0]});
    runs[1].with_positions = false;
    run(seq, k, encoder, FwRcKmerValueCollector<E, L>{&runs[1]});
    buffers.apply([&](auto&... b) {
        run(seq, k, encoder, FwRcKmerCollector<E, L>{&runs[2]}, b...);
    });
    buffers.template check<ChunkSize>(seq, k);
    EXPECT_TRUE(runs[2] == runs[0]);
    return runs;
};

// The function for the forward k-mers, with a scratch of its own.
template <bool Checked>
inline constexpr auto forward_ascii_scalar = []<
    fisk::Encoding E, fisk::Layout L, std::size_t ChunkSize
>(std::string const& seq, std::size_t k) {
    FwRcKmers out;
    ChunkedKmerCollector<E, L> const callback{&out.positions, &out.fw_values};
    fisk::WordEncoderButterfly<E, L> const encoder;
    if constexpr (Checked) {
        fisk::PackedSequenceWithValidity<E, L> scratch;
        fisk::for_each_kmer_ascii_checked_chunked_scalar<ChunkSize>(
            seq, k, encoder, scratch, callback
        );
    } else {
        fisk::PackedSequence<E, L> scratch;
        fisk::for_each_kmer_ascii_unchecked_chunked_scalar<ChunkSize>(
            seq, k, encoder, scratch, callback
        );
    }
    return out;
};

// -------------------------------------------------------------------------------------------------
//     SIMD
// -------------------------------------------------------------------------------------------------

// The function of the arch `Simd` for unchecked or checked input, `Checked`, called as for
// fw_rc_ascii_scalar_run.
template <fisk::SimdArch Simd, bool Checked, std::size_t ChunkSize>
inline constexpr auto fw_rc_ascii_simd_run = [](
    std::string const& seq, std::size_t k, auto const& encoder, auto const& callback,
    auto&... scratch
) {
    if constexpr (Checked) {
        fisk::for_each_kmer_fw_rc_ascii_checked_chunked_simd<Simd, ChunkSize>(
            seq, k, encoder, scratch..., callback
        );
    } else {
        fisk::for_each_kmer_fw_rc_ascii_unchecked_chunked_simd<Simd, ChunkSize>(
            seq, k, encoder, scratch..., callback
        );
    }
};

// The function of the arch `Simd` for unchecked or checked input, `Checked`, as a `collect` for the
// checks of kmer_extract/common.hpp: with the vectors as they come, which follow each other without
// gaps for chunk sizes that are multiples of 32, and start at a multiple of the lanes from the
// start of each chunk for all chunk sizes, and with the pairs of single k-mers of their valid
// lanes, in both callback forms. It also runs with buffers of its own, as fw_rc_ascii_scalar does.
template <fisk::SimdArch Simd, bool Checked>
inline constexpr auto fw_rc_ascii_simd = []<
    fisk::Encoding E, fisk::Layout L, std::size_t ChunkSize
>(std::string const& seq, std::size_t k) {
    static FwRcChunkedBuffers<E, L, Checked, false> buffers;
    fisk::WordEncoderButterfly<E, L> const encoder;
    auto const& run = fw_rc_ascii_simd_run<Simd, Checked, ChunkSize>;
    std::size_t const num_kmers = seq.size() >= k ? seq.size() - k + 1 : 0;
    bool const check_shape = ChunkSize % 32 == 0;
    std::size_t next_pos = 0;
    std::vector<FwRcKmers> runs(4);
    run(
        seq, k, encoder,
        FwRcVectorCollector<Simd>{&runs[0], &next_pos, num_kmers, check_shape, ChunkSize}
    );
    run(seq, k, encoder, FwRcLaneCallback<FwRcKmerCollector<E, L>>{{&runs[1]}});
    runs[2].with_positions = false;
    run(seq, k, encoder, FwRcLaneCallback<FwRcKmerValueCollector<E, L>>{{&runs[2]}});
    next_pos = 0;
    buffers.apply([&](auto&... b) {
        run(
            seq, k, encoder,
            FwRcVectorCollector<Simd>{&runs[3], &next_pos, num_kmers, check_shape, ChunkSize},
            b...
        );
    });
    buffers.template check<ChunkSize>(seq, k);
    EXPECT_TRUE(runs[3] == runs[0]);
    return runs;
};

// The function of the arch `Simd` for the forward k-mers, with a scratch of its own.
template <fisk::SimdArch Simd, bool Checked>
inline constexpr auto forward_ascii_simd = []<
    fisk::Encoding E, fisk::Layout L, std::size_t ChunkSize
>(std::string const& seq, std::size_t k) {
    FwRcKmers out;
    ChunkedKmerCollector<E, L> const single{&out.positions, &out.fw_values};
    LaneCallback<ChunkedKmerCollector<E, L>> const lanes{single};
    fisk::WordEncoderButterfly<E, L> const encoder;
    if constexpr (Checked) {
        fisk::PackedSequenceWithValidity<E, L> scratch;
        fisk::for_each_kmer_ascii_checked_chunked_simd<Simd, ChunkSize>(
            seq, k, encoder, scratch, lanes
        );
    } else {
        fisk::PackedSequence<E, L> scratch;
        fisk::for_each_kmer_ascii_unchecked_chunked_simd<Simd, ChunkSize>(
            seq, k, encoder, scratch, lanes
        );
    }
    return out;
};

// -------------------------------------------------------------------------------------------------
//     Checks
// -------------------------------------------------------------------------------------------------

// All checks of kmer_extract/common.hpp for the function `collect` for unchecked or checked input,
// `Checked`, and the forward function `forward`, see check_fw_rc_chunked_all() and
// check_fw_rc_chunked_forward_unchanged(), and the checks against the oracle also on the sequences
// with invalid characters of the forward functions, see chunked_invalid_sequences(), with bytes
// from the whole range.
template <bool Checked, typename Collect, typename Forward>
inline void check_fw_rc_ascii(Collect const& collect, Forward const& forward)
{
    using fisk::Encoding;
    using fisk::Layout;
    using ChunkSizes = FwRcAsciiChunkSizes;
    check_fw_rc_chunked_all<Checked, ChunkSizes>(collect);
    for (auto const& seq : chunked_invalid_sequences()) {
        check_fw_rc_chunked_sequence<Encoding::kACGT, Layout::kMSB, Checked, ChunkSizes>(
            seq, collect
        );
        check_fw_rc_chunked_sequence<Encoding::kACTG, Layout::kLSB, Checked, ChunkSizes>(
            seq, collect
        );
    }
    check_fw_rc_chunked_forward_unchanged<Encoding::kACGT, Layout::kMSB, Checked, ChunkSizes>(
        collect, forward
    );
    check_fw_rc_chunked_forward_unchanged<Encoding::kACGT, Layout::kLSB, Checked, ChunkSizes>(
        collect, forward
    );
}

// The scalar function for unchecked or checked input, `Checked`, under the conventions of `E` and
// `L`, with the chunk size `ChunkSize`, called as `run(seq, k, callback, buffers...)` with a
// callback of single pairs of k-mers, see check_fw_rc_chunked_nested().
template <bool Checked, fisk::Encoding E, fisk::Layout L, std::size_t ChunkSize>
inline constexpr auto fw_rc_ascii_scalar_pairs_run = [](
    std::string const& seq, std::size_t k, auto const& callback, auto&... buffers
) {
    fisk::WordEncoderButterfly<E, L> const encoder;
    fw_rc_ascii_scalar_run<Checked, ChunkSize>(seq, k, encoder, callback, buffers...);
};

// The same for the function of the arch `Simd`.
template <
    fisk::SimdArch Simd, bool Checked, fisk::Encoding E, fisk::Layout L, std::size_t ChunkSize
>
inline constexpr auto fw_rc_ascii_simd_pairs_run = [](
    std::string const& seq, std::size_t k, auto const& callback, auto&... buffers
) {
    fisk::WordEncoderButterfly<E, L> const encoder;
    fw_rc_ascii_simd_run<Simd, Checked, ChunkSize>(
        seq, k, encoder, FwRcLaneCallback<std::remove_cvref_t<decltype(callback)>>{callback},
        buffers...
    );
};

// The nested call and the buffers of the scalar function for unchecked or checked input,
// `Checked`, under the conventions of `E` and `L`, with the chunk size `ChunkSize`, see
// check_fw_rc_chunked_nested() and check_fw_rc_chunked_buffers().
template <bool Checked, fisk::Encoding E, fisk::Layout L, std::size_t ChunkSize>
inline void check_fw_rc_ascii_scalar_buffers()
{
    auto const& run = fw_rc_ascii_scalar_pairs_run<Checked, E, L, ChunkSize>;
    FwRcChunkedBuffers<E, L, Checked, false> buffers;
    buffers.apply([&](auto&... b) {
        check_fw_rc_chunked_nested<E, L, Checked>(run, b...);
    });
    check_fw_rc_chunked_buffers<E, L, Checked, false, ChunkSize>(run);
}

// The same for the function of the arch `Simd`.
template <
    fisk::SimdArch Simd, bool Checked, fisk::Encoding E, fisk::Layout L, std::size_t ChunkSize
>
inline void check_fw_rc_ascii_simd_buffers()
{
    auto const& run = fw_rc_ascii_simd_pairs_run<Simd, Checked, E, L, ChunkSize>;
    FwRcChunkedBuffers<E, L, Checked, false> buffers;
    buffers.apply([&](auto&... b) {
        check_fw_rc_chunked_nested<E, L, Checked>(run, b...);
    });
    check_fw_rc_chunked_buffers<E, L, Checked, false, ChunkSize>(run);
}

// New buffers of the scalar function and of the function of the arch `Simd` for unchecked or
// checked input, `Checked`, with ACGT in kMSB and chunks of 32, 64, and 96 nucleotides, see
// check_fw_rc_chunked_fresh_buffers().
template <bool Checked>
inline void check_fw_rc_ascii_scalar_fresh_buffers()
{
    constexpr fisk::Encoding E = fisk::Encoding::kACGT;
    constexpr fisk::Layout L = fisk::Layout::kMSB;
    check_fw_rc_chunked_fresh_buffers<E, L, Checked, false, 32>(
        fw_rc_ascii_scalar_pairs_run<Checked, E, L, 32>
    );
    check_fw_rc_chunked_fresh_buffers<E, L, Checked, false, 64>(
        fw_rc_ascii_scalar_pairs_run<Checked, E, L, 64>
    );
    check_fw_rc_chunked_fresh_buffers<E, L, Checked, false, 96>(
        fw_rc_ascii_scalar_pairs_run<Checked, E, L, 96>
    );
}

template <fisk::SimdArch Simd, bool Checked>
inline void check_fw_rc_ascii_simd_fresh_buffers()
{
    constexpr fisk::Encoding E = fisk::Encoding::kACGT;
    constexpr fisk::Layout L = fisk::Layout::kMSB;
    check_fw_rc_chunked_fresh_buffers<E, L, Checked, false, 32>(
        fw_rc_ascii_simd_pairs_run<Simd, Checked, E, L, 32>
    );
    check_fw_rc_chunked_fresh_buffers<E, L, Checked, false, 64>(
        fw_rc_ascii_simd_pairs_run<Simd, Checked, E, L, 64>
    );
    check_fw_rc_chunked_fresh_buffers<E, L, Checked, false, 96>(
        fw_rc_ascii_simd_pairs_run<Simd, Checked, E, L, 96>
    );
}

// The checks above for the scalar function and for the function of the arch `Simd`: through
// check_fw_rc_ascii(), the nested call and the buffers with ACGT in kMSB with chunks of 32
// nucleotides, and with ACTG in kLSB with chunks of 7, and the call form without a chunk size,
// see check_fw_rc_chunked_default_chunk_size(). The scalar function has the first part in
// check_fw_rc_ascii_scalar() and the others in check_fw_rc_ascii_scalar_chunks(), so that a test
// file can take each on its own.
template <bool Checked>
inline void check_fw_rc_ascii_scalar()
{
    check_fw_rc_ascii<Checked>(fw_rc_ascii_scalar<Checked>, forward_ascii_scalar<Checked>);
}

template <bool Checked>
inline void check_fw_rc_ascii_scalar_chunks()
{
    using fisk::Encoding;
    using fisk::Layout;
    check_fw_rc_ascii_scalar_buffers<Checked, Encoding::kACGT, Layout::kMSB, 32>();
    check_fw_rc_ascii_scalar_buffers<Checked, Encoding::kACTG, Layout::kLSB, 7>();
    check_fw_rc_chunked_default_chunk_size<
        Encoding::kACGT, Layout::kMSB, Checked, fisk::kDefaultAsciiChunkSize
    >([](std::string const& seq, std::size_t k, auto const& callback) {
        fisk::WordEncoderButterfly<Encoding::kACGT, Layout::kMSB> const encoder;
        if constexpr (Checked) {
            fisk::for_each_kmer_fw_rc_ascii_checked_chunked_scalar(seq, k, encoder, callback);
        } else {
            fisk::for_each_kmer_fw_rc_ascii_unchecked_chunked_scalar(seq, k, encoder, callback);
        }
    });
}

template <fisk::SimdArch Simd, bool Checked>
inline void check_fw_rc_ascii_simd()
{
    using fisk::Encoding;
    using fisk::Layout;
    check_fw_rc_ascii<Checked>(fw_rc_ascii_simd<Simd, Checked>, forward_ascii_simd<Simd, Checked>);
    check_fw_rc_ascii_simd_buffers<Simd, Checked, Encoding::kACGT, Layout::kMSB, 32>();
    check_fw_rc_ascii_simd_buffers<Simd, Checked, Encoding::kACTG, Layout::kLSB, 7>();
    check_fw_rc_chunked_default_chunk_size<
        Encoding::kACGT, Layout::kMSB, Checked, fisk::kDefaultAsciiChunkSize
    >([](std::string const& seq, std::size_t k, auto const& callback) {
        fisk::WordEncoderButterfly<Encoding::kACGT, Layout::kMSB> const encoder;
        FwRcLaneCallback<std::remove_cvref_t<decltype(callback)>> const lanes{callback};
        if constexpr (Checked) {
            fisk::for_each_kmer_fw_rc_ascii_checked_chunked_simd<Simd>(seq, k, encoder, lanes);
        } else {
            fisk::for_each_kmer_fw_rc_ascii_unchecked_chunked_simd<Simd>(seq, k, encoder, lanes);
        }
    });
}

// The encoder is independent of the arch of the loop: the word encoder of the arch `EncoderSimd`
// packs the chunks for the function of the arch `Simd` for unchecked or checked input, `Checked`,
// as in the forward test KmerExtractAsciiChunkedSimd.UncheckedEncoderOfOtherArch, on the sequences
// of the forward checks, see chunked_test_sequences() and chunked_invalid_sequences().
template <fisk::SimdArch Simd, fisk::SimdArch EncoderSimd, bool Checked>
inline void check_fw_rc_ascii_simd_encoder_of_other_arch()
{
    constexpr fisk::Encoding E = fisk::Encoding::kACGT;
    constexpr fisk::Layout L = fisk::Layout::kMSB;
    fisk::WordEncoderDirect<E, L, EncoderSimd> const encoder;
    for (auto const* seqs : {&chunked_test_sequences(), &chunked_invalid_sequences()}) {
        for (auto const& seq : *seqs) {
            for (std::size_t const k : {std::size_t{1}, std::size_t{15}, std::size_t{31}}) {
                std::vector<FwRcKmers> runs(1);
                fw_rc_ascii_simd_run<Simd, Checked, 32>(
                    seq, k, encoder, FwRcLaneCallback<FwRcKmerCollector<E, L>>{{&runs[0]}}
                );
                check_fw_rc_oracle_for_k<E, L, Checked>(seq, k, runs);
            }
        }
    }
}
