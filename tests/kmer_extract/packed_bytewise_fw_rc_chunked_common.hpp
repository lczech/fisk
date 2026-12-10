#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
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
#include "fisk/kmer_extract/packed_bytewise_scalar.hpp"
#include "fisk/kmer_extract/packed_bytewise_simd.hpp"
#include "kmer_extract/common.hpp"
#include "testing.hpp"

// =================================================================================================
//     K-mer Extraction of Both Strands from a PackedSequence, Chunked: Shared Test Helpers
// =================================================================================================

// The helpers of the tests of the extraction of the k-mers of both strands by the functions of
// packed_bytewise_scalar.hpp and packed_bytewise_simd.hpp, which run the loops of
// kmer_extract/packed_bytewise_fw_rc_common.hpp chunk by chunk, on the ranges of the sequence. The
// tests are split into test_packed_bytewise_{scalar,simd}_fw_rc_chunked_unchecked.cpp and
// _checked.cpp, as each compiles the loops once more for the ranges.

// -------------------------------------------------------------------------------------------------
//     Scalar
// -------------------------------------------------------------------------------------------------

// The function for unchecked or checked input, `Checked`, called as `run(input, k, callback,
// complement_scratch...)`: the overload with the thread-local buffer without `complement_scratch`,
// and the one that takes it otherwise.
template <bool Checked, std::size_t ChunkSize>
inline constexpr auto fw_rc_packed_scalar_run = [](
    auto const& input, std::size_t k, auto const& callback, auto&... complement_scratch
) {
    if constexpr (Checked) {
        fisk::for_each_kmer_fw_rc_packed_checked_bytewise_scalar<ChunkSize>(
            input, k, complement_scratch..., callback
        );
    } else {
        fisk::for_each_kmer_fw_rc_packed_unchecked_bytewise_scalar<ChunkSize>(
            input, k, complement_scratch..., callback
        );
    }
};

// The function for unchecked or checked input, `Checked`, as a `collect` for the checks of
// kmer_extract/common.hpp, in both callback forms, on `seq` packed with its validity if `Checked`,
// and without otherwise. It also runs with a complement buffer of its own, which all calls share,
// so that it is reused for sequences of every length and every k, and gives the k-mers of the
// thread-local one, and the buffer holds its last chunk after, see FwRcChunkedBuffers
// (complement_views.hpp). The function for unchecked input also runs on `seq` packed with its
// validity, which it ignores.
template <bool Checked>
inline constexpr auto fw_rc_packed_scalar_chunked = []<
    fisk::Encoding E, fisk::Layout L, std::size_t ChunkSize
>(std::string const& seq, std::size_t k) {
    static FwRcChunkedBuffers<E, L, Checked, true> buffers;
    auto const packed = pack_for_fw_rc<E, L, Checked>(seq);
    auto const& run = fw_rc_packed_scalar_run<Checked, ChunkSize>;
    std::vector<FwRcKmers> runs(Checked ? 3 : 4);
    run(packed, k, FwRcKmerCollector<E, L>{&runs[0]});
    runs[1].with_positions = false;
    run(packed, k, FwRcKmerValueCollector<E, L>{&runs[1]});
    run(packed, k, FwRcKmerCollector<E, L>{&runs[2]}, buffers.complement);
    buffers.template check<ChunkSize>(seq, k);
    EXPECT_TRUE(runs[2] == runs[0]);
    if constexpr (!Checked) {
        run(pack_for_fw_rc<E, L, true>(seq), k, FwRcKmerCollector<E, L>{&runs[3]});
    }
    return runs;
};

// The function for the forward k-mers.
template <bool Checked>
inline constexpr auto forward_packed_scalar = []<fisk::Encoding E, fisk::Layout L, std::size_t>(
    std::string const& seq, std::size_t k
) {
    auto const packed = pack_for_fw_rc<E, L, Checked>(seq);
    FwRcKmers out;
    ChunkedKmerCollector<E, L> const callback{&out.positions, &out.fw_values};
    if constexpr (Checked) {
        fisk::for_each_kmer_packed_checked_bytewise_scalar(packed, k, callback);
    } else {
        fisk::for_each_kmer_packed_unchecked_bytewise_scalar(packed, k, callback);
    }
    return out;
};

// -------------------------------------------------------------------------------------------------
//     SIMD
// -------------------------------------------------------------------------------------------------

// The function of the arch `Simd` for unchecked or checked input, `Checked`, called as for
// fw_rc_packed_scalar_run.
template <fisk::SimdArch Simd, bool Checked, std::size_t ChunkSize>
inline constexpr auto fw_rc_packed_simd_run = [](
    auto const& input, std::size_t k, auto const& callback, auto&... complement_scratch
) {
    if constexpr (Checked) {
        fisk::for_each_kmer_fw_rc_packed_checked_bytewise_simd<Simd, ChunkSize>(
            input, k, complement_scratch..., callback
        );
    } else {
        fisk::for_each_kmer_fw_rc_packed_unchecked_bytewise_simd<Simd, ChunkSize>(
            input, k, complement_scratch..., callback
        );
    }
};

// The function of the arch `Simd` for unchecked or checked input, `Checked`, as a `collect` for the
// checks of kmer_extract/common.hpp, on `seq` packed as for fw_rc_packed_scalar_chunked: with the
// vectors as they come, which follow each other without gaps, as the chunks are multiples of 32,
// and with the pairs of single k-mers of their valid lanes, in both callback forms. It also runs
// with a complement buffer of its own, as fw_rc_packed_scalar_chunked does. The function for
// unchecked input also runs on `seq` packed with its validity, which it ignores.
template <fisk::SimdArch Simd, bool Checked>
inline constexpr auto fw_rc_packed_simd_chunked = []<
    fisk::Encoding E, fisk::Layout L, std::size_t ChunkSize
>(std::string const& seq, std::size_t k) {
    static FwRcChunkedBuffers<E, L, Checked, true> buffers;
    auto const packed = pack_for_fw_rc<E, L, Checked>(seq);
    auto const& run = fw_rc_packed_simd_run<Simd, Checked, ChunkSize>;
    std::size_t const num_kmers = seq.size() >= k ? seq.size() - k + 1 : 0;
    std::size_t next_pos = 0;
    std::vector<FwRcKmers> runs(Checked ? 4 : 5);
    run(packed, k, FwRcVectorCollector<Simd>{&runs[0], &next_pos, num_kmers, true});
    EXPECT_TRUE(next_pos >= num_kmers);
    run(packed, k, FwRcLaneCallback<FwRcKmerCollector<E, L>>{{&runs[1]}});
    runs[2].with_positions = false;
    run(packed, k, FwRcLaneCallback<FwRcKmerValueCollector<E, L>>{{&runs[2]}});
    next_pos = 0;
    run(
        packed, k, FwRcVectorCollector<Simd>{&runs[3], &next_pos, num_kmers, true},
        buffers.complement
    );
    buffers.template check<ChunkSize>(seq, k);
    EXPECT_TRUE(runs[3] == runs[0]);
    if constexpr (!Checked) {
        next_pos = 0;
        run(
            pack_for_fw_rc<E, L, true>(seq), k,
            FwRcVectorCollector<Simd>{&runs[4], &next_pos, num_kmers, true}
        );
    }
    return runs;
};

// The function of the arch `Simd` for the forward k-mers.
template <fisk::SimdArch Simd, bool Checked>
inline constexpr auto forward_packed_simd = []<fisk::Encoding E, fisk::Layout L, std::size_t>(
    std::string const& seq, std::size_t k
) {
    auto const packed = pack_for_fw_rc<E, L, Checked>(seq);
    FwRcKmers out;
    ChunkedKmerCollector<E, L> const single{&out.positions, &out.fw_values};
    LaneCallback<ChunkedKmerCollector<E, L>> const lanes{single};
    if constexpr (Checked) {
        fisk::for_each_kmer_packed_checked_bytewise_simd<Simd>(packed, k, lanes);
    } else {
        fisk::for_each_kmer_packed_unchecked_bytewise_simd<Simd>(packed, k, lanes);
    }
    return out;
};

// -------------------------------------------------------------------------------------------------
//     Checks
// -------------------------------------------------------------------------------------------------

// All checks of kmer_extract/common.hpp for the function `collect` for unchecked or checked input,
// `Checked`, and the forward function `forward`, see check_fw_rc_chunked_all() and
// check_fw_rc_chunked_forward_unchanged().
template <bool Checked, typename Collect, typename Forward>
inline void check_fw_rc_packed(Collect const& collect, Forward const& forward)
{
    using fisk::Encoding;
    using fisk::Layout;
    using ChunkSizes = FwRcPackedChunkSizes;
    check_fw_rc_chunked_all<Checked, ChunkSizes>(collect);
    check_fw_rc_chunked_forward_unchanged<Encoding::kACGT, Layout::kMSB, Checked, ChunkSizes>(
        collect, forward
    );
    check_fw_rc_chunked_forward_unchanged<Encoding::kACGT, Layout::kLSB, Checked, ChunkSizes>(
        collect, forward
    );
}

// A packed sequence with validity bits of a type of the user's, which holds a
// PackedSequenceWithValidity, and whose sequence() returns an lvalue reference to the sequence
// without the validity bits, as that of PackedSequenceWithValidity does, see
// fisk::PackedSequenceWithValidityType.
template <fisk::Encoding E, fisk::Layout L>
struct UserPackedSequenceWithValidity
{
    static constexpr fisk::Encoding encoding = E;
    static constexpr fisk::Layout layout = L;

    fisk::PackedSequenceWithValidity<E, L> packed;

    std::span<std::uint8_t const> codes() const noexcept
    {
        return packed.codes();
    }

    std::size_t length() const noexcept
    {
        return packed.length();
    }

    std::span<std::uint8_t const> validity() const noexcept
    {
        return packed.validity();
    }

    fisk::PackedSequence<E, L> const& sequence() const noexcept
    {
        return packed.sequence();
    }
};

// Checks the function under test, `run(packed, k, callback)` with a callback of single pairs of
// k-mers, for unchecked or checked input, `Checked`, on sequences packed with their validity as a
// UserPackedSequenceWithValidity, against the oracle, on some of the sequences around the ends of
// the chunks, see fw_rc_chunk_edge_sequences().
template <bool Checked, typename Run>
inline void check_fw_rc_packed_user_sequence(Run const& run)
{
    constexpr fisk::Encoding E = fisk::Encoding::kACGT;
    constexpr fisk::Layout L = fisk::Layout::kMSB;
    auto const& seqs = fw_rc_chunk_edge_sequences();
    for (std::size_t i = 0; i < seqs.size(); i += 7) {
        UserPackedSequenceWithValidity<E, L> const user{pack_for_fw_rc<E, L, true>(seqs[i])};
        check_fw_rc_oracle_runs<E, L, Checked>(seqs[i], [&](std::size_t k) {
            std::vector<FwRcKmers> runs(1);
            run(user, k, FwRcKmerCollector<E, L>{&runs[0]});
            return runs;
        });
    }
}

// The scalar function for unchecked or checked input, `Checked`, under the conventions of `E` and
// `L`, with the chunk size `ChunkSize`, called as `run(seq, k, callback, buffers...)` with a
// callback of single pairs of k-mers, on `seq` packed, see check_fw_rc_chunked_nested().
template <bool Checked, fisk::Encoding E, fisk::Layout L, std::size_t ChunkSize>
inline constexpr auto fw_rc_packed_scalar_pairs_run = [](
    std::string const& seq, std::size_t k, auto const& callback, auto&... buffers
) {
    auto const packed = pack_for_fw_rc<E, L, Checked>(seq);
    fw_rc_packed_scalar_run<Checked, ChunkSize>(packed, k, callback, buffers...);
};

// The same for the function of the arch `Simd`.
template <
    fisk::SimdArch Simd, bool Checked, fisk::Encoding E, fisk::Layout L, std::size_t ChunkSize
>
inline constexpr auto fw_rc_packed_simd_pairs_run = [](
    std::string const& seq, std::size_t k, auto const& callback, auto&... buffers
) {
    auto const packed = pack_for_fw_rc<E, L, Checked>(seq);
    fw_rc_packed_simd_run<Simd, Checked, ChunkSize>(
        packed, k, FwRcLaneCallback<std::remove_cvref_t<decltype(callback)>>{callback},
        buffers...
    );
};

// The nested call and the buffers of the scalar function for unchecked or checked input,
// `Checked`, under the conventions of `E` and `L`, with the chunk size `ChunkSize`, see
// check_fw_rc_chunked_nested() and check_fw_rc_chunked_buffers().
template <bool Checked, fisk::Encoding E, fisk::Layout L, std::size_t ChunkSize>
inline void check_fw_rc_packed_scalar_buffers()
{
    auto const& run = fw_rc_packed_scalar_pairs_run<Checked, E, L, ChunkSize>;
    FwRcChunkedBuffers<E, L, Checked, true> buffers;
    buffers.apply([&](auto&... b) {
        check_fw_rc_chunked_nested<E, L, Checked>(run, b...);
    });
    check_fw_rc_chunked_buffers<E, L, Checked, true, ChunkSize>(run);
}

// The same for the function of the arch `Simd`.
template <
    fisk::SimdArch Simd, bool Checked, fisk::Encoding E, fisk::Layout L, std::size_t ChunkSize
>
inline void check_fw_rc_packed_simd_buffers()
{
    auto const& run = fw_rc_packed_simd_pairs_run<Simd, Checked, E, L, ChunkSize>;
    FwRcChunkedBuffers<E, L, Checked, true> buffers;
    buffers.apply([&](auto&... b) {
        check_fw_rc_chunked_nested<E, L, Checked>(run, b...);
    });
    check_fw_rc_chunked_buffers<E, L, Checked, true, ChunkSize>(run);
}

// New buffers of the scalar function and of the function of the arch `Simd` for unchecked or
// checked input, `Checked`, with ACGT in kMSB and chunks of 32, 64, and 96 nucleotides, see
// check_fw_rc_chunked_fresh_buffers().
template <bool Checked>
inline void check_fw_rc_packed_scalar_fresh_buffers()
{
    constexpr fisk::Encoding E = fisk::Encoding::kACGT;
    constexpr fisk::Layout L = fisk::Layout::kMSB;
    check_fw_rc_chunked_fresh_buffers<E, L, Checked, true, 32>(
        fw_rc_packed_scalar_pairs_run<Checked, E, L, 32>
    );
    check_fw_rc_chunked_fresh_buffers<E, L, Checked, true, 64>(
        fw_rc_packed_scalar_pairs_run<Checked, E, L, 64>
    );
    check_fw_rc_chunked_fresh_buffers<E, L, Checked, true, 96>(
        fw_rc_packed_scalar_pairs_run<Checked, E, L, 96>
    );
}

template <fisk::SimdArch Simd, bool Checked>
inline void check_fw_rc_packed_simd_fresh_buffers()
{
    constexpr fisk::Encoding E = fisk::Encoding::kACGT;
    constexpr fisk::Layout L = fisk::Layout::kMSB;
    check_fw_rc_chunked_fresh_buffers<E, L, Checked, true, 32>(
        fw_rc_packed_simd_pairs_run<Simd, Checked, E, L, 32>
    );
    check_fw_rc_chunked_fresh_buffers<E, L, Checked, true, 64>(
        fw_rc_packed_simd_pairs_run<Simd, Checked, E, L, 64>
    );
    check_fw_rc_chunked_fresh_buffers<E, L, Checked, true, 96>(
        fw_rc_packed_simd_pairs_run<Simd, Checked, E, L, 96>
    );
}

// The checks above for the scalar function and for the function of the arch `Simd`: through
// check_fw_rc_packed(), the nested call and the buffers with ACGT in kMSB with chunks of 32
// nucleotides, and with ACTG in kLSB with chunks of 64, the call form without a chunk size, see
// check_fw_rc_chunked_default_chunk_size(), the validity bits alone, see
// check_fw_rc_chunked_invalid_in_validity_only(), and a packed sequence of the user's, see
// check_fw_rc_packed_user_sequence().
template <bool Checked>
inline void check_fw_rc_packed_scalar()
{
    using fisk::Encoding;
    using fisk::Layout;
    constexpr Encoding E = Encoding::kACGT;
    constexpr Layout L = Layout::kMSB;
    check_fw_rc_packed<Checked>(
        fw_rc_packed_scalar_chunked<Checked>, forward_packed_scalar<Checked>
    );
    check_fw_rc_packed_scalar_buffers<Checked, E, L, 32>();
    check_fw_rc_packed_scalar_buffers<Checked, Encoding::kACTG, Layout::kLSB, 64>();
    check_fw_rc_chunked_default_chunk_size<E, L, Checked, fisk::kDefaultPackedChunkSize>(
        [](std::string const& seq, std::size_t k, auto const& callback) {
            auto const packed = pack_for_fw_rc<E, L, Checked>(seq);
            if constexpr (Checked) {
                fisk::for_each_kmer_fw_rc_packed_checked_bytewise_scalar(packed, k, callback);
            } else {
                fisk::for_each_kmer_fw_rc_packed_unchecked_bytewise_scalar(packed, k, callback);
            }
        }
    );
    check_fw_rc_chunked_invalid_in_validity_only<E, L, Checked>(
        fw_rc_packed_scalar_run<Checked, 32>
    );
    check_fw_rc_packed_user_sequence<Checked>(fw_rc_packed_scalar_run<Checked, 32>);
}

template <fisk::SimdArch Simd, bool Checked>
inline void check_fw_rc_packed_simd()
{
    using fisk::Encoding;
    using fisk::Layout;
    constexpr Encoding E = Encoding::kACGT;
    constexpr Layout L = Layout::kMSB;
    check_fw_rc_packed<Checked>(
        fw_rc_packed_simd_chunked<Simd, Checked>, forward_packed_simd<Simd, Checked>
    );
    check_fw_rc_packed_simd_buffers<Simd, Checked, E, L, 32>();
    check_fw_rc_packed_simd_buffers<Simd, Checked, Encoding::kACTG, Layout::kLSB, 64>();
    check_fw_rc_chunked_default_chunk_size<E, L, Checked, fisk::kDefaultPackedChunkSize>(
        [](std::string const& seq, std::size_t k, auto const& callback) {
            auto const packed = pack_for_fw_rc<E, L, Checked>(seq);
            FwRcLaneCallback<std::remove_cvref_t<decltype(callback)>> const lanes{callback};
            if constexpr (Checked) {
                fisk::for_each_kmer_fw_rc_packed_checked_bytewise_simd<Simd>(packed, k, lanes);
            } else {
                fisk::for_each_kmer_fw_rc_packed_unchecked_bytewise_simd<Simd>(packed, k, lanes);
            }
        }
    );
    auto const run = [](auto const& packed, std::size_t k, auto const& callback) {
        fw_rc_packed_simd_run<Simd, Checked, 32>(
            packed, k, FwRcLaneCallback<std::remove_cvref_t<decltype(callback)>>{callback}
        );
    };
    check_fw_rc_chunked_invalid_in_validity_only<E, L, Checked>(run);
    check_fw_rc_packed_user_sequence<Checked>(run);
}
