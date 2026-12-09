#pragma once

#include <cstddef>
#include <string>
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
// test_packed_bytewise_{scalar,simd}_fw_rc.cpp chunk by chunk, on the ranges of the sequence. The
// tests are in test_packed_bytewise_scalar_fw_rc_chunked.cpp, and split into
// test_packed_bytewise_simd_fw_rc_chunked_unchecked.cpp and _checked.cpp, as each compiles the
// loops once more for the ranges.

// -------------------------------------------------------------------------------------------------
//     Scalar
// -------------------------------------------------------------------------------------------------

// The function for unchecked or checked input, `Checked`, as a `collect` for the checks of
// kmer_extract/common.hpp, in both callback forms, on `seq` packed with its validity if `Checked`,
// and without otherwise. The function for unchecked input also runs on `seq` packed with its
// validity, which it ignores.
template <bool Checked>
inline constexpr auto fw_rc_packed_scalar = []<
    fisk::Encoding E, fisk::Layout L, std::size_t ChunkSize
>(std::string const& seq, std::size_t k) {
    auto const packed = pack_for_fw_rc<E, L, Checked>(seq);
    auto const run_ = [&](auto const& input, auto const& callback) {
        if constexpr (Checked) {
            fisk::for_each_kmer_fw_rc_packed_checked_bytewise_scalar<ChunkSize>(
                input, k, callback
            );
        } else {
            fisk::for_each_kmer_fw_rc_packed_unchecked_bytewise_scalar<ChunkSize>(
                input, k, callback
            );
        }
    };
    std::vector<FwRcKmers> runs(Checked ? 2 : 3);
    run_(packed, FwRcKmerCollector<E, L>{&runs[0]});
    runs[1].with_positions = false;
    run_(packed, FwRcKmerValueCollector<E, L>{&runs[1]});
    if constexpr (!Checked) {
        run_(pack_for_fw_rc<E, L, true>(seq), FwRcKmerCollector<E, L>{&runs[2]});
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

// The function of the arch `Simd` for unchecked or checked input, `Checked`, as a `collect` for the
// checks of kmer_extract/common.hpp, on `seq` packed as for fw_rc_packed_scalar: with the vectors
// as they come, which follow each other without gaps, as the chunks are multiples of 32, and with
// the pairs of single k-mers of their valid lanes, in both callback forms. The function for
// unchecked input also runs on `seq` packed with its validity, which it ignores.
template <fisk::SimdArch Simd, bool Checked>
inline constexpr auto fw_rc_packed_simd = []<
    fisk::Encoding E, fisk::Layout L, std::size_t ChunkSize
>(std::string const& seq, std::size_t k) {
    auto const packed = pack_for_fw_rc<E, L, Checked>(seq);
    auto const run_ = [&](auto const& input, auto const& callback) {
        if constexpr (Checked) {
            fisk::for_each_kmer_fw_rc_packed_checked_bytewise_simd<Simd, ChunkSize>(
                input, k, callback
            );
        } else {
            fisk::for_each_kmer_fw_rc_packed_unchecked_bytewise_simd<Simd, ChunkSize>(
                input, k, callback
            );
        }
    };
    std::size_t const num_kmers = seq.size() >= k ? seq.size() - k + 1 : 0;
    std::size_t next_pos = 0;
    std::vector<FwRcKmers> runs(Checked ? 3 : 4);
    run_(packed, FwRcVectorCollector<Simd>{&runs[0], &next_pos, num_kmers, true});
    EXPECT_TRUE(next_pos >= num_kmers);
    run_(packed, FwRcLaneCallback<FwRcKmerCollector<E, L>>{{&runs[1]}});
    runs[2].with_positions = false;
    run_(packed, FwRcLaneCallback<FwRcKmerValueCollector<E, L>>{{&runs[2]}});
    if constexpr (!Checked) {
        next_pos = 0;
        run_(
            pack_for_fw_rc<E, L, true>(seq),
            FwRcVectorCollector<Simd>{&runs[3], &next_pos, num_kmers, true}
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

// The checks above for the scalar function and for the function of the arch `Simd`.
template <bool Checked>
inline void check_fw_rc_packed_scalar()
{
    check_fw_rc_packed<Checked>(fw_rc_packed_scalar<Checked>, forward_packed_scalar<Checked>);
}

template <fisk::SimdArch Simd, bool Checked>
inline void check_fw_rc_packed_simd()
{
    check_fw_rc_packed<Checked>(
        fw_rc_packed_simd<Simd, Checked>, forward_packed_simd<Simd, Checked>
    );
}
