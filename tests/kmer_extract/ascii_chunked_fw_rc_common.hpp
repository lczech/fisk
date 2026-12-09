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
// test_ascii_chunked_{scalar,simd}_fw_rc_unchecked.cpp and _checked.cpp, as each compiles the
// loops of test_packed_bytewise_{scalar,simd}_fw_rc.cpp once more. See
// test_ascii_chunked_scalar_unchecked.cpp, test_ascii_chunked_scalar_checked.cpp, and
// test_ascii_chunked_simd.cpp for the forward k-mers.

// -------------------------------------------------------------------------------------------------
//     Scalar
// -------------------------------------------------------------------------------------------------

// The function for unchecked or checked input, `Checked`, as a `collect` for the checks of
// kmer_extract/common.hpp, in both callback forms.
template <bool Checked>
inline constexpr auto fw_rc_ascii_scalar = []<
    fisk::Encoding E, fisk::Layout L, std::size_t ChunkSize
>(std::string const& seq, std::size_t k) {
    fisk::WordEncoderButterfly<E, L> const encoder;
    auto const run_ = [&](auto const& callback) {
        if constexpr (Checked) {
            fisk::for_each_kmer_fw_rc_ascii_checked_chunked_scalar<ChunkSize>(
                seq, k, encoder, callback
            );
        } else {
            fisk::for_each_kmer_fw_rc_ascii_unchecked_chunked_scalar<ChunkSize>(
                seq, k, encoder, callback
            );
        }
    };
    std::vector<FwRcKmers> runs(2);
    run_(FwRcKmerCollector<E, L>{&runs[0]});
    runs[1].with_positions = false;
    run_(FwRcKmerValueCollector<E, L>{&runs[1]});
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

// The function of the arch `Simd` for unchecked or checked input, `Checked`, as a `collect` for the
// checks of kmer_extract/common.hpp: with the vectors as they come, which follow each other without
// gaps for chunk sizes that are multiples of 32, and with the pairs of single k-mers of their valid
// lanes, in both callback forms.
template <fisk::SimdArch Simd, bool Checked>
inline constexpr auto fw_rc_ascii_simd = []<
    fisk::Encoding E, fisk::Layout L, std::size_t ChunkSize
>(std::string const& seq, std::size_t k) {
    fisk::WordEncoderButterfly<E, L> const encoder;
    auto const run_ = [&](auto const& callback) {
        if constexpr (Checked) {
            fisk::for_each_kmer_fw_rc_ascii_checked_chunked_simd<Simd, ChunkSize>(
                seq, k, encoder, callback
            );
        } else {
            fisk::for_each_kmer_fw_rc_ascii_unchecked_chunked_simd<Simd, ChunkSize>(
                seq, k, encoder, callback
            );
        }
    };
    std::size_t const num_kmers = seq.size() >= k ? seq.size() - k + 1 : 0;
    std::size_t next_pos = 0;
    std::vector<FwRcKmers> runs(3);
    run_(FwRcVectorCollector<Simd>{&runs[0], &next_pos, num_kmers, ChunkSize % 32 == 0});
    run_(FwRcLaneCallback<FwRcKmerCollector<E, L>>{{&runs[1]}});
    runs[2].with_positions = false;
    run_(FwRcLaneCallback<FwRcKmerValueCollector<E, L>>{{&runs[2]}});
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
// check_fw_rc_chunked_forward_unchanged().
template <bool Checked, typename Collect, typename Forward>
inline void check_fw_rc_ascii(Collect const& collect, Forward const& forward)
{
    using fisk::Encoding;
    using fisk::Layout;
    using ChunkSizes = FwRcAsciiChunkSizes;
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
inline void check_fw_rc_ascii_scalar()
{
    check_fw_rc_ascii<Checked>(fw_rc_ascii_scalar<Checked>, forward_ascii_scalar<Checked>);
}

template <fisk::SimdArch Simd, bool Checked>
inline void check_fw_rc_ascii_simd()
{
    check_fw_rc_ascii<Checked>(fw_rc_ascii_simd<Simd, Checked>, forward_ascii_simd<Simd, Checked>);
}
