#include "fisk/bit_extract/simd.hpp"
#include "fisk/core/types.hpp"
#include "fisk/simd/avx2.hpp"
#include "fisk/simd/avx512.hpp"
#include "fisk/simd/neon.hpp"
#include "fisk/simd/scalar.hpp"
#include "fisk/simd/sse2.hpp"
#include "fisk/spaced_kmer_extract/ascii_chunked_simd.hpp"
#include "spaced_kmer_extract/chunked_fw_rc_common.hpp"
#include "spaced_kmer_extract/common.hpp"
#include "spaced_kmer_extract/packed_fw_rc_common.hpp"
#include "testing.hpp"

using namespace fisk;

// The functions for the spaced k-mers of both strands from ASCII input of ascii_chunked_simd.hpp,
// with Encoding::kACTG, whose complement buffers differ from those of Encoding::kACGT, see
// test_ascii_chunked_simd_fw_rc_checked.cpp and _unchecked.cpp for the other checks: each arch with
// the butterfly kernel, unchecked in kLSB and checked in kMSB, for spans up to 32, through the
// overload for a std::span of masks with `mask_idx` only.

// =================================================================================================
//     Helpers
// =================================================================================================

using ChunkSizes = SpacedFwRcAsciiChunkSizes;

// Checks the functions with the kernel `Kernel` for unchecked or checked input, `Checked`, in `L`:
// against the oracle and around the ends of the chunks.
template <typename Kernel, bool Checked, Layout L>
static void check_functions()
{
    constexpr Encoding E = Encoding::kACTG;
    using Family = FwRcAsciiSimdFamily<Kernel>;
    FwRcChunkedCollect<Family, Checked, kNarrowMaxSpan, false> const collect;
    auto const seqs = Checked ? fw_rc_checked_spaced_sequences(false)
        : Family::kPacked ? fw_rc_unchecked_spaced_sequences(false)
        : fw_rc_ascii_unchecked_spaced_sequences(false);
    check_spaced_fw_rc_chunked_oracle<E, L, Checked, ChunkSizes>(
        collect, fw_rc_chunked_mask_sets(), seqs
    );
    check_spaced_fw_rc_chunked_edges<E, L, Checked, ChunkSizes>(collect, fw_rc_asymmetric_masks());
}

template <SimdArch Simd>
static void check_arch()
{
    check_functions<BitExtractKernelButterfly<Simd>, false, Layout::kLSB>();
    check_functions<BitExtractKernelButterfly<Simd>, true, Layout::kMSB>();
}

// =================================================================================================
//     Tests
// =================================================================================================

TEST(SpacedKmerExtractAsciiChunkedSimdFwRc, ActgScalar)
{
    check_arch<SimdScalar>();
}

#if defined(FISK_HAS_SSE2)
TEST(SpacedKmerExtractAsciiChunkedSimdFwRc, ActgSse2)
{
    check_arch<SimdSSE2>();
}
#endif

#if defined(FISK_HAS_AVX2)
TEST(SpacedKmerExtractAsciiChunkedSimdFwRc, ActgAvx2)
{
    check_arch<SimdAVX2>();
}
#endif

#if defined(FISK_HAS_AVX512)
TEST(SpacedKmerExtractAsciiChunkedSimdFwRc, ActgAvx512)
{
    check_arch<SimdAVX512>();
}
#endif

#if defined(FISK_HAS_NEON)
TEST(SpacedKmerExtractAsciiChunkedSimdFwRc, ActgNeon)
{
    check_arch<SimdNEON>();
}
#endif
