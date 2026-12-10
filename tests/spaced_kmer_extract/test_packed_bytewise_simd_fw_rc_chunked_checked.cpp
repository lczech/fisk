#include <cstddef>
#include <string>
#include <vector>

#include "fisk/bit_extract/simd.hpp"
#include "fisk/core/types.hpp"
#include "fisk/simd/avx2.hpp"
#include "fisk/simd/avx512.hpp"
#include "fisk/simd/neon.hpp"
#include "fisk/simd/scalar.hpp"
#include "fisk/simd/sse2.hpp"
#include "fisk/spaced_kmer_extract/packed_bytewise_simd.hpp"
#include "spaced_kmer_extract/chunked_fw_rc_common.hpp"
#include "spaced_kmer_extract/common.hpp"
#include "spaced_kmer_extract/packed_fw_rc_common.hpp"
#include "testing.hpp"

using namespace fisk;

// The functions for the spaced k-mers of both strands from checked packed input of
// packed_bytewise_simd.hpp, which run the loop chunk by chunk, for spans up to 32, see
// test_packed_bytewise_simd_fw_rc_checked.cpp for the loop itself. The tests of the functions
// are split into this file, _chunked_unchecked.cpp and _chunked_wide.cpp, so that each compiles
// with less memory.

// =================================================================================================
//     Helpers
// =================================================================================================

using ChunkSizes = SpacedFwRcPackedChunkSizes;

// Checks the functions with the kernel `Kernel` in `L`: against the oracle, around the ends of
// the chunks, with the default chunk size, the symmetry of the strands, the masks with their mirror
// image, the forward spaced k-mers, and a nested call.
template <typename Kernel, Layout L>
static void check_kernel()
{
    constexpr Encoding E = Encoding::kACGT;
    using Family = FwRcPackedSimdFamily<Kernel>;
    FwRcChunkedCollect<Family, true, kNarrowMaxSpan> const collect;
    auto const& mask_sets = fw_rc_chunked_mask_sets();
    auto const seqs = fw_rc_checked_spaced_sequences(false);
    check_spaced_fw_rc_chunked_oracle<E, L, true, ChunkSizes>(collect, mask_sets, seqs);
    check_spaced_fw_rc_chunked_edges<E, L, true, ChunkSizes>(collect, fw_rc_asymmetric_masks());
    check_spaced_fw_rc_chunked_default<E, L, true, kDefaultPackedChunkSize>(collect, mask_sets);
    check_spaced_fw_rc_chunked_symmetry<E, L, true, ChunkSizes>(collect, mask_sets, seqs);
    check_spaced_fw_rc_chunked_mirror<E, L, true, ChunkSizes>(
        collect, fw_rc_single_masks(mask_sets), seqs
    );
    check_spaced_fw_rc_chunked_forward_unchanged<E, L, ChunkSizes>(
        collect, FwRcChunkedForward<Family, true, kNarrowMaxSpan>{}, mask_sets, seqs
    );
    check_spaced_fw_rc_chunked_nested<Family, true, kNarrowMaxSpan, E, L>(
        {"110111", "101011", "111001"}
    );
}

// Each arch with the block shift kernel in one layout, and with the butterfly kernel in the other
// in test_packed_bytewise_simd_fw_rc_chunked_unchecked.cpp.
template <SimdArch Simd>
static void check_arch()
{
    check_kernel<BitExtractKernelBlockShift<Simd>, Layout::kMSB>();
}

// =================================================================================================
//     for_each_spaced_kmer_fw_rc_packed_checked_bytewise_simd()
// =================================================================================================

TEST(SpacedKmerExtractPackedBytewiseSimdFwRcChunked, CheckedScalar)
{
    check_arch<SimdScalar>();
}

#if defined(FISK_HAS_SSE2)
TEST(SpacedKmerExtractPackedBytewiseSimdFwRcChunked, CheckedSse2)
{
    check_arch<SimdSSE2>();
}
#endif

#if defined(FISK_HAS_AVX2)
TEST(SpacedKmerExtractPackedBytewiseSimdFwRcChunked, CheckedAvx2)
{
    check_arch<SimdAVX2>();
}
#endif

#if defined(FISK_HAS_AVX512)
TEST(SpacedKmerExtractPackedBytewiseSimdFwRcChunked, CheckedAvx512)
{
    check_arch<SimdAVX512>();
}
#endif

#if defined(FISK_HAS_NEON)
TEST(SpacedKmerExtractPackedBytewiseSimdFwRcChunked, CheckedNeon)
{
    check_arch<SimdNEON>();
}
#endif

#if defined(FISK_HAS_BMI2)
TEST(SpacedKmerExtractPackedBytewiseSimdFwRcChunked, CheckedPext)
{
    check_kernel<BitExtractKernelPext, Layout::kLSB>();
}
#endif
