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
#include "fisk/spaced_kmer_extract/ascii_chunked_simd.hpp"
#include "spaced_kmer_extract/chunked_fw_rc_common.hpp"
#include "spaced_kmer_extract/common.hpp"
#include "spaced_kmer_extract/packed_fw_rc_common.hpp"
#include "testing.hpp"

using namespace fisk;

// The functions for the spaced k-mers of both strands from unchecked ASCII input of
// ascii_chunked_simd.hpp, which pack the sequence chunk by chunk with the complement of each
// chunk, for spans up to 32. The tests of the functions are split into this file, _checked.cpp and
// _wide.cpp, so that each compiles with less memory.

// =================================================================================================
//     Helpers
// =================================================================================================

using ChunkSizes = SpacedFwRcAsciiChunkSizes;

// Checks the functions with the kernel `Kernel` in `L`: against the oracle, around the ends of
// the chunks, with the default chunk size, the symmetry of the strands, the masks with their mirror
// image, the forward spaced k-mers, and a nested call.
template <typename Kernel, Layout L>
static void check_kernel()
{
    constexpr Encoding E = Encoding::kACGT;
    using Family = FwRcAsciiSimdFamily<Kernel>;
    FwRcChunkedCollect<Family, false, kNarrowMaxSpan> const collect;
    auto const& mask_sets = fw_rc_chunked_mask_sets();
    auto const seqs = fw_rc_ascii_unchecked_spaced_sequences(false);
    check_spaced_fw_rc_chunked_oracle<E, L, false, ChunkSizes>(collect, mask_sets, seqs);
    check_spaced_fw_rc_chunked_edges<E, L, false, ChunkSizes>(collect, fw_rc_asymmetric_masks());
    check_spaced_fw_rc_chunked_default<E, L, false, kDefaultAsciiChunkSize>(collect, mask_sets);
    check_spaced_fw_rc_chunked_symmetry<E, L, false, ChunkSizes>(collect, mask_sets, seqs);
    check_spaced_fw_rc_chunked_mirror<E, L, false, ChunkSizes>(
        collect, fw_rc_single_masks(mask_sets), seqs
    );
    check_spaced_fw_rc_chunked_forward_unchanged<E, L, ChunkSizes>(
        collect, FwRcChunkedForward<Family, false, kNarrowMaxSpan>{}, mask_sets, seqs
    );
    check_spaced_fw_rc_chunked_nested<Family, false, kNarrowMaxSpan, E, L>(
        {"110111", "101011", "111001"}
    );
}

// Each arch with the butterfly kernel in one layout, and with the block shift kernel in the other
// in test_ascii_chunked_simd_fw_rc_checked.cpp.
template <SimdArch Simd>
static void check_arch()
{
    check_kernel<BitExtractKernelButterfly<Simd>, Layout::kMSB>();
}

// =================================================================================================
//     for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_simd()
// =================================================================================================

TEST(SpacedKmerExtractAsciiChunkedSimdFwRc, UncheckedScalar)
{
    check_arch<SimdScalar>();
}

#if defined(FISK_HAS_SSE2)
TEST(SpacedKmerExtractAsciiChunkedSimdFwRc, UncheckedSse2)
{
    check_arch<SimdSSE2>();
}
#endif

#if defined(FISK_HAS_AVX2)
TEST(SpacedKmerExtractAsciiChunkedSimdFwRc, UncheckedAvx2)
{
    check_arch<SimdAVX2>();
}
#endif

#if defined(FISK_HAS_AVX512)
TEST(SpacedKmerExtractAsciiChunkedSimdFwRc, UncheckedAvx512)
{
    check_arch<SimdAVX512>();
}
#endif

#if defined(FISK_HAS_NEON)
TEST(SpacedKmerExtractAsciiChunkedSimdFwRc, UncheckedNeon)
{
    check_arch<SimdNEON>();
}
#endif

#if defined(FISK_HAS_BMI2)
TEST(SpacedKmerExtractAsciiChunkedSimdFwRc, UncheckedPext)
{
    check_kernel<BitExtractKernelPext, Layout::kLSB>();
}
#endif
