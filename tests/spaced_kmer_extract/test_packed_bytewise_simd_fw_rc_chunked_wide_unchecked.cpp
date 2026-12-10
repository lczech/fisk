#include <cstddef>

#include "fisk/bit_extract/simd.hpp"
#include "fisk/core/types.hpp"
#include "fisk/simd/avx2.hpp"
#include "fisk/simd/avx512.hpp"
#include "fisk/simd/neon.hpp"
#include "fisk/simd/scalar.hpp"
#include "fisk/simd/sse2.hpp"
#include "fisk/spaced_kmer_extract/packed_bytewise_simd.hpp"
#include "spaced_kmer_extract/chunked_fw_rc_common.hpp"
#include "testing.hpp"

using namespace fisk;

// The functions for the spaced k-mers of both strands from unchecked packed input of
// packed_bytewise_simd.hpp, for spans above 32, and their errors, see
// test_packed_bytewise_simd_fw_rc_chunked_unchecked.cpp for spans up to 32, and _wide_checked.cpp
// for checked input.

// =================================================================================================
//     Helpers
// =================================================================================================

// Checks the functions with the kernel `Kernel`, in the other layout than in _wide_checked.cpp,
// see check_spaced_fw_rc_chunked_wide().
template <typename Kernel, Layout L = Layout::kLSB>
static void check_kernel()
{
    check_spaced_fw_rc_chunked_wide<
        FwRcPackedSimdFamily<Kernel>, false, SpacedFwRcPackedChunkSizes, kDefaultPackedChunkSize, L
    >();
}

// =================================================================================================
//     for_each_spaced_kmer_fw_rc_packed_unchecked_bytewise_simd()
// =================================================================================================

TEST(SpacedKmerExtractPackedBytewiseSimdFwRcChunked, UncheckedWideScalar)
{
    check_kernel<BitExtractKernelButterfly<SimdScalar>>();
}

#if defined(FISK_HAS_SSE2)
TEST(SpacedKmerExtractPackedBytewiseSimdFwRcChunked, UncheckedWideSse2)
{
    check_kernel<BitExtractKernelButterfly<SimdSSE2>>();
}
#endif

#if defined(FISK_HAS_AVX2)
TEST(SpacedKmerExtractPackedBytewiseSimdFwRcChunked, UncheckedWideAvx2)
{
    check_kernel<BitExtractKernelButterfly<SimdAVX2>>();
}
#endif

#if defined(FISK_HAS_AVX512)
TEST(SpacedKmerExtractPackedBytewiseSimdFwRcChunked, UncheckedWideAvx512)
{
    check_kernel<BitExtractKernelButterfly<SimdAVX512>>();
}
#endif

#if defined(FISK_HAS_NEON)
TEST(SpacedKmerExtractPackedBytewiseSimdFwRcChunked, UncheckedWideNeon)
{
    check_kernel<BitExtractKernelButterfly<SimdNEON>>();
}
#endif

#if defined(FISK_HAS_BMI2)
TEST(SpacedKmerExtractPackedBytewiseSimdFwRcChunked, UncheckedWidePext)
{
    check_kernel<BitExtractKernelPext, Layout::kMSB>();
}
#endif

// =================================================================================================
//     Errors
// =================================================================================================

TEST(SpacedKmerExtractPackedBytewiseSimdFwRcChunked, UncheckedErrorContract)
{
    check_spaced_fw_rc_chunked_throws<
        FwRcPackedSimdFamily<BitExtractKernelButterfly<SimdScalar>>, false, 128
    >();
}
