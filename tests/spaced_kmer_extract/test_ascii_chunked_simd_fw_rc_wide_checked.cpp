#include <cstddef>

#include "fisk/bit_extract/simd.hpp"
#include "fisk/core/types.hpp"
#include "fisk/simd/avx2.hpp"
#include "fisk/simd/avx512.hpp"
#include "fisk/simd/neon.hpp"
#include "fisk/simd/scalar.hpp"
#include "fisk/simd/sse2.hpp"
#include "fisk/spaced_kmer_extract/ascii_chunked_simd.hpp"
#include "spaced_kmer_extract/chunked_fw_rc_common.hpp"
#include "testing.hpp"

using namespace fisk;

// The functions for the spaced k-mers of both strands from checked ASCII input of
// ascii_chunked_simd.hpp, for spans above 32, and their errors, see
// test_ascii_chunked_simd_fw_rc_checked.cpp for spans up to 32, and _wide_unchecked.cpp for
// unchecked input. The archs are split into this file and _wide_checked_avx.cpp, so that each
// compiles with less memory.

// =================================================================================================
//     Helpers
// =================================================================================================

// Checks the functions with the kernel `Kernel`, in the other layout than in _wide_unchecked.cpp,
// see check_spaced_fw_rc_chunked_wide().
template <typename Kernel, Layout L = Layout::kMSB>
static void check_kernel()
{
    check_spaced_fw_rc_chunked_wide<
        FwRcAsciiSimdFamily<Kernel>, true, SpacedFwRcAsciiChunkSizes, kDefaultAsciiChunkSize, L
    >();
}

// =================================================================================================
//     for_each_spaced_kmer_fw_rc_ascii_checked_chunked_simd()
// =================================================================================================

TEST(SpacedKmerExtractAsciiChunkedSimdFwRc, CheckedWideScalar)
{
    check_kernel<BitExtractKernelButterfly<SimdScalar>>();
}

#if defined(FISK_HAS_SSE2)
TEST(SpacedKmerExtractAsciiChunkedSimdFwRc, CheckedWideSse2)
{
    check_kernel<BitExtractKernelButterfly<SimdSSE2>>();
}
#endif

#if defined(FISK_HAS_NEON)
TEST(SpacedKmerExtractAsciiChunkedSimdFwRc, CheckedWideNeon)
{
    check_kernel<BitExtractKernelButterfly<SimdNEON>>();
}
#endif

#if defined(FISK_HAS_BMI2)
TEST(SpacedKmerExtractAsciiChunkedSimdFwRc, CheckedWidePext)
{
    check_kernel<BitExtractKernelPext, Layout::kLSB>();
}
#endif

// =================================================================================================
//     Errors
// =================================================================================================

TEST(SpacedKmerExtractAsciiChunkedSimdFwRc, CheckedErrorContract)
{
    check_spaced_fw_rc_chunked_throws<
        FwRcAsciiSimdFamily<BitExtractKernelButterfly<SimdScalar>>, true, 128
    >();
}
