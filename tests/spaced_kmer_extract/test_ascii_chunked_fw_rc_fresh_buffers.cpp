#include "fisk/bit_extract/bit_extract.hpp"
#include "fisk/bit_extract/simd.hpp"
#include "fisk/core/types.hpp"
#include "fisk/simd/avx2.hpp"
#include "fisk/simd/avx512.hpp"
#include "fisk/simd/neon.hpp"
#include "fisk/simd/scalar.hpp"
#include "fisk/simd/sse2.hpp"
#include "spaced_kmer_extract/chunked_fw_rc_common.hpp"
#include "testing.hpp"

using namespace fisk;

// The functions for the spaced k-mers of both strands of ascii_chunked_scalar.hpp and
// ascii_chunked_simd.hpp with buffers that have not been used before, see
// check_spaced_fw_rc_chunked_fresh_buffers() (spaced_kmer_extract/chunked_fw_rc_common.hpp): the
// scalar functions with the bit loop, and the SIMD functions of each arch with the butterfly
// kernel, unchecked in kMSB and checked in kLSB, and the scalar functions also checked in kLSB for
// a span above 32.

// =================================================================================================
//     Helpers
// =================================================================================================

template <typename Family>
static void check_family()
{
    check_spaced_fw_rc_chunked_fresh_buffers_all<Family, false, Layout::kMSB>();
    check_spaced_fw_rc_chunked_fresh_buffers_all<Family, true, Layout::kLSB>();
}

template <SimdArch Simd>
using SimdFamily = FwRcAsciiSimdFamily<BitExtractKernelButterfly<Simd>>;

// =================================================================================================
//     Fresh Buffers
// =================================================================================================

TEST(SpacedKmerExtractAsciiChunkedFwRcFreshBuffers, Scalar)
{
    check_family<FwRcAsciiScalarFamily<BitExtractBitLoop>>();
}

TEST(SpacedKmerExtractAsciiChunkedFwRcFreshBuffers, ScalarWide)
{
    check_spaced_fw_rc_chunked_fresh_buffers_all<
        FwRcAsciiScalarFamily<BitExtractBitLoop>, true, Layout::kLSB, true
    >();
}

TEST(SpacedKmerExtractAsciiChunkedFwRcFreshBuffers, SimdScalar)
{
    check_family<SimdFamily<SimdScalar>>();
}

#if defined(FISK_HAS_SSE2)
TEST(SpacedKmerExtractAsciiChunkedFwRcFreshBuffers, Sse2)
{
    check_family<SimdFamily<SimdSSE2>>();
}
#endif

#if defined(FISK_HAS_AVX2)
TEST(SpacedKmerExtractAsciiChunkedFwRcFreshBuffers, Avx2)
{
    check_family<SimdFamily<SimdAVX2>>();
}
#endif

#if defined(FISK_HAS_AVX512)
TEST(SpacedKmerExtractAsciiChunkedFwRcFreshBuffers, Avx512)
{
    check_family<SimdFamily<SimdAVX512>>();
}
#endif

#if defined(FISK_HAS_NEON)
TEST(SpacedKmerExtractAsciiChunkedFwRcFreshBuffers, Neon)
{
    check_family<SimdFamily<SimdNEON>>();
}
#endif
