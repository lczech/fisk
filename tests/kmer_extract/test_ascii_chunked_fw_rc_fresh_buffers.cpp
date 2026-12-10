#include "fisk/simd/avx2.hpp"
#include "fisk/simd/avx512.hpp"
#include "fisk/simd/neon.hpp"
#include "fisk/simd/scalar.hpp"
#include "fisk/simd/sse2.hpp"
#include "kmer_extract/ascii_chunked_fw_rc_common.hpp"
#include "testing.hpp"

using namespace fisk;

// The extraction of the k-mers of both strands by the functions of ascii_chunked_scalar.hpp and ascii_chunked_simd.hpp
// with buffers that have not been used before, see check_fw_rc_chunked_fresh_buffers()
// (kmer_extract/common.hpp).

TEST(KmerExtractAsciiChunkedFwRcFreshBuffers, Scalar)
{
    check_fw_rc_ascii_scalar_fresh_buffers<false>();
    check_fw_rc_ascii_scalar_fresh_buffers<true>();
}

TEST(KmerExtractAsciiChunkedFwRcFreshBuffers, SimdScalar)
{
    check_fw_rc_ascii_simd_fresh_buffers<SimdScalar, false>();
    check_fw_rc_ascii_simd_fresh_buffers<SimdScalar, true>();
}

#if defined(FISK_HAS_SSE2)
TEST(KmerExtractAsciiChunkedFwRcFreshBuffers, Sse2)
{
    check_fw_rc_ascii_simd_fresh_buffers<SimdSSE2, false>();
    check_fw_rc_ascii_simd_fresh_buffers<SimdSSE2, true>();
}
#endif

#if defined(FISK_HAS_AVX2)
TEST(KmerExtractAsciiChunkedFwRcFreshBuffers, Avx2)
{
    check_fw_rc_ascii_simd_fresh_buffers<SimdAVX2, false>();
    check_fw_rc_ascii_simd_fresh_buffers<SimdAVX2, true>();
}
#endif

#if defined(FISK_HAS_AVX512)
TEST(KmerExtractAsciiChunkedFwRcFreshBuffers, Avx512)
{
    check_fw_rc_ascii_simd_fresh_buffers<SimdAVX512, false>();
    check_fw_rc_ascii_simd_fresh_buffers<SimdAVX512, true>();
}
#endif

#if defined(FISK_HAS_NEON)
TEST(KmerExtractAsciiChunkedFwRcFreshBuffers, Neon)
{
    check_fw_rc_ascii_simd_fresh_buffers<SimdNEON, false>();
    check_fw_rc_ascii_simd_fresh_buffers<SimdNEON, true>();
}
#endif
