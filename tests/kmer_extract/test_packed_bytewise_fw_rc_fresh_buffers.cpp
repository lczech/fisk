#include "fisk/simd/avx2.hpp"
#include "fisk/simd/avx512.hpp"
#include "fisk/simd/neon.hpp"
#include "fisk/simd/scalar.hpp"
#include "fisk/simd/sse2.hpp"
#include "kmer_extract/packed_bytewise_fw_rc_chunked_common.hpp"
#include "testing.hpp"

using namespace fisk;

// The extraction of the k-mers of both strands by the functions of packed_bytewise_scalar.hpp and packed_bytewise_simd.hpp
// with buffers that have not been used before, see check_fw_rc_chunked_fresh_buffers()
// (kmer_extract/common.hpp).

TEST(KmerExtractPackedBytewiseFwRcFreshBuffers, Scalar)
{
    check_fw_rc_packed_scalar_fresh_buffers<false>();
    check_fw_rc_packed_scalar_fresh_buffers<true>();
}

TEST(KmerExtractPackedBytewiseFwRcFreshBuffers, SimdScalar)
{
    check_fw_rc_packed_simd_fresh_buffers<SimdScalar, false>();
    check_fw_rc_packed_simd_fresh_buffers<SimdScalar, true>();
}

#if defined(FISK_HAS_SSE2)
TEST(KmerExtractPackedBytewiseFwRcFreshBuffers, Sse2)
{
    check_fw_rc_packed_simd_fresh_buffers<SimdSSE2, false>();
    check_fw_rc_packed_simd_fresh_buffers<SimdSSE2, true>();
}
#endif

#if defined(FISK_HAS_AVX2)
TEST(KmerExtractPackedBytewiseFwRcFreshBuffers, Avx2)
{
    check_fw_rc_packed_simd_fresh_buffers<SimdAVX2, false>();
    check_fw_rc_packed_simd_fresh_buffers<SimdAVX2, true>();
}
#endif

#if defined(FISK_HAS_AVX512)
TEST(KmerExtractPackedBytewiseFwRcFreshBuffers, Avx512)
{
    check_fw_rc_packed_simd_fresh_buffers<SimdAVX512, false>();
    check_fw_rc_packed_simd_fresh_buffers<SimdAVX512, true>();
}
#endif

#if defined(FISK_HAS_NEON)
TEST(KmerExtractPackedBytewiseFwRcFreshBuffers, Neon)
{
    check_fw_rc_packed_simd_fresh_buffers<SimdNEON, false>();
    check_fw_rc_packed_simd_fresh_buffers<SimdNEON, true>();
}
#endif
