#include "fisk/core/types.hpp"
#include "fisk/simd/avx2.hpp"
#include "fisk/simd/avx512.hpp"
#include "fisk/simd/neon.hpp"
#include "fisk/simd/scalar.hpp"
#include "fisk/simd/sse2.hpp"
#include "kmer_extract/packed_bytewise_fw_rc_common.hpp"
#include "testing.hpp"

using namespace fisk;

// The extraction of the k-mers of both strands by the loops of packed_bytewise_simd.hpp in the
// LSB Layout, see check_fw_rc_packed_simd_arch() (kmer_extract/packed_bytewise_fw_rc_common.hpp),
// and test_packed_bytewise_simd.cpp for the forward k-mers. A file of its own, as its checks
// compile the loops once more for each arch.

// =================================================================================================
//     Archs
// =================================================================================================

TEST(KmerExtractPackedBytewiseSimdFwRc, ScalarLsb)
{
    check_fw_rc_packed_simd_arch<SimdScalar, Layout::kLSB>();
}

#if defined(FISK_HAS_SSE2)
TEST(KmerExtractPackedBytewiseSimdFwRc, Sse2Lsb)
{
    check_fw_rc_packed_simd_arch<SimdSSE2, Layout::kLSB>();
}
#endif

#if defined(FISK_HAS_AVX2)
TEST(KmerExtractPackedBytewiseSimdFwRc, Avx2Lsb)
{
    check_fw_rc_packed_simd_arch<SimdAVX2, Layout::kLSB>();
}
#endif

#if defined(FISK_HAS_AVX512)
TEST(KmerExtractPackedBytewiseSimdFwRc, Avx512Lsb)
{
    check_fw_rc_packed_simd_arch<SimdAVX512, Layout::kLSB>();
}
#endif

#if defined(FISK_HAS_NEON)
TEST(KmerExtractPackedBytewiseSimdFwRc, NeonLsb)
{
    check_fw_rc_packed_simd_arch<SimdNEON, Layout::kLSB>();
}
#endif
