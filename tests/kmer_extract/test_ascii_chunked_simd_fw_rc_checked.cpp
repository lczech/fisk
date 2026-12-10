#include "fisk/simd/avx2.hpp"
#include "fisk/simd/avx512.hpp"
#include "fisk/simd/neon.hpp"
#include "fisk/simd/scalar.hpp"
#include "fisk/simd/sse2.hpp"
#include "kmer_extract/ascii_chunked_fw_rc_common.hpp"
#include "testing.hpp"

using namespace fisk;

// The extraction of the k-mers of both strands from checked input by the functions of
// ascii_chunked_simd.hpp, for each arch, see kmer_extract/ascii_chunked_fw_rc_common.hpp.

TEST(KmerExtractAsciiChunkedSimdFwRc, ScalarChecked)
{
    check_fw_rc_ascii_simd<SimdScalar, true>();
}

#if defined(FISK_HAS_SSE2)
TEST(KmerExtractAsciiChunkedSimdFwRc, Sse2Checked)
{
    check_fw_rc_ascii_simd<SimdSSE2, true>();
}
#endif

#if defined(FISK_HAS_AVX2)
TEST(KmerExtractAsciiChunkedSimdFwRc, Avx2Checked)
{
    check_fw_rc_ascii_simd<SimdAVX2, true>();
}
#endif

#if defined(FISK_HAS_AVX512)
TEST(KmerExtractAsciiChunkedSimdFwRc, Avx512Checked)
{
    check_fw_rc_ascii_simd<SimdAVX512, true>();
}
#endif

#if defined(FISK_HAS_NEON)
TEST(KmerExtractAsciiChunkedSimdFwRc, NeonChecked)
{
    check_fw_rc_ascii_simd<SimdNEON, true>();
}
#endif

// The encoder is independent of the arch of the loop, see
// check_fw_rc_ascii_simd_encoder_of_other_arch().
#if defined(FISK_HAS_SSE2) && defined(FISK_HAS_AVX2)
TEST(KmerExtractAsciiChunkedSimdFwRc, CheckedEncoderOfOtherArch)
{
    check_fw_rc_ascii_simd_encoder_of_other_arch<SimdAVX2, SimdSSE2, true>();
}
#endif
