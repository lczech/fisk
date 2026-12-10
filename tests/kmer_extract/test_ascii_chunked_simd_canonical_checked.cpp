#include "fisk/simd/avx2.hpp"
#include "fisk/simd/avx512.hpp"
#include "fisk/simd/neon.hpp"
#include "fisk/simd/scalar.hpp"
#include "fisk/simd/sse2.hpp"
#include "kmer_extract/canonical_chunked_common.hpp"
#include "testing.hpp"

using namespace fisk;

// The extraction of the canonical k-mers from checked input by the functions of
// ascii_chunked_simd.hpp, for each arch, see kmer_extract/canonical_chunked_common.hpp.

TEST(KmerExtractAsciiChunkedSimdCanonical, ScalarChecked)
{
    check_canonical_ascii_simd<SimdScalar, true>();
}

#if defined(FISK_HAS_SSE2)
TEST(KmerExtractAsciiChunkedSimdCanonical, Sse2Checked)
{
    check_canonical_ascii_simd<SimdSSE2, true>();
}
#endif

#if defined(FISK_HAS_AVX2)
TEST(KmerExtractAsciiChunkedSimdCanonical, Avx2Checked)
{
    check_canonical_ascii_simd<SimdAVX2, true>();
}
#endif

#if defined(FISK_HAS_AVX512)
TEST(KmerExtractAsciiChunkedSimdCanonical, Avx512Checked)
{
    check_canonical_ascii_simd<SimdAVX512, true>();
}
#endif

#if defined(FISK_HAS_NEON)
TEST(KmerExtractAsciiChunkedSimdCanonical, NeonChecked)
{
    check_canonical_ascii_simd<SimdNEON, true>();
}
#endif
