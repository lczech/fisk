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
#include "spaced_kmer_extract/common.hpp"
#include "spaced_kmer_extract/packed_fw_rc_common.hpp"
#include "testing.hpp"

using namespace fisk;

// The extraction of the spaced k-mers of both strands from checked input by the loop of
// packed_bytewise_simd.hpp with the ACTG encoding, for spans above 32, see
// test_packed_bytewise_simd_fw_rc_wide_checked.cpp and _actg.cpp.

// =================================================================================================
//     Helpers
// =================================================================================================

// Checks each arch with the butterfly kernel against the oracle, in kLSB.
template <SimdArch Simd>
static void check_arch()
{
    using Kernel = BitExtractKernelButterfly<Simd>;
    auto const fw_rc = [](auto const& view, std::vector<std::string> const& mask_strings) {
        return collect_spaced_fw_rc_simd<Kernel, 128>(view, mask_strings);
    };
    check_spaced_fw_rc_oracle<Encoding::kACTG, Layout::kLSB, true>(
        fw_rc, fw_rc_wide_mask_sets(), fw_rc_checked_spaced_sequences(true)
    );
}

// =================================================================================================
//     Archs
// =================================================================================================

TEST(SpacedKmerExtractPackedBytewiseSimdFwRc, WideActgScalar)
{
    check_arch<SimdScalar>();
}

#if defined(FISK_HAS_SSE2)
TEST(SpacedKmerExtractPackedBytewiseSimdFwRc, WideActgSse2)
{
    check_arch<SimdSSE2>();
}
#endif

#if defined(FISK_HAS_AVX2)
TEST(SpacedKmerExtractPackedBytewiseSimdFwRc, WideActgAvx2)
{
    check_arch<SimdAVX2>();
}
#endif

#if defined(FISK_HAS_AVX512)
TEST(SpacedKmerExtractPackedBytewiseSimdFwRc, WideActgAvx512)
{
    check_arch<SimdAVX512>();
}
#endif

#if defined(FISK_HAS_NEON)
TEST(SpacedKmerExtractPackedBytewiseSimdFwRc, WideActgNeon)
{
    check_arch<SimdNEON>();
}
#endif
