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
// packed_bytewise_simd.hpp, for spans above 32, with the block shift kernel, see
// test_packed_bytewise_simd_fw_rc_wide_checked.cpp for the butterfly kernel.

// =================================================================================================
//     Helpers
// =================================================================================================

// Checks each arch with the block shift kernel in kLSB: against the oracle, and with the invalid
// characters of check_spaced_fw_rc_n_stress().
template <SimdArch Simd>
static void check_arch()
{
    auto const fw_rc = [](auto const& view, std::vector<std::string> const& mask_strings) {
        return collect_spaced_fw_rc_simd<BitExtractKernelBlockShift<Simd>, 128>(
            view, mask_strings
        );
    };
    check_spaced_fw_rc_oracle<Encoding::kACGT, Layout::kLSB, true>(
        fw_rc, fw_rc_wide_mask_sets(), fw_rc_checked_spaced_sequences(true)
    );
    check_spaced_fw_rc_n_stress<Encoding::kACGT, Layout::kLSB>(
        fw_rc, fw_rc_single_masks(fw_rc_wide_mask_sets())
    );
}

// =================================================================================================
//     Archs
// =================================================================================================

TEST(SpacedKmerExtractPackedBytewiseSimdFwRc, CheckedWideBlockShiftScalar)
{
    check_arch<SimdScalar>();
}

#if defined(FISK_HAS_SSE2)
TEST(SpacedKmerExtractPackedBytewiseSimdFwRc, CheckedWideBlockShiftSse2)
{
    check_arch<SimdSSE2>();
}
#endif

#if defined(FISK_HAS_AVX2)
TEST(SpacedKmerExtractPackedBytewiseSimdFwRc, CheckedWideBlockShiftAvx2)
{
    check_arch<SimdAVX2>();
}
#endif

#if defined(FISK_HAS_AVX512)
TEST(SpacedKmerExtractPackedBytewiseSimdFwRc, CheckedWideBlockShiftAvx512)
{
    check_arch<SimdAVX512>();
}
#endif

#if defined(FISK_HAS_NEON)
TEST(SpacedKmerExtractPackedBytewiseSimdFwRc, CheckedWideBlockShiftNeon)
{
    check_arch<SimdNEON>();
}
#endif
