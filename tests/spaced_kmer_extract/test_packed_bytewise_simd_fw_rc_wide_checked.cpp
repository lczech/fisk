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
// packed_bytewise_simd.hpp, for spans above 32, see test_packed_bytewise_simd_fw_rc_checked.cpp.

// =================================================================================================
//     Helpers
// =================================================================================================

// The single masks of fw_rc_wide_mask_sets(), for the checks of the invalid characters.
static std::vector<std::string> wide_single_masks()
{
    std::vector<std::string> out;
    for (auto const& mask_strings : fw_rc_wide_mask_sets()) {
        if (mask_strings.size() == 1) {
            out.push_back(mask_strings.front());
        }
    }
    return out;
}

// Checks the loop with the kernel `Kernel` in `L`: against the oracle, with the invalid characters
// of check_spaced_fw_rc_n_stress(), and the symmetry of the strands.
template <typename Kernel, Layout L>
static void check_kernel()
{
    auto const fw_rc = [](auto const& view, std::vector<std::string> const& mask_strings) {
        return collect_spaced_fw_rc_simd<Kernel, 128>(view, mask_strings);
    };
    auto const seqs = fw_rc_checked_spaced_sequences(true);
    check_spaced_fw_rc_oracle<Encoding::kACGT, L, true>(fw_rc, fw_rc_wide_mask_sets(), seqs);
    check_spaced_fw_rc_n_stress<Encoding::kACGT, L>(fw_rc, wide_single_masks());
    check_spaced_fw_rc_symmetry<Encoding::kACGT, L, true>(fw_rc, fw_rc_wide_mask_sets(), seqs);
}

// Each arch with the butterfly kernel, in the other layout than in
// test_packed_bytewise_simd_fw_rc_wide_unchecked.cpp.
template <SimdArch Simd>
static void check_arch()
{
    check_kernel<BitExtractKernelButterfly<Simd>, Layout::kMSB>();
}

// =================================================================================================
//     Archs
// =================================================================================================

TEST(SpacedKmerExtractPackedBytewiseSimdFwRc, CheckedWideScalar)
{
    check_arch<SimdScalar>();
}

#if defined(FISK_HAS_SSE2)
TEST(SpacedKmerExtractPackedBytewiseSimdFwRc, CheckedWideSse2)
{
    check_arch<SimdSSE2>();
}
#endif

#if defined(FISK_HAS_AVX2)
TEST(SpacedKmerExtractPackedBytewiseSimdFwRc, CheckedWideAvx2)
{
    check_arch<SimdAVX2>();
}
#endif

#if defined(FISK_HAS_AVX512)
TEST(SpacedKmerExtractPackedBytewiseSimdFwRc, CheckedWideAvx512)
{
    check_arch<SimdAVX512>();
}
#endif

#if defined(FISK_HAS_NEON)
TEST(SpacedKmerExtractPackedBytewiseSimdFwRc, CheckedWideNeon)
{
    check_arch<SimdNEON>();
}
#endif

#if defined(FISK_HAS_BMI2)
TEST(SpacedKmerExtractPackedBytewiseSimdFwRc, CheckedWidePext)
{
    check_kernel<BitExtractKernelPext, Layout::kLSB>();
}
#endif
