#include <cstddef>
#include <string>
#include <vector>

#include "fisk/bit_extract/simd.hpp"
#include "fisk/core/types.hpp"
#include "fisk/simd/avx2.hpp"
#include "fisk/spaced_kmer_extract/packed_bytewise_simd.hpp"
#include "spaced_kmer_extract/common.hpp"
#include "spaced_kmer_extract/packed_fw_rc_common.hpp"
#include "testing.hpp"

using namespace fisk;

// The extraction of the spaced k-mers of both strands by the loop of packed_bytewise_simd.hpp with
// each kernel in the layouts and input checks that the tests of all archs leave out, see
// test_packed_bytewise_simd_fw_rc_checked.cpp and _unchecked.cpp, on AVX2, for spans up to 32;
// and with sets of more masks than those tests have.

// =================================================================================================
//     Helpers
// =================================================================================================

// Checks the loop with the kernel `Kernel` in `L` against the oracle, unchecked or checked.
template <typename Kernel, Layout L, bool Checked>
static void check_kernel()
{
    auto const fw_rc = [](auto const& view, std::vector<std::string> const& mask_strings) {
        return collect_spaced_fw_rc_simd<Kernel, kNarrowMaxSpan>(view, mask_strings);
    };
    check_spaced_fw_rc_oracle<Encoding::kACGT, L, Checked>(
        fw_rc, fw_rc_mask_sets(),
        Checked ? fw_rc_checked_spaced_sequences(false) : fw_rc_unchecked_spaced_sequences(false)
    );
}

// =================================================================================================
//     Tests
// =================================================================================================

#if defined(FISK_HAS_AVX2)
TEST(SpacedKmerExtractPackedBytewiseSimdFwRc, KernelLayoutsAvx2)
{
    check_kernel<BitExtractKernelButterfly<SimdAVX2>, Layout::kLSB, true>();
    check_kernel<BitExtractKernelButterfly<SimdAVX2>, Layout::kMSB, false>();
    check_kernel<BitExtractKernelBlockShift<SimdAVX2>, Layout::kMSB, true>();
    check_kernel<BitExtractKernelBlockShift<SimdAVX2>, Layout::kLSB, false>();
}

TEST(SpacedKmerExtractPackedBytewiseSimdFwRc, ManyMasksAvx2)
{
    using Kernel = BitExtractKernelButterfly<SimdAVX2>;
    check_spaced_fw_rc_many_masks<Encoding::kACGT, Layout::kMSB, true, Kernel>();
    check_spaced_fw_rc_many_masks<Encoding::kACGT, Layout::kLSB, false, Kernel>();
}
#endif

#if defined(FISK_HAS_BMI2)
TEST(SpacedKmerExtractPackedBytewiseSimdFwRc, KernelLayoutsPext)
{
    check_kernel<BitExtractKernelPext, Layout::kMSB, true>();
    check_kernel<BitExtractKernelPext, Layout::kLSB, false>();
}
#endif
