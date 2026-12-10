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
// packed_bytewise_simd.hpp, for spans up to 32, see test_packed_bytewise_simd_checked.cpp for the
// forward spaced k-mers. The tests of both strands are split into this file, _unchecked.cpp,
// _actg.cpp, _kernels.cpp, _ranges.cpp, _wide_checked.cpp, _wide_unchecked.cpp, _wide_actg.cpp,
// _wide_block_shift.cpp and _wide_pieces.cpp, so that each compiles with less memory.

// =================================================================================================
//     Helpers
// =================================================================================================

// Checks the loop with the kernel `Kernel` in `L`: against the oracle, with the invalid characters
// of check_spaced_fw_rc_n_stress(), the symmetry of the strands, and the forward spaced k-mers.
template <typename Kernel, Layout L>
static void check_kernel()
{
    auto const fw_rc = [](auto const& view, std::vector<std::string> const& mask_strings) {
        return collect_spaced_fw_rc_simd<Kernel, kNarrowMaxSpan>(view, mask_strings);
    };
    auto const forward = [](auto const& packed, std::vector<std::string> const& mask_strings) {
        return forward_spaced_scalar<kNarrowMaxSpan>(packed, mask_strings);
    };
    auto const seqs = fw_rc_checked_spaced_sequences(false);
    check_spaced_fw_rc_oracle<Encoding::kACGT, L, true>(fw_rc, fw_rc_mask_sets(), seqs);
    check_spaced_fw_rc_n_stress<Encoding::kACGT, L>(fw_rc, fw_rc_asymmetric_masks());
    check_spaced_fw_rc_symmetry<Encoding::kACGT, L, true>(fw_rc, fw_rc_mask_sets(), seqs);
    check_spaced_fw_rc_forward_unchanged<Encoding::kACGT, L, true>(
        fw_rc, forward, fw_rc_mask_sets(), seqs
    );
}

// Each arch with the butterfly kernel in one layout and the block shift kernel in the other, the
// other way round than test_packed_bytewise_simd_fw_rc_unchecked.cpp.
template <SimdArch Simd>
static void check_arch()
{
    check_kernel<BitExtractKernelButterfly<Simd>, Layout::kMSB>();
    check_kernel<BitExtractKernelBlockShift<Simd>, Layout::kLSB>();
}

// =================================================================================================
//     Archs
// =================================================================================================

TEST(SpacedKmerExtractPackedBytewiseSimdFwRc, CheckedScalar)
{
    check_arch<SimdScalar>();
}

#if defined(FISK_HAS_SSE2)
TEST(SpacedKmerExtractPackedBytewiseSimdFwRc, CheckedSse2)
{
    check_arch<SimdSSE2>();
}
#endif

#if defined(FISK_HAS_AVX2)
TEST(SpacedKmerExtractPackedBytewiseSimdFwRc, CheckedAvx2)
{
    check_arch<SimdAVX2>();
}
#endif

#if defined(FISK_HAS_AVX512)
TEST(SpacedKmerExtractPackedBytewiseSimdFwRc, CheckedAvx512)
{
    check_arch<SimdAVX512>();
}
#endif

#if defined(FISK_HAS_NEON)
TEST(SpacedKmerExtractPackedBytewiseSimdFwRc, CheckedNeon)
{
    check_arch<SimdNEON>();
}
#endif

#if defined(FISK_HAS_BMI2)
TEST(SpacedKmerExtractPackedBytewiseSimdFwRc, CheckedPext)
{
    check_kernel<BitExtractKernelPext, Layout::kLSB>();
}
#endif
