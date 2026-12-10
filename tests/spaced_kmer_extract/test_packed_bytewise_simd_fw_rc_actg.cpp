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

// The extraction of the spaced k-mers of both strands by the loop of packed_bytewise_simd.hpp with
// the ACTG encoding, see test_packed_bytewise_simd_fw_rc_checked.cpp: checked in one layout and
// unchecked in the other, for spans up to 32. Spans above 32 are in _wide_actg.cpp.

// =================================================================================================
//     Helpers
// =================================================================================================

// Checks each arch with the butterfly kernel against the oracle.
template <SimdArch Simd>
static void check_arch()
{
    using Kernel = BitExtractKernelButterfly<Simd>;
    auto const fw_rc = [](auto const& view, std::vector<std::string> const& mask_strings) {
        return collect_spaced_fw_rc_simd<Kernel, kNarrowMaxSpan>(view, mask_strings);
    };
    check_spaced_fw_rc_oracle<Encoding::kACTG, Layout::kMSB, true>(
        fw_rc, fw_rc_mask_sets(), fw_rc_checked_spaced_sequences(false)
    );
    check_spaced_fw_rc_oracle<Encoding::kACTG, Layout::kLSB, false>(
        fw_rc, fw_rc_mask_sets(), fw_rc_unchecked_spaced_sequences(false)
    );
}

// =================================================================================================
//     Archs
// =================================================================================================

TEST(SpacedKmerExtractPackedBytewiseSimdFwRc, ActgScalar)
{
    check_arch<SimdScalar>();
}

#if defined(FISK_HAS_SSE2)
TEST(SpacedKmerExtractPackedBytewiseSimdFwRc, ActgSse2)
{
    check_arch<SimdSSE2>();
}
#endif

#if defined(FISK_HAS_AVX2)
TEST(SpacedKmerExtractPackedBytewiseSimdFwRc, ActgAvx2)
{
    check_arch<SimdAVX2>();
}
#endif

#if defined(FISK_HAS_AVX512)
TEST(SpacedKmerExtractPackedBytewiseSimdFwRc, ActgAvx512)
{
    check_arch<SimdAVX512>();
}
#endif

#if defined(FISK_HAS_NEON)
TEST(SpacedKmerExtractPackedBytewiseSimdFwRc, ActgNeon)
{
    check_arch<SimdNEON>();
}
#endif
