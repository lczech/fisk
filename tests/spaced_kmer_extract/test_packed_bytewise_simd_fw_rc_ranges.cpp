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

// The extraction of the spaced k-mers of both strands by the loop of packed_bytewise_simd.hpp from
// ranges of a longer sequence, see check_spaced_fw_rc_ranges(), for spans up to 32, see
// test_packed_bytewise_simd_fw_rc_checked.cpp.

// =================================================================================================
//     Helpers
// =================================================================================================

// Checks each arch with the butterfly kernel, unchecked in one layout and checked in the other.
template <SimdArch Simd>
static void check_arch()
{
    using Kernel = BitExtractKernelButterfly<Simd>;
    auto const fw_rc = [](auto const& view, std::vector<std::string> const& mask_strings) {
        return collect_spaced_fw_rc_simd<Kernel, kNarrowMaxSpan>(view, mask_strings);
    };
    std::vector<std::size_t> const spans = {1, 5, 16, 29, 30, 31, 32};
    check_spaced_fw_rc_ranges<Encoding::kACGT, Layout::kMSB, false>(
        fw_rc, fw_rc_unchecked_spaced_sequences(true), spans
    );
    check_spaced_fw_rc_ranges<Encoding::kACGT, Layout::kLSB, true>(
        fw_rc, fw_rc_checked_spaced_sequences(true), spans
    );
}

// =================================================================================================
//     Archs
// =================================================================================================

TEST(SpacedKmerExtractPackedBytewiseSimdFwRc, RangesScalar)
{
    check_arch<SimdScalar>();
}

#if defined(FISK_HAS_SSE2)
TEST(SpacedKmerExtractPackedBytewiseSimdFwRc, RangesSse2)
{
    check_arch<SimdSSE2>();
}
#endif

#if defined(FISK_HAS_AVX2)
TEST(SpacedKmerExtractPackedBytewiseSimdFwRc, RangesAvx2)
{
    check_arch<SimdAVX2>();
}
#endif

#if defined(FISK_HAS_AVX512)
TEST(SpacedKmerExtractPackedBytewiseSimdFwRc, RangesAvx512)
{
    check_arch<SimdAVX512>();
}
#endif

#if defined(FISK_HAS_NEON)
TEST(SpacedKmerExtractPackedBytewiseSimdFwRc, RangesNeon)
{
    check_arch<SimdNEON>();
}
#endif
