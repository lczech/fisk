#include <cstddef>

#include "fisk/bit_extract/simd.hpp"
#include "fisk/core/types.hpp"
#include "fisk/simd/avx2.hpp"
#include "fisk/simd/avx512.hpp"
#include "fisk/simd/neon.hpp"
#include "fisk/simd/scalar.hpp"
#include "fisk/simd/sse2.hpp"
#include "fisk/spaced_kmer_extract/packed_bytewise_simd.hpp"
#include "spaced_kmer_extract/chunked_fw_rc_common.hpp"
#include "testing.hpp"

using namespace fisk;

// The checks of _wide_checked.cpp, for the AVX archs, see there.

// =================================================================================================
//     Helpers
// =================================================================================================

// Checks the functions with the kernel `Kernel`, in the other layout than in _wide_unchecked.cpp,
// see check_spaced_fw_rc_chunked_wide().
template <typename Kernel, Layout L = Layout::kMSB>
static void check_kernel()
{
    check_spaced_fw_rc_chunked_wide<
        FwRcPackedSimdFamily<Kernel>, true, SpacedFwRcPackedChunkSizes, kDefaultPackedChunkSize, L
    >();
}

// =================================================================================================
//     for_each_spaced_kmer_fw_rc_packed_checked_bytewise_simd()
// =================================================================================================

#if defined(FISK_HAS_AVX2)
TEST(SpacedKmerExtractPackedBytewiseSimdFwRcChunked, CheckedWideAvx2)
{
    check_kernel<BitExtractKernelButterfly<SimdAVX2>>();
}
#endif

#if defined(FISK_HAS_AVX512)
TEST(SpacedKmerExtractPackedBytewiseSimdFwRcChunked, CheckedWideAvx512)
{
    check_kernel<BitExtractKernelButterfly<SimdAVX512>>();
}
#endif
