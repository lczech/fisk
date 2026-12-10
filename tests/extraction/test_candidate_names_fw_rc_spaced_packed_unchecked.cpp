#include <tuple>

#include "fisk/bit_extract/bit_extract.hpp"
#include "fisk/bit_extract/simd.hpp"
#include "fisk/spaced_kmer_extract/packed_bytewise_scalar.hpp"
#include "fisk/spaced_kmer_extract/packed_bytewise_simd.hpp"
#include "extraction/candidate_names_common.hpp"
#include "extraction/candidate_names_fw_rc_common.hpp"
#include "testing.hpp"

// =================================================================================================
//     Spaced K-mers of Both Strands, Packed, Unchecked
// =================================================================================================

// The names of the candidates of for_each_spaced_kmer_fw_rc() and
// for_each_spaced_kmer_canonical() for unchecked packed input, see
// candidate_names_fw_rc_common.hpp.

TEST(CandidateNamesFwRc, SpacedPackedUnchecked)
{
    auto const& masks = fw_rc_table_masks();
    check_spaced_fw_rc_table<kPacked, kUnchecked, false, kBoth>(std::tuple{
        #if defined(FISK_HAS_BMI2)
        FISK_TEST_ALGORITHM(
            for_each_spaced_kmer_fw_rc_packed_unchecked_bytewise_scalar, , "_pext",
            (seq, fixed_masks<BitExtractMask>(masks), bit_extract_pext, callback)
        ),
        #endif
        FISK_TEST_ALGORITHM(
            for_each_spaced_kmer_fw_rc_packed_unchecked_bytewise_scalar, , "_butterfly",
            (
                seq, fixed_masks<BitExtractButterflyMask>(masks), bit_extract_butterfly,
                callback
            )
        ),
        FISK_TEST_SIMD_ALGORITHM(
            for_each_spaced_kmer_fw_rc_packed_unchecked_bytewise_simd, , "_butterfly",
            (seq, fixed_masks<BitExtractKernelButterfly<Simd>>(masks), callback)
        ),
    });
    check_spaced_fw_rc_table<kPacked, kUnchecked, true, kBoth>(std::tuple{
        #if defined(FISK_HAS_BMI2)
        FISK_TEST_ALGORITHM(
            for_each_spaced_kmer_canonical_packed_unchecked_bytewise_scalar, , "_pext",
            (seq, fixed_masks<BitExtractMask>(masks), bit_extract_pext, callback)
        ),
        #endif
        FISK_TEST_ALGORITHM(
            for_each_spaced_kmer_canonical_packed_unchecked_bytewise_scalar, , "_butterfly",
            (
                seq, fixed_masks<BitExtractButterflyMask>(masks), bit_extract_butterfly,
                callback
            )
        ),
        FISK_TEST_SIMD_ALGORITHM(
            for_each_spaced_kmer_canonical_packed_unchecked_bytewise_simd, , "_butterfly",
            (seq, fixed_masks<BitExtractKernelButterfly<Simd>>(masks), callback)
        ),
    });
}
