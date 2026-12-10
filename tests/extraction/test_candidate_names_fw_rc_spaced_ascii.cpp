#include <tuple>

#include "fisk/bit_extract/bit_extract.hpp"
#include "fisk/bit_extract/simd.hpp"
#include "fisk/spaced_kmer_extract/ascii_chunked_scalar.hpp"
#include "fisk/spaced_kmer_extract/ascii_chunked_simd.hpp"
#include "extraction/candidate_names_common.hpp"
#include "extraction/candidate_names_fw_rc_common.hpp"
#include "testing.hpp"

// =================================================================================================
//     Spaced K-mers of Both Strands, ASCII
// =================================================================================================

// The names of the candidates of for_each_spaced_kmer_fw_rc() and
// for_each_spaced_kmer_canonical() for ASCII input, see candidate_names_fw_rc_common.hpp.

TEST(CandidateNamesFwRc, SpacedAsciiChecked)
{
    DefaultWordEncoder<kAcgt, kMsb> const encoder{};
    auto const& masks = fw_rc_table_masks();
    check_spaced_fw_rc_table<kAscii, kChecked, false, kBoth>(std::tuple{
        #if defined(FISK_HAS_BMI2)
        FISK_TEST_ALGORITHM(
            for_each_spaced_kmer_fw_rc_ascii_checked_chunked_scalar, , "_pext",
            (seq, fixed_masks<BitExtractMask>(masks), encoder, bit_extract_pext, callback)
        ),
        #endif
        FISK_TEST_ALGORITHM(
            for_each_spaced_kmer_fw_rc_ascii_checked_chunked_scalar, , "_butterfly",
            (
                seq, fixed_masks<BitExtractButterflyMask>(masks), encoder, bit_extract_butterfly,
                callback
            )
        ),
        FISK_TEST_SIMD_ALGORITHM(
            for_each_spaced_kmer_fw_rc_ascii_checked_chunked_simd, , "_butterfly",
            (seq, fixed_masks<BitExtractKernelButterfly<Simd>>(masks), encoder, callback)
        ),
    });
    check_spaced_fw_rc_table<kAscii, kChecked, true, kBoth>(std::tuple{
        #if defined(FISK_HAS_BMI2)
        FISK_TEST_ALGORITHM(
            for_each_spaced_kmer_canonical_ascii_checked_chunked_scalar, <kBoth>, "_pext",
            (seq, fixed_masks<BitExtractMask>(masks), encoder, bit_extract_pext, callback)
        ),
        #endif
        FISK_TEST_ALGORITHM(
            for_each_spaced_kmer_canonical_ascii_checked_chunked_scalar, <kBoth>, "_butterfly",
            (
                seq, fixed_masks<BitExtractButterflyMask>(masks), encoder, bit_extract_butterfly,
                callback
            )
        ),
        FISK_TEST_SIMD_ALGORITHM(
            for_each_spaced_kmer_canonical_ascii_checked_chunked_simd, <kBoth>, "_butterfly",
            (seq, fixed_masks<BitExtractKernelButterfly<Simd>>(masks), encoder, callback)
        ),
    });
    check_spaced_fw_rc_table<kAscii, kChecked, true, kEither>(std::tuple{
        #if defined(FISK_HAS_BMI2)
        FISK_TEST_ALGORITHM(
            for_each_spaced_kmer_canonical_ascii_checked_chunked_scalar, <kEither>, "_pext",
            (seq, fixed_masks<BitExtractMask>(masks), encoder, bit_extract_pext, callback)
        ),
        #endif
        FISK_TEST_ALGORITHM(
            for_each_spaced_kmer_canonical_ascii_checked_chunked_scalar, <kEither>, "_butterfly",
            (
                seq, fixed_masks<BitExtractButterflyMask>(masks), encoder, bit_extract_butterfly,
                callback
            )
        ),
        FISK_TEST_SIMD_ALGORITHM(
            for_each_spaced_kmer_canonical_ascii_checked_chunked_simd, <kEither>, "_butterfly",
            (seq, fixed_masks<BitExtractKernelButterfly<Simd>>(masks), encoder, callback)
        ),
    });
}

TEST(CandidateNamesFwRc, SpacedAsciiUnchecked)
{
    DefaultWordEncoder<kAcgt, kMsb> const encoder{};
    auto const& masks = fw_rc_table_masks();
    check_spaced_fw_rc_table<kAscii, kUnchecked, false, kBoth>(std::tuple{
        #if defined(FISK_HAS_BMI2)
        FISK_TEST_ALGORITHM(
            for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_scalar, , "_pext",
            (seq, fixed_masks<BitExtractMask>(masks), encoder, bit_extract_pext, callback)
        ),
        #endif
        FISK_TEST_ALGORITHM(
            for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_scalar, , "_butterfly",
            (
                seq, fixed_masks<BitExtractButterflyMask>(masks), encoder, bit_extract_butterfly,
                callback
            )
        ),
        FISK_TEST_SIMD_ALGORITHM(
            for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_simd, , "_butterfly",
            (seq, fixed_masks<BitExtractKernelButterfly<Simd>>(masks), encoder, callback)
        ),
    });
    check_spaced_fw_rc_table<kAscii, kUnchecked, true, kBoth>(std::tuple{
        #if defined(FISK_HAS_BMI2)
        FISK_TEST_ALGORITHM(
            for_each_spaced_kmer_canonical_ascii_unchecked_chunked_scalar, , "_pext",
            (seq, fixed_masks<BitExtractMask>(masks), encoder, bit_extract_pext, callback)
        ),
        #endif
        FISK_TEST_ALGORITHM(
            for_each_spaced_kmer_canonical_ascii_unchecked_chunked_scalar, , "_butterfly",
            (
                seq, fixed_masks<BitExtractButterflyMask>(masks), encoder, bit_extract_butterfly,
                callback
            )
        ),
        FISK_TEST_SIMD_ALGORITHM(
            for_each_spaced_kmer_canonical_ascii_unchecked_chunked_simd, , "_butterfly",
            (seq, fixed_masks<BitExtractKernelButterfly<Simd>>(masks), encoder, callback)
        ),
    });
}
