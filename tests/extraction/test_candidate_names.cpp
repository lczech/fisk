#include <algorithm>
#include <cstddef>
#include <span>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "fisk/bit_extract/bit_extract.hpp"
#include "fisk/bit_extract/simd.hpp"
#include "fisk/core/kmer_callback.hpp"
#include "fisk/extraction/estimate.hpp"
#include "fisk/extraction/kmer_estimate.hpp"
#include "fisk/extraction/spaced_kmer_estimate.hpp"
#include "fisk/extraction/spaced_kmer_mask_forms.hpp"
#include "fisk/kmer_extract/ascii_chunked_scalar.hpp"
#include "fisk/kmer_extract/ascii_chunked_simd.hpp"
#include "fisk/kmer_extract/packed_bytewise_scalar.hpp"
#include "fisk/kmer_extract/packed_bytewise_simd.hpp"
#include "fisk/spaced_kmer_extract/ascii_chunked_scalar.hpp"
#include "fisk/spaced_kmer_extract/ascii_chunked_simd.hpp"
#include "fisk/spaced_kmer_extract/packed_bytewise_scalar.hpp"
#include "fisk/spaced_kmer_extract/packed_bytewise_simd.hpp"
#include "extraction/candidate_names_common.hpp"
#include "extraction/common.hpp"
#include "oracle.hpp"
#include "testing.hpp"

using namespace fisk;

constexpr auto kAcgt = Encoding::kACGT;
constexpr auto kMsb = Layout::kMSB;
constexpr auto kAscii = InputFormat::kAscii;
constexpr auto kPacked = InputFormat::kPacked;
constexpr auto kChecked = InputCheck::kChecked;
constexpr auto kUnchecked = InputCheck::kUnchecked;

// =================================================================================================
//     K-mers
// =================================================================================================

constexpr std::size_t kK = 15;

TEST(CandidateNames, KmerAsciiChecked)
{
    DefaultWordEncoder<kAcgt, kMsb> const encoder{};
    auto const table = std::tuple{
        FISK_TEST_ALGORITHM(
            for_each_kmer_ascii_checked_chunked_scalar, , "", (seq, kK, encoder, callback)
        ),
        FISK_TEST_SIMD_ALGORITHM(
            for_each_kmer_ascii_checked_chunked_simd, <Simd>, "", (seq, kK, encoder, callback)
        ),
    };
    check_algorithm_table<KmerTableRecorder, kAscii, kChecked, kAcgt, kMsb>(
        typename detail::KmerEstimate<kAscii, kChecked, kAcgt, kMsb>::type{}, kK, table
    );
}

TEST(CandidateNames, KmerAsciiUnchecked)
{
    DefaultWordEncoder<kAcgt, kMsb> const encoder{};
    auto const table = std::tuple{
        FISK_TEST_ALGORITHM(
            for_each_kmer_ascii_unchecked_chunked_scalar, , "", (seq, kK, encoder, callback)
        ),
        FISK_TEST_SIMD_ALGORITHM(
            for_each_kmer_ascii_unchecked_chunked_simd, <Simd>, "", (seq, kK, encoder, callback)
        ),
    };
    check_algorithm_table<KmerTableRecorder, kAscii, kUnchecked, kAcgt, kMsb>(
        typename detail::KmerEstimate<kAscii, kUnchecked, kAcgt, kMsb>::type{}, kK, table
    );
}

TEST(CandidateNames, KmerPackedChecked)
{
    auto const table = std::tuple{
        FISK_TEST_ALGORITHM(
            for_each_kmer_packed_checked_bytewise_scalar, , "", (seq, kK, callback)
        ),
        FISK_TEST_SIMD_ALGORITHM(
            for_each_kmer_packed_checked_bytewise_simd, <Simd>, "", (seq, kK, callback)
        ),
    };
    check_algorithm_table<KmerTableRecorder, kPacked, kChecked, kAcgt, kMsb>(
        typename detail::KmerEstimate<kPacked, kChecked, kAcgt, kMsb>::type{}, kK, table
    );
}

TEST(CandidateNames, KmerPackedUnchecked)
{
    auto const table = std::tuple{
        FISK_TEST_ALGORITHM(
            for_each_kmer_packed_unchecked_bytewise_scalar, , "", (seq, kK, callback)
        ),
        FISK_TEST_SIMD_ALGORITHM(
            for_each_kmer_packed_unchecked_bytewise_simd, <Simd>, "", (seq, kK, callback)
        ),
    };
    check_algorithm_table<KmerTableRecorder, kPacked, kUnchecked, kAcgt, kMsb>(
        typename detail::KmerEstimate<kPacked, kUnchecked, kAcgt, kMsb>::type{}, kK, table
    );
}

// =================================================================================================
//     Spaced K-mers
// =================================================================================================

TableMaskForms const table_masks({"1101101", "1011011"});

TEST(CandidateNames, SpacedAsciiChecked)
{
    DefaultWordEncoder<kAcgt, kMsb> const encoder{};
    auto const& masks = table_masks;
    auto const table = std::tuple{
        #if defined(FISK_HAS_BMI2)
        FISK_TEST_ALGORITHM(
            for_each_spaced_kmer_ascii_checked_chunked_scalar, , "_pext",
            (seq, fixed_masks<BitExtractMask>(masks), encoder, bit_extract_pext, callback)
        ),
        #endif
        FISK_TEST_ALGORITHM(
            for_each_spaced_kmer_ascii_checked_chunked_scalar, , "_butterfly",
            (
                seq, fixed_masks<BitExtractButterflyMask>(masks), encoder, bit_extract_butterfly,
                callback
            )
        ),
        FISK_TEST_SIMD_ALGORITHM(
            for_each_spaced_kmer_ascii_checked_chunked_simd, , "_butterfly",
            (seq, fixed_masks<BitExtractKernelButterfly<Simd>>(masks), encoder, callback)
        ),
    };
    check_algorithm_table<SpacedTableRecorder, kAscii, kChecked, kAcgt, kMsb>(
        typename detail::SpacedKmerEstimate<
            kAscii, kChecked, kAcgt, kMsb, kTableMasks
        >::type{},
        masks, table
    );
}

TEST(CandidateNames, SpacedAsciiUnchecked)
{
    DefaultWordEncoder<kAcgt, kMsb> const encoder{};
    auto const& masks = table_masks;
    auto const table = std::tuple{
        #if defined(FISK_HAS_BMI2)
        FISK_TEST_ALGORITHM(
            for_each_spaced_kmer_ascii_unchecked_chunked_scalar, , "_pext",
            (seq, fixed_masks<BitExtractMask>(masks), encoder, bit_extract_pext, callback)
        ),
        #endif
        FISK_TEST_ALGORITHM(
            for_each_spaced_kmer_ascii_unchecked_chunked_scalar, , "_butterfly",
            (
                seq, fixed_masks<BitExtractButterflyMask>(masks), encoder, bit_extract_butterfly,
                callback
            )
        ),
        FISK_TEST_SIMD_ALGORITHM(
            for_each_spaced_kmer_ascii_unchecked_chunked_simd, , "_butterfly",
            (seq, fixed_masks<BitExtractKernelButterfly<Simd>>(masks), encoder, callback)
        ),
    };
    check_algorithm_table<SpacedTableRecorder, kAscii, kUnchecked, kAcgt, kMsb>(
        typename detail::SpacedKmerEstimate<
            kAscii, kUnchecked, kAcgt, kMsb, kTableMasks
        >::type{},
        masks, table
    );
}

TEST(CandidateNames, SpacedPackedChecked)
{
    auto const& masks = table_masks;
    auto const table = std::tuple{
        #if defined(FISK_HAS_BMI2)
        FISK_TEST_ALGORITHM(
            for_each_spaced_kmer_packed_checked_bytewise_scalar, , "_pext",
            (seq, fixed_masks<BitExtractMask>(masks), bit_extract_pext, callback)
        ),
        #endif
        FISK_TEST_ALGORITHM(
            for_each_spaced_kmer_packed_checked_bytewise_scalar, , "_butterfly",
            (seq, fixed_masks<BitExtractButterflyMask>(masks), bit_extract_butterfly, callback)
        ),
        FISK_TEST_SIMD_ALGORITHM(
            for_each_spaced_kmer_packed_checked_bytewise_simd, , "_butterfly",
            (seq, fixed_masks<BitExtractKernelButterfly<Simd>>(masks), callback)
        ),
    };
    check_algorithm_table<SpacedTableRecorder, kPacked, kChecked, kAcgt, kMsb>(
        typename detail::SpacedKmerEstimate<
            kPacked, kChecked, kAcgt, kMsb, kTableMasks
        >::type{},
        masks, table
    );
}

TEST(CandidateNames, SpacedPackedUnchecked)
{
    auto const& masks = table_masks;
    auto const table = std::tuple{
        #if defined(FISK_HAS_BMI2)
        FISK_TEST_ALGORITHM(
            for_each_spaced_kmer_packed_unchecked_bytewise_scalar, , "_pext",
            (seq, fixed_masks<BitExtractMask>(masks), bit_extract_pext, callback)
        ),
        #endif
        FISK_TEST_ALGORITHM(
            for_each_spaced_kmer_packed_unchecked_bytewise_scalar, , "_butterfly",
            (seq, fixed_masks<BitExtractButterflyMask>(masks), bit_extract_butterfly, callback)
        ),
        FISK_TEST_SIMD_ALGORITHM(
            for_each_spaced_kmer_packed_unchecked_bytewise_simd, , "_butterfly",
            (seq, fixed_masks<BitExtractKernelButterfly<Simd>>(masks), callback)
        ),
    };
    check_algorithm_table<SpacedTableRecorder, kPacked, kUnchecked, kAcgt, kMsb>(
        typename detail::SpacedKmerEstimate<
            kPacked, kUnchecked, kAcgt, kMsb, kTableMasks
        >::type{},
        masks, table
    );
}
