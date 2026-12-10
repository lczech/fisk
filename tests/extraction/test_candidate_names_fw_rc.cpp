#include <tuple>

#include "fisk/kmer_extract/ascii_chunked_scalar.hpp"
#include "fisk/kmer_extract/ascii_chunked_simd.hpp"
#include "fisk/kmer_extract/packed_bytewise_scalar.hpp"
#include "fisk/kmer_extract/packed_bytewise_simd.hpp"
#include "extraction/candidate_names_common.hpp"
#include "extraction/candidate_names_fw_rc_common.hpp"
#include "testing.hpp"

// =================================================================================================
//     K-mers of Both Strands
// =================================================================================================

// The names of the candidates of for_each_kmer_fw_rc() and for_each_kmer_canonical(), see
// candidate_names_fw_rc_common.hpp.

TEST(CandidateNamesFwRc, KmerAsciiChecked)
{
    DefaultWordEncoder<kAcgt, kMsb> const encoder{};
    check_kmer_fw_rc_table<kAscii, kChecked, false>(std::tuple{
        FISK_TEST_ALGORITHM(
            for_each_kmer_fw_rc_ascii_checked_chunked_scalar, , "", (seq, kK, encoder, callback)
        ),
        FISK_TEST_SIMD_ALGORITHM(
            for_each_kmer_fw_rc_ascii_checked_chunked_simd, <Simd>, "",
            (seq, kK, encoder, callback)
        ),
    });
    check_kmer_fw_rc_table<kAscii, kChecked, true>(std::tuple{
        FISK_TEST_ALGORITHM(
            for_each_kmer_canonical_ascii_checked_chunked_scalar, , "",
            (seq, kK, encoder, callback)
        ),
        FISK_TEST_SIMD_ALGORITHM(
            for_each_kmer_canonical_ascii_checked_chunked_simd, <Simd>, "",
            (seq, kK, encoder, callback)
        ),
    });
}

TEST(CandidateNamesFwRc, KmerAsciiUnchecked)
{
    DefaultWordEncoder<kAcgt, kMsb> const encoder{};
    check_kmer_fw_rc_table<kAscii, kUnchecked, false>(std::tuple{
        FISK_TEST_ALGORITHM(
            for_each_kmer_fw_rc_ascii_unchecked_chunked_scalar, , "",
            (seq, kK, encoder, callback)
        ),
        FISK_TEST_SIMD_ALGORITHM(
            for_each_kmer_fw_rc_ascii_unchecked_chunked_simd, <Simd>, "",
            (seq, kK, encoder, callback)
        ),
    });
    check_kmer_fw_rc_table<kAscii, kUnchecked, true>(std::tuple{
        FISK_TEST_ALGORITHM(
            for_each_kmer_canonical_ascii_unchecked_chunked_scalar, , "",
            (seq, kK, encoder, callback)
        ),
        FISK_TEST_SIMD_ALGORITHM(
            for_each_kmer_canonical_ascii_unchecked_chunked_simd, <Simd>, "",
            (seq, kK, encoder, callback)
        ),
    });
}

TEST(CandidateNamesFwRc, KmerPackedChecked)
{
    check_kmer_fw_rc_table<kPacked, kChecked, false>(std::tuple{
        FISK_TEST_ALGORITHM(
            for_each_kmer_fw_rc_packed_checked_bytewise_scalar, , "", (seq, kK, callback)
        ),
        FISK_TEST_SIMD_ALGORITHM(
            for_each_kmer_fw_rc_packed_checked_bytewise_simd, <Simd>, "", (seq, kK, callback)
        ),
    });
    check_kmer_fw_rc_table<kPacked, kChecked, true>(std::tuple{
        FISK_TEST_ALGORITHM(
            for_each_kmer_canonical_packed_checked_bytewise_scalar, , "", (seq, kK, callback)
        ),
        FISK_TEST_SIMD_ALGORITHM(
            for_each_kmer_canonical_packed_checked_bytewise_simd, <Simd>, "", (seq, kK, callback)
        ),
    });
}

TEST(CandidateNamesFwRc, KmerPackedUnchecked)
{
    check_kmer_fw_rc_table<kPacked, kUnchecked, false>(std::tuple{
        FISK_TEST_ALGORITHM(
            for_each_kmer_fw_rc_packed_unchecked_bytewise_scalar, , "", (seq, kK, callback)
        ),
        FISK_TEST_SIMD_ALGORITHM(
            for_each_kmer_fw_rc_packed_unchecked_bytewise_simd, <Simd>, "", (seq, kK, callback)
        ),
    });
    check_kmer_fw_rc_table<kPacked, kUnchecked, true>(std::tuple{
        FISK_TEST_ALGORITHM(
            for_each_kmer_canonical_packed_unchecked_bytewise_scalar, , "", (seq, kK, callback)
        ),
        FISK_TEST_SIMD_ALGORITHM(
            for_each_kmer_canonical_packed_unchecked_bytewise_simd, <Simd>, "",
            (seq, kK, callback)
        ),
    });
}
