#include "fisk/simd/scalar.hpp"
#include "kmer_extract/ascii_chunked_fw_rc_common.hpp"
#include "testing.hpp"

using namespace fisk;

// The extraction of the k-mers of both strands from checked input by the functions of
// ascii_chunked_scalar.hpp, see check_fw_rc_ascii_scalar()
// (kmer_extract/ascii_chunked_fw_rc_common.hpp). The other checks of these functions are in
// test_ascii_chunked_scalar_fw_rc_checked_chunks.cpp.

TEST(KmerExtractAsciiChunkedScalarFwRc, Checked)
{
    check_fw_rc_ascii_scalar<true>();
}
