#include "fisk/simd/scalar.hpp"
#include "kmer_extract/ascii_chunked_fw_rc_common.hpp"
#include "testing.hpp"

using namespace fisk;

// The extraction of the k-mers of both strands from checked input by the functions of
// ascii_chunked_scalar.hpp in the nested call, with the buffers, and without a chunk size, see
// check_fw_rc_ascii_scalar_chunks() (kmer_extract/ascii_chunked_fw_rc_common.hpp).

TEST(KmerExtractAsciiChunkedScalarFwRc, CheckedChunks)
{
    check_fw_rc_ascii_scalar_chunks<true>();
}
