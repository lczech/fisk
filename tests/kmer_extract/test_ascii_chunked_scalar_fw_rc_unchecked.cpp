#include "fisk/simd/scalar.hpp"
#include "kmer_extract/ascii_chunked_fw_rc_common.hpp"
#include "testing.hpp"

using namespace fisk;

// The extraction of the k-mers of both strands from unchecked input by the functions of
// ascii_chunked_scalar.hpp, see kmer_extract/ascii_chunked_fw_rc_common.hpp.

TEST(KmerExtractAsciiChunkedScalarFwRc, Unchecked)
{
    check_fw_rc_ascii_scalar<false>();
    check_fw_rc_ascii_scalar_chunks<false>();
}
