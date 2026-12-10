#include "kmer_extract/packed_bytewise_fw_rc_chunked_common.hpp"
#include "testing.hpp"

using namespace fisk;

// The extraction of the k-mers of both strands from checked input by the functions of
// packed_bytewise_scalar.hpp, see kmer_extract/packed_bytewise_fw_rc_chunked_common.hpp.

TEST(KmerExtractPackedBytewiseScalarFwRcChunked, Checked)
{
    check_fw_rc_packed_scalar<true>();
}
