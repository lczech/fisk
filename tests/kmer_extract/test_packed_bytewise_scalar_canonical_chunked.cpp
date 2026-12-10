#include "kmer_extract/canonical_chunked_common.hpp"
#include "testing.hpp"

using namespace fisk;

// The extraction of the canonical k-mers by the functions of packed_bytewise_scalar.hpp, see
// kmer_extract/canonical_chunked_common.hpp.

TEST(KmerExtractPackedBytewiseScalarCanonicalChunked, Unchecked)
{
    check_canonical_packed_scalar<false>();
}

TEST(KmerExtractPackedBytewiseScalarCanonicalChunked, Checked)
{
    check_canonical_packed_scalar<true>();
}
