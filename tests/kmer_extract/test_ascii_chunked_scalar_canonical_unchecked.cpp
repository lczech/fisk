#include "fisk/simd/scalar.hpp"
#include "kmer_extract/canonical_chunked_common.hpp"
#include "testing.hpp"

using namespace fisk;

// The extraction of the canonical k-mers from unchecked input by the functions of
// ascii_chunked_scalar.hpp, see kmer_extract/canonical_chunked_common.hpp.

TEST(KmerExtractAsciiChunkedScalarCanonical, Unchecked)
{
    check_canonical_ascii_scalar<false>();
}
