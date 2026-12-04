#include <cstdint>
#include <string>

#include "fisk/sequence_pack/pack_sequence.hpp"
#include "sequence_pack_unchecked/bench.hpp"

#if defined(FISK_HAS_SSSE3)

using namespace fisk;

std::uint64_t run_var_unchecked_direct_x4_sse2_actg_lsb(
    InputSequence const& seq,
    PackedSequence<Encoding::kACTG, Layout::kLSB>& out
) {
    pack_sequence_unchecked(
        seq, WordEncoderDirect<Encoding::kACTG, Layout::kLSB, SimdSSE2, 4>{}, out
    );
    return 0;
}

#endif // FISK_HAS_SSSE3
