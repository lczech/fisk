#include <cstddef>
#include <cstdint>
#include <vector>

#include "fisk/bit_extract/bit_extract.hpp"
#include "fisk/util/intrinsics.hpp"
#include "external/instlatx64.hpp"
#include "bit_extract_weights/bench.hpp"

#if defined(PLATFORM_X86_64) && defined(FISK_HAS_CLMUL)

using namespace fisk;

std::uint64_t run_var_instlatx(
    BitExtractWeightsBatch const& batch,
    std::size_t rounds,
    SinkBuffer& sink_buffer
) {
    auto sink = make_sink(sink_buffer);
    std::uint64_t const* const values = batch.values.data();
    BitExtractMask const* const masks = batch.masks.data();
    std::size_t const size = batch.values.size();
    for (std::size_t r = 0; r < rounds; ++r) {
        detail::clobber_memory(values);
        for (std::size_t i = 0; i < size; ++i) {
            sink.consume(instlatx64::pext64_emu(values[i], masks[i].mask));
        }
    }
    return sink.finalize();
}

#endif // defined(PLATFORM_X86_64) && defined(FISK_HAS_CLMUL)
