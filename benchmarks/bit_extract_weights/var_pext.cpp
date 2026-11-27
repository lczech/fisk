#include <cstddef>
#include <cstdint>
#include <vector>

#include "fisk/bit_extract/bit_extract.hpp"
#include "fisk/util/intrinsics.hpp"
#include "bit_extract_weights/bench.hpp"

#if defined(FISK_HAS_BMI2)

using namespace fisk;

std::uint64_t run_var_pext(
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
            sink.consume(bit_extract_pext(values[i], masks[i]));
        }
    }
    return sink.finalize();
}

#endif // defined(FISK_HAS_BMI2)
