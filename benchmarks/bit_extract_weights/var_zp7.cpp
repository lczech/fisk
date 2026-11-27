#include <cstddef>
#include <cstdint>
#include <vector>

#include "fisk/bit_extract/bit_extract.hpp"
#include "fisk/util/intrinsics.hpp"
#include "external/zp7.hpp"
#include "bit_extract_weights/bench.hpp"

using namespace fisk;

std::uint64_t run_var_zp7(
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
            sink.consume(zp7::zp7_pext_64(values[i], masks[i].mask));
        }
    }
    return sink.finalize();
}
