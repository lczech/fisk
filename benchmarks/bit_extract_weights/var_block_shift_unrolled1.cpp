#include <cstddef>
#include <cstdint>
#include <vector>

#include "fisk/bit_extract/bit_extract.hpp"
#include "fisk/util/intrinsics.hpp"
#include "bit_extract_weights/bench.hpp"

using namespace fisk;

std::uint64_t run_var_block_shift_unrolled1(
    BitExtractWeightsBatch const& batch,
    std::size_t rounds,
    SinkBuffer& sink_buffer
) {
    auto sink = make_sink(sink_buffer);
    std::uint64_t const* const values = batch.values.data();
    BitExtractBlockShiftMask const* const block_shift_masks = batch.block_shift_masks.data();
    std::size_t const size = batch.values.size();
    for (std::size_t r = 0; r < rounds; ++r) {
        detail::clobber_memory(values);
        for (std::size_t i = 0; i < size; ++i) {
            sink.consume(bit_extract_block_shift_unrolled<1>(values[i], block_shift_masks[i]));
        }
    }
    return sink.finalize();
}
