#include <cstdint>
#include <string_view>

#include "for_each_loops/bench.hpp"
#include "for_each_loops/variant.hpp"

std::uint64_t run_var_spaced_kmer_ascii_checked_multi_vectors(
    std::string_view seq, ForEachMultiMaskForms const& mask_forms, SinkBuffer& sink_buffer
) {
    return run_scaling_spaced_kmer</*Vectors=*/true, fisk::InputCheck::kChecked>(
        seq, mask_forms, sink_buffer
    );
}
