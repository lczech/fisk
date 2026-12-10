#include <cstdint>
#include <string_view>

#include "for_each_scaling/bench.hpp"
#include "for_each_scaling/variant.hpp"

std::uint64_t run_var_spaced_kmer_ascii_unchecked_vectors(
    std::string_view seq, ScalingMaskForms const& mask_forms, SinkBuffer& sink_buffer
) {
    return run_scaling_spaced_kmer</*Vectors=*/true, fisk::InputCheck::kUnchecked>(
        seq, mask_forms, sink_buffer
    );
}
