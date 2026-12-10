#include <cstdint>
#include <string_view>

#include "fisk/bit_extract/bit_extract.hpp"
#include "fisk/util/cpu_runtime.hpp"
#include "for_each_loops/bench.hpp"
#include "rc_baselines.hpp"

// The bit extraction of the spaced k-mers on this CPU, as the default algorithm of
// for_each_spaced_kmer() chooses it: PEXT where it is likely fast, see pext_likely_fast(), else
// the butterfly bit extraction.
std::uint64_t run_var_spaced_kmer_canonical_rolling_both_strands(
    std::string_view seq, ForEachCanonicalMask const& mask, SinkBuffer& sink_buffer
) {
    auto sink = make_sink(sink_buffer);
    #if defined(FISK_HAS_BMI2)
    if (fisk::pext_likely_fast()) {
        rolling_both_strands_spaced_kmer_canonical(
            seq, mask.span, mask.positions, fisk::bit_extract_pext,
            [](std::uint64_t bits) { return fisk::BitExtractMask{ bits }; }, sink
        );
        return sink.finalize();
    }
    #endif
    rolling_both_strands_spaced_kmer_canonical(
        seq, mask.span, mask.positions, fisk::bit_extract_butterfly,
        [](std::uint64_t bits) { return fisk::make_bit_extract_butterfly_mask(bits); }, sink
    );
    return sink.finalize();
}
