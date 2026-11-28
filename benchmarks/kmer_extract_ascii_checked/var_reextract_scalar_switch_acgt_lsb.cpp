#include <cstdint>
#include <string>
#include <vector>

#include "fisk/core/char_encoder.hpp"
#include "fisk/kmer_extract/ascii_reextract_scalar.hpp"
#include "kmer_extract_ascii_checked/bench.hpp"

using namespace fisk;

std::uint64_t run_var_reextract_scalar_switch_acgt_lsb(
    InputSequence const& seq,
    std::size_t k,
    SinkBuffer& sink_buffer
) {
    auto sink = make_sink(sink_buffer);
    CharEncoderSwitch<Encoding::kACGT> const encoder;
    for_each_kmer_ascii_checked_reextract_scalar<Layout::kLSB>(
        seq, k, encoder, [&](auto kmer) FISK_ALWAYS_INLINE_LAMBDA {
            sink.consume(kmer_value(kmer));
        }
    );
    return sink.finalize();
}
