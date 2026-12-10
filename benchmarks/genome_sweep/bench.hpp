#pragma once

#include <ostream>
#include <string>
#include <vector>

#include "for_each_loops/bench.hpp"
#include "seq_data.hpp"

/**
 * @brief Run the wrappers for_each_kmer() and for_each_spaced_kmer() on whole sequences, such as a
 * genome, see --genome-sweep in main.cpp.
 *
 * k-mers with k = 31, spaced k-mers with the first of `masks`, and with all of them at once,
 * checked, ACGT, LSB, from ASCII and from packed input, with the loops of the for_each suites
 * (for_each_loops/): each with a callback of one k-mer at a time, and with one that also takes the
 * vectors of the SIMD algorithms. The default algorithm of each wrapper is in the case label. The
 * packed input is the output of pack_sequence_checked(), which is timed as a case of its own. Each
 * repeat is a single pass over all sequences, see main.cpp for the settings.
 */
void bench_genome_sweep(
    std::vector<InputSequence> const& sequences,
    std::vector<std::string> const& masks,
    std::ostream& csv_os
);
