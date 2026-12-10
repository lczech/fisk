// =================================================================================================
//     Benchmark Suite Structure
// =================================================================================================
//
// Each compared implementation variant lives in its own translation unit: benchmarks/<suite>/
// var_<name>.cpp defines exactly one run_var_<name>() and nothing else that could pull unrelated
// code into the same TU. This keeps one variant's compiler codegen (inlining, register
// allocation, layout) from being perturbed by changes to a completely unrelated variant that just
// happens to share a file with it.
//
// This isolation is set up and enforced at the build level, not by convention alone: see
// CMakeLists.txt's `fisk_benchmarks` target, which globs every benchmarks/*.cpp file into one
// executable (so a new var_*.cpp needs no manual registration) and explicitly turns
// INTERPROCEDURAL_OPTIMIZATION off (LTO/IPO would otherwise let the linker re-fuse all those TUs
// back into one optimization unit, silently defeating the point). There is currently no automated
// check that a var_*.cpp only ever defines one run_var_*().
//
// See sink.hpp for the separate (complementary) per-call measurement strategy (Sum/Barrier/Write)
// that every run_var_*() reduces its result through.

#include <algorithm>
#include <functional>
#include <iostream>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <optional>
#include <stdexcept>
#include <filesystem>
#include <fstream>

#include "arg_parser.hpp"
#include "for_each_loops/bench.hpp"
#include "for_each_scaling/bench.hpp"
#include "genome_sweep/bench.hpp"
#include "kmer_extract_ascii_checked/bench.hpp"
#include "kmer_extract_ascii_unchecked/bench.hpp"
#include "kmer_extract_packed_unchecked/bench.hpp"
#include "kmer_extract_packed_checked/bench.hpp"
#include "spaced_kmer_extract_ascii_checked_single/bench.hpp"
#include "spaced_kmer_extract_ascii_checked_multi/bench.hpp"
#include "spaced_kmer_extract_ascii_unchecked_single/bench.hpp"
#include "spaced_kmer_extract_ascii_unchecked_multi/bench.hpp"
#include "spaced_kmer_extract_packed_unchecked_single/bench.hpp"
#include "spaced_kmer_extract_packed_unchecked_multi/bench.hpp"
#include "spaced_kmer_extract_packed_checked_single/bench.hpp"
#include "spaced_kmer_extract_packed_checked_multi/bench.hpp"
#include "spaced_kmer_extract_packed_unchecked_spans/bench.hpp"
#include "spaced_kmer_extract_packed_checked_spans/bench.hpp"
#include "spaced_kmer_extract_ascii_unchecked_spans/bench.hpp"
#include "spaced_kmer_extract_ascii_checked_spans/bench.hpp"
#include "kmer_clark/bench.hpp"
#include "bit_extract_blocks/bench.hpp"
#include "bit_extract_weights/bench.hpp"
#include "char_encoder/bench.hpp"
#include "sequence_pack_unchecked/bench.hpp"
#include "sequence_pack_checked/bench.hpp"
#include "microbench.hpp"
#include "utils.hpp"
#include "seq_data.hpp"
#include "fisk/util/cpu_runtime.hpp"

// The revision of the sources, for sys_info.txt; set by CMakeLists.txt for this file only.
#if !defined(FISK_BENCHMARK_SOURCE_REVISION)
    #define FISK_BENCHMARK_SOURCE_REVISION "unknown"
#endif

using namespace fisk;

struct Options
{
    // Input fasta file with sequence data
    std::string input_file;

    // Input sequence length to randomly generate
    std::string input_length;

    // Probability to randomly generate an N nucleotide instead of ACGT
    std::string n_prob = "0.001";

    // Seed of the random input, fixed so that every machine measures the same input
    std::string seed = "42";

    // Timing settings, see MicrobenchSettings
    std::string sample_ms = "10";
    std::string warmup_ms = "1";
    std::string repeats = "5";

    // Value of k for the k-mers
    std::string k;

    // File with masks
    std::string masks_file;

    // Largest input length of the for_each scaling, 4 Gi nucleotides
    std::string scaling_max_length = "4294967296";

    // Output directory for benchmark results
    std::string output_dir = "results";

    // Comma-separated names of the suites to run, all if empty
    std::string suites;

    // Run only the genome sweep on the --input-fasta, see bench_genome_sweep()
    bool genome_sweep = false;
};

int main(int argc, char **argv)
{
    // Set up command line parsing
    Options opts;
    ArgParser parser(argv[0]);

    // ------------------------------------------------------------------------
    //     Declare command line options
    // ------------------------------------------------------------------------

    parser.add_option(
        "--input-fasta", "-i",
        "Input fasta file with sequence data. Excludes --input-length",
        opts.input_file
    );

    parser.add_option(
        "--input-length", "-l",
        "Input length to randomly geneate a sequence of ACGT. Excludes --input-fasta",
        opts.input_length
    );

    parser.add_option(
        "--n-prob", "-p",
        "Probability to randomly generate an N nucleotide instead of ACGT",
        opts.n_prob
    );

    parser.add_option(
        "--seed", "-s",
        "Seed of the random input sequence (default: 42)",
        opts.seed
    );

    parser.add_option(
        "--sample-ms", "",
        "Time of each measurement in milliseconds, as whole passes over the input (default: 10)",
        opts.sample_ms
    );

    parser.add_option(
        "--warmup-ms", "",
        "Minimum warm-up before each measurement in milliseconds (default: 1)",
        opts.warmup_ms
    );

    parser.add_option(
        "--repeats", "",
        "Number of measurements per benchmark; the CSVs report their minimum, median, and mean "
        "(default: 5)",
        opts.repeats
    );

    parser.add_option(
        "--k", "-k",
        "Value of k to use for the k-mers of the suites of the direct calls; the for_each suites "
        "run k = 21 and 31, for_each_scaling and the genome sweep k = 31",
        opts.k
    );

    parser.add_option(
        "--masks-file", "-m",
        "File path with masks, given as sequences of [01], one per line",
        opts.masks_file
    );

    parser.add_option(
        "--scaling-max-length", "",
        "Largest input length of the for_each scaling, a random sequence that is in memory as a "
        "whole; 0 to skip it (default: 4294967296, i.e., 4 Gi nucleotides)",
        opts.scaling_max_length
    );

    parser.add_option(
        "--output-dir", "-o",
        "Output directory for benchmark CSV files (default: results)",
        opts.output_dir
    );

    parser.add_option(
        "--suites", "",
        "Comma-separated names of the suites to run, as in the suite column and the names of the "
        "CSV files, e.g. bit_extract_weights,bit_extract_blocks (default: all)",
        opts.suites
    );

    parser.add_flag(
        "--genome-sweep", "",
        "Run only the genome sweep on the --input-fasta, such as a genome: the wrappers "
        "for_each_kmer() and for_each_spaced_kmer(), and the packing, the best of 3 single passes "
        "each, into genome_sweep.csv",
        opts.genome_sweep
    );

    // ------------------------------------------------------------------------
    //     Parse args and setup
    // ------------------------------------------------------------------------

    // Run our simple arg parser.
    try {
        parser.parse(argc, argv);
    } catch (std::exception const& e) {
        std::cerr << "Error: " << e.what() << "\n";
        std::cerr << "Use --help for usage.\n";
        return 1;
    }
    if (opts.genome_sweep && !opts.suites.empty()) {
        std::cerr << "Error: --suites does not apply to --genome-sweep.\n";
        return 1;
    }

    // Timing settings for all suites.
    microbench_settings.sample_seconds = std::stod(opts.sample_ms) / 1000.0;
    microbench_settings.warmup_seconds = std::stod(opts.warmup_ms) / 1000.0;
    microbench_settings.repeats = std::stoul(opts.repeats);
    if(
        !(microbench_settings.sample_seconds > 0.0) || !(microbench_settings.warmup_seconds >= 0.0)
        || microbench_settings.repeats == 0
    ) {
        throw std::invalid_argument(
            "Options --sample-ms and --repeats have to be > 0, and --warmup-ms >= 0."
        );
    }

    // Get the sequence to process, either random, or from fasta.
    // The input description goes into sys_info.txt along with the timing settings.
    std::vector<InputSequence> sequences;
    std::string input_info;
    if (opts.input_file.size() && opts.input_length.size()) {
        throw std::invalid_argument(
            "Options --input-length and --input-fasta are mutually exclusive."
        );
    }
    if (opts.input_file.size()) {
        std::cout << "Reading input file " << opts.input_file << "\n";
        sequences = load_fasta_clean( opts.input_file );
        size_t sum = 0;
        for( auto const& seq : sequences ) {
            sum += seq.size();
        }
        std::cout << "Input file with " << sequences.size() << " sequences";
        std::cout << " and " << sum << " total nucleotides\n";
        input_info = "file " + opts.input_file + ", " + std::to_string(sequences.size())
            + " sequences, " + std::to_string(sum) + " nucleotides";
    } else {
        // By default 256 Ki nucleotides, which fit the L2 cache of the CPUs we benchmark, so that
        // the measurements show the algorithms rather than memory throughput.
        size_t inp_len = 0;
        if(opts.input_length.size()) {
            inp_len = std::stoull(opts.input_length);
        } else {
            std::cout << "No input provided, using default\n";
            size_t const default_len = (1u << 18);
            inp_len = default_len;
        }
        auto const n_prob = std::stod(opts.n_prob);
        auto const seed = std::stoull(opts.seed);
        std::cout << "Generating input sequence of length " << inp_len;
        std::cout << " with N probability " << n_prob << " and seed " << seed << "\n";
        sequences = std::vector<InputSequence>{ random_acgt( inp_len, n_prob, seed )};
        input_info = "random, length " + std::to_string(inp_len) + ", N probability "
            + opts.n_prob + ", seed " + std::to_string(seed);
    }
    std::cout << "Measuring " << opts.sample_ms << " ms per sample after at least "
        << opts.warmup_ms << " ms of warm-up, " << opts.repeats << " repeats\n";

    // Get the value for k.
    size_t k = 0;
    if( opts.k.size() ) {
        k = std::stoul(opts.k);
        std::cout << "Using k=" << k << "\n";
        if( k < 1 || k > 32 ) {
            throw std::invalid_argument(
                "Option -k has to be in [1, 32]."
            );
        }
    } else {
        std::cout << "No k provided, testing all values\n";
    }

    // Get the masks file
    std::vector<std::string> single_masks;
    std::vector<std::vector<std::string>> multi_masks;
    if( opts.masks_file.size() ) {
        // Use the same set of masks in both cases
        single_masks = load_lines( opts.masks_file );
        multi_masks.push_back(single_masks);
    } else {
        // Masks to use by default.
        // The default.txt mask is identical to W22L31.txt
        std::string const single_mask_file = "default.txt";
        std::vector<std::string> multi_mask_files = {
            "W10L15.txt",
            "W14L31.txt",
            "W18L31.txt",
            "W22L31.txt",
            "W26L31.txt",
            "W32L45.txt"
        };

        // By default, we test single masks with the `default`, and multi across all mask sets,
        // one of which has a span above 32.
        std::cout << "No masks provided, using defaults\n";
        auto bin_path = parent_directory(argv[0]) / "../masks/";
        single_masks = load_lines( (bin_path / single_mask_file).string() );
        for( auto const& mmf : multi_mask_files ) {
            multi_masks.push_back(load_lines( (bin_path / mmf).string() ));
        }

        // The plots label the one-mask rows of the for_each suites and the genome sweep, which do
        // not record their mask set, as the masks of W22L31.
        if( single_masks != multi_masks[3] ) {
            throw std::invalid_argument(
                "masks/default.txt has to equal masks/W22L31.txt (same masks, same order)."
            );
        }
    }
    std::cout << "Using " << single_masks.size() << " single masks\n";
    std::cout << "Using " << multi_masks.size() << " multi mask sets with {";
    for( auto const& masks : multi_masks ) {
        std::cout << " " << masks.size();
    }
    std::cout << " } masks\n";

    // Prepare output directory
    std::filesystem::path out_dir;
    try {
        out_dir = ensure_output_dir(opts.output_dir);
    } catch (std::exception const& e) {
        std::cerr << "Output directory error: " << e.what() << "\n";
        return 2;
    }

    // ------------------------------------------------------------------------
    //     Main
    // ------------------------------------------------------------------------

    // The genome sweep, on its own: a single pass over the whole input per repeat, as the input
    // is large, and no warm-up beyond the single pass that Microbench always runs before a timing.
    if (opts.genome_sweep) {
        if (opts.input_file.empty()) {
            std::cerr << "Error: --genome-sweep needs --input-fasta.\n";
            return 1;
        }
        std::size_t const mask_set = find_mask_set(single_masks, multi_masks);
        microbench_settings.sample_seconds = 1e-9;
        microbench_settings.warmup_seconds = 0.0;
        microbench_settings.repeats = 3;
        {
            auto os_info = get_ofstream(out_dir, "genome_sweep_sys_info.txt" );
            info_print_system(os_info);
            info_print_host(os_info);
            info_print_benchmark_build(os_info, FISK_BENCHMARK_SOURCE_REVISION);
            info_print_power(os_info);
            os_info << "Genome sweep:\n";
            os_info << "  input      : " << input_info << "\n";
            os_info << "  repeats    : " << microbench_settings.repeats
                    << ", one pass each, after one pass of warm-up\n";
            os_info << "  mask       : " << single_masks.front() << "\n";
            os_info << "  mask set   : " << mask_set << ", the " << single_masks.size()
                    << " single masks\n";
        }
        auto os = get_ofstream(out_dir, "genome_sweep.csv" );
        bench_genome_sweep(sequences, single_masks, os);
        return 0;
    }

    // ------------------------------------------------------------------------
    //     Suites
    // ------------------------------------------------------------------------

    // All suites, in the order in which they run, by their name, which is that of their CSV file
    // and of their suite column. The k-mer extraction runs either the given k, or all of them; the
    // for_each suites run k = 21 and 31. The for_each scaling runs last, as its input takes the
    // most memory.
    std::vector<std::pair<std::string, std::function<void(std::ostream&)>>> const suites = {
        { "bit_extract_weights", [](std::ostream& os) { bench_bit_extract_weights(os); } },
        { "bit_extract_blocks", [](std::ostream& os) { bench_bit_extract_blocks(os); } },
        { "char_encoder", [&](std::ostream& os) { bench_char_encoder(sequences, os); } },
        { "sequence_pack_unchecked", [&](std::ostream& os) {
            bench_sequence_pack_unchecked(sequences, os);
        } },
        { "sequence_pack_checked", [&](std::ostream& os) {
            bench_sequence_pack_checked(sequences, os);
        } },
        { "kmer_extract_ascii_checked", [&](std::ostream& os) {
            if (k == 0) {
                bench_kmer_extract_ascii_checked(sequences, os);
            } else {
                bench_kmer_extract_ascii_checked(sequences, k, k, os);
            }
        } },
        { "kmer_extract_ascii_unchecked", [&](std::ostream& os) {
            if (k == 0) {
                bench_kmer_extract_ascii_unchecked(sequences, os);
            } else {
                bench_kmer_extract_ascii_unchecked(sequences, k, k, os);
            }
        } },
        { "kmer_extract_packed_unchecked", [&](std::ostream& os) {
            if (k == 0) {
                bench_kmer_extract_packed_unchecked(sequences, os);
            } else {
                bench_kmer_extract_packed_unchecked(sequences, k, k, os);
            }
        } },
        { "kmer_extract_packed_checked", [&](std::ostream& os) {
            if (k == 0) {
                bench_kmer_extract_packed_checked(sequences, os);
            } else {
                bench_kmer_extract_packed_checked(sequences, k, k, os);
            }
        } },
        { "spaced_kmer_extract_ascii_checked_single", [&](std::ostream& os) {
            bench_spaced_kmer_extract_ascii_checked_single(sequences, single_masks, os);
        } },
        { "spaced_kmer_extract_ascii_checked_multi", [&](std::ostream& os) {
            bench_spaced_kmer_extract_ascii_checked_multi(sequences, multi_masks, os);
        } },
        { "spaced_kmer_extract_ascii_unchecked_single", [&](std::ostream& os) {
            bench_spaced_kmer_extract_ascii_unchecked_single(sequences, single_masks, os);
        } },
        { "spaced_kmer_extract_ascii_unchecked_multi", [&](std::ostream& os) {
            bench_spaced_kmer_extract_ascii_unchecked_multi(sequences, multi_masks, os);
        } },
        { "spaced_kmer_extract_packed_unchecked_single", [&](std::ostream& os) {
            bench_spaced_kmer_extract_packed_unchecked_single(sequences, single_masks, os);
        } },
        { "spaced_kmer_extract_packed_unchecked_multi", [&](std::ostream& os) {
            bench_spaced_kmer_extract_packed_unchecked_multi(sequences, multi_masks, os);
        } },
        { "spaced_kmer_extract_packed_checked_single", [&](std::ostream& os) {
            bench_spaced_kmer_extract_packed_checked_single(sequences, single_masks, os);
        } },
        { "spaced_kmer_extract_packed_checked_multi", [&](std::ostream& os) {
            bench_spaced_kmer_extract_packed_checked_multi(sequences, multi_masks, os);
        } },
        { "spaced_kmer_extract_packed_unchecked_spans", [&](std::ostream& os) {
            bench_spaced_kmer_extract_packed_unchecked_spans(sequences, os);
        } },
        { "spaced_kmer_extract_packed_checked_spans", [&](std::ostream& os) {
            bench_spaced_kmer_extract_packed_checked_spans(sequences, os);
        } },
        { "spaced_kmer_extract_ascii_unchecked_spans", [&](std::ostream& os) {
            bench_spaced_kmer_extract_ascii_unchecked_spans(sequences, os);
        } },
        { "spaced_kmer_extract_ascii_checked_spans", [&](std::ostream& os) {
            bench_spaced_kmer_extract_ascii_checked_spans(sequences, os);
        } },
        { "kmer_clark", [&](std::ostream& os) { bench_kmer_clark(sequences, os); } },
        { "for_each_kmer", [&](std::ostream& os) { bench_for_each_kmer(sequences, os); } },
        { "for_each_spaced_kmer_single", [&](std::ostream& os) {
            bench_for_each_spaced_kmer_single(sequences, single_masks, os);
        } },
        { "for_each_spaced_kmer_multi", [&](std::ostream& os) {
            bench_for_each_spaced_kmer_multi(sequences, single_masks, multi_masks, os);
        } },
        { "for_each_kmer_canonical", [&](std::ostream& os) {
            bench_for_each_kmer_canonical(sequences, os);
        } },
        { "for_each_spaced_kmer_canonical", [&](std::ostream& os) {
            bench_for_each_spaced_kmer_canonical(sequences, single_masks, os);
        } },
        { "for_each_scaling", [&](std::ostream& os) {
            bench_for_each_scaling(
                std::stoull(opts.scaling_max_length), std::stod(opts.n_prob),
                std::stoull(opts.seed), os
            );
        } },
    };

    // The names of --suites, each of which has to be one of the suites above.
    std::set<std::string> selected;
    for (std::size_t begin = 0; begin < opts.suites.size();) {
        auto const end = std::min(opts.suites.find(',', begin), opts.suites.size());
        selected.insert(opts.suites.substr(begin, end - begin));
        begin = end + 1;
    }
    for (auto const& name : selected) {
        auto const known = std::any_of(suites.begin(), suites.end(), [&](auto const& suite) {
            return suite.first == name;
        });
        if (!known) {
            std::cerr << "Error: unknown suite '" << name << "' in --suites. The suites are:\n";
            for (auto const& suite : suites) {
                std::cerr << "  " << suite.first << "\n";
            }
            return 1;
        }
    }

    // User output of system information
    {
        auto os_info = get_ofstream(out_dir, "sys_info.txt" );
        info_print_system(os_info);
        info_print_host(os_info);
        info_print_benchmark_build(os_info, FISK_BENCHMARK_SOURCE_REVISION);
        info_print_power(os_info);
        os_info << "Benchmark run:\n";
        os_info << "  input      : " << input_info << "\n";
        os_info << "  sample     : " << opts.sample_ms << " ms\n";
        os_info << "  warm-up    : " << opts.warmup_ms << " ms\n";
        os_info << "  repeats    : " << opts.repeats << "\n";
        os_info << "  scaling    : up to " << opts.scaling_max_length << " nucleotides\n";
        os_info << "Clock:\n";
        info_print_clock_max(os_info);
        info_print_clock(os_info, "before    ");
    }

    // Run the benchmarks
    for (auto const& [name, run] : suites) {
        if (selected.empty() || selected.count(name)) {
            auto os = get_ofstream(out_dir, name + ".csv");
            run(os);
        }
    }

    // The clock again after the last suite, on the same CPU, to show whether it changed.
    {
        std::ofstream os_info(out_dir / "sys_info.txt", std::ios::app);
        info_print_clock(os_info, "after     ");
    }

    return 0;
}
