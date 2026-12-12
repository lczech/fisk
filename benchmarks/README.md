# Benchmarks

The benchmark program `fisk_benchmarks`, which produced the results in the manuscript, see [results/](../results/README.md).

## Running the benchmarks

To build and run the benchmarks as for the results, call, in the main directory of the repository,

```
scripts/run_benchmarks.sh
```

This needs CMake (3.20 or later) and a C++20 compiler; on macOS, the Xcode command line tools, and CMake, e.g., from Homebrew. For stable timings, run it on mains power, with other programs closed. The script

 - builds and runs the benchmarks with GCC and Clang on Linux, as far as they are installed, or with Apple Clang on macOS, each in the three modes of handling the results, see [Measurements](#measurements), pinned to one CPU core on Linux;
 - runs the genome sweep (see [Suites](#suites)) in each mode, and the [example](../example/README.md) with each compiler, on the human genome, which it downloads once into `example/data/`; this needs curl, and about 5 GB of disk space and 4 GB of memory;
 - runs the benchmark of [our fork of DuoHash](https://github.com/lczech/DuoHash) with each compiler, three times, which it clones once into `build-bench/duohash/`; this needs git and python3, and about 6 GB of memory;
 - writes the results to `results/<CPU>/<Compiler>_<version>/`, see [results/README.md](../results/README.md).

Its main options are `--compilers` (e.g., `gcc,clang`) and `--modes` (e.g., `sum,write`) to run only some of them, `--skip-genome` to leave out the genome sweep and the example, `--skip-duohash` to leave out the DuoHash benchmark that the results compare against (see [results/README.md](../results/README.md)), and `--genome-file` to use an existing copy of the human genome instead of the download; everything after `--` is passed on to the program, e.g., `-- -k 31 --sample-ms 5`, or `-- --suites <list>` to run only some suites (see below). As the script first moves the previous results of each mode to `results/_archive/`, a run of a few suites goes best with `--results-dir`, `--skip-genome`, and `--skip-duohash`. `scripts/run_benchmarks.sh --help` lists all options. The plots are not in git; to make them from the results, see [plot/README.md](../plot/README.md).

### Running the program directly

`make` in the main directory of the repository builds the benchmarks and the tests, as `bin/fisk_benchmarks` and `bin/fisk_tests`. Each build runs in one mode, set by the CMake option `FISK_BENCHMARK_SINK_MODE` (`FISK_BENCHMARK_SINK_SUM` by default). Without options, the program runs all suites except the genome sweep, with the settings of the results in `results/`, and writes its CSVs to `results/` in the current directory, or to `--output-dir`. A single run, pinned to one CPU on Linux:

```
taskset -c 2 ./bin/fisk_benchmarks
```

`./bin/fisk_benchmarks --help` lists its options, such as the input (`--input-fasta`, `--input-length`), the value of k (`-k`), the masks (`--masks-file`), and the timing (`--sample-ms`, `--repeats`). `--suites` runs only the given suites, by the names of their CSV files, such as `--suites bit_extract_weights,bit_extract_blocks`; an unknown name stops the program with the list of suites. Without `--masks-file`, the program reads its masks from `masks/` in the repository, next to `bin/`. `--scaling-max-length 0` skips `for_each_scaling`, which takes the most memory, see [Suites](#suites).

## Measurements

Each suite times variants of an algorithm on the same input: by default, 256 Ki random nucleotides from a fixed seed. The exceptions are the `bit_extract_*` suites, which make random words and masks, `for_each_scaling`, which makes its own input of each length, and `genome_sweep`, which reads its FASTA file. Each measurement takes whole passes over the input, as many as fill the sample time (10 ms by default), after a short warm-up; each variant is measured several times (5 by default), in turn with the other variants of its case. The CSVs give the time per operation, such as per extracted k-mer: the minimum over the measurements as `ns_per_op`, as well as their median and mean, and the passes per measurement (`rounds`).

The mode (`sink.hpp`) sets what each variant does with its results:

 - `sum` adds them up, which the compiler can combine with the extraction, e.g., vectorize.
 - `barrier` passes each one through an optimization barrier, so that they cannot be combined.
 - `write` stores them in a small buffer, as a consumer that keeps its results does.

These modes thus reflect different aspects that a compiler might utilize and optimize differently in real code with user callbacks as well.
The `sequence_pack_*` and `kmer_clark` suites do not use the mode, and their `sink` column is `none`.

## Suites

| Suite | Measures |
|---|---|
| `kmer_extract_<input>_<check>` | The extraction of k-mers. |
| `spaced_kmer_extract_<input>_<check>_single`, `…_multi` | The extraction of spaced k-mers, for one mask, or several. |
| `spaced_kmer_extract_<input>_<check>_spans` | The extraction of spaced k-mers, for one mask per span from 1 to 128. |
| `sequence_pack_<check>` | The packing of ASCII input, with each word encoder. |
| `char_encoder` | The per-character encoding, from ASCII to 2-bit codes. |
| `bit_extract_weights` | The bit extraction, for masks of each weight. |
| `bit_extract_blocks` | The bit extraction, for masks of each number of blocks of consecutive 1s. |
| `kmer_clark` | The spaced k-mer code of CLARK-S, to examine its bottlenecks. |
| `for_each_kmer`, `for_each_spaced_kmer_single`, `…_multi` | The wrappers `for_each_kmer()` and `for_each_spaced_kmer()`, for k-mers, one mask, or all masks at once. |
| `for_each_kmer_canonical`, `for_each_spaced_kmer_canonical` | The wrappers `for_each_kmer_canonical()` and `for_each_spaced_kmer_canonical()`, and the ways to get canonical k-mers without them. |
| `for_each_scaling` | `for_each_kmer()`, `for_each_spaced_kmer()`, and their canonical functions over the length of the input. |
| `genome_sweep` | The wrappers and the packing, on the human genome. |

`<input>` is `ascii` or `packed`, and `<check>` is `checked` or `unchecked`. The extraction suites are named after the functions they test (see [Algorithms](../README.md#algorithms)), and their variants complete that name: for instance, the variant `rolling_scalar_ifs` of the suite `kmer_extract_ascii_checked` is `for_each_kmer_ascii_checked_rolling_scalar()` with the `CharEncoderIfs` encoder. The `sequence_pack_<check>` suites test `pack_sequence_<check>()`, with variants named after their word encoder. The Encoding and Layout are in the `case` column. The names of the SIMD variants end in the form of their callback: `_scalars` for one k-mer per call, `_vectors` for one SIMD vector of k-mers per call. The `chunked_*` variants pass a scratch buffer of their own; `for_each_kmer()` and `for_each_spaced_kmer()` call the overloads without one, which use a buffer per thread, and `chunked_scalar_threadlocal` of `kmer_extract_ascii_unchecked` times that form.

**`for_each_kmer`**, **`for_each_spaced_kmer_single`**, and **`for_each_spaced_kmer_multi`** time the wrappers `for_each_kmer()` and `for_each_spaced_kmer()` on the input of the other suites: k-mers with k = 21 and 31, whatever `-k` is (`k` in the `case` column), spaced k-mers with each of the single masks on its own (`mask`, its index), and with all of them at once (`mask_set`, the index of that set among the multi-mask sets, 3 for W22L31 by default; the program stops if the set is none of them). Each row is the default algorithm of the wrapper, which names it, as in `for_each_scaling`: `for_each_<kind>_<input>_<check>_<algorithm>`, such as `for_each_kmer_ascii_checked_chunked_simd_avx2`, from ASCII and from packed input, checked and unchecked, ACGT, LSB. The packed input is packed once, as in the packed suites, and the time is per k-mer of each mask, as in the direct suites, so that each row compares one to one with the direct call of the same algorithm there. Each runs with a callback of one k-mer at a time, or also of the vectors of the SIMD algorithms (`callback`). As the codes of N are unspecified in the unchecked loops, their sums are not compared. The three suites share the directory `for_each_loops/`, which reuses the loops of `for_each_scaling/` for k-mers and one mask from ASCII.

**`for_each_kmer_canonical`** and **`for_each_spaced_kmer_canonical`** time the wrappers `for_each_kmer_canonical()` and `for_each_spaced_kmer_canonical()` as the suites above, with the same cases (`callback`, `k` or `mask`), but checked only, the spaced k-mers with `CanonicalValidity::kBothStrands`: `for_each_kmer_canonical_<input>_checked_<algorithm>`. With a callback of one k-mer at a time, they also run the ways to get the canonical k-mers without these functions, from ASCII ([rc_baselines.hpp](rc_baselines.hpp)): for k-mers, `rolling_both_strands`, the rolling update of the k-mers of both strands, as in tools such as minimap2, and `rc_per_kmer`, `for_each_kmer()` with `reverse_complement()` of each k-mer; for spaced k-mers, `rolling_both_strands` (for spans up to 32), the rolling update of the windows of both strands with the bit extraction of the spaced k-mers that the default algorithm uses on the CPU (PEXT where it is likely fast, else the butterfly), taken out of the windows as CLARK-S takes its seeds out of the k-mers of both strands, and `by_hand`, `for_each_spaced_kmer()` with the mask and its reverse in one call, with `reverse_complement()` of the spaced k-mer of the reversed mask; and for both, `two_passes`, the forward function on the sequence and on its reverse complement, computed in the timed call into a buffer allocated outside of it, with the forward values stored by position. Each row hands the canonical k-mer of each position where both strands are valid to the sink, so that the sums of a case are compared, and the time is per position, as in the forward suites. The suites share `for_each_loops/` as well.

**`for_each_scaling`** runs k-mers (k = 31) and spaced k-mers (mask W22L31), checked and unchecked, and their canonical functions, checked, from 64 nucleotides up to 4 Gi nucleotides (`--scaling-max-length`), to show where the caches and the memory set their speed, and what a call costs on short input. Its input is in memory as a whole, 4 GiB by default. Each runs with a callback of one k-mer at a time, or also of the vectors of the SIMD algorithms (`callback` in the `case` column).

**`genome_sweep`** runs with `--genome-sweep --input-fasta <fasta>`, and then only this suite. It times the wrappers, checked, ACGT, LSB, from ASCII and from packed input: k-mers with k = 31 (`for_each_kmer_<form>`), spaced k-mers with the first of the single masks (`for_each_spaced_kmer_<form>`), and with all of them at once (`for_each_spaced_kmer_multi_<form>`), as in the for_each suites, where `<form>` is `scalars` for a callback of one k-mer at a time, or `vectors` for one that also takes the vectors of the SIMD algorithms. The packed input is the output of `pack_sequence_checked()`, whose time is a row of its own (`kind=pack`). The `case` column has the `input`, the `kind` (`kmers`, `spaced_kmers`, `spaced_kmers_multi`, or `pack`), and the default algorithm of the wrapper (`estimate`). The time is per position, times the number of masks for all masks at once, and per nucleotide for the packing. `genome_sweep_sys_info.txt` names the mask and the index of the set among the multi-mask sets; the program stops if the set is none of them. Each time is the best of 3 single passes over the genome.

Each suite has a directory here, with its `bench.cpp` and one `var_*.cpp` per variant, each in its own translation unit, so that the code of one cannot change how the compiler builds another. The shared driver code is in the files at the top level of this directory.

## External comparisons

The benchmarks compare against the code of other projects, in [external/](external/), each with its source and license in its header:

| Code | Suites |
|---|---|
| [zp7](https://github.com/zwegner/zp7) and [InstLatX64_Demo](https://github.com/InstLatx64/InstLatX64_Demo), software PEXT | `bit_extract_weights`, `bit_extract_blocks` |
| [CLARK](https://github.com/rouni001/CLARK), spaced k-mers of CLARK-S (GPL v3) | `kmer_clark` |
| [cute-nucleotides](https://github.com/Daniel-Liu-c0deb0t/cute-nucleotides) and [fastdna](https://github.com/eitanf/fastdna), packing of ASCII input | `sequence_pack_unchecked` |

The `missh` variant of `spaced_kmer_extract_ascii_checked_single` is a loose re-implementation of the extraction of [MISSH](https://github.com/CominLab/MISSH), as a baseline, and the `naive` variant of it and of `…_multi` is the same with a faster character encoder. The methods of the [DuoHash](https://github.com/CominLab/DuoHash) repository, such as MISSH itself, are timed by a benchmark program of their own, in [our fork of DuoHash](https://github.com/lczech/DuoHash), see [results/README.md](../results/README.md).
