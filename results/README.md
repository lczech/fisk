# Results

The results of the [benchmarks](../benchmarks/README.md), for each CPU and compiler that we tested, as written by `scripts/run_benchmarks.sh`. The plots are not in git; to make them, see [plot/README.md](../plot/README.md).

The results of one CPU and compiler are in `<CPU>/<Compiler>_<version>/`, such as `Intel_Core_7_240H/GCC_15/`:

 - `<mode>/`, for each mode of handling the results (`sum`, `barrier`, `write`, see [Measurements](../benchmarks/README.md#measurements)): one CSV per suite, `sys_info.txt` with the system, the build, the benchmark settings, and the clock of the CPU (the maximum that the OS reports, and the one measured before and after the suites), and `log.txt` with the output; `genome_sweep.csv`, with its own `genome_sweep_sys_info.txt` and `genome_sweep_log.txt`.
 - `human_genome.csv`: the output of the [example](../example/README.md) on the human genome.
 - `DuoHash/`: the results of the DuoHash benchmark, see below.

The folder of each CPU also has `run_log_<date>.txt`, all that `scripts/run_benchmarks.sh` printed in that run, with all its compilers.

The columns of the CSVs of the suites are described in [Measurements](../benchmarks/README.md#measurements).

**DuoHash.** The [DuoHash](https://github.com/CominLab/DuoHash) repository has a benchmark program of the spaced k-mer hashing methods FSH, ISSH, and MISSH, which [our fork of it](https://github.com/lczech/DuoHash) runs for the mask sets W10L15 to W32L45, for one mask (`single`) and for several (`multi`). `scripts/run_benchmarks.sh` runs it with each compiler, via `scripts/run_duohash.sh`, three times, as the program measures each case once. `DuoHash/` has the three runs, `run1.csv` to `run3.csv`, with the time per operation of each method and case, as `ns_per_op` (per input base and mask of its 150-base reads; the plots convert it to the time per spaced k-mer), their time and memory in `run1_time.txt` to `run3_time.txt`, the system and the build in `sys_info.txt`, and `best_of_3.csv`, with the lowest time of the three runs for each method and case, as `scripts/duohash_best_of_3.py` makes it; the plots use that one.
