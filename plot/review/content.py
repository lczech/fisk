"""Content of the review page. An entry: code, related figures and tables, recommendation, [(file, caption draft)], notes, decisions."""

DEF = ("The default algorithm is the variant that for_each_kmer() or for_each_spaced_kmer() runs on that CPU and compiler, "
       "measured as a direct call of its loop.")
SINK = "ACGT encoding, LSB layout, barrier mode (each k-mer is passed through an optimization barrier)"
BEST = "throughput = 1 / time, with the best of 5 repeats"
MEAN9 = "throughput = 1 / (mean over the 9 masks of W22L31 of the best of 5 repeats)"
ONE = "one k-mer per call"
VEC = "one SIMD vector of k-mers per call"
VNOTE = ("Scalar loops call back with one k-mer at a time also with a callback that takes SIMD vectors; their values are those of the "
         "figure with one k-mer per call. The numbers do not include the work of a consumer of the vectors; for checked input, they include "
         "setting the invalid lanes of each vector to zero.")
W22 = "Mask set W22L31: 9 masks of span 31 and weight 22."
CC = "Clang solid, GCC dashed."
SPANS = ("One generated mask per span: weight = min(32, (2 x span + 2) / 3), at least 2, positions spread evenly. "
         "Vertical lines: the mask needs one more piece from span 33, 58, 86 and 114 on. Steps at span 30 to 32: loops with fixed shifts. Up to span 57, the loop is compiled for its number of pieces; above, one slower loop runs over the pieces, so the step at 58 is larger than one more piece alone. The benchmarks set the maximum span to 128 (default of the library: 64).")
SCALAR_VEC = " Clang vectorizes the scalar butterfly for masks of several pieces."
FL = ("Throughput of for_each_kmer() and for_each_spaced_kmer() (the default algorithm) over the input length, 64 to 4 Gi nucleotides of random "
      "sequence, from ASCII, checked and unchecked, k = 31 and one mask of W22L31, " + SINK + ", {}; " + BEST + ".")

GROUPS = [
("Main figures", [
 ("M1", "S-fg has all four panels, S-ge (CSV) the numbers of all CPUs", "main", [
  ("M1-row", f"k-mers (k = 31) and spaced k-mers (one mask of W22L31) of the human genome (GRCh38), from ASCII, with for_each_kmer() and for_each_spaced_kmer() (the default algorithm), checked, {ONE}, {SINK}; best of 3 passes. Clang plain, GCC hatched."),
  ("M1-column", "As M1-row, for one column.")],
  ["Throughput per position, that is, n - k + 1 for each sequence; 5.3% of the positions have an N and emit no k-mer. The packed loops do not skip runs of N, so these make the genome slower, not faster (genome/random input in barrier mode: 1.01-1.08 AMD and M5, 1.1 Core 7, 1.2-1.3 Xeon, where memory probably adds to it).",
   "Default algorithm: Chunked AVX2 (k-mers, x86), Chunked Neon (k-mers, M5), Chunked PEXT (spaced, EPYC and Xeon), Chunked butterfly AVX2 (spaced, Ryzen), Chunked butterfly Neon (spaced, M5)."],
  []),
 ("M1d", "S-xa has all variants (default algorithms are the lines of S-xa), S-xp the packed input", "main", [("M1d", f"Spaced k-mers from ASCII, checked, over the span of the mask (1 to 128): the default algorithm, {ONE}, {SINK}; {BEST}. {CC} {DEF}")],
  [SPANS, "Default algorithms: Chunked PEXT on the EPYC and the Xeon, Chunked butterfly AVX2 on the Ryzen, Chunked butterfly Neon on the M5.",
   "PEXT from span 57 to 58: 0.49x (Clang) and 0.60x (GCC) on the EPYC and the Xeon; one more piece alone would be 0.67x. Ryzen GCC 0.68x, M5 0.66x."], []),
 ("M2", "S-pk has all variants and the AVX-512 bars, S-ce the encodings, S-td-pack-* (CSV) all numbers", "main", [("M2", f"Packing ASCII into two-bit codes, unchecked, ACTG encoding, LSB layout; {BEST}. No sink. DirectDouble: the encoder that for_each_kmer() packs with, AVX2 on x86 and Neon on the M5. FastDNA, cute-nucleotides: the fastest variant of each in that run.")],
  ["FastDNA: unordered PEXT, as it is, 2x and 4x unrolled; cute-nucleotides: mul and movemask. Which of the two variants of cute-nucleotides is the faster differs: mul on the EPYC (Clang) and the Ryzen, movemask on the EPYC (GCC) and the Xeon.",
   "External packers in their convention (ACTG, LSB). FastDNA needs PEXT, which the M5 does not have and the Ryzen only in microcode; cute-nucleotides is x86 only and has no publication (cite its repository)."],
  []),
]),
("Summaries of the extraction (supplement)", [
 ("M1a", "bars are part of S-ka at k = 31, of S-cu-ascii (checked) and of S-td-kmers-ascii-lsb-scalars (CSV)", "supp", [("M1a", f"k-mers from ASCII, checked, k = 31, {ONE}, {SINK}; {BEST}. Rolling: the loop with a lookup table; all others are the chunked loop, scalar or with SIMD. {DEF}")],
  ["Default: AVX2 on x86, Neon on the M5, a fixed order per CPU feature. Which variant is fastest depends on the callback: in barrier mode, the scalar loop is faster than the default at k = 31 on the Ryzen (Clang, 3.8 against 2.6), the Xeon (GCC, 4.1 against 2.9), and the M5 (5.8 against 4.3); in write mode the default is never slower at k = 8 to 29 (242 cases), see S-tm.",
   "The rolling loop takes 0.47-0.95 ns per k-mer (preprint: 0.88-1.17, with other compilers and partly other CPUs).",
   "Not called naive: the naive algorithm of the preprint for k-mers is re-extraction (S-ke)."], []),
 ("M1b", "extended by S-ss; the S-td-spaced-ascii-single tables (CSV)", "supp", [("M1b", f"Spaced k-mers from ASCII, checked, one mask at a time, {ONE}, {SINK}; {MEAN9}. PEXT: the chunked loop with PEXT; scalar to Neon: the chunked butterfly. {DEF}")],
  [W22, "The spread over the 9 masks is about 1% for all bars, so no whiskers. Naive is the textbook loop; the quoted ratios to it depend on how it is written."], []),
 ("M1c", "extended by S-sm; the S-td-spaced-ascii-multi tables (CSV)", "supp", [("M1c", f"Spaced k-mers from ASCII, checked, 9 masks per position (W22L31), throughput per spaced k-mer, that is, per mask and position, {ONE}, {SINK}; {BEST}. Variants as in M1b.")],
  ["The masks share the window of one position. The high values of the EPYC are real: Zen 5 runs 3 PEXT per cycle (AMD Pub. 58455 Rev. 1.00, 2.10.2, p. 41), of which we reach about 2 (0.51-0.55 cycles per spaced k-mer from packed input, unchecked); Zen 4 and the Xeon run 1 per cycle (Xeon and Core 7: 1.0 cycles per spaced k-mer with one mask). The barrier puts every value into a register.",
   "The benchmarks allow up to 10 masks per call (default of the library: 4)."], []),
]),
("k-mers", [
 ("S-ke", "S-ka has the SIMD variants; M1a at k = 31; S-td-kmers-ascii-lsb-scalars (CSV)", "supp", [
  ("S-ke", f"Character encoders (if, switch, ASCII bit trick, lookup table) in the rolling loop and re-extracted for every k-mer, and the chunked scalar loop, over k: k-mers from ASCII, checked, {ONE}, {SINK}; throughput = 1 / best of 5 repeats, log scale. Solid: rolling and chunked, dashed: re-extracted. Up to k = 29, a k-mer fits into one 64-bit word at any of the four bit offsets within a byte (58 + 6 = 64 bits); longer ones need a second load, hence the drop of the chunked loop.")],
  ["One panel per CPU and compiler, the place of the missing M5 GCC run has the legend."], []),
 ("S-ka", "M1a (k = 31), S-ke (encoders), S-tm (modes), S-td-kmers-ascii-lsb-* (CSV)", "supp", [
  ("S-ka", f"k-mers from ASCII, checked, over k, {ONE}, {SINK}; {BEST}. {CC} One panel per CPU. SSE2, AVX2, AVX-512 from light to dark. {DEF}"),
  ("S-ka-vectors", f"k-mers from ASCII, checked, over k, {VEC}, {SINK}; {BEST}. {CC} {VNOTE}")],
  ["k <= 29 are faster (see S-ke). At k = 31 the values of S-ka are those of M1a.",
   "In barrier mode, the scalar loop beats the SIMD loop with one k-mer per call for most k (up to 2.6x on the Ryzen); in write mode the SIMD loop is never slower at k = 8 to 29, and in sum mode only on the M5 (1.7x). Hence the default stays the SIMD loop, see S-tm."],
  []),
 ("S-kp", "S-cu-packed (checked bars), S-td-kmers-packed-* (CSV)", "supp", [
  ("S-kp", f"k-mers from packed input, checked, over k, {ONE}, {SINK}; {BEST}. {CC} One panel per CPU."),
  ("S-kp-vectors", f"k-mers from packed input, checked, over k, {VEC}, {SINK}; {BEST}. {CC} {VNOTE}")],
  ["At k = 31 the lines of S-kp are the same measurements as the checked bars of S-cu-packed."], []),
]),
("Spaced k-mers", [
 ("S-ss", "extends M1b (same naive, PEXT and chunked butterfly bars); S-sm for 9 masks; S-td-spaced-ascii-single-* (CSV)", "supp", [
  ("S-ss", f"Spaced k-mers from ASCII, checked, one mask at a time, {ONE}, {SINK}; {MEAN9}; whiskers: min and max over the masks. The extended set of M1b, with the alternatives that are not used: the rolling block shift, scalar and SIMD."),
  ("S-ss-vectors", f"Spaced k-mers from ASCII, checked, one mask at a time, {VEC}, {SINK}; {MEAN9}; whiskers: min and max over the masks. {VNOTE}")],
  [W22, "The block shifts run on the rolling loop, the PEXT and butterfly bars on the chunked one: these bars do not compare the bit extraction alone. The whiskers matter for the block shifts (1.2-2.0x over the masks), which depend on the number of blocks; all others vary by about 1%.",
   "Block shift numbers depend on the code that the compiler makes (a longer error message changed one by 24%): quote them only roughly.",
   "Scalar variants in the vectors figure: Naive, Rolling block shift (8x unrolled), Chunked PEXT, Chunked butterfly."], []),
 ("S-sm", "extends M1c; S-td-spaced-ascii-multi-* (CSV)", "supp", [
  ("S-sm", f"Spaced k-mers from ASCII, checked, 9 masks per position (W22L31), throughput per spaced k-mer, {ONE}, {SINK}; {BEST}. The extended set of M1c."),
  ("S-sm-vectors", f"Spaced k-mers from ASCII, checked, 9 masks per position (W22L31), throughput per spaced k-mer, {VEC}, {SINK}; {BEST}. {VNOTE}")],
  ["As S-ss. One mask set, no whiskers."], []),
 ("S-xa", "M1d (default lines)", "supp", [
  ("S-xa", f"Spaced k-mers from ASCII, checked, over the span of the mask (1 to 128), {ONE}, {SINK}; {BEST}. {CC} One panel per CPU."),
  ("S-xa-vectors", f"Spaced k-mers from ASCII, checked, over the span of the mask, {VEC}, {SINK}; {BEST}. {CC} {VNOTE}")],
  [SPANS + SCALAR_VEC, "The mask at span 31 is not one of W22L31, so the values at span 31 are not those of the bars in S-cu-ascii (they agree within a few percent). No rolling line: the rolling loops go up to span 32 only."],
  []),
 ("S-xp", "packed version of S-xa", "supp", [
  ("S-xp", f"Spaced k-mers from packed input, checked, over the span of the mask (1 to 128), {ONE}, {SINK}; {BEST}. {CC} One panel per CPU."),
  ("S-xp-vectors", f"Spaced k-mers from packed input, checked, over the span of the mask, {VEC}, {SINK}; {BEST}. {CC} {VNOTE}")],
  [SPANS + SCALAR_VEC], []),
 ("S-fl", "S-fg (genome), for_each_scaling of one run (below)", "supp", [("S-fl", FL.format(ONE) + " Crosses: the sizes of the data caches (L1 data, L2, L3) of the CPU, on the lines, where the input has that length."), ("S-fl-vectors", FL.format(VEC) + " " + VNOTE)],
  ["Short sequences are slower, as each call has a fixed cost. The range of the y-axis is shared per row.",
   "The drops are at the sizes of the caches: EPYC L2 1 MiB, L3 32 MiB; Ryzen L3 4 MiB (per core complex); Xeon L3 300 MiB, where the Xeon drops for long inputs; M5 L2 16 MiB (no L3 in sys_info), hardly a drop.",
   "On the EPYC and the Xeon, spaced k-mers run the scalar PEXT, which calls back with single k-mers also with a vector callback (vectors/single 1.00-1.01).",
   "The genome is read from memory in all runs."], []),
 ("S-fg", "M1-row and M1-column show the two ASCII panels; S-ge (CSV)", "supp", [("S-fg", f"k-mers (k = 31) and spaced k-mers (one mask of W22L31) of the human genome (GRCh38), from ASCII and from packed input, with for_each_kmer() and for_each_spaced_kmer() (the default algorithm), checked, {ONE}, {SINK}; best of 3 passes.")],
  ["See M1 for the N positions. The text quotes these numbers (barrier), not the example's."], []),
]),
("Checked, layouts, encodings, vectors", [
 ("S-cu", "checked bars: M1a, M1b, M1c (ASCII); S-kp (k-mers, packed); S-td-*-scalars (CSV)", "supp", [
  ("S-cu-ascii", f"Checked (dark) against unchecked (light), from ASCII: k-mers (k = 31), spaced k-mers with one mask and with 9 masks per position, {ONE}, {SINK}; best of 5 repeats, mean over the 9 masks of W22L31. PEXT, scalar (chunked scalar for k-mers, chunked butterfly otherwise) and SIMD archs."),
  ("S-cu-packed", "As S-cu-ascii, from packed input (bytewise loops).")],
  ["Shows also how the spaced k-mers get faster with wider SIMD vectors (SSE2 to AVX-512).",
   "The check is not free everywhere: PEXT from ASCII, one mask, checked/unchecked time Xeon 1.28 (Clang) and 1.11 (GCC), Core 7 1.19 and 1.09; from packed input 1.03-1.05. It costs one test per 32 positions; the checked loop runs them as one unrolled block, the unchecked scalar loops one step at a time, so on AMD Zen 4/5 the checked form can be faster. The cause of the Xeon Clang gap is not known.",
   "The first row has no PEXT bars (k-mers do not need bit extraction)."], []),
 ("S-pk", "M2 (selection), S-td-pack-unchecked-actg-lsb (CSV)", "supp", [("S-pk", f"Packing ASCII into two-bit codes, unchecked, ACTG encoding, LSB layout, all SIMD archs of DirectDouble and all variants of FastDNA (unordered PEXT) and cute-nucleotides; {BEST}. No sink.")],
  ["This is the old M2 plus FastDNA 4x unrolled. The AVX-512 bars are not what the k-mer loops pack with."], []),
 ("S-la", "S-td-kmers-ascii-lsb-scalars, S-td-kmers-ascii-msb-scalars (CSV) are the two sides of the bars", "supp", [
  ("S-la", f"Layouts LSB and MSB: k-mers from ASCII, checked, k = 31, ACGT encoding, {ONE}, barrier mode; {BEST}."),
  ("S-la-cpus", "As S-la, one panel per algorithm, LSB dark, MSB light.")],
  ["SIMD: LSB is 1.01 to 1.52x faster than MSB; scalar: mixed, 0.59 to 1.31x."],
  []),
 ("S-ce", "S-td-pack-unchecked-* (CSV), M2, S-pk", "supp", [
  ("S-ce", f"Encodings ACGT and ACTG: packing ASCII, unchecked, LSB layout; {BEST}. No sink."),
  ("S-ce-cpus", "As S-ce, one panel per algorithm, ACGT dark, ACTG light.")], ["Our SIMD encoders cost the same for both."], []),
 ("S-sv", "S-ss and S-ss-vectors have the same bars", "supp", [
  ("S-sv", f"One k-mer per call against one SIMD vector per call: spaced k-mers from ASCII, checked, one mask at a time, chunked butterfly, {SINK}; {MEAN9}."),
  ("S-sv-cpus", "As S-sv, one panel per instruction set, one k-mer per call dark, SIMD vectors light.")],
  ["A vector callback gets whole SIMD vectors; the numbers do not include the cost of a consumer; they include setting invalid lanes to zero."], []),
]),
("Bit extraction", [
 ("S-bw", "S-bo-weights has the means", "supp", [
  ("S-bw", "Bit extraction over the weight of the mask (popcount), per CPU and compiler; throughput = 1 / best of 5 repeats, barrier mode, log scale.")],
  ["The throughput depends on the weight for the loop baselines (bit loop, block shift), and for PEXT on the Ryzen 4750U (0.17 to 0.016 G/s); the others are flat."], []),
 ("S-bb", "S-bo-blocks has the means", "supp", [
  ("S-bb", "Bit extraction over the number of blocks (runs of 1s) of the mask, per CPU and compiler; throughput = 1 / best of 5 repeats, barrier mode, log scale.")], [], []),
 ("S-bo", "means of S-bw and S-bb", "supp", [
  ("S-bo-weights", "Bit extraction, mean over the mask weights; throughput = 1 / (mean over the weights of the best of 5 repeats), barrier mode, log scale; whiskers: the fastest and the slowest weight."),
  ("S-bo-blocks", "Bit extraction, mean over the numbers of blocks; same definition.")],
  ["The upper ends of the whiskers of the loops are the mask without any 1 (weight 0, no block), where they end at once. Butterfly, byte lookup and PEXT (not on the Ryzen) are flat, so their whiskers are invisible."],
  []),
]),
("Existing methods", [
 ("S-dh", "S-dr has the speedups", "supp", [
  ("S-dh-single", "Spaced k-mers with DuoHash, one mask (the first of W22L31); throughput per spaced k-mer, best of 3 runs."),
  ("S-dh-multi", "Spaced k-mers with DuoHash, all 9 masks of W22L31; throughput per spaced k-mer, best of 3 runs.")],
  ["The benchmark is ours, in our fork of DuoHash: 500,000 random reads of 150 bases; the masks, the flags (-O3 without -march=native) and the allocation per read are DuoHash's; our benchmarks are built with -O3 -march=native. Its times per input base and mask are converted by 150/(151-31) = 1.25 to the time per spaced k-mer. Unchecked (N is encoded as A), LSB-equivalent; includes storing all results.",
   "The methods depend strongly on the hardware: Apple CPUs are fast with them (M5 ISSH 0.50 G/s, 0.37-0.50 over the three runs; M1 Pro, new runs of 2026-12-01, not in the figures: 0.226 G/s in all three runs, faster than all x86 CPUs but the EPYC 9655 with 0.3), while their naive method is not faster than elsewhere (M5 0.108, M1 Pro 0.068, EPYC 9655 0.079-0.125 G/s). The old M1 Pro numbers (per input base, ISSH 4.5 to 6.5 ns for one mask, 5.3 to 22.5 ns for all masks, by mask set) were unstable; the new ones are stable.",
   "MISSH col parallel is left out (same as MISSH col). M5: the ISSH bar is the fastest of three runs (2.08, 1.59, 2.17 ns), kept."],
  []),
 ("S-cl", "numbers table (CLARK-S), no table of its own", "supp or drop", [("S-cl", "CLARK-S: its loop over spaced k-mers from ASCII with 3 masks, as it is and improved by us; per position, best of 5 repeats. No sink.")],
  ["Masks of CLARK-S: T295, T38570, T58570. The title says CLARK, the bars CLARK-S. The improvement per run is in the box below (CLARK-S row of the numbers)."], []),
]),
("Default algorithm and fastest variant", [
 ("S-pf", "S-tp, S-tp-vectors (CSV, with the names of all runs), S-tm (modes), M1a-c (default bars)", "supp", [
  ("S-pf", f"The default algorithm and the fastest production variant, per CPU and compiler, from ASCII, checked: k-mers (k = 31), spaced k-mers with one mask, and with 9 masks of W22L31 per position, {ONE}, {SINK}. {DEF}"),
  ("S-pf-vectors", f"As S-pf, {VEC}. {VNOTE}")],
  ["Where the fastest one is another variant than the default, one k-mer per call: Ryzen Clang Chunked scalar (3.78 against 2.56), Xeon Clang Chunked SSE2 (2.84 against 2.83), Xeon GCC Chunked scalar (4.13 against 2.85), M5 Chunked scalar (5.81 against 4.34); spaced k-mers: none.",
   "SIMD vectors: EPYC Clang and GCC Chunked AVX-512 (15.6 against 13.3, 16.9 against 12.3), spaced one mask Chunked butterfly AVX-512 (3.67 against 3.57, 3.81 against 3.36); Ryzen Clang Chunked SSE2 (4.21 against 3.67); Xeon GCC Chunked AVX-512 (8.24 against 7.18); M5 Chunked scalar (5.81 against 5.65).",
   "The default is a fixed pick per CPU feature. Which variant is fastest depends on what the callback does (S-tm). Production variants are the loops of for_each_kmer() and for_each_spaced_kmer() with all SIMD widths; rolling loops are not among them (M5, one mask: Rolling butterfly Neon 1.18 against the default 1.05).",
   "The same loop can run 14-21% apart in two places of one binary, so small differences between default and fastest are not meaningful."], []),
]),
]
