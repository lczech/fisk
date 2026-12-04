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
 ("M1", "S-ge (CSV) has the numbers of all CPUs; M1 (one column) and S-fg are dropped, as M1-eight has all their panels", "main", [
  ("M1-eight", f"k-mers (k = 31) and spaced k-mers (one mask of W22L31) of the human genome (GRCh38), with for_each_kmer() and for_each_spaced_kmer() (the default algorithm of each run), checked, {SINK}; best of 3 passes. Columns: from ASCII with one k-mer per call, from ASCII with SIMD vectors, from packed input with one k-mer per call, and from packed input with SIMD vectors (packing not included); k-mers above, spaced k-mers below. Clang plain, GCC hatched."),
  ("M1-six", "As M1-eight, without the column of packed input with one k-mer per call.")],
  ["Throughput per position, that is, n - k + 1 for each sequence; 5.3% of the positions have an N and emit no k-mer. The packed loops do not skip runs of N, so these make the genome slower, not faster (genome/random input in barrier mode: 1.01-1.08 AMD and M5, 1.1 Core 7, 1.2-1.3 Xeon, where memory probably adds to it).",
   "Default algorithm: Chunked AVX2 (k-mers, x86), Chunked Neon (k-mers, M5), Chunked PEXT (spaced, EPYC and Xeon), Chunked butterfly AVX2 (spaced, Ryzen), Chunked butterfly Neon (spaced, M5).",
   "With SIMD vectors and packed input, the k-mers reach 4.1-17 G/s instead of 2.3-6.5. Packed input alone, one k-mer per call (the new third column): k-mers 2.8-7.6 G/s, 1.16-1.35x of ASCII; spaced k-mers 1.0-4.1 G/s, 1.03-1.36x. The spaced k-mers gain little from SIMD vectors: on the EPYC and the Xeon the default is the scalar PEXT loop, which calls back with one k-mer at a time also for a callback that takes vectors (so the vectors columns equal the one-k-mer columns there). Several masks per position cannot be shown on the genome (no data); M1c has them on random input (up to 8 G/s on the EPYC).",
   "Width: M1-eight is for the full width of a page (17 cm print); its panels are 4 cm wide there, with the same font sizes as all other figures.",
   "for_each against a direct call of the same loop, on the genome (barrier): mostly within 5%, but 0.75-1.26x over the 12 runs (figure runs 0.89-1.23x). M1-eight (for_each) and M1a (direct call) can therefore differ: EPYC 9655 GCC k-mers 5.6 against 6.7 G/s (1.19x). Reasons are the compiler context (inlining of the callback, register use), not different algorithms."],
  []),
 ("M1d", "S-xa has all variants (default algorithms are the lines of S-xa), S-xp the packed input", "main", [("M1d", f"Spaced k-mers from ASCII, checked, over the span of the mask (1 to 128): the default algorithm, {ONE}, {SINK}; {BEST}. {CC} {DEF} Gray vertical lines: from these spans on, the mask needs one more piece (a span of up to 32 is one piece; a longer mask has pieces of 28 positions and a last one of up to 29), which costs one more extraction step.")],
  [SPANS, "Default algorithms: Chunked PEXT on the EPYC and the Xeon, Chunked butterfly AVX2 on the Ryzen, Chunked butterfly Neon on the M5.",
   "For the caption of the 9-mask panel (top): With 9 masks per position, the EPYC 9655 gains the most (2.2-2.3x the throughput with one mask), as its Zen 5 cores run three PEXT instructions per cycle; the other CPUs gain 1.1-1.3x.",
   "PEXT from span 57 to 58: 0.49x (Clang) and 0.60x (GCC) on the EPYC and the Xeon; one more piece alone would be 0.67x. Ryzen GCC 0.68x, M5 0.66x."], []),
 ("M2", "S-pk has all variants and the AVX-512 bars, S-ce the encodings, S-td-pack-* (CSV) all numbers", "main", [("M2", f"Packing ASCII into two-bit codes, unchecked, ACTG encoding, LSB layout; {BEST}. No sink. Scalar, AVX2 / Neon: our encoders (Neon on the M5). FastDNA, cute-nucleotides: the fastest variant of each in that run; the M5 has neither (FastDNA needs PEXT, cute-nucleotides is x86 only). AVX-512 is up to 1.9x faster still (EPYC 9655: 181 G/s, see S-pk), but is not the default, as the library prefers AVX2 in builds with AVX-512, see the notes."),
  ],
  ["In builds with AVX-512, the library packs with AVX2 (DefaultWordEncoder, and for_each_kmer()): its estimate does not use AVX-512, as its k-mer loops with single k-mers are not faster with it. For packing alone, AVX-512 is faster on all three CPUs that have it (1.15x 9684X, 1.15x Xeon, 1.9x 9655): making it the default packer of AVX-512 builds is a library change for later, which would need new runs.",
   "Scalar is WordEncoderButterfly, the encoder of a build without SIMD (Clang vectorizes it on AVX-512, hence the 65 G/s on the EPYC); AVX2 / Neon is WordEncoderDirectDouble, which for_each_kmer() packs with. Their names are in S-pk.",
   "Unchecked, as neither external packer checks its input: both encode any character as one of the four codes (FastDNA: table or PEXT on two bits of the character; cute-nucleotides: the same bits).",
   "FastDNA: unordered PEXT and 2x unrolled, as in its repository (our 4x unrolled variant is in the tables only); cute-nucleotides: mul and movemask. Which of the two variants of cute-nucleotides is the faster differs: mul on the EPYC (Clang) and the Ryzen, movemask on the EPYC (GCC) and the Xeon.",
   "External packers in their convention (ACTG, LSB). FastDNA needs PEXT, which the M5 does not have and the Ryzen only in microcode; cute-nucleotides is x86 only and has no publication (cite its repository)."],
  []),
]),
("k-mers", [
 ("M1a", "bars are part of S-ka at k = 31, of S-cu-ascii (checked) and of S-td-kmers-ascii-lsb-scalars (CSV)", "supp", [("M1a", f"k-mers from ASCII, checked, k = 31, {ONE}, {SINK}; {BEST}. Rolling: the loop with a lookup table; all others are the chunked loop, scalar or with SIMD. {DEF}")],
  ["The chunked loops, Chunked scalar included, pack each chunk with the SIMD encoder DirectDouble (AVX2 on x86, Neon on the M5), as for_each_kmer() does; so 'scalar' is the extraction from the packed chunk.", "Why the default stays the SIMD loop although the scalar loop wins here: barrier mode is the hardest case for SIMD, as every k-mer has to be unpacked from the vectors into a register of its own; with callbacks that store or add up the k-mers the SIMD loop is the faster one (S-pm), and the SIMD-vector figures show what a callback that takes vectors reaches. One k-mer per call is what most users write.", "For the text: the default is a fixed order per CPU feature; in-situ tuning (timing the candidates at run time) was tried and found very fragile.",
   "Default: AVX2 on x86, Neon on the M5, a fixed order per CPU feature. Which variant is fastest depends on the callback: in barrier mode, the scalar loop is faster than the default at k = 31 on the Ryzen (Clang, 3.8 against 2.6), the Xeon (GCC, 4.1 against 2.9), and the M5 (5.8 against 4.3); in write mode the default is never slower at k = 8 to 29 in the 11 runs of v3 (242 cases), but the M1 Pro (tables only) is an exception: there the scalar loop is faster in all its 22 cases (up to 1.13x); see S-pm and S-tm.",
   "The rolling loop takes 0.47-0.95 ns per k-mer (preprint: 0.88-1.17, with other compilers and partly other CPUs).",
   "Not called naive: the naive algorithm of the preprint for k-mers is re-extraction (S-ke)."], []),
 ("S-ke", "S-ka has the SIMD variants; M1a at k = 31; S-td-kmers-ascii-lsb-scalars (CSV)", "supp", [
  ("S-ke", f"Character encoders (if, switch, ASCII bit trick, lookup table) in the rolling loop and re-extracted for every k-mer, and the chunked scalar loop, over k: k-mers from ASCII, checked, {ONE}, {SINK}; throughput = 1 / best of 5 repeats, log scale. Solid: rolling and chunked, dashed: re-extracted. Up to k = 29, a k-mer fits into one 64-bit word at any of the four bit offsets within a byte (58 + 6 = 64 bits); longer ones need a second load, hence the drop of the chunked loop.")],
  ["One panel per CPU and compiler, the place of the missing M5 GCC run has the legend."], []),
 ("S-ka", "M1a (k = 31), S-ke (encoders), S-pm (modes), S-td-kmers-ascii-lsb-* (CSV)", "supp", [
  ("S-ka-scalars", f"k-mers from ASCII, checked, over k, {ONE}, {SINK}; {BEST}. {CC} One panel per CPU. Scalar, SSE2 / Neon, AVX2, AVX-512 from light to dark; Rolling in gray. {DEF}"),
  ("S-ka-vectors", f"k-mers from ASCII, checked, over k, {VEC}, {SINK}; {BEST}. {CC} {VNOTE}")],
  ["k <= 29 are faster (see S-ke). At k = 31 the values of S-ka are those of M1a.",
   "The chunked loops, Chunked scalar included, pack each chunk with the SIMD encoder DirectDouble (AVX2 on x86, Neon on the M5), as for_each_kmer() does; so 'scalar' is the extraction from the packed chunk.",
   "In barrier mode, the scalar loop beats the SIMD loop with one k-mer per call for most k (up to 2.6x on the Ryzen); in write mode the SIMD loop is never slower at k = 8 to 29 (except on the M1 Pro, tables only, up to 1.13x), and in sum mode only on the M5 (1.7x) and the M1 Pro. Hence the default stays the SIMD loop, see S-tm."],
  []),
 ("S-kp", "S-cu-packed (checked bars), S-td-kmers-packed-* (CSV)", "supp", [
  ("S-kp-scalars", f"k-mers from packed input, checked, over k, {ONE}, {SINK}; {BEST}. {CC} One panel per CPU."),
  ("S-kp-vectors", f"k-mers from packed input, checked, over k, {VEC}, {SINK}; {BEST}. {CC} {VNOTE}")],
  ["At k = 31 the lines of S-kp are the same measurements as the checked bars of S-cu-packed."], []),
]),
("Spaced k-mers", [
 ("M1b", "extended by S-ss; the S-td-spaced-ascii-single tables (CSV)", "supp", [("M1b", f"Spaced k-mers from ASCII, checked, one mask at a time, {ONE}, {SINK}; {MEAN9}. PEXT: the chunked loop with PEXT; scalar to Neon: the chunked butterfly. {DEF}")],
  [W22, "The spread over the 9 masks is about 1% for all bars, so no whiskers. Naive is the textbook loop; the quoted ratios to it depend on how it is written. PEXT on the Ryzen 4750U (Zen 2) is microcoded, hence its very low bars."], []),
 ("S-ss", "extends M1b (same naive, PEXT and chunked butterfly bars); S-sm for 9 masks; S-td-spaced-ascii-single-* (CSV)", "supp", [
  ("S-ss-scalars", f"Spaced k-mers from ASCII, checked, one mask at a time, {ONE}, {SINK}; {MEAN9}; whiskers: min and max over the masks. The extended set of M1b, with the alternatives that are not used: the rolling block shift, scalar and SIMD. The block shifts run on the rolling loop, the PEXT and butterfly bars on the chunked one, so the bars do not compare the bit extraction alone."),
  ("S-ss-vectors", f"Spaced k-mers from ASCII, checked, one mask at a time, {VEC}, {SINK}; {MEAN9}; whiskers: min and max over the masks. {VNOTE}")],
  [W22, "PEXT on the Ryzen 4750U (Zen 2) is microcoded, hence its very low bars.",
   "The block shifts run on the rolling loop, the PEXT and butterfly bars on the chunked one: these bars do not compare the bit extraction alone. The whiskers matter for the block shifts (1.2-2.0x over the masks), which depend on the number of blocks; all others vary by about 1%.",
   "Block shift numbers depend on the code that the compiler makes (a longer error message changed one by 24%): quote them only roughly.",
   "Scalar variants in the vectors figure: Naive, Rolling block shift (8x unrolled), Chunked PEXT, Chunked butterfly."], []),
 ("M1c", "extended by S-sm; the S-td-spaced-ascii-multi tables (CSV)", "supp", [("M1c", f"Spaced k-mers from ASCII, checked, 9 masks per position (W22L31), throughput per spaced k-mer, that is, per mask and position, {ONE}, {SINK}; {BEST}. Variants as in M1b.")],
  ["The masks share the window of one position. The high values of the EPYC are real: Zen 5 runs 3 PEXT per cycle (AMD Pub. 58455 Rev. 1.00, 2.10.2, p. 41), of which we reach about 2 (0.51-0.55 cycles per spaced k-mer from packed input, unchecked); Zen 4 and the Xeon run 1 per cycle (Xeon and Core 7: 1.0 cycles per spaced k-mer with one mask). The barrier puts every value into a register.",
   "The benchmarks allow up to 10 masks per call (default of the library: 4)."], []),
 ("S-sm", "extends M1c; S-td-spaced-ascii-multi-* (CSV)", "supp", [
  ("S-sm-scalars", f"Spaced k-mers from ASCII, checked, 9 masks per position (W22L31), throughput per spaced k-mer, {ONE}, {SINK}; {BEST}. The extended set of M1c. The block shifts run on the rolling loop, the PEXT and butterfly bars on the chunked one, so the bars do not compare the bit extraction alone."),
  ("S-sm-vectors", f"Spaced k-mers from ASCII, checked, 9 masks per position (W22L31), throughput per spaced k-mer, {VEC}, {SINK}; {BEST}. {VNOTE}")],
  ["As S-ss. One mask set, no whiskers."], []),
 ("S-xa", "M1d (default lines)", "supp", [
  ("S-xa-scalars", f"Spaced k-mers from ASCII, checked, over the span of the mask (1 to 128), {ONE}, {SINK}; {BEST}. {CC} One panel per CPU. Gray vertical lines: from these spans on, the mask needs one more piece (a span of up to 32 is one piece; a longer mask has pieces of 28 positions and a last one of up to 29), which costs one more extraction step."),
  ("S-xa-vectors", f"Spaced k-mers from ASCII, checked, over the span of the mask, {VEC}, {SINK}; {BEST}. {CC} {VNOTE}")],
  [SPANS + SCALAR_VEC, "The mask at span 31 is not one of W22L31, so the values at span 31 are not those of the bars in S-cu-ascii (they agree within a few percent). No rolling line: the rolling loops go up to span 32 only."],
  []),
 ("S-xp", "packed version of S-xa", "supp", [
  ("S-xp-scalars", f"Spaced k-mers from packed input, checked, over the span of the mask (1 to 128), {ONE}, {SINK}; {BEST}. {CC} One panel per CPU. Gray vertical lines: from these spans on, the mask needs one more piece (a span of up to 32 is one piece; a longer mask has pieces of 28 positions and a last one of up to 29), which costs one more extraction step."),
  ("S-xp-vectors", f"Spaced k-mers from packed input, checked, over the span of the mask, {VEC}, {SINK}; {BEST}. {CC} {VNOTE}")],
  [SPANS + SCALAR_VEC], []),
 ("S-fl", "M1-eight (genome)", "supp", [("S-fl-scalars", FL.format(ONE) + " Crosses: the sizes of the data caches (L1 data, L2, L3) of the CPU, on the lines, where the input has that length."), ("S-fl-vectors", FL.format(VEC) + " " + VNOTE)],
  ["Below about 1 kb, a fixed cost per call of about 5 to 25 ns (20 to 90 cycles; packing into the buffer, setup, and the last partial step) lowers the throughput per k-mer: to about 25 to 55% of the plateau at 64 nucleotides (one k-mer per call), 50 to 80% at 128, and over 95% from 1 kb on. Each length is one sequence, timed repeatedly; reads of varying length cost somewhat more per call (draft caption sentence).",
   "The fixed cost is mostly real, not an artifact of the benchmark. Of the fixed cost, 60-85% is library work that every call pays (packing into the per-thread buffer with resizing and zeroing its padding, re-reading the just stored codes, dispatch, the tail); 15-40% is the call through a function that is not inlined, as a user calling per read also has; the timing harness adds 0-4 ns. The benchmark is even a bit kind to short inputs: one fixed length repeated, lengths of powers of two. Reads of varying length at random offsets cost 20-41 ns per call on the Core 7 against 12-23 ns in the benchmark form. So the figure starts at 64, as reads of 100-300 nucleotides are where it matters (50-90% of the plateau).",
   "Possibly for the library later (not for the manuscript): the per-call packing setup (thread-local buffer, resize, memset of the padding, twice when checked) and store forwarding stalls are most of the cost; a batch interface over many reads could save a part of it.",
   "The range of the y-axis is shared per row.",
   "The drops are at the sizes of the caches: EPYC L2 1 MiB, L3 32 MiB; Ryzen L3 4 MiB (per core complex); Xeon L3 300 MiB, where the Xeon drops for long inputs; M5 L2 16 MiB (no L3 in sys_info), hardly a drop.",
   "On the EPYC and the Xeon, spaced k-mers run the scalar PEXT, which calls back with single k-mers also with a vector callback (vectors/single 1.00-1.01).",
   "The genome is read from memory in all runs."], []),
]),
("Checked, layouts, encodings, vectors", [
 ("S-cu", "checked bars: M1a, M1b, M1c (ASCII); S-kp (k-mers, packed); S-td-*-scalars (CSV)", "supp", [
  ("S-cu-ascii", f"Checked (dark) against unchecked (light), from ASCII: k-mers (k = 31), spaced k-mers with one mask and with 9 masks per position, {ONE}, {SINK}; best of 5 repeats, mean over the 9 masks of W22L31. PEXT, scalar (chunked scalar for k-mers, chunked butterfly otherwise) and SIMD archs."),
  ("S-cu-packed", "As S-cu-ascii, from packed input (bytewise loops).")],
  ["Shows also how the spaced k-mers get faster with wider SIMD vectors (SSE2 to AVX-512).",
   "The check is not free everywhere: PEXT from ASCII, one mask, checked/unchecked time Xeon 1.28 (Clang) and 1.11 (GCC), Core 7 1.19 and 1.09; from packed input 1.03-1.05. It costs one test per 32 positions; the checked loop runs them as one unrolled block, the unchecked scalar loops one step at a time, so on AMD Zen 4/5 the checked form can be faster. The cause of the Xeon Clang gap is not known.",
   "The first row has no PEXT bars (k-mers do not need bit extraction)."], []),
 ("S-pk", "M2 (selection), S-td-pack-unchecked-actg-lsb (CSV)", "supp", [("S-pk", f"Packing ASCII into two-bit codes, unchecked, ACTG encoding, LSB layout, the scalar encoders Butterfly and Direct, all SIMD archs of DirectDouble, and all variants of FastDNA (unordered PEXT) and cute-nucleotides; {BEST}. No sink.")],
  ["The old M2 plus Direct scalar (FastDNA 4x unrolled, our addition, only in the tables). The AVX-512 bars are not what the k-mer loops pack with.", "Direct scalar is the scalar form of DirectDouble; Clang vectorizes it with AVX-512 on the EPYC 9655 (141 G/s, faster than our AVX2 encoder)."], []),
 ("S-la", "S-td-kmers-ascii-lsb-scalars, S-td-kmers-ascii-msb-scalars (CSV) are the two sides of the bars", "supp", [
  ("S-la", f"Layouts LSB (dark) and MSB (light): k-mers from ASCII, checked, k = 31, chunked loops, ACGT encoding, {ONE}, barrier mode; {BEST}. One panel per instruction set, all with the same y-range. The Ryzen has no AVX-512, and the M5 only Neon.")],
  ["SIMD: LSB is 1.01 to 1.52x faster than MSB; scalar: mixed, 0.59 to 1.31x.",
   "Without the rolling loop: it is the textbook loop, and its layouts (CSV) say nothing about the loops of the library; this gives the 2x2 of S-ce and S-sv."], []),
 ("S-ce", "S-td-pack-unchecked-* (CSV), M2, S-pk", "supp", [
  ("S-ce", f"Encodings ACGT (dark) and ACTG (light): packing ASCII, unchecked, LSB layout; {BEST}. No sink. One panel per instruction set, each with its own y-range: Scalar is the butterfly, all others are DirectDouble.")],
  ["Our SIMD encoders cost the same for both encodings; the scalar ones are up to 1.2x faster with ACTG.",
   "There is no scalar DirectDouble: it packs two vectors with one store, and has no meaning for a single word. The scalar encoder is the butterfly, the one that a build without SIMD uses, and the Scalar of M2. There is a scalar Direct encoder, the same algorithm on one word: 1.1-2.2x faster than the butterfly in all 12 runs, and on the EPYC with Clang even faster than our AVX2 encoder (120 ACGT / 141 ACTG against 96 G/s), as Clang vectorizes it with AVX-512. It is not the default of any build. Fold and PEXT are gone from the figure.",
   "A shared y-range is possible (0 to 200), but makes the Ryzen and scalar bars very small."],
  []),
 ("S-sv", "S-ss and S-ss-vectors have the same bars", "supp", [
  ("S-sv", f"One k-mer per call (dark) against one SIMD vector per call (light): spaced k-mers from ASCII, checked, one mask at a time, chunked butterfly, {SINK}; {MEAN9}. One panel per instruction set, all with the same y-range; the scalar loop has one k-mer per call only, as a comparison.")],
  ["A vector callback gets whole SIMD vectors; the numbers do not include the cost of a consumer; they include setting invalid lanes to zero.",
   "Only S-ss, S-sm have these values otherwise."], []),
]),
("Bit extraction", [
 ("S-bw", "S-bo-weights has the means", "supp", [
  ("S-bw", "Bit extraction over the weight of the mask (popcount), per CPU and compiler; throughput = 1 / best of 5 repeats, barrier mode, log scale.")],
  ["The throughput depends on the weight for the loop baselines (bit loop, block shift), and for PEXT on the Ryzen 4750U (0.17 to 0.016 G/s); the others are flat."], []),
 ("S-bb", "S-bo-blocks has the means", "supp", [
  ("S-bb", "Bit extraction over the number of blocks (runs of 1s) of the mask, per CPU and compiler; throughput = 1 / best of 5 repeats, barrier mode, log scale.")], [], []),
 ("S-bo", "means of S-bw and S-bb", "supp", [
  ("S-bo", "Bit extraction, mean over the mask weights (top) and over the numbers of blocks (bottom); throughput = 1 / (mean over the weights or blocks of the best of 5 repeats), barrier mode, log scale; value above the bar, whiskers: the fastest and the slowest weight or number of blocks.")],
  ["The upper ends of the whiskers of the loops are the mask without any 1 (weight 0, no block), where they end at once. Butterfly, byte lookup and PEXT (not on the Ryzen) are flat, so their whiskers are invisible."],
  []),
]),
("Existing methods", [
 ("S-dh", "S-dr has the speedups", "supp", [
  ("S-dh", "Spaced k-mers with DuoHash, mask set W22L31: one mask (the first of the set, left) and all 9 masks (right); throughput per spaced k-mer, best of 3 runs. The bars have the same width in both panels.")],
  ["The benchmark is ours, in our fork of DuoHash: 500,000 random reads of 150 bases; the masks, the flags (-O3 without -march=native) and the allocation per read are DuoHash's; our benchmarks are built with -O3 -march=native. Its times per input base and mask are converted by 150/(151-31) = 1.25 to the time per spaced k-mer. Unchecked (N is encoded as A), LSB-equivalent; includes storing all results.",
   "Apple CPUs are fast with these methods (their spread over the CPUs is still not larger than that of fisk: one mask 3.7x for both, 9 masks 3.8x against 7x) (M5 ISSH 0.50 G/s, 0.37-0.50 over the three runs; M1 Pro, in S-dr only: 0.226 G/s in all three runs, faster than all x86 CPUs but the EPYC 9655 with 0.3), while their naive method is not faster than elsewhere (M5 0.108, M1 Pro 0.068, EPYC 9655 0.079-0.125 G/s). The old M1 Pro numbers of the preprint (one run, per input base, ISSH 4.5 to 6.5 ns for one mask, 5.3 to 22.5 ns for all masks, by mask set) were unstable; the new ones are stable.",
   "MISSH col parallel is left out (same as MISSH col). M5: the ISSH bar is the fastest of three runs (2.08, 1.59, 2.17 ns), kept."],
  []),
 ("S-cl", "numbers table (CLARK-S), no table of its own", "supp or drop", [("S-cl", "CLARK-S: its loop over spaced k-mers from ASCII with 3 masks, as it is and improved by us; per position, best of 5 repeats. No sink.")],
  ["Masks of CLARK-S: T295, T38570, T58570. The title says CLARK, the bars CLARK-S. The improvement per run is in the box below (CLARK-S row of the numbers)."], []),
]),
("Default algorithm and fastest variant", [
 ("S-pf", "S-pm (modes), S-tp, S-tp-vectors (CSV, with the names of all runs), M1a-c (default bars)", "supp", [
  ("S-pf", f"The default algorithm and the fastest production variant, per CPU and compiler, from ASCII, checked: k-mers (k = 31), spaced k-mers with one mask, and with 9 masks of W22L31 per position, {SINK}; top: {ONE}, bottom: {VEC}. {DEF} {VNOTE}")],
  ["One panel per kind of extraction, the default dark and the fastest light, in the color of the CPU.",
   "Where the fastest one is another variant than the default, one k-mer per call: Ryzen Clang Chunked scalar (3.78 against 2.56), Xeon Clang Chunked SSE2 (2.84 against 2.83), Xeon GCC Chunked scalar (4.13 against 2.85), M5 Chunked scalar (5.81 against 4.34); spaced k-mers: none.",
   "SIMD vectors: EPYC Clang and GCC Chunked AVX-512 (15.6 against 13.3, 16.9 against 12.3), spaced one mask Chunked butterfly AVX-512 (3.67 against 3.57, 3.81 against 3.36); Ryzen Clang Chunked SSE2 (4.21 against 3.67); Xeon GCC Chunked AVX-512 (8.24 against 7.18); M5 Chunked scalar (5.81 against 5.65).",
   "The chunked loops, Chunked scalar included, pack each chunk with the SIMD encoder DirectDouble (AVX2 on x86, Neon on the M5), as for_each_kmer() does; so 'scalar' is the extraction from the packed chunk.",
   "For the text: the default is a fixed order per CPU feature; in-situ tuning (timing the candidates at run time) was tried and found very fragile.",
   "The default is a fixed pick per CPU feature. Which variant is fastest depends on what the callback does (S-pm). Production variants are the loops of for_each_kmer() and for_each_spaced_kmer() with all SIMD widths; rolling loops are not among them (M5, one mask: Rolling butterfly Neon 1.18 against the default 1.05).",
   "The same loop can run 14-21% apart in two places of one binary, so small differences between default and fastest are not meaningful."], []),
 ("S-pm", "S-pf (barrier only), S-tm (CSV, all k and all runs)", "supp", [
  ("S-pm", f"The default algorithm and the fastest production variant of the k-mers, as in S-pf, in each mode of handling the k-mers: barrier, write (the callback stores the k-mers), and sum (it adds them up), for k = 21 (a k-mer fits into one word at all bit offsets, as for k <= 29) and k = 31; k-mers from ASCII, checked, {ONE}, ACGT, LSB.")],
  ["What it shows: S-pf alone suggests that the default is a poor choice for k-mers on the Ryzen, the Xeon (GCC) and the M5. S-pm shows that this comes from the barrier callback: in the write mode the default is the fastest or within 1.07x on all runs, in the sum mode within 1.18x except on the M5 (1.28x at k = 31, 1.70x at k = 21). In barrier mode, the gap is up to 2.4x (Ryzen, Clang, k = 21).",
   "The alternative is not always Chunked scalar: in barrier mode it nearly always is; in sum mode it is AVX-512 on the EPYC and the Xeon and Chunked scalar on the M5. S-tm only had these two, as they are the two ways of the default choice (SIMD or scalar)."],
  []),
]),
]
