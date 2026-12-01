"""Content of the review page. An entry: code, old name, recommendation, [(file, first caption sentence)], notes, decisions."""

DEF = ("The default algorithm is the variant that for_each_kmer() or for_each_spaced_kmer() runs on that CPU and compiler, "
       "measured as a direct call of its loop.")
SINK = "ACGT encoding, LSB layout, barrier mode (each k-mer is passed through an optimization barrier)"
BEST = "throughput = 1 / time, with the best of 5 repeats"
MEAN9 = "throughput = 1 / (mean over the 9 masks of W22L31 of the best of 5 repeats)"
ONE = "one k-mer per call"
VEC = "one SIMD vector of k-mers per call"
VNOTE = ("Scalar loops call back with one k-mer at a time also with a callback that takes vectors; their values are those of the "
         "figure with one k-mer per call. The numbers do not include the work of a consumer of the vectors.")
W22 = "Mask set W22L31: 9 masks of span 31 and weight 22."
CC = "Clang solid, GCC dashed."
SPANS = ("One generated mask per span: weight = min(32, (2 x span + 2) / 3), at least 2, positions spread evenly. "
         "Vertical lines: the mask needs one more piece from span 33, 58, 86 and 114 on. Steps at span 30 to 32: loops with fixed shifts.")
SCALAR_VEC = " Clang vectorizes the scalar butterfly for masks of several pieces."
FL = ("Throughput of for_each_kmer() and for_each_spaced_kmer() (the default algorithm) over the input length, 64 to 4 Gi nucleotides of random "
      "sequence, from ASCII, checked and unchecked, k = 31 and one mask of W22L31, " + SINK + ", {}; " + BEST + ".")

GROUPS = [
("Main figures", [
 ("M1a", "new", "main", [("M1a", f"k-mers from ASCII, checked, k = 31, {ONE}, {SINK}; {BEST}. {DEF}")],
  ["The default is Chunked AVX2 on x86 and Chunked Neon on the M5: a fixed order per CPU feature. Which variant is fastest depends on the callback "
   "(barrier is the hardest for SIMD, since it has to unpack the vectors). Rolling lookup table is the textbook loop.",
   "Chunked loops pack with DirectDouble (AVX2 or Neon). k = 30 to 32 have loops of their own; shorter k are faster (S-ka).",
   "M5: Chunked scalar (5.8) beats the default (4.3) in barrier mode, and also in sum mode; in write mode Neon is 3-4% faster (k = 8 to 29)."],
  []),
 ("M1b", "Fig. 2a", "main", [("M1b", f"Spaced k-mers from ASCII, checked, one mask at a time, {ONE}, {SINK}; {MEAN9}. {DEF}")],
  [W22, "PEXT is a hardware instruction, microcoded on the Ryzen 4750U. Naive is the textbook loop."], []),
 ("M1c", "Fig. 2b", "main", [("M1c", f"Spaced k-mers from ASCII, checked, 9 masks per position (W22L31), throughput per spaced k-mer, that is, per mask and position, {ONE}, {SINK}; {BEST}. {DEF}")],
  ["The masks share the window of one position. Zen 5 runs 3 PEXT per cycle (AMD Pub. 58455 Rev. 1.00, 2.10.2, p. 41), Zen 4 and the Xeon 1."], []),
 ("M1d", "new (spans)", "main", [("M1d", f"Spaced k-mers from ASCII, checked, over the span of the mask (1 to 128): the default algorithm, {ONE}, {SINK}; {BEST}. {DEF}")],
  [SPANS, "The M5 and Ryzen lines nearly coincide; one hides the other."],
  []),
 ("M2", "new", "main", [("M2", f"Packing ASCII into two-bit codes, unchecked, ACTG encoding, LSB layout; {BEST}. No sink.")],
  ["External packers in their convention (ACTG, LSB). The M5 has no FastDNA (it needs PEXT), and cute-nucleotides is x86 only. cute-nucleotides has no publication: cite its GitHub repository.",
   "The k-mer loops pack with DirectDouble in AVX2 (Neon on the M5), so the AVX-512 bars are not what they use. Our SIMD encoders cost the same for ACGT and ACTG (S-ce)."],
  []),
]),
("k-mers", [
 ("S-ke", "S-k / preprint S1", "supp", [
  ("S-ke", f"Character encoders (if, switch, ASCII bit trick, lookup table) in the rolling loop and re-extracted for every k-mer, over k: k-mers from ASCII, checked, {ONE}, {SINK}; time per k-mer, best of 5 repeats, log scale. Solid: rolling (and Chunked scalar), dashed: re-extracted."),
  ("S-ke-ops", "As S-ke, but throughput (log scale).")],
  ["Chunked scalar is the production loop, for reference. One panel per CPU and compiler."],
  []),
 ("S-ka", "new (S-p is the packed one)", "supp", [
  ("S-ka", f"k-mers from ASCII, checked, over k, {ONE}, {SINK}; {BEST}. {CC} One panel per CPU. {DEF}"),
  ("S-ka-vectors", f"k-mers from ASCII, checked, over k, {VEC}, {SINK}; {BEST}. {CC} {VNOTE}")],
  ["k <= 29 are faster (narrow width); k = 30 to 32 have loops of their own. At k = 31 the values of S-ka are those of M1a.",
   "Which variant is fastest depends on the callback: in barrier mode the SIMD loops have to unpack their vectors, see S-tm. On the M5, the scalar loop is faster than Neon at k = 31 in both figures."],
  []),
 ("S-kp", "S-p", "supp", [
  ("S-kp", f"k-mers from packed input, checked, over k, {ONE}, {SINK}; {BEST}. {CC} One panel per CPU."),
  ("S-kp-vectors", f"k-mers from packed input, checked, over k, {VEC}, {SINK}; {BEST}. {CC} {VNOTE}")],
  ["At k = 31 the lines of S-kp are the same measurements as the checked bars of S-cu-packed."], []),
]),
("Spaced k-mers", [
 ("S-ss", "S-s1 / preprint S6", "supp", [
  ("S-ss", f"Spaced k-mers from ASCII, checked, one mask at a time, {ONE}, {SINK}; {MEAN9}; whiskers: min and max over the masks."),
  ("S-ss-vectors", f"Spaced k-mers from ASCII, checked, one mask at a time, {VEC}, {SINK}; {MEAN9}; whiskers: min and max over the masks. {VNOTE}")],
  [W22, "The block shifts run on the rolling loop, the PEXT and butterfly bars on the chunked one: these bars do not compare the bit extraction alone.",
   "The panels share one x-axis, so CPUs without an instruction set have an empty slot."],
  []),
 ("S-sm", "S-sm / preprint S7", "supp", [
  ("S-sm", f"Spaced k-mers from ASCII, checked, 9 masks per position (W22L31), throughput per spaced k-mer, {ONE}, {SINK}; {BEST}."),
  ("S-sm-vectors", f"Spaced k-mers from ASCII, checked, 9 masks per position (W22L31), throughput per spaced k-mer, {VEC}, {SINK}; {BEST}. {VNOTE}")],
  ["The block shifts run on the rolling loop, the PEXT and butterfly bars on the chunked one: these bars do not compare the bit extraction alone.", "One mask set, no whiskers."], []),
 ("S-xa", "S-sp (back)", "supp", [
  ("S-xa", f"Spaced k-mers from ASCII, checked, over the span of the mask (1 to 128), {ONE}, {SINK}; {BEST}. {CC} One panel per CPU."),
  ("S-xa-vectors", f"Spaced k-mers from ASCII, checked, over the span of the mask, {VEC}, {SINK}; {BEST}. {CC} {VNOTE}")],
  [SPANS + SCALAR_VEC, "The mask at span 31 is not one of W22L31, so the values at span 31 are not those of the bars in S-cu-ascii (they agree within a few percent).",
   "Hidden lines."],
  []),
 ("S-xp", "S-o", "supp", [
  ("S-xp", f"Spaced k-mers from packed input, checked, over the span of the mask (1 to 128), {ONE}, {SINK}; {BEST}. {CC} One panel per CPU."),
  ("S-xp-vectors", f"Spaced k-mers from packed input, checked, over the span of the mask, {VEC}, {SINK}; {BEST}. {CC} {VNOTE}")],
  [SPANS + SCALAR_VEC], []),
 ("S-fl", "S-sc", "supp", [("S-fl", FL.format(ONE)), ("S-fl-vectors", FL.format(VEC) + " " + VNOTE)],
  ["The range of the y-axis is shared per row (k-mers, spaced k-mers). The Xeon drops for very long inputs; the cause is not known.",
   "On the EPYC and the Xeon, spaced k-mers run the scalar PEXT, which calls back with single k-mers also with a vector callback (measured vectors/single 1.00-1.01)."], []),
 ("S-fg", "S-e", "supp, main text quotes it", [("S-fg", f"k-mers (k = 31) and spaced k-mers (one mask of W22L31) of the human genome (GRCh38), from ASCII and from packed input, with for_each_kmer() and for_each_spaced_kmer() (the default algorithm), checked, {ONE}, {SINK}; best of 3 passes.")],
  ["The table S-ge has the same numbers for all CPUs of the tables."], []),
]),
("Checked, layouts, encodings, vectors", [
 ("S-cu", "S-cu", "supp", [
  ("S-cu-ascii", f"Checked (dark) against unchecked (light), from ASCII: k-mers (k = 31), spaced k-mers with one mask and with 9 masks per position, {ONE}, {SINK}; best of 5 repeats, mean over the 9 masks of W22L31."),
  ("S-cu-packed", "As S-cu-ascii, from packed input.")],
  ["The check costs one test per 32 positions; the checked loop runs them as one unrolled block, the unchecked scalar loops one step at a time, so on AMD Zen 4/5 the checked form can be faster.",
   "The value labels are 5.5 pt at print size."], []),
 ("S-la", "S-c", "supp or drop", [("S-la", f"Layouts MSB and LSB: k-mers from ASCII, checked, k = 31, ACGT encoding, {ONE}, barrier mode; {BEST}.")], [],
  []),
 ("S-ce", "new (ACGT/ACTG)", "supp or drop", [("S-ce", f"Encodings ACGT and ACTG: packing ASCII, unchecked, LSB layout; {BEST}. No sink.")], ["Our SIMD encoders cost the same for both."], []),
 ("S-sv", "S-v", "supp or drop", [("S-sv", f"Single k-mers against SIMD vectors: spaced k-mers from ASCII, checked, one mask at a time, chunked butterfly, {SINK}; {MEAN9}.")],
  ["A vector callback gets whole vectors; the numbers do not include the cost of a consumer."], []),
]),
("Bit extraction", [
 ("S-bw", "preprint S3", "supp", [
  ("S-bw", "Bit extraction over the weight of the mask (popcount), per CPU and compiler; throughput = 1 / best of 5 repeats, barrier mode."),
  ("S-bw-log", "As S-bw, log scale.")],
  ["The throughput depends on the weight for the loop baselines (bit loop, block shift), and for PEXT on the Ryzen 4750U (0.17 to 0.016 G/s); the others are flat. PEXT and the bit loop can hide each other there."],
  []),
 ("S-bb", "preprint S4", "supp", [
  ("S-bb", "Bit extraction over the number of blocks (runs of 1s) of the mask, per CPU and compiler; throughput = 1 / best of 5 repeats, barrier mode."),
  ("S-bb-log", "As S-bb, log scale.")], [], []),
 ("S-bo", "preprint S5", "supp", [
  ("S-bo-weights", "Bit extraction, mean over the mask weights; throughput = 1 / (mean over the weights of the best of 5 repeats), barrier mode."),
  ("S-bo-blocks", "Bit extraction, mean over the numbers of blocks; same definition.")],
  ["The mean over the weights matters only for the loop baselines (bit loop, block shift), and for PEXT on the Ryzen; the spread over the cases is large there (more than two orders of magnitude for the bit loop)."], []),
]),
("Existing methods", [
 ("S-dh", "preprint S9", "supp", [
  ("S-dh-single", "Spaced k-mers with DuoHash, one mask (the first of W22L31); throughput per spaced k-mer, best of 3 runs."),
  ("S-dh-multi", "Spaced k-mers with DuoHash, all 9 masks of W22L31; throughput per spaced k-mer, best of 3 runs.")],
  ["The benchmark is ours, in our fork of DuoHash: 500,000 random reads of 150 bases; the masks, the flags (-O3 without -march=native) and the allocation per read are DuoHash's. Its times per input base and seed are converted by 150/(151-31) = 1.25 to the time per spaced k-mer. Unchecked (N is encoded as A), LSB-equivalent; includes storing all results.",
   "MISSH col parallel is left out (same as MISSH col). M5: the ISSH bar is the fastest of three runs (2.08, 1.59, 2.17 ns), kept."],
  []),
 ("S-cl", "S-d", "supp or drop", [("S-cl", "CLARK-S: its loop over spaced k-mers from ASCII with 3 masks, as it is and improved by us; per position, best of 5 repeats. No sink.")],
  ["Masks of CLARK-S: T295, T38570, T58570. The title says CLARK, the bars CLARK-S."], []),
]),
("Default algorithm and fastest variant", [
 ("S-pf", "S-t figure", "supp", [
  ("S-pf", f"The default algorithm and the fastest production variant, per CPU and compiler, from ASCII, checked: k-mers (k = 31), spaced k-mers with one mask, and with 9 masks of W22L31 per position, {ONE}, {SINK}. {DEF}"),
  ("S-pf-vectors", f"As S-pf, {VEC}. {VNOTE}")],
  ["A fixed pick per CPU feature. Which variant is fastest depends on what the callback does (S-tm): barrier is the most demanding for SIMD, as it has to unpack the vectors. Production variants are the loops of for_each_kmer() and for_each_spaced_kmer() with all SIMD widths; rolling loops are not among them (M5, one mask: Rolling butterfly Neon 1.18 against the default 1.05).",
   "Two digits: bars that look the same can have slightly different values."], []),
]),
]
