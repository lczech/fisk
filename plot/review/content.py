"""Content of the review page. An entry: code, related figures and tables, recommendation, [(file, caption draft)], notes, decisions.

Every measured number is a placeholder that make_review.py fills from numbers.csv (plot/manuscript_numbers.py):
[n:id] the text of a number, [n:id@<run label>] one run, [n:id.x86] the x86 runs, [n:id.high] / [n:id.low] the highest
or lowest value, [n:id.run] the run of the highest. Typed here are only constants of the setup (k = 31, 9 masks, spans,
sizes in cm), hardware facts with their source, and quotes of the preprint.
"""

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
PIECES = ("Gray vertical lines: from these spans on, the mask needs one more piece (a span of up to 32 is one piece; a longer mask has "
          "pieces of 28 positions and a last one of up to 29), which costs one more extraction step.")
SPANS = ("One generated mask per span: weight = min(32, (2 x span + 2) / 3), at least 2 (1 at span 1), positions spread evenly. "
         "Vertical lines: the mask needs one more piece from span 33, 58, 86 and 114 on. Steps at span 30 to 32: loops with fixed shifts. "
         "Up to span 57, the loop is compiled for its number of pieces; above, one loop runs over any number of pieces. From ASCII with PEXT "
         "(the default on the EPYC 9655 and the Xeon, M-sp), the step at 58 is larger than one more piece alone; with the butterfly about as large. The benchmarks set the maximum span to 128 (default of the library: 64).")
SCALAR_VEC = " Clang vectorizes the scalar butterfly for masks of several pieces."
FL = ("Throughput of for_each_kmer() and for_each_spaced_kmer() (the default algorithm) over the input length, 64 to 4 Gi nucleotides of random "
      "sequence, from ASCII, checked and unchecked, k = 31 and one mask of W22L31, " + SINK + ", {}; " + BEST + ".")
PACKER = ("The chunked loops, Chunked scalar included, pack each chunk with the default packer, Direct with four vectors per step of the "
          "widest instruction set of the build (AVX-512 on the EPYCs and the Xeon, AVX2 on the Ryzen and the Core, Neon on the Macs), as "
          "for_each_kmer() does; so 'scalar' is the extraction from the packed chunk.")
TUNING = "For the text: the default is a fixed order per CPU feature; in-situ tuning (timing the candidates at run time) was tried and found very fragile."
TWO_PLACES = ("The same loop can run noticeably apart in two places of one binary (compiler context; measured in an earlier study, "
              "not in these results), so small differences between default and fastest are not meaningful.")
EPYC55 = "AMD EPYC 9655"
M5 = "Apple M5, Apple Clang 21"

GROUPS = [
("Main figures", [
 ("M-ge", "S-ge (CSV) has the numbers of all CPUs; human_genome below is the example program", "main", [
  ("M-ge", f"k-mers (k = 31) and spaced k-mers (one mask of W22L31) of the human genome (GRCh38), with for_each_kmer() and for_each_spaced_kmer() (the default algorithm of each run), checked, {SINK}; best of 3 passes. Columns: from ASCII with one k-mer per call, from ASCII with SIMD vectors, from packed input with one k-mer per call, and from packed input with SIMD vectors (packing not included); k-mers above, spaced k-mers below. Clang plain, GCC hatched.")],
  ["Throughput per position, that is, n - k + 1 for each sequence; [n:genome_n_share] of the positions have an N and emit no k-mer. The packed loops do not skip runs of N. "
   "Time of the direct call of the default k-mer loop on the genome over the same loop on random input (S-ok), from ASCII: EPYC 9655 [n:genome_random_kmers_epyc_9655], "
   "EPYC 9684X [n:genome_random_kmers_epyc_9684x], Ryzen [n:genome_random_kmers_ryzen], Core 7 [n:genome_random_kmers_core_7], Xeon [n:genome_random_kmers_xeon], "
   "M5 [n:genome_random_kmers_m5], M1 Pro [n:genome_random_kmers_m1_pro] (EPYC 9684X, Core 7 and M1 Pro in the tables only). The Xeon loses the most on the genome, where memory probably adds to it.",
   "Default algorithm from ASCII: Chunked AVX2 (k-mers, x86), Chunked Neon (k-mers, M5), Chunked PEXT (spaced, EPYC and Xeon), Chunked butterfly AVX2 (spaced, Ryzen), Chunked butterfly Neon (spaced, M5); from packed input the Bytewise loops of the same instruction sets.",
   "With SIMD vectors and packed input, the k-mers reach [n:genome_kmers_packed_vectors] instead of [n:genome_kmers_ascii] (from ASCII, one k-mer per call). "
   "Packed input alone, one k-mer per call (the third column): k-mers [n:genome_kmers_packed], [n:genome_packed_over_ascii_kmers] faster than from ASCII; "
   "spaced k-mers [n:genome_spaced_kmers_packed], [n:genome_packed_over_ascii_spaced]. The spaced k-mers gain little from SIMD vectors: on the EPYC and the Xeon the default is "
   "the scalar PEXT loop, which calls back with one k-mer at a time also for a callback that takes vectors (so the vectors columns are about equal to the one-k-mer columns there). "
   "Several masks per position are not measured on the genome; M-sp and S-om have them on random input (up to [n:multi_scalars.high] G spaced k-mers/s, [n:multi_scalars.run]).",
   "Width: M-ge is for the full width of a page (17 cm print); its panels are 4 cm wide there, with the same font sizes as all other figures.",
   "for_each against a direct call of the same loop, on the genome (barrier), time ratio: within 5% in [n:foreach_vs_direct_within_5pct] cases, [n:foreach_vs_direct] over the 12 runs "
   "(runs of the figures: [n:foreach_vs_direct_figures], within 5% in [n:foreach_vs_direct_within_5pct_figures]). M-ge (for_each) and S-ok (direct call, random input) can therefore differ: "
   "[n:foreach_vs_direct_example.run], k-mers from ASCII: for_each [n:foreach_vs_direct_example_foreach] against the direct call [n:foreach_vs_direct_example_direct] on the genome "
   "([n:foreach_vs_direct_example] the time). Reasons are the compiler context (inlining of the callback, register use), not different algorithms."],
  []),
 ("M-sp", "S-om has all variants with 9 masks; S-xa all variants over the span (the default algorithms are lines of S-xa), S-xp the packed input", "main", [("M-sp", f"Spaced k-mers from ASCII, checked, with the default algorithm, {ONE}, {SINK}; {BEST}. Top: the masks of W22L31 one at a time (light; the mean over the 9 masks) and all 9 per position (dark), throughput per spaced k-mer, that is, per mask and position. Bottom: one mask over its span (1 to 128). CPUs by color; Clang plain and solid, GCC hatched and dashed. {DEF} {PIECES} "
   "With 9 masks per position, the EPYC 9655 gains the most ([n:multi_gain_epyc_9655] the throughput with one mask); its Zen 5 cores have three PEXT units. The other CPUs gain [n:multi_gain_ryzen] (Ryzen), [n:multi_gain_xeon] (Xeon) and [n:multi_gain_m5] (M5).")],
  [SPANS, "Default algorithms: Chunked PEXT on the EPYC and the Xeon, Chunked butterfly AVX2 on the Ryzen, Chunked butterfly Neon on the M5.",
   "The gain of 9 masks per position on the CPUs of the tables: EPYC 9684X [n:multi_gain_epyc_9684x] (Zen 4, one PEXT per cycle, uops.info), Core 7 [n:multi_gain_core_7], M1 Pro [n:multi_gain_m1_pro]. "
   "So the three PEXT units of Zen 5 explain only a part of the gain of the EPYC 9655.",
   "From span 57 to 58, throughput at 58 over that at 57: EPYC 9655 [n:span_step_57_58_epyc_9655], Xeon [n:span_step_57_58_xeon], Ryzen [n:span_step_57_58_ryzen], M5 [n:span_step_57_58_m5]; "
   "one more piece alone (three instead of two) would be 0.67x.",
   "The top panel has the values of the default algorithm in S-os (light, one mask) and S-om (dark, 9 masks), the bottom one those of S-xa."],
  []),
 ("M-pk", "S-pk has all variants and the AVX-512 bars, S-ce the encodings, S-td-pack-* (CSV) all numbers", "main", [("M-pk", f"Packing ASCII into two-bit codes, ACTG encoding, that of the external packers; {BEST}. No sink. fisk, checked and fisk, unchecked: the packer of pack_sequence(), with and without the check of the input, Direct with four vectors per step of the widest instruction set of the build (AVX-512 on the EPYCs and the Xeon, AVX2 on the Ryzen and the Core, Neon on the Macs), LSB layout; it packs both layouts and both encodings equally fast (MSB over LSB [n:pack_default_layouts], ACTG over ACGT [n:encoding_actg_simd]). FastDNA and cute-nucleotides each offer only one layout, which for FastDNA depends on the algorithm: cute-nucleotides LSB; FastDNA LSB for its unordered PEXT, MSB for its table (LUT) and ordered PEXT. Their bars are the fastest variant of each in that run, in its layout, unchecked: for FastDNA its unordered PEXT where PEXT is fast, and its table on the Ryzen (microcoded PEXT) and the Macs (no PEXT); FastDNA chooses its variant by command-line flags, not by the CPU. cute-nucleotides needs AVX2 and does not run on the Macs. With AVX2 alone, fisk, unchecked is [n:pack_avx2_cute] faster than cute-nucleotides and [n:pack_avx2_fastdna] faster than FastDNA, see S-pk."),
  ],
  ["The packer is DefaultWordEncoder, which pack_sequence() and the chunked loops of for_each_kmer() use: Direct with four vectors per step of the widest instruction set of the build, AVX-512 in builds with it. The k-mer loops themselves stay on AVX2 (their estimate), as with single k-mers they are not faster with AVX-512.",
   "Checked packing, which the external packers do not offer, is faster than their unchecked packing in the runs of the figures ([n:pack_checked]); the tables (S-td-pack-*) have the other CPUs, where it is not always faster.",
   "Our packer needs no PEXT; FastDNA's fast variants do. Where PEXT is microcoded (Ryzen, Zen 2) and on the Macs (no PEXT), its fastest variant is its table (LUT): fisk is [n:pack_fastdna_ryzen] faster on the Ryzen (fisk [n:pack_ryzen], FastDNA [n:fastdna_ryzen]). The fastest variant of FastDNA per run, and its speedup over the next fastest: [n:pack_fastdna_variant].",
   "The scalar encoder (WordEncoderButterfly, the packer of a build without SIMD) and the packers of all instruction sets are in S-pk.",
   "Unchecked, as neither external packer checks its input: both encode any character as one of the four codes (FastDNA: table or PEXT on two bits of the character; cute-nucleotides: the same bits).",
   "FastDNA: its table (LUT) and ordered PEXT (MSB), and unordered PEXT, 1x and 2x unrolled (LSB), as in its repository (our 4x unrolled variant is in the tables only); cute-nucleotides: mul and movemask (LSB). Which of the two variants of cute-nucleotides is the faster differs per run: [n:pack_cute_variant].",
   "External packers in their convention: ACTG, and the layout of each variant (FastDNA's ordered variants MSB, its unordered PEXT LSB; cute-nucleotides LSB); fisk in LSB, as both layouts are equally fast. FastDNA is a command-line tool: its default is the table, -p turns on PEXT, -u the unordered layout. cute-nucleotides is x86 only (its kernels need AVX2) and has no publication (cite its repository).",
   "The Macs: their FastDNA bar is its table, the one variant without PEXT; their speedup over it is not meaningful until the Mac rerun, as the fisk bars are placeholders.",
   "The Macs: the fisk bars are placeholders (Direct x4 Neon, 1.0 ns) until the Mac rerun."],
  []),
]),
("k-mers", [
 ("S-ok", "bars are part of S-ka at k = 31, of S-cu-ascii (checked) and of S-td-kmers-ascii-lsb-scalars (CSV)", "supp", [("S-ok", f"k-mers from ASCII, checked, k = 31, {ONE}, {SINK}; {BEST}. Rolling: the loop with a lookup table; all others are the chunked loop, scalar or with SIMD. {DEF}")],
  [PACKER, "Why the default stays the SIMD loop although the scalar loop wins in some runs here: barrier mode is the hardest case for SIMD, as every k-mer has to be unpacked from the vectors into a register of its own; with callbacks that store or add up the k-mers the SIMD loop is the faster one on x86 (S-pm; not on the Apple CPUs), and the SIMD-vector figures show what a callback that takes vectors reaches. One k-mer per call is what most users write.", TUNING,
   "Default: AVX2 on x86, Neon on the M5, a fixed order per CPU feature. Which variant is fastest depends on the callback: in barrier mode, at k = 31, another variant is faster than the default in these runs: [n:pick_vs_fastest_scalars_kmers]. "
   "In write mode, at k = 8 to 29, the scalar loop is faster than the default in [n:mode_vs_scalar_write_count] cases of the 12 runs: on x86 in [n:mode_vs_scalar_write_count.x86] "
   "(up to [n:mode_vs_scalar_write.x86.high], [n:mode_vs_scalar_write.x86.run]), the others on the M1 Pro (tables only, up to [n:mode_vs_scalar_write@Apple M1 Pro, Apple Clang 21]); see S-pm and S-tm.",
   "The rolling loop takes [n:rolling_ns] per k-mer (preprint: 0.88-1.17 ns, with other compilers and partly other CPUs).",
   "Not called naive: the naive algorithm of the preprint for k-mers is re-extraction (S-ke)."], []),
 ("S-ke", "S-ka has the SIMD variants; S-ok at k = 31; S-td-kmers-ascii-lsb-scalars (CSV)", "supp", [
  ("S-ke", f"Character encoders (if, switch, ASCII bit trick, lookup table) in the rolling loop and re-extracted for every k-mer, and the chunked scalar loop, over k: k-mers from ASCII, checked, {ONE}, {SINK}; throughput = 1 / best of 5 repeats, log scale. Solid: rolling and chunked, dashed: re-extracted. Up to k = 29, a k-mer fits into one 64-bit word at any of the four bit offsets within a byte (58 + 6 = 64 bits); longer ones need a second load, hence the drop of the chunked loop.")],
  ["One panel per CPU and compiler, the place of the missing M5 GCC run has the legend."], []),
 ("S-ka", "S-ok (k = 31), S-ke (encoders), S-pm (modes), S-td-kmers-ascii-lsb-* (CSV)", "supp", [
  ("S-ka-scalars", f"k-mers from ASCII, checked, over k, {ONE}, {SINK}; {BEST}. {CC} One panel per CPU. Scalar, SSE2 / Neon, AVX2, AVX-512 from light to dark; Rolling in gray. {DEF}"),
  ("S-ka-vectors", f"k-mers from ASCII, checked, over k, {VEC}, {SINK}; {BEST}. {CC} {VNOTE}")],
  ["k <= 29 are faster (see S-ke). At k = 31 the values of S-ka are those of S-ok.", PACKER,
   "With one k-mer per call, at k = 8 to 29, the scalar loop is faster than the default SIMD loop in barrier mode in [n:mode_vs_scalar_barrier_count] cases of the 12 runs "
   "(up to [n:mode_vs_scalar_barrier.high], [n:mode_vs_scalar_barrier.run]); in write mode in [n:mode_vs_scalar_write_count] (x86: [n:mode_vs_scalar_write_count.x86], see S-ok), "
   "and in sum mode in [n:mode_vs_scalar_sum_count] (x86: [n:mode_vs_scalar_sum_count.x86]; M5 up to [n:mode_vs_scalar_sum@Apple M5, Apple Clang 21], M1 Pro up to [n:mode_vs_scalar_sum@Apple M1 Pro, Apple Clang 21]). Hence the default stays the SIMD loop, see S-tm."],
  []),
 ("S-kp", "S-cu-packed (checked bars), S-td-kmers-packed-* (CSV)", "supp", [
  ("S-kp-scalars", f"k-mers from packed input, checked, over k, {ONE}, {SINK}; {BEST}. {CC} One panel per CPU."),
  ("S-kp-vectors", f"k-mers from packed input, checked, over k, {VEC}, {SINK}; {BEST}. {CC} {VNOTE}")],
  ["At k = 31 the lines of S-kp are the same measurements as the checked bars of S-cu-packed."], []),
]),
("Spaced k-mers", [
 ("S-os", "extended by S-ss; the S-td-spaced-ascii-single tables (CSV)", "supp", [("S-os", f"Spaced k-mers from ASCII, checked, one mask at a time, {ONE}, {SINK}; {MEAN9}. PEXT: the chunked loop with PEXT; scalar to Neon: the chunked butterfly. {DEF}")],
  [W22, "The spread over the 9 masks (slowest over fastest, minus 1) is at most [n:mask_spread_os] for all bars, so no whiskers. Naive is the textbook loop; the quoted ratios to it depend on how it is written. PEXT on the Ryzen 4750U (Zen 2) is microcoded, hence its very low bars."], []),
 ("S-ss", "extends S-os (same naive, PEXT and chunked butterfly bars); S-sm for 9 masks; S-td-spaced-ascii-single-* (CSV)", "supp", [
  ("S-ss-scalars", f"Spaced k-mers from ASCII, checked, one mask at a time, {ONE}, {SINK}; {MEAN9}; whiskers: min and max over the masks. The extended set of S-os, with the alternatives that are not used: the rolling block shift, scalar and SIMD. The block shifts run on the rolling loop, the PEXT and butterfly bars on the chunked one, so the bars do not compare the bit extraction alone."),
  ("S-ss-vectors", f"Spaced k-mers from ASCII, checked, one mask at a time, {VEC}, {SINK}; {MEAN9}; whiskers: min and max over the masks. {VNOTE}")],
  [W22, "PEXT on the Ryzen 4750U (Zen 2) is microcoded, hence its very low bars.",
   "The block shifts run on the rolling loop, the PEXT and butterfly bars on the chunked one: these bars do not compare the bit extraction alone. The whiskers matter for the block shifts ([n:mask_spread_blockshift] slowest over fastest mask), which depend on the number of blocks; all others vary by at most [n:mask_spread_other].",
   "Block shift numbers depend on the code that the compiler makes around them: quote them only roughly.",
   "Scalar variants in the vectors figure: Naive, Rolling block shift (8x unrolled), Chunked PEXT, Chunked butterfly."], []),
 ("S-om", "extended by S-sm; the top panel of M-sp has its default bars; the S-td-spaced-ascii-multi tables (CSV)", "supp", [("S-om", f"Spaced k-mers from ASCII, checked, 9 masks per position (W22L31), throughput per spaced k-mer, that is, per mask and position, {ONE}, {SINK}; {BEST}. Variants as in S-os.")],
  ["The masks share the window of one position. The high values of the EPYC 9655 are real: Zen 5 runs 3 PEXT per cycle (AMD Pub. 58455 Rev. 1.00, 2.10.2, p. 41), of which we reach [n:pext_cycles_multi_epyc_9655] per spaced k-mer from packed input, unchecked; Zen 4 and the Intel cores run 1 per cycle (uops.info: Zen 4, Emerald Rapids as in the Xeon, Alder Lake-P as the closest to the Core 7; Zen 5 0.33 cycles), and we reach about that: EPYC 9684X with 9 masks [n:pext_cycles_multi_epyc_9684x], with one mask Xeon [n:pext_cycles_single_xeon] and Core 7 [n:pext_cycles_single_core_7] per spaced k-mer. The barrier puts every value into a register.",
   "The benchmarks allow up to 10 masks per call (default of the library: 4)."], []),
 ("S-sm", "extends S-om; S-td-spaced-ascii-multi-* (CSV)", "supp", [
  ("S-sm-scalars", f"Spaced k-mers from ASCII, checked, 9 masks per position (W22L31), throughput per spaced k-mer, {ONE}, {SINK}; {BEST}. The extended set of S-om. The block shifts run on the rolling loop, the PEXT and butterfly bars on the chunked one, so the bars do not compare the bit extraction alone."),
  ("S-sm-vectors", f"Spaced k-mers from ASCII, checked, 9 masks per position (W22L31), throughput per spaced k-mer, {VEC}, {SINK}; {BEST}. {VNOTE}")],
  ["As S-ss. One mask set, no whiskers."], []),
 ("S-xa", "M-sp (default lines)", "supp", [
  ("S-xa-scalars", f"Spaced k-mers from ASCII, checked, over the span of the mask (1 to 128), {ONE}, {SINK}; {BEST}. {CC} One panel per CPU. {PIECES}"),
  ("S-xa-vectors", f"Spaced k-mers from ASCII, checked, over the span of the mask, {VEC}, {SINK}; {BEST}. {CC} {VNOTE}")],
  [SPANS + SCALAR_VEC, "The mask at span 31 is not one of W22L31, so the values at span 31 are not those of the bars in S-cu-ascii. No rolling line: the rolling loops go up to span 32 only."],
  []),
 ("S-xp", "packed version of S-xa", "supp", [
  ("S-xp-scalars", f"Spaced k-mers from packed input, checked, over the span of the mask (1 to 128), {ONE}, {SINK}; {BEST}. {CC} One panel per CPU. {PIECES}"),
  ("S-xp-vectors", f"Spaced k-mers from packed input, checked, over the span of the mask, {VEC}, {SINK}; {BEST}. {CC} {VNOTE}")],
  [SPANS + SCALAR_VEC], []),
 ("S-fl", "M-ge (genome)", "supp", [("S-fl-scalars", FL.format(ONE) + " Crosses: the sizes of the data caches (L1 data, L2, L3) of the CPU, on the lines, where the input has that length."), ("S-fl-vectors", FL.format(VEC) + " " + VNOTE)],
  ["Below about 1 kb, a fixed cost per call of [n:scaling_fit_ns] ([n:scaling_fit_cycles]; packing into the buffer, setup, and the last partial step; least-squares fit of the time per call to a + b n, relative to the time per call) lowers the throughput per k-mer, "
   "one k-mer per call, to [n:scaling_fit_share_64_scalars] of the plateau at 64 nucleotides, [n:scaling_fit_share_128_scalars] at 128, [n:scaling_fit_share_256_scalars] at 256; at 1024 it is [n:scaling_fit_share_1024_scalars] "
   "(SIMD vectors: [n:scaling_fit_share_1024_vectors]). Each length is one sequence, timed repeatedly; reads of varying length cost somewhat more per call.",
   "The fixed cost is mostly real, not an artifact of the benchmark. Most of the fixed cost is library work that every call pays (packing into the per-thread buffer with resizing and zeroing its padding, re-reading the just stored codes, dispatch, the tail); "
   "a smaller part is the call through a function that is not inlined, as a user calling per read also has; the timing harness adds little. The benchmark is even a bit kind to short inputs: one fixed length repeated, lengths of powers of two; "
   "reads of varying length at random offsets cost more per call (side study on the Core 7, not in these results). So the figure starts at 64, as reads of 100-300 nucleotides are where it matters "
   "([n:scaling_fit_share_128_scalars] of the plateau at 128, [n:scaling_fit_share_256_scalars] at 256).",
   "Possibly for the library later (not for the manuscript): the per-call packing setup (thread-local buffer, resize, memset of the padding, twice when checked) and store forwarding stalls are most of the cost; a batch interface over many reads could save a part of it.",
   "The range of the y-axis is shared per row.",
   "The drops are at the sizes of the caches (sys_info): EPYC 9655 L2 [n:cache_l2_epyc_9655], L3 [n:cache_l3_epyc_9655]; Ryzen L3 [n:cache_l3_ryzen] (per core complex); Xeon L3 [n:cache_l3_xeon], where the Xeon drops for long inputs (to [n:scaling_drop_xeon] of its highest throughput); "
   "M5 L2 [n:cache_l2_m5] (no L3 in sys_info), hardly a drop ([n:scaling_drop_m5]).",
   "On the EPYC and the Xeon, spaced k-mers run the scalar PEXT, which calls back with single k-mers also with a vector callback (vectors over single: [n:scaling_vectors_over_scalars_spaced]).",
   "The genome is read from memory in all runs."], []),
]),
("Default algorithm and fastest variant", [
 ("S-pf", "S-pm (modes), S-tp, S-tp-vectors (CSV, with the names of all runs), S-ok, S-os, S-om (default bars)", "supp", [
  ("S-pf", f"The default algorithm and the fastest production variant, per CPU and compiler, from ASCII, checked: k-mers (k = 31), spaced k-mers with one mask, and with 9 masks of W22L31 per position, {SINK}; top: {ONE}, bottom: {VEC}. {DEF} {VNOTE}")],
  ["One panel per kind of extraction, the default dark and the fastest light, in the color of the CPU.",
   "Where the fastest one is another variant than the default, one k-mer per call: k-mers [n:pick_vs_fastest_scalars_kmers]; spaced k-mers, one mask: [n:pick_vs_fastest_scalars_single]; 9 masks: [n:pick_vs_fastest_scalars_multi].",
   "SIMD vectors: k-mers [n:pick_vs_fastest_vectors_kmers]; spaced k-mers, one mask: [n:pick_vs_fastest_vectors_single]; 9 masks: [n:pick_vs_fastest_vectors_multi].",
   PACKER, TUNING,
   "The default is a fixed pick per CPU feature. Which variant is fastest depends on what the callback does (S-pm). Production variants are the loops of for_each_kmer() and for_each_spaced_kmer() with all SIMD widths; rolling loops are not among them (M5, one mask: Rolling butterfly Neon [n:m5_rolling_butterfly] against the default [n:m5_rolling_butterfly_default]).",
   TWO_PLACES], []),
 ("S-pm", "S-pf (barrier only), S-tm (CSV, all k and all runs)", "supp", [
  ("S-pm", f"The default algorithm and the fastest production variant of the k-mers, as in S-pf, in each mode of handling the k-mers: barrier, write (the callback stores the k-mers), and sum (it adds them up), for k = 21 (a k-mer fits into one word at all bit offsets, as for k <= 29) and k = 31; k-mers from ASCII, checked, {ONE}, ACGT, LSB.")],
  ["What it shows: S-pf alone suggests that the default is a poor choice for k-mers on the Ryzen (Clang), the Xeon (GCC) and the M5. S-pm shows that this comes from the barrier callback: time of the default over the fastest, in the write mode up to [n:spm_write_k31.high] at k = 31 and [n:spm_write_k21.high] at k = 21; "
   "in the sum mode up to [n:spm_sum_k31.x86.high] at k = 31 and [n:spm_sum_k21.x86.high] at k = 21 on x86, and on the M5 [n:spm_sum_k31@Apple M5, Apple Clang 21] and [n:spm_sum_k21@Apple M5, Apple Clang 21]. "
   "In barrier mode, the gap is up to [n:spm_barrier_k21.high] ([n:spm_barrier_k21.run], k = 21).",
   "The alternative is not always Chunked scalar: in barrier mode it nearly always is; in sum mode it is AVX-512 on the EPYC 9655 and, at k = 31, on the Xeon with Clang, SSE2 on the Ryzen with GCC at k = 31, and Chunked scalar on the M5 (the variant of each run is in the spm_* rows of the box below). S-tm only had these two, as they are the two ways of the default choice (SIMD or scalar)."],
  []),
]),
("Checked, layouts, encodings, vectors", [
 ("S-cu", "checked bars: S-ok, S-os, S-om (ASCII); S-kp (k-mers, packed); S-td-*-scalars (CSV)", "supp", [
  ("S-cu-ascii", f"Checked (dark) against unchecked (light), from ASCII: k-mers (k = 31), spaced k-mers with one mask and with 9 masks per position, {ONE}, {SINK}; best of 5 repeats, mean over the 9 masks of W22L31. PEXT, scalar (chunked scalar for k-mers, chunked butterfly otherwise) and SIMD archs."),
  ("S-cu-packed", "As S-cu-ascii, from packed input (bytewise loops).")],
  ["Shows also how the spaced k-mers get faster with wider SIMD vectors (SSE2 to AVX-512).",
   "The check is not free everywhere. PEXT, time checked over unchecked, one mask, from ASCII: Xeon [n:checked_over_unchecked_pext_ascii_single_xeon], Core 7 [n:checked_over_unchecked_pext_ascii_single_core_7], "
   "EPYC 9655 [n:checked_over_unchecked_pext_ascii_single@AMD EPYC 9655, Clang 21] (Clang) and [n:checked_over_unchecked_pext_ascii_single@AMD EPYC 9655, GCC 15] (GCC), EPYC 9684X [n:checked_over_unchecked_pext_ascii_single_epyc_9684x]; "
   "from packed input [n:checked_over_unchecked_pext_packed_single]. With 9 masks per position: EPYC 9655 [n:checked_over_unchecked_pext_ascii_multi@AMD EPYC 9655, Clang 21] (Clang) and [n:checked_over_unchecked_pext_ascii_multi@AMD EPYC 9655, GCC 15] (GCC), "
   "EPYC 9684X [n:checked_over_unchecked_pext_ascii_multi@AMD EPYC 9684X, Clang 21] (Clang) and [n:checked_over_unchecked_pext_ascii_multi@AMD EPYC 9684X, GCC 15] (GCC); below 1, the checked form is the faster one. "
   "The check costs one test per 32 positions; the checked loop runs them as one unrolled block, the unchecked scalar loops one step at a time, so the checked form can be faster.",
   "The first row has no PEXT bars (k-mers do not need bit extraction)."], []),
 ("S-pk", "M-pk (selection), S-td-pack-unchecked-actg-lsb (CSV)", "supp", [("S-pk", f"Packing ASCII into two-bit codes, unchecked, ACTG encoding; fisk in LSB layout: the scalar encoders Butterfly and Direct, and Direct with four vectors per step in each SIMD instruction set; and all variants of FastDNA and cute-nucleotides in their repositories, each in its layout: FastDNA's table (LUT) and ordered PEXT in MSB, its unordered PEXT, 1x and 2x unrolled, in LSB, cute-nucleotides in LSB; {BEST}. No sink.")],
  ["All packers of M-pk, plus Butterfly scalar and Direct scalar, and every variant of the external packers (FastDNA 4x unrolled, our addition, only in the tables). The bar of the widest instruction set of each CPU is the default packer (M-pk). "
   "Direct with one and two vectors per step is in the tables (S-td-pack-*) only. Direct x4 over x1 in the runs of the figures, unchecked: SSE2 [n:pack_x4_over_x1_sse2], AVX2 [n:pack_x4_over_x1_avx2], AVX-512 [n:pack_x4_over_x1_avx512]; checked (S-td-pack-checked-actg-lsb): SSE2 [n:pack_x4_over_x1_checked_sse2], AVX2 [n:pack_x4_over_x1_checked_avx2], AVX-512 [n:pack_x4_over_x1_checked_avx512] (Neon after the Mac rerun).",
   "Exceptions to the default packer (x4 stays the default), where AVX-512 with one vector per step is faster than with four: on the EPYC 9655 unchecked (x4 over x1: [n:pack_x4_over_x1_avx512_epyc_9655]; checked [n:pack_x4_over_x1_checked_avx512_epyc_9655]), and on [n:pack_x4_over_x1_checked_avx512.low.run] checked ([n:pack_x4_over_x1_checked_avx512.low]; unchecked [n:pack_x4_over_x1_avx512@Intel Xeon Platinum 8568Y, GCC 15]). There are no others in the 12 runs (the EPYC 9684X and the Core 7 included).",
   "Direct scalar is the scalar form of Direct; Clang vectorizes it with AVX-512 on the EPYC 9655 ([n:pack_direct_scalar.run]: [n:pack_direct_scalar], [n:pack_direct_scalar_vs_avx2_x4] the throughput of AVX2 x4, [n:pack_direct_scalar_vs_avx512_x4] that of AVX-512 x4).",
   "The Macs: the Direct x4 Neon bars are placeholders (1.0 ns) until the Mac rerun."], []),
 ("S-la", "S-td-kmers-ascii-lsb-scalars, S-td-kmers-ascii-msb-scalars (CSV) are the two sides of the bars", "supp", [
  ("S-la", f"Layouts LSB (dark) and MSB (light): k-mers from ASCII, checked, k = 31, chunked loops, ACGT encoding, {ONE}, barrier mode; {BEST}. One panel per instruction set, all with the same y-range. The Ryzen has no AVX-512, and the M5 only Neon.")],
  ["SIMD: LSB is [n:layout_lsb_over_msb_simd] faster than MSB; scalar: mixed, [n:layout_lsb_over_msb_scalar].",
   "Without the rolling loop: it is the textbook loop, and its layouts (CSV) say nothing about the loops of the library; this gives the 2x2 of S-ce and S-sv."], []),
 ("S-ce", "S-td-pack-unchecked-* (CSV), M-pk, S-pk", "supp", [
  ("S-ce", f"Encodings ACGT (dark) and ACTG (light): packing ASCII, unchecked, LSB layout; {BEST}. No sink. One panel per instruction set, each with its own y-range: Scalar is the butterfly, all others are Direct with four vectors per step.")],
  ["Our SIMD encoders cost the same for both encodings (ACTG over ACGT: [n:encoding_actg_simd]); the scalar ones are up to [n:encoding_actg_scalar.high] faster with ACTG.",
   "Direct with several vectors per step has no scalar form, as it stores several vectors at once. The scalar encoder is the butterfly, the one that a build without SIMD uses. There is a scalar Direct encoder, the same algorithm on one word: "
   "[n:pack_direct_scalar_over_butterfly] faster than the butterfly (all runs), and on the EPYC 9655 with Clang [n:pack_direct_scalar_vs_avx2_x4] the throughput of AVX2 x4, as Clang vectorizes it with AVX-512. It is not the default of any build. Fold and PEXT are gone from the figure.",
   "A shared y-range is possible (the highest bar is [n:pack_max]), but makes the Ryzen and scalar bars very small.",
   "The Macs: the Neon bars are placeholders (1.0 ns) until the Mac rerun."],
  []),
 ("S-sv", "S-ss and S-ss-vectors have the same bars", "supp", [
  ("S-sv", f"One k-mer per call (dark) against one SIMD vector per call (light): spaced k-mers from ASCII, checked, one mask at a time, chunked butterfly, {SINK}; {MEAN9}. One panel per instruction set, all with the same y-range; the scalar loop has one k-mer per call only, as a comparison.")],
  ["A vector callback gets whole SIMD vectors; the numbers do not include the cost of a consumer; they include setting invalid lanes to zero.",
   "Only S-ss, S-sm have these values otherwise."], []),
]),
("Bit extraction", [
 ("S-bw", "S-bo-weights has the means", "supp", [
  ("S-bw", "Bit extraction over the weight of the mask (popcount), per CPU and compiler; throughput = 1 / best of 5 repeats, barrier mode, log scale.")],
  ["The throughput depends on the weight for the loop baselines (bit loop, block shift), and for PEXT on the Ryzen 4750U ([n:bitextract_pext_ryzen] over the weights); the others vary little."], []),
 ("S-bb", "S-bo-blocks has the means", "supp", [
  ("S-bb", "Bit extraction over the number of blocks (runs of 1s) of the mask, per CPU and compiler; throughput = 1 / best of 5 repeats, barrier mode, log scale.")], [], []),
 ("S-bo", "means of S-bw and S-bb", "supp", [
  ("S-bo", "Bit extraction, mean over the mask weights (top) and over the numbers of blocks (bottom); throughput = 1 / (mean over the weights or blocks of the best of 5 repeats), barrier mode, log scale; value above the bar, whiskers: the fastest and the slowest weight or number of blocks.")],
  ["The upper ends of the whiskers of the loops are the mask without any 1 (weight 0, no block), where they end at once. Butterfly, byte lookup and PEXT (not on the Ryzen) are nearly flat, so their whiskers are hardly visible."],
  []),
]),
("Existing methods", [
 ("S-dh", "S-dr has the speedups", "supp", [
  ("S-dh", "Spaced k-mers with DuoHash, mask set W22L31: one mask (the first of the set, left) and all 9 masks (right); throughput per spaced k-mer, best of 3 runs. The bars have the same width in both panels.")],
  ["The benchmark is ours, in our fork of DuoHash: 500,000 random reads of 150 bases; the masks, the flags (-O3 without -march=native) and the allocation per read are DuoHash's; our benchmarks are built with -O3 -march=native. Its times per input base and mask are converted by 150/(151-31) = 1.25 to the time per spaced k-mer. Unchecked (N is encoded as A), LSB-equivalent; includes storing all results.",
   "Apple CPUs are fast with these methods, but their spread over the CPUs of the figures is not larger than that of fisk (fastest over slowest run: one mask [n:duohash_spread_single] against [n:duohash_spread_default_single] for fisk, 9 masks [n:duohash_spread_multi] against [n:duohash_spread_default_multi]). "
   "M5 ISSH [n:duohash_method_issh_single_m5] (its three runs: [n:duohash_runs_issh_single_m5]); M1 Pro, in S-dr only: [n:duohash_runs_issh_single_m1_pro] in all three runs; EPYC 9655 [n:duohash_method_issh_single_epyc_9655]. "
   "Their naive method is fast too: M5 [n:duohash_method_naive_single_m5], faster than all other runs but the EPYC 9655 with Clang (EPYC 9655: [n:duohash_method_naive_single_epyc_9655]); M1 Pro [n:duohash_method_naive_single_m1_pro]. "
   "The old M1 Pro numbers of the preprint (one run, per input base, ISSH 4.5 to 6.5 ns for one mask, 5.3 to 22.5 ns for all masks, by mask set) were unstable; the new ones are stable.",
   "MISSH col parallel is left out (same as MISSH col). M5: the ISSH bar is the fastest of three runs, kept. The DuoHash results were not rerun (unchanged code)."],
  []),
 ("S-cl", "numbers table (CLARK-S), no table of its own", "supp or drop", [("S-cl", "CLARK-S: its loop over spaced k-mers from ASCII with 3 masks, as it is and improved by us; per position, best of 5 repeats. No sink.")],
  ["Masks of CLARK-S: T295, T38570, T58570. The title says CLARK, the bars CLARK-S. The improvement per run is in the box below (CLARK-S row of the numbers)."], []),
]),
]

# The figures for one column of a page (8.5 cm); all others are for the full width (17 cm).
COLUMN_FIGURES = {"M-sp", "M-pk"}

# The title of each figure, the bold first sentence of its caption.
TITLES = {
    "M-ge": "k-mers and spaced k-mers of the human genome",
    "M-sp": "Spaced k-mers with several masks and over the span",
    "M-pk": "Packing ASCII into two-bit codes",
    "S-ok": "k-mers, overview",
    "S-ke": "Character encoders, rolling and re-extracted",
    "S-ka-scalars": "k-mers from ASCII over k",
    "S-ka-vectors": "k-mers from ASCII over k, SIMD vectors",
    "S-kp-scalars": "k-mers from packed input over k",
    "S-kp-vectors": "k-mers from packed input over k, SIMD vectors",
    "S-os": "Spaced k-mers with one mask, overview",
    "S-ss-scalars": "Spaced k-mers with one mask, all variants",
    "S-ss-vectors": "Spaced k-mers with one mask, all variants, SIMD vectors",
    "S-om": "Spaced k-mers with several masks, overview",
    "S-sm-scalars": "Spaced k-mers with several masks, all variants",
    "S-sm-vectors": "Spaced k-mers with several masks, all variants, SIMD vectors",
    "S-xa-scalars": "Spaced k-mers from ASCII over the span",
    "S-xa-vectors": "Spaced k-mers from ASCII over the span, SIMD vectors",
    "S-xp-scalars": "Spaced k-mers from packed input over the span",
    "S-xp-vectors": "Spaced k-mers from packed input over the span, SIMD vectors",
    "S-fl-scalars": "Throughput over the input length",
    "S-fl-vectors": "Throughput over the input length, SIMD vectors",
    "S-cu-ascii": "Checked and unchecked input, from ASCII",
    "S-cu-packed": "Checked and unchecked input, from packed input",
    "S-pk": "Packing, all variants",
    "S-la": "Layouts of the k-mers",
    "S-ce": "Encodings of the packing",
    "S-sv": "One spaced k-mer and one SIMD vector per call",
    "S-bw": "Bit extraction over the weight of the mask",
    "S-bb": "Bit extraction over the number of blocks of the mask",
    "S-bo": "Bit extraction, means",
    "S-dh": "Spaced k-mers with DuoHash",
    "S-cl": "The k-mer loop of CLARK-S",
    "S-pf": "Default algorithm and fastest variant",
    "S-pm": "Default algorithm and fastest variant in each mode",
}

# Images beside the figures, as (after figure, name, title, text); not figures of the manuscript.
EXTRA = [
    ("M-ge", "human_genome", "Beside M-ge: the example on the human genome",
     "The example times one pass of for_each_kmer() and for_each_spaced_kmer() (checked, ACGT, LSB; without reading the file) with a callback that adds up the "
     "k-mers (checksum); M-ge is the genome sweep of the benchmark program, in barrier mode, best of 3 passes. The text quotes the genome sweep."),
]

READ_FIRST = [
    ("Numbers:", "every measured number in the text of this page is filled in from plot/manuscript_numbers.py (table Numbers, with the run of each end); none is typed by hand."),
    ("Apple Direct x4:", "the Macs have placeholder values (1.0 ns) for Direct x4 Neon until the Mac rerun, which show as very low packing throughput in M-pk, S-pk, S-ce and the packing tables "
     "; the numbers leave them out: the throughput of the default packer, its speedups over the external packers, and those per SIMD arch. All other Apple values are from the Apple runs before the packing rework, whose chunked loops packed with Direct with two vectors per step."),
    ("M5 and the default k-mer algorithm:", "in barrier mode the scalar loop is faster than the default for most k also on x86 ([n:mode_vs_scalar_barrier_count] cases of k = 8 to 29 in the 12 runs, x86: [n:mode_vs_scalar_barrier_count.x86]); "
     "the Apple CPUs differ in the other modes: in sum mode the scalar loop is faster at every k on the M5 and the M1 Pro ([n:mode_vs_scalar_sum_count], x86: [n:mode_vs_scalar_sum_count.x86]), in write mode on the M1 Pro but not the M5 ([n:mode_vs_scalar_write_count], x86: [n:mode_vs_scalar_write_count.x86]). Visible in S-ka (M5 panel, k = 29: [n:m5_ka_scalar_vs_default_scalar] against [n:m5_ka_scalar_vs_default_default]), S-pf (k = 31), and S-pm (all modes)."),
    ("For the text:", "contiguous k-mers have no comparison with other tools; a sentence could say that the default is [n:rolling] faster than the rolling loop with a lookup table (runs of the figures, as all ranges here). "
     "Packing: [n:pack_cute] faster than the fastest variant of cute-nucleotides, [n:pack_fastdna] than FastDNA (the upper end is the [n:pack_fastdna.run], whose PEXT is microcoded, so that FastDNA's fastest variant there is its table); with AVX2 alone [n:pack_avx2_cute] and [n:pack_avx2_fastdna]. "
     "Cost per position of 9 masks, weight dependence, seconds per genome are in Numbers."),
]

METHODS = ("Input: 256 Ki random nucleotides (fixed seed 42, N probability 0.001; for k-mers with k = 31 about 3% of the positions have an N, for a spaced k-mer of W22L31 about 2%, "
           "as only the kept positions count; such positions emit no k-mer). The bit extraction and scaling suites make their own input. Inputs are 64-byte aligned; code is built with "
           "-O3 -march=native (auto-vectorization on; DuoHash is built with its own flags, -O3 without -march) and -falign-functions=64 -falign-loops=64. Callbacks are inlined. "
           "Each measurement: whole passes filling 10 ms, 1 ms warm-up, 5 repeats, the best is reported. Pinned to one core on Linux; one thread. On the cluster, 8 cores of an otherwise "
           "idle node (not exclusive). \"Throughput per position\" counts n - k + 1 positions, including those with N. The span figures use masks of maximum span 128 (default 64), and the "
           "9-mask figures a maximum of 10 masks per call (default 4), both compile-time settings. Modes: barrier passes each k-mer through an optimization barrier (a register); write "
           "stores the k-mers into a wrapping 64 KiB buffer; sum adds them up. Limits of the library: weight at most 32; all masks of one call share their span; rolling loops up to span 32. "
           "The same loop can run noticeably apart in two places of one binary (compiler context; earlier study), and for_each runs [n:foreach_vs_direct] the time of a "
           "direct call of its loop on the genome (within 5% in [n:foreach_vs_direct_within_5pct] cases; runs of the figures [n:foreach_vs_direct_figures]). The chunked loops of the "
           "benchmarks, the scalar one included, pack each chunk with the default packer, Direct with four vectors per step of the widest instruction set of the build (AVX-512 on the "
           "EPYCs and the Xeon, AVX2 on the Ryzen and the Core, Neon on the Macs), as for_each_kmer() does. DuoHash: 3 runs, best of 3, 500,000 random reads of 150 bases. The M1 Pro is "
           "in the tables only. The measured clock is that of a short loop before and after the benchmarks of a mode. Core 7: [n:clock_core_7] measured against [n:clock_os_max_core_7] "
           "from the OS, so the OS value is not what it ran at; the Ryzen reports [n:clock_os_max_ryzen], its base clock.")
