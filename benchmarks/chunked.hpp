#pragma once

#include <cstddef>

#include "fisk/bit_extract/bit_extract.hpp"
#include "fisk/bit_extract/simd.hpp"
#include "fisk/core/kmer_spaced.hpp"
#include "fisk/core/types.hpp"
#include "fisk/sequence_pack/word_encoder.hpp"
#include "fisk/simd/avx2.hpp"
#include "fisk/simd/avx512.hpp"
#include "fisk/simd/neon.hpp"
#include "fisk/simd/scalar.hpp"
#include "fisk/simd/sse2.hpp"

// =================================================================================================
//     Chunked Extraction from ASCII
// =================================================================================================

/**
 * @brief The word encoder of the benchmarks of the chunked extraction from ASCII, and of the
 * packing that they are compared against, for the arch of the build.
 *
 * WordEncoderDirect with two vectors per step, the fastest word encoder in the sequence_pack
 * suites, with AVX2 or Neon, else SSE2 (whose store of two vectors needs SSSE3, as in the
 * sequence_pack suites), else WordEncoderButterfly. AVX512 is left out, as it is not measured for
 * packing yet.
 * The encoder is independent of the arch of the k-mer loops, see kmer_extract/ascii_chunked.hpp.
 */
#if defined(FISK_HAS_AVX2)
template <fisk::Encoding E, fisk::Layout L>
using ChunkedWordEncoder = fisk::WordEncoderDirect<E, L, fisk::SimdAVX2, 2>;
#elif defined(FISK_HAS_NEON)
template <fisk::Encoding E, fisk::Layout L>
using ChunkedWordEncoder = fisk::WordEncoderDirect<E, L, fisk::SimdNEON, 2>;
#elif defined(FISK_HAS_SSSE3)
template <fisk::Encoding E, fisk::Layout L>
using ChunkedWordEncoder = fisk::WordEncoderDirect<E, L, fisk::SimdSSE2, 2>;
#else
template <fisk::Encoding E, fisk::Layout L>
using ChunkedWordEncoder = fisk::WordEncoderButterfly<E, L>;
#endif

// The scratch of the chunked loops, without and with validity, and the masks and kernels of the
// spaced ones, of the default maximum span unless given.
template <fisk::Layout L>
using ChunkedScratch = fisk::PackedSequence<fisk::Encoding::kACGT, L>;
template <fisk::Layout L>
using ChunkedCheckedScratch = fisk::PackedSequenceWithValidity<fisk::Encoding::kACGT, L>;
template <fisk::Layout L, std::size_t MaxSpan = 64>
using PextMask = fisk::SpacedKmerMask<L, fisk::BitExtractMask, MaxSpan>;
template <fisk::Layout L, std::size_t MaxSpan = 64>
using ButterflyMask = fisk::SpacedKmerMask<L, fisk::BitExtractButterflyMask, MaxSpan>;
template <fisk::Layout L, typename Simd, std::size_t MaxSpan = 64>
using ButterflyKernel = fisk::SpacedKmerMask<L, fisk::BitExtractKernelButterfly<Simd>, MaxSpan>;
