#pragma once

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "fisk/simd/simd.hpp"
#include "fisk/simd/avx2.hpp"
#include "fisk/simd/avx512.hpp"
#include "fisk/simd/neon.hpp"
#include "fisk/simd/scalar.hpp"
#include "fisk/simd/sse2.hpp"
#include "fisk/core/types.hpp"
#include "fisk/kmer_extract/ascii_chunked_scalar.hpp"
#include "fisk/kmer_extract/ascii_chunked_simd.hpp"
#include "fisk/kmer_extract/packed_bytewise_scalar.hpp"
#include "fisk/kmer_extract/packed_bytewise_simd.hpp"
#include "fisk/sequence_pack/word_encoder.hpp"
#include "kmer_extract/ascii_chunked_fw_rc_common.hpp"
#include "kmer_extract/common.hpp"
#include "testing.hpp"

// =================================================================================================
//     Canonical K-mer Extraction, Chunked: Shared Test Helpers
// =================================================================================================

// The helpers of the tests of the extraction of the canonical k-mers, the smaller of the k-mers of
// both strands, by the functions of packed_bytewise_{scalar,simd}.hpp and
// ascii_chunked_{scalar,simd}.hpp, which run the fw_rc functions with a callback that takes the
// smaller one. The tests are in test_packed_bytewise_scalar_canonical_chunked.cpp,
// test_packed_bytewise_simd_canonical_chunked_{unchecked,checked}.cpp, and
// test_ascii_chunked_{scalar,simd}_canonical_{unchecked,checked}.cpp, split as those of the fw_rc
// functions, see kmer_extract/packed_bytewise_fw_rc_chunked_common.hpp and
// kmer_extract/ascii_chunked_fw_rc_common.hpp.
//
// The checks take the function under test as a callable `collect`, called as
// `collect.template operator()<E, L, ChunkSize>(seq, k)` with an ASCII sequence `seq`, which packs
// it, for the functions that take packed input, runs the function once for each of its callback
// forms, and returns the output of each run. The expected canonical k-mers are the smaller of the
// forward k-mers and the reverse complements of the oracle, see oracle_canonical_kmers().

// -------------------------------------------------------------------------------------------------
//     Helpers
// -------------------------------------------------------------------------------------------------

// The output of one run of a canonical function, in the order of the calls: the positions, if the
// callback form has them, and the values of the canonical k-mers.
struct CanonicalKmers
{
    bool with_positions = true;
    std::vector<std::size_t> positions;
    std::vector<std::uint64_t> values;

    bool operator==(CanonicalKmers const&) const = default;
};

// The canonical k-mers of the windows of length k in `seq`, in order: the smaller of the values of
// the forward k-mer and its reverse complement of the oracle, see oracle_kmers_all_windows() and
// oracle_rc_kmers_all_windows(), and nullopt where either is. Checked, only the windows of
// nucleotides only.
template <fisk::Encoding E, fisk::Layout L, bool Checked>
inline std::vector<ExpectedKmer> oracle_canonical_kmers(std::string const& seq, std::size_t k)
{
    auto const fw = oracle_kmers_all_windows<E, L>(seq, k);
    auto const rc = oracle_rc_kmers_all_windows<E, L>(seq, k);
    std::vector<ExpectedKmer> out;
    for (std::size_t i = 0; i < fw.size(); ++i) {
        std::optional<std::uint64_t> value;
        if (fw[i].value && rc[i].value) {
            value = std::min(*fw[i].value, *rc[i].value);
        }
        if (!Checked || value) {
            out.push_back({fw[i].pos, value});
        }
    }
    return out;
}

// Checks the `runs` of a canonical function for one k against the expected canonical k-mers.
inline void check_canonical_runs(
    std::vector<ExpectedKmer> const& expected, std::size_t k,
    std::vector<CanonicalKmers> const& runs
) {
    for (auto const& run : runs) {
        check_emitted_kmers(expected, k, run.values, run.with_positions ? &run.positions : nullptr);
    }
}

// The vector callback of the canonical functions of the arch `Simd`, as a named type, for the
// reason given for ChunkedKmerCollector: it appends the lanes to `out`, with the checks of
// append_fw_rc_lanes() for the sequence of `num_kmers` k-mers.
template <fisk::SimdArch Simd>
struct CanonicalVectorCollector
{
    CanonicalKmers* out;
    std::size_t* next_pos;
    std::size_t num_kmers;
    bool check_shape;

    template <typename Kmers, typename Validity>
    void operator()(std::size_t pos, Kmers kmers, Validity validity) const
    {
        FwRcKmers lanes;
        auto const value = fisk::kmer_value(kmers);
        append_fw_rc_lanes<Simd>(
            lanes, *next_pos, num_kmers, pos, value, value, validity, check_shape
        );
        out->positions.insert(out->positions.end(), lanes.positions.begin(), lanes.positions.end());
        out->values.insert(out->values.end(), lanes.fw_values.begin(), lanes.fw_values.end());
    }
};

// A callback of single k-mers that collects them, as ChunkedKmerCollector, and calls `nested()`
// after each, for check_canonical_chunked_nested(). A named type, for the reason given for
// ChunkedKmerCollector.
template <fisk::Encoding E, fisk::Layout L, typename Nested>
struct CanonicalNestingCollector
{
    CanonicalKmers* out;
    Nested const* nested;

    void operator()(std::size_t pos, fisk::Kmer<E, L> kmer) const
    {
        ChunkedKmerCollector<E, L>{&out->positions, &out->values}(pos, kmer);
        (*nested)();
    }
};

// Reverse palindromes, which are their own reverse complement, and whose windows of even length at
// the center are as well, so that the forward k-mer and its reverse complement tie: ACGT and other
// short ones, and a random sequence followed by its reverse complement, of several lengths.
inline std::vector<std::string> const& canonical_palindrome_sequences()
{
    static std::vector<std::string> const seqs = [] {
        std::vector<std::string> out{"AT", "GC", "ACGT", "AATT", "GAATTC", "TTTAAA"};
        fisk::Splitmix64 rng(14031);
        for (std::size_t const half : std::initializer_list<std::size_t>{1, 2, 7, 16, 31, 33, 70}) {
            std::string const seq = random_sequence(rng, half, "ACGT");
            out.push_back(seq + oracle_reverse_complement_string(seq));
        }
        return out;
    }();
    return seqs;
}

// -------------------------------------------------------------------------------------------------
//     Checks
// -------------------------------------------------------------------------------------------------

// Checks `collect` on `seq` against the oracle for every k from `k_min` to 32, with each chunk size
// of `ChunkSizes`, and that the first runs of all chunk sizes are the same. Stops at the first k
// that fails.
template <
    fisk::Encoding E, fisk::Layout L, bool Checked, typename ChunkSizes, typename Collect
>
inline void check_canonical_chunked_sequence(
    std::string const& seq, Collect const& collect, std::size_t k_min = 1
) {
    for (std::size_t k = k_min; k <= 32 && !fisk_testing::detail::current_test_failed(); ++k) {
        auto const expected = oracle_canonical_kmers<E, L, Checked>(seq, k);
        std::optional<CanonicalKmers> first;
        for_each_fw_rc_chunk_size(ChunkSizes{}, [&](auto chunk_size) {
            constexpr std::size_t ChunkSize = decltype(chunk_size)::value;
            auto const runs = collect.template operator()<E, L, ChunkSize>(seq, k);
            check_canonical_runs(expected, k, runs);
            if (!first) {
                first = runs.front();
            } else {
                EXPECT_TRUE(runs.front() == *first);
            }
        });
    }
}

// Checks `collect` against the oracle under the conventions of `E` and `L`, for each chunk size of
// `ChunkSizes`, on the sequences of the fw_rc checks, see check_fw_rc_chunked_oracle(), and on the
// palindromes above. For the other Encoding, on fewer of them.
template <
    fisk::Encoding E, fisk::Layout L, bool Checked, typename ChunkSizes, typename Collect
>
inline void check_canonical_chunked_oracle(Collect const& collect)
{
    auto const& seqs = Checked ? fw_rc_checked_sequences() : fw_rc_unchecked_sequences();
    for (auto const& seq : canonical_palindrome_sequences()) {
        check_canonical_chunked_sequence<E, L, Checked, ChunkSizes>(seq, collect);
    }
    if constexpr (E == fisk::Encoding::kACGT) {
        for (auto const& seq : seqs) {
            check_canonical_chunked_sequence<E, L, Checked, ChunkSizes>(seq, collect);
        }
        if constexpr (Checked) {
            for (auto const& seq : fw_rc_chunk_edge_sequences()) {
                check_canonical_chunked_sequence<E, L, Checked, ChunkSizes>(seq, collect);
            }
        } else {
            for (auto const& seq : fw_rc_long_sequences()) {
                check_canonical_chunked_sequence<E, L, Checked, ChunkSizes>(seq, collect, 29);
            }
        }
    } else {
        for (std::size_t i = 0; i < seqs.size(); i += seqs[i].size() <= 100 ? 1u : 7u) {
            check_canonical_chunked_sequence<E, L, Checked, ChunkSizes>(seqs[i], collect);
        }
    }
}

// Checks the strand invariance through `collect`, for each chunk size of `ChunkSizes`: the reverse
// complement `rc_seq` of a sequence `seq` has the same canonical k-mers, each at the mirrored
// position `n - k - pos`, in reverse order. Both from the first run, which has the positions. For
// the palindromes, which are their own reverse complement, the canonical k-mers of one run are
// thus the same in reverse order.
template <
    fisk::Encoding E, fisk::Layout L, bool Checked, typename ChunkSizes, typename Collect
>
inline void check_canonical_chunked_strand_invariance(Collect const& collect)
{
    auto const& seqs = Checked ? fw_rc_checked_sequences() : fw_rc_unchecked_sequences();
    std::vector<std::string> invariance_seqs = canonical_palindrome_sequences();
    for (std::size_t i = 0; i < seqs.size(); i += 3) {
        invariance_seqs.push_back(seqs[i]);
    }
    for (auto const& seq : invariance_seqs) {
        std::string upper = seq;
        for (char& c : upper) {
            c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        }
        std::string const rc_seq = oracle_reverse_complement_string(upper);
        std::size_t const n = upper.size();
        for (std::size_t k = 1; k <= 32 && k <= n; ++k) {
            for_each_fw_rc_chunk_size(ChunkSizes{}, [&](auto chunk_size) {
                constexpr std::size_t ChunkSize = decltype(chunk_size)::value;
                if (fisk_testing::detail::current_test_failed()) {
                    return;
                }
                auto const a = collect.template operator()<E, L, ChunkSize>(seq, k).front();
                auto const b = collect.template operator()<E, L, ChunkSize>(rc_seq, k).front();
                EXPECT_EQ(a.positions.size(), b.positions.size());
                std::size_t const m = std::min(a.positions.size(), b.positions.size());
                for (std::size_t j = 0; j < m && a.positions.size() == b.positions.size(); ++j) {
                    EXPECT_EQ(b.positions[j], n - k - a.positions[m - 1 - j]);
                    EXPECT_EQ(b.values[j], a.values[m - 1 - j]);
                }
            });
        }
    }
}

// Checks `collect` against the oracle with the default chunk size `DefaultChunkSize` on a sequence
// longer than one chunk of it, so that the function runs on two chunks, for a few k. Checked, the
// sequence has Ns, also around the end of the first chunk.
template <
    fisk::Encoding E, fisk::Layout L, bool Checked, std::size_t DefaultChunkSize, typename Collect
>
inline void check_canonical_chunked_default(Collect const& collect)
{
    fisk::Splitmix64 rng(14032);
    std::string seq = random_sequence(rng, DefaultChunkSize + 100);
    if constexpr (Checked) {
        for (std::size_t const at : std::initializer_list<std::size_t>{
            0, 777, DefaultChunkSize - 3, DefaultChunkSize + 1, DefaultChunkSize + 99
        }) {
            seq[at] = 'N';
        }
    }
    for (std::size_t const k : std::initializer_list<std::size_t>{1, 7, 32}) {
        check_canonical_runs(
            oracle_canonical_kmers<E, L, Checked>(seq, k), k,
            collect.template operator()<E, L, DefaultChunkSize>(seq, k)
        );
    }
}

// Checks a nested call under the conventions of `E` and `L`, as check_fw_rc_chunked_nested() does
// for the fw_rc functions: `run(seq, k, callback, scratch...)` runs the function under test on
// `seq` with a callback of single k-mers, with its thread-local buffers when called without
// `scratch`, and with the given buffers otherwise, and a run with the thread-local buffers has a
// callback that runs the function with `scratch` at each call. Both runs have to give the k-mers
// of the oracle.
template <fisk::Encoding E, fisk::Layout L, bool Checked, typename Run, typename... Scratch>
inline void check_canonical_chunked_nested(Run const& run, Scratch&... scratch)
{
    fisk::Splitmix64 rng(14033);
    std::string outer_seq = random_sequence(rng, 150);
    std::string inner_seq = random_sequence(rng, 100);
    if constexpr (Checked) {
        inject_invalid(outer_seq, rng, 0.05, kHandPickedInvalid);
        inject_invalid(inner_seq, rng, 0.05, kHandPickedInvalid);
    }
    for (std::size_t const k : {std::size_t{5}, std::size_t{31}}) {
        auto const inner_expected = oracle_canonical_kmers<E, L, Checked>(inner_seq, k);
        std::size_t inner_runs = 0;
        auto const nested = [&] {
            if (fisk_testing::detail::current_test_failed()) {
                return;
            }
            CanonicalKmers inner;
            run(
                inner_seq, k, ChunkedKmerCollector<E, L>{&inner.positions, &inner.values},
                scratch...
            );
            check_canonical_runs(inner_expected, k, {inner});
            ++inner_runs;
        };
        CanonicalKmers outer;
        run(outer_seq, k, CanonicalNestingCollector<E, L, decltype(nested)>{&outer, &nested});
        check_canonical_runs(oracle_canonical_kmers<E, L, Checked>(outer_seq, k), k, {outer});
        EXPECT_EQ(inner_runs, outer.positions.size());
    }
}

// All checks of `collect` against the oracle and of the strand invariance, for both Encodings and
// Layouts, with the chunk sizes `ChunkSizes`, and with the default chunk size `DefaultChunkSize` on
// a longer sequence, and that an invalid k throws.
template <bool Checked, typename ChunkSizes, std::size_t DefaultChunkSize, typename Collect>
inline void check_canonical_chunked_all(Collect const& collect)
{
    using fisk::Encoding;
    using fisk::Layout;
    check_canonical_chunked_oracle<Encoding::kACGT, Layout::kMSB, Checked, ChunkSizes>(collect);
    check_canonical_chunked_oracle<Encoding::kACGT, Layout::kLSB, Checked, ChunkSizes>(collect);
    check_canonical_chunked_oracle<Encoding::kACTG, Layout::kMSB, Checked, ChunkSizes>(collect);
    check_canonical_chunked_oracle<Encoding::kACTG, Layout::kLSB, Checked, ChunkSizes>(collect);
    check_canonical_chunked_strand_invariance<Encoding::kACGT, Layout::kMSB, Checked, ChunkSizes>(
        collect
    );
    check_canonical_chunked_strand_invariance<Encoding::kACTG, Layout::kLSB, Checked, ChunkSizes>(
        collect
    );
    check_canonical_chunked_default<Encoding::kACGT, Layout::kMSB, Checked, DefaultChunkSize>(
        collect
    );
    check_invalid_k_throws(32, [&](std::string const& seq, std::size_t k) {
        collect.template operator()<Encoding::kACGT, Layout::kMSB, 32>(seq, k);
    });
}

// -------------------------------------------------------------------------------------------------
//     Packed, Scalar
// -------------------------------------------------------------------------------------------------

// The function for unchecked or checked input, `Checked`, called as `run(input, k, callback,
// complement_scratch...)`: the overload with the thread-local buffer without `complement_scratch`,
// and the one that takes it otherwise.
template <bool Checked, std::size_t ChunkSize>
inline constexpr auto canonical_packed_scalar_run = [](
    auto const& input, std::size_t k, auto const& callback, auto&... complement_scratch
) {
    if constexpr (Checked) {
        fisk::for_each_kmer_canonical_packed_checked_bytewise_scalar<ChunkSize>(
            input, k, complement_scratch..., callback
        );
    } else {
        fisk::for_each_kmer_canonical_packed_unchecked_bytewise_scalar<ChunkSize>(
            input, k, complement_scratch..., callback
        );
    }
};

// The function for unchecked or checked input, `Checked`, as a `collect`, in both callback forms,
// on `seq` packed as for fw_rc_packed_scalar, and with a complement buffer of its own, which all
// calls share, which gives the k-mers of the thread-local one. The function for unchecked input
// also runs on `seq` packed with its validity, which it ignores.
template <bool Checked>
inline constexpr auto canonical_packed_scalar = []<
    fisk::Encoding E, fisk::Layout L, std::size_t ChunkSize
>(std::string const& seq, std::size_t k) {
    static fisk::ComplementScratch<E, L> complement_scratch;
    auto const packed = pack_for_fw_rc<E, L, Checked>(seq);
    auto const& run = canonical_packed_scalar_run<Checked, ChunkSize>;
    std::vector<CanonicalKmers> runs(Checked ? 3 : 4);
    run(packed, k, ChunkedKmerCollector<E, L>{&runs[0].positions, &runs[0].values});
    runs[1].with_positions = false;
    run(packed, k, ChunkedKmerValueCollector<E, L>{&runs[1].values});
    run(
        packed, k, ChunkedKmerCollector<E, L>{&runs[2].positions, &runs[2].values},
        complement_scratch
    );
    EXPECT_TRUE(runs[2] == runs[0]);
    if constexpr (!Checked) {
        run(
            pack_for_fw_rc<E, L, true>(seq), k,
            ChunkedKmerCollector<E, L>{&runs[3].positions, &runs[3].values}
        );
    }
    return runs;
};

// All checks for the scalar function, and a nested call, with a complement buffer of its own.
template <bool Checked>
inline void check_canonical_packed_scalar()
{
    using fisk::Encoding;
    using fisk::Layout;
    check_canonical_chunked_all<Checked, FwRcPackedChunkSizes, fisk::kDefaultPackedChunkSize>(
        canonical_packed_scalar<Checked>
    );

    fisk::ComplementScratch<Encoding::kACGT, Layout::kMSB> complement_scratch;
    check_canonical_chunked_nested<Encoding::kACGT, Layout::kMSB, Checked>(
        [](std::string const& seq, std::size_t k, auto const& callback, auto&... scratch) {
            auto const packed = pack_for_fw_rc<Encoding::kACGT, Layout::kMSB, Checked>(seq);
            canonical_packed_scalar_run<Checked, 32>(packed, k, callback, scratch...);
        },
        complement_scratch
    );
}

// -------------------------------------------------------------------------------------------------
//     Packed, SIMD
// -------------------------------------------------------------------------------------------------

// The function of the arch `Simd` for unchecked or checked input, `Checked`, called as for
// canonical_packed_scalar_run.
template <fisk::SimdArch Simd, bool Checked, std::size_t ChunkSize>
inline constexpr auto canonical_packed_simd_run = [](
    auto const& input, std::size_t k, auto const& callback, auto&... complement_scratch
) {
    if constexpr (Checked) {
        fisk::for_each_kmer_canonical_packed_checked_bytewise_simd<Simd, ChunkSize>(
            input, k, complement_scratch..., callback
        );
    } else {
        fisk::for_each_kmer_canonical_packed_unchecked_bytewise_simd<Simd, ChunkSize>(
            input, k, complement_scratch..., callback
        );
    }
};

// The function of the arch `Simd` for unchecked or checked input, `Checked`, as a `collect`: with
// the vectors as they come, which follow each other without gaps, and with the single k-mers of
// their valid lanes, in both callback forms. It also runs with a complement buffer of its own, and
// for unchecked input on `seq` packed with its validity, as canonical_packed_scalar does.
template <fisk::SimdArch Simd, bool Checked>
inline constexpr auto canonical_packed_simd = []<
    fisk::Encoding E, fisk::Layout L, std::size_t ChunkSize
>(std::string const& seq, std::size_t k) {
    static fisk::ComplementScratch<E, L> complement_scratch;
    auto const packed = pack_for_fw_rc<E, L, Checked>(seq);
    auto const& run = canonical_packed_simd_run<Simd, Checked, ChunkSize>;
    std::size_t const num_kmers = seq.size() >= k ? seq.size() - k + 1 : 0;
    std::size_t next_pos = 0;
    std::vector<CanonicalKmers> runs(Checked ? 4 : 5);
    run(packed, k, CanonicalVectorCollector<Simd>{&runs[0], &next_pos, num_kmers, true});
    EXPECT_TRUE(next_pos >= num_kmers);
    ChunkedKmerCollector<E, L> const single{&runs[1].positions, &runs[1].values};
    run(packed, k, LaneCallback<ChunkedKmerCollector<E, L>>{single});
    runs[2].with_positions = false;
    ChunkedKmerValueCollector<E, L> const value{&runs[2].values};
    run(packed, k, LaneCallback<ChunkedKmerValueCollector<E, L>>{value});
    next_pos = 0;
    run(
        packed, k, CanonicalVectorCollector<Simd>{&runs[3], &next_pos, num_kmers, true},
        complement_scratch
    );
    EXPECT_TRUE(runs[3] == runs[0]);
    if constexpr (!Checked) {
        next_pos = 0;
        run(
            pack_for_fw_rc<E, L, true>(seq), k,
            CanonicalVectorCollector<Simd>{&runs[4], &next_pos, num_kmers, true}
        );
    }
    return runs;
};

// All checks for the function of the arch `Simd`, and a nested call, with a complement buffer of
// its own.
template <fisk::SimdArch Simd, bool Checked>
inline void check_canonical_packed_simd()
{
    using fisk::Encoding;
    using fisk::Layout;
    check_canonical_chunked_all<Checked, FwRcPackedChunkSizes, fisk::kDefaultPackedChunkSize>(
        canonical_packed_simd<Simd, Checked>
    );

    fisk::ComplementScratch<Encoding::kACGT, Layout::kMSB> complement_scratch;
    check_canonical_chunked_nested<Encoding::kACGT, Layout::kMSB, Checked>(
        [](std::string const& seq, std::size_t k, auto const& callback, auto&... scratch) {
            auto const packed = pack_for_fw_rc<Encoding::kACGT, Layout::kMSB, Checked>(seq);
            canonical_packed_simd_run<Simd, Checked, 32>(
                packed, k, LaneCallback<std::remove_cvref_t<decltype(callback)>>{callback},
                scratch...
            );
        },
        complement_scratch
    );
}

// -------------------------------------------------------------------------------------------------
//     ASCII, Scalar
// -------------------------------------------------------------------------------------------------

// The function for unchecked or checked input, `Checked`, called as `run(seq, k, encoder,
// callback, scratch...)`: the overload with the thread-local buffers without `scratch`, and the
// one that takes the scratch and the complement buffer otherwise.
template <bool Checked, std::size_t ChunkSize>
inline constexpr auto canonical_ascii_scalar_run = [](
    std::string const& seq, std::size_t k, auto const& encoder, auto const& callback,
    auto&... scratch
) {
    if constexpr (Checked) {
        fisk::for_each_kmer_canonical_ascii_checked_chunked_scalar<ChunkSize>(
            seq, k, encoder, scratch..., callback
        );
    } else {
        fisk::for_each_kmer_canonical_ascii_unchecked_chunked_scalar<ChunkSize>(
            seq, k, encoder, scratch..., callback
        );
    }
};

// The function for unchecked or checked input, `Checked`, as a `collect`, in both callback forms,
// and with a scratch and a complement buffer of its own, which all calls share, which give the
// k-mers of the thread-local ones, and hold its last chunk after, see FwRcChunkedBuffers
// (complement_views.hpp).
template <bool Checked>
inline constexpr auto canonical_ascii_scalar = []<
    fisk::Encoding E, fisk::Layout L, std::size_t ChunkSize
>(std::string const& seq, std::size_t k) {
    static FwRcChunkedBuffers<E, L, Checked, false> buffers;
    fisk::WordEncoderButterfly<E, L> const encoder;
    auto const& run = canonical_ascii_scalar_run<Checked, ChunkSize>;
    std::vector<CanonicalKmers> runs(3);
    run(seq, k, encoder, ChunkedKmerCollector<E, L>{&runs[0].positions, &runs[0].values});
    runs[1].with_positions = false;
    run(seq, k, encoder, ChunkedKmerValueCollector<E, L>{&runs[1].values});
    buffers.apply([&](auto&... b) {
        run(
            seq, k, encoder, ChunkedKmerCollector<E, L>{&runs[2].positions, &runs[2].values},
            b...
        );
    });
    buffers.template check<ChunkSize>(seq, k);
    EXPECT_TRUE(runs[2] == runs[0]);
    return runs;
};

// All checks for the scalar function, and a nested call, with a scratch and a complement buffer of
// its own.
template <bool Checked>
inline void check_canonical_ascii_scalar()
{
    using fisk::Encoding;
    using fisk::Layout;
    check_canonical_chunked_all<Checked, FwRcAsciiChunkSizes, fisk::kDefaultAsciiChunkSize>(
        canonical_ascii_scalar<Checked>
    );

    FwRcChunkedBuffers<Encoding::kACGT, Layout::kMSB, Checked, false> buffers;
    buffers.apply([&](auto&... b) {
        check_canonical_chunked_nested<Encoding::kACGT, Layout::kMSB, Checked>(
            [](std::string const& seq, std::size_t k, auto const& callback, auto&... scratch) {
                fisk::WordEncoderButterfly<Encoding::kACGT, Layout::kMSB> const encoder;
                canonical_ascii_scalar_run<Checked, 32>(seq, k, encoder, callback, scratch...);
            },
            b...
        );
    });
}

// -------------------------------------------------------------------------------------------------
//     ASCII, SIMD
// -------------------------------------------------------------------------------------------------

// The function of the arch `Simd` for unchecked or checked input, `Checked`, called as for
// canonical_ascii_scalar_run.
template <fisk::SimdArch Simd, bool Checked, std::size_t ChunkSize>
inline constexpr auto canonical_ascii_simd_run = [](
    std::string const& seq, std::size_t k, auto const& encoder, auto const& callback,
    auto&... scratch
) {
    if constexpr (Checked) {
        fisk::for_each_kmer_canonical_ascii_checked_chunked_simd<Simd, ChunkSize>(
            seq, k, encoder, scratch..., callback
        );
    } else {
        fisk::for_each_kmer_canonical_ascii_unchecked_chunked_simd<Simd, ChunkSize>(
            seq, k, encoder, scratch..., callback
        );
    }
};

// The function of the arch `Simd` for unchecked or checked input, `Checked`, as a `collect`: with
// the vectors as they come, which follow each other without gaps for chunk sizes that are
// multiples of 32, and with the single k-mers of their valid lanes, in both callback forms. It
// also runs with buffers of its own, as canonical_ascii_scalar does.
template <fisk::SimdArch Simd, bool Checked>
inline constexpr auto canonical_ascii_simd = []<
    fisk::Encoding E, fisk::Layout L, std::size_t ChunkSize
>(std::string const& seq, std::size_t k) {
    static FwRcChunkedBuffers<E, L, Checked, false> buffers;
    fisk::WordEncoderButterfly<E, L> const encoder;
    auto const& run = canonical_ascii_simd_run<Simd, Checked, ChunkSize>;
    std::size_t const num_kmers = seq.size() >= k ? seq.size() - k + 1 : 0;
    bool const check_shape = ChunkSize % 32 == 0;
    std::size_t next_pos = 0;
    std::vector<CanonicalKmers> runs(4);
    run(
        seq, k, encoder,
        CanonicalVectorCollector<Simd>{&runs[0], &next_pos, num_kmers, check_shape}
    );
    ChunkedKmerCollector<E, L> const single{&runs[1].positions, &runs[1].values};
    run(seq, k, encoder, LaneCallback<ChunkedKmerCollector<E, L>>{single});
    runs[2].with_positions = false;
    ChunkedKmerValueCollector<E, L> const value{&runs[2].values};
    run(seq, k, encoder, LaneCallback<ChunkedKmerValueCollector<E, L>>{value});
    next_pos = 0;
    buffers.apply([&](auto&... b) {
        run(
            seq, k, encoder,
            CanonicalVectorCollector<Simd>{&runs[3], &next_pos, num_kmers, check_shape}, b...
        );
    });
    buffers.template check<ChunkSize>(seq, k);
    EXPECT_TRUE(runs[3] == runs[0]);
    return runs;
};

// All checks for the function of the arch `Simd`, and a nested call, with a scratch and a
// complement buffer of its own.
template <fisk::SimdArch Simd, bool Checked>
inline void check_canonical_ascii_simd()
{
    using fisk::Encoding;
    using fisk::Layout;
    check_canonical_chunked_all<Checked, FwRcAsciiChunkSizes, fisk::kDefaultAsciiChunkSize>(
        canonical_ascii_simd<Simd, Checked>
    );

    FwRcChunkedBuffers<Encoding::kACGT, Layout::kMSB, Checked, false> buffers;
    buffers.apply([&](auto&... b) {
        check_canonical_chunked_nested<Encoding::kACGT, Layout::kMSB, Checked>(
            [](std::string const& seq, std::size_t k, auto const& callback, auto&... scratch) {
                fisk::WordEncoderButterfly<Encoding::kACGT, Layout::kMSB> const encoder;
                canonical_ascii_simd_run<Simd, Checked, 32>(
                    seq, k, encoder,
                    LaneCallback<std::remove_cvref_t<decltype(callback)>>{callback}, scratch...
                );
            },
            b...
        );
    });
}
