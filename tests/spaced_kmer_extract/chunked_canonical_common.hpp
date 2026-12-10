#pragma once

#include <cstddef>
#include <initializer_list>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fisk/core/kmer.hpp"
#include "fisk/core/kmer_callback.hpp"
#include "fisk/core/types.hpp"
#include "fisk/sequence_pack/word_encoder.hpp"
#include "fisk/spaced_kmer_extract/ascii_chunked_scalar.hpp"
#include "fisk/spaced_kmer_extract/ascii_chunked_simd.hpp"
#include "fisk/spaced_kmer_extract/mask.hpp"
#include "fisk/spaced_kmer_extract/packed_bytewise_scalar.hpp"
#include "fisk/spaced_kmer_extract/packed_bytewise_simd.hpp"
#include "fisk/util/random.hpp"
#include "corpus.hpp"
#include "oracle.hpp"
#include "spaced_kmer_extract/ascii_chunked_simd_common.hpp"
#include "spaced_kmer_extract/chunked_fw_rc_common.hpp"
#include "spaced_kmer_extract/common.hpp"
#include "spaced_kmer_extract/packed_fw_rc_common.hpp"
#include "testing.hpp"

// =================================================================================================
//     Canonical Spaced K-mers, Chunked: Shared Test Helpers
// =================================================================================================

// The functions for the canonical spaced k-mers run the functions for the spaced k-mers of both
// strands, see chunked_fw_rc_common.hpp, with a callback that takes the smaller of the two, and
// from checked input, that of the valid strands that `Validity` asks for, see
// fisk::CanonicalValidity. The checks take the functions under test as a callable `collect`,
// called as `collect.template operator()<E, L, ChunkSize>(seq, mask_strings)`, which runs them once
// for each of their callback forms and overloads, and returns the calls of each run as SpacedEvent,
// see FwRcChunkedCollect with `Canonical`. The expected calls are those of the oracle of the spaced
// k-mers of both strands, see oracle_spaced_fw_rc_events(), with the smaller of the values of the
// strands that `Validity` asks for, see oracle_spaced_canonical_events(). The checks against the
// oracle, with the default chunk size, of nested calls, and of the errors are those of the
// functions of both strands with `Canonical`, see chunked_fw_rc_common.hpp.

// -------------------------------------------------------------------------------------------------
//     Families
// -------------------------------------------------------------------------------------------------

// The canonical functions under test, by family, which add to those of the functions of both
// strands, see FwRcAsciiScalarFamily and the others, `canonical<E, L, ChunkSize, Checked,
// Validity>(input, mask_or_masks, callback, buffers...)`, which runs the canonical function for
// unchecked input, or for checked input with `Validity`, as `run` does the fw_rc function.

template <typename BitExtract>
struct CanonicalAsciiScalarFamily : FwRcAsciiScalarFamily<BitExtract>
{
    template <
        fisk::Encoding E, fisk::Layout L, std::size_t ChunkSize, bool Checked,
        fisk::CanonicalValidity Validity, typename MaskOrMasks, typename Callback,
        typename... Buffers
    >
    static void canonical(
        std::string const& seq, MaskOrMasks const& masks, Callback const& callback,
        Buffers&... buffers
    ) {
        fisk::WordEncoderButterfly<E, L> const encoder;
        if constexpr (Checked) {
            fisk::for_each_spaced_kmer_canonical_ascii_checked_chunked_scalar<Validity, ChunkSize>(
                seq, masks, encoder, BitExtract{}, buffers..., callback
            );
        } else {
            fisk::for_each_spaced_kmer_canonical_ascii_unchecked_chunked_scalar<ChunkSize>(
                seq, masks, encoder, BitExtract{}, buffers..., callback
            );
        }
    }
};

template <typename BitExtract>
struct CanonicalPackedScalarFamily : FwRcPackedScalarFamily<BitExtract>
{
    template <
        fisk::Encoding E, fisk::Layout L, std::size_t ChunkSize, bool Checked,
        fisk::CanonicalValidity Validity, typename Seq, typename MaskOrMasks, typename Callback,
        typename... Buffers
    >
    static void canonical(
        Seq const& packed, MaskOrMasks const& masks, Callback const& callback, Buffers&... buffers
    ) {
        if constexpr (Checked) {
            fisk::for_each_spaced_kmer_canonical_packed_checked_bytewise_scalar<
                Validity, ChunkSize
            >(packed, masks, BitExtract{}, buffers..., callback);
        } else {
            fisk::for_each_spaced_kmer_canonical_packed_unchecked_bytewise_scalar<ChunkSize>(
                packed, masks, BitExtract{}, buffers..., callback
            );
        }
    }
};

template <typename Kernel>
struct CanonicalAsciiSimdFamily : FwRcAsciiSimdFamily<Kernel>
{
    template <
        fisk::Encoding E, fisk::Layout L, std::size_t ChunkSize, bool Checked,
        fisk::CanonicalValidity Validity, typename MaskOrMasks, typename Callback,
        typename... Buffers
    >
    static void canonical(
        std::string const& seq, MaskOrMasks const& kernels, Callback const& callback,
        Buffers&... buffers
    ) {
        fisk::WordEncoderButterfly<E, L> const encoder;
        if constexpr (Checked) {
            fisk::for_each_spaced_kmer_canonical_ascii_checked_chunked_simd<Validity, ChunkSize>(
                seq, kernels, encoder, buffers..., callback
            );
        } else {
            fisk::for_each_spaced_kmer_canonical_ascii_unchecked_chunked_simd<ChunkSize>(
                seq, kernels, encoder, buffers..., callback
            );
        }
    }
};

template <typename Kernel>
struct CanonicalPackedSimdFamily : FwRcPackedSimdFamily<Kernel>
{
    template <
        fisk::Encoding E, fisk::Layout L, std::size_t ChunkSize, bool Checked,
        fisk::CanonicalValidity Validity, typename Seq, typename MaskOrMasks, typename Callback,
        typename... Buffers
    >
    static void canonical(
        Seq const& packed, MaskOrMasks const& kernels, Callback const& callback,
        Buffers&... buffers
    ) {
        if constexpr (Checked) {
            fisk::for_each_spaced_kmer_canonical_packed_checked_bytewise_simd<Validity, ChunkSize>(
                packed, kernels, buffers..., callback
            );
        } else {
            fisk::for_each_spaced_kmer_canonical_packed_unchecked_bytewise_simd<ChunkSize>(
                packed, kernels, buffers..., callback
            );
        }
    }
};

// -------------------------------------------------------------------------------------------------
//     Masks and Sequences
// -------------------------------------------------------------------------------------------------

// The sets of masks of the checks against the oracle: those of the functions of both strands, see
// fw_rc_chunked_mask_sets() and, for spans above 32, `wide`, fw_rc_chunked_wide_mask_sets(), and
// masks that keep 32 positions, whose spaced k-mers use all 64 bits, so that the top bits of the
// values of the two strands differ in some windows, which the minimum has to compare as unsigned:
// for spans up to 32, the mask of 32 ones, alone and with two random masks; for spans above 32,
// masks that keep the first and the last position and 30 others at random, alone and with their
// mirror image and a random mask, and one that is its own mirror image.
inline std::vector<std::vector<std::string>> const& spaced_canonical_mask_sets(bool wide)
{
    static std::vector<std::vector<std::string>> const narrow_sets = [] {
        std::vector<std::vector<std::string>> out = fw_rc_chunked_mask_sets();
        fisk::Splitmix64 rng(14235);
        std::string const ones(32, '1');
        out.push_back({ones});
        out.push_back({random_fw_rc_mask(rng, 32), ones, random_fw_rc_mask(rng, 32)});
        return out;
    }();
    static std::vector<std::vector<std::string>> const wide_sets = [] {
        std::vector<std::vector<std::string>> out = fw_rc_chunked_wide_mask_sets();
        fisk::Splitmix64 rng(14236);
        for (std::size_t const span_k : std::initializer_list<std::size_t>{40, 61, 100}) {
            std::string mask = std::string("1").append(span_k - 2, '0').append("1");
            for (std::size_t kept = 2; kept < 32;) {
                char& c = mask[1 + rng.get_uint64() % (span_k - 2)];
                kept += c == '0';
                c = '1';
            }
            out.push_back({mask});
            out.push_back({
                mask, std::string(mask.rbegin(), mask.rend()), random_fw_rc_mask(rng, span_k, 20)
            });
        }
        out.push_back({std::string(16, '1').append(32, '0').append(16, '1')});
        return out;
    }();
    return wide ? wide_sets : narrow_sets;
}

// Reverse palindromes, which are their own reverse complement: a random sequence followed by its
// reverse complement, of several lengths. With a mask that is its own mirror image, the window at
// the center is its own rc strand, so that the values of both strands tie there. For checked
// input, `checked`, also palindromes with N, which is its own complement: at the center of a
// sequence of odd length, and at a position and its mirror image.
inline std::vector<std::string> const& spaced_canonical_palindrome_sequences(bool checked)
{
    static std::vector<std::string> const unchecked_seqs = [] {
        std::vector<std::string> out{"ACGT", "GAATTC"};
        fisk::Splitmix64 rng(14231);
        for (std::size_t const half : std::initializer_list<std::size_t>{1, 4, 16, 33, 70}) {
            std::string const seq = random_sequence(rng, half, "ACGT");
            out.push_back(seq + oracle_reverse_complement_string(seq));
        }
        return out;
    }();
    static std::vector<std::string> const checked_seqs = [] {
        std::vector<std::string> out = unchecked_seqs;
        fisk::Splitmix64 rng(14237);
        for (std::size_t const half : std::initializer_list<std::size_t>{3, 16, 33, 70}) {
            std::string const seq = random_sequence(rng, half, "ACGT");
            std::string const rc = oracle_reverse_complement_string(seq);
            out.push_back(seq + "N" + rc);
            std::string pair = seq + rc;
            pair[half / 3] = 'N';
            pair[2 * half - 1 - half / 3] = 'N';
            out.push_back(std::move(pair));
        }
        return out;
    }();
    return checked ? checked_seqs : unchecked_seqs;
}

// -------------------------------------------------------------------------------------------------
//     Checks
// -------------------------------------------------------------------------------------------------

// Checks `collect` around the ends of the chunks and on the invalid characters against the oracle,
// for each mask of `masks`, alone and with its mirror image, on the sequences of
// fw_rc_chunk_edge_spaced_sequences(), and checked also on those of fw_rc_n_stress_sequences().
// Checked, for the masks that are not their own mirror image, some windows have to be valid on the
// forward strand only, and some on the rc strand only: with kEitherStrand, the canonical function
// calls back for them, with the value of the valid strand, and with kBothStrands, it does not.
// Both are in the oracle, see oracle_spaced_canonical_events(); the counts here make sure that the
// sequences have such windows, and that the calls differ from those of the other `Validity` by
// them. The rc strand of a mask reads the positions of its mirror image, so that with both masks,
// where one is valid on one strand only, the other one is valid on the other strand only, at the
// same position: the function calls back for both there with kEitherStrand, and for neither with
// kBothStrands.
template <
    fisk::Encoding E, fisk::Layout L, bool Checked, fisk::CanonicalValidity Validity,
    typename ChunkSizes, typename Collect
>
inline void check_spaced_canonical_chunked_edges(
    Collect const& collect, std::vector<std::string> const& masks
) {
    using fisk::CanonicalValidity;
    for (auto const& mask : masks) {
        std::string const mirror(mask.rbegin(), mask.rend());
        std::vector<std::vector<std::string>> const mask_sets = {{mask}, {mask, mirror}};
        auto const edge_seqs = fw_rc_chunk_edge_spaced_sequences(mask.size(), Checked);
        std::vector<std::string> const n_stress_seqs
            = Checked ? fw_rc_n_stress_sequences(mask.size()) : std::vector<std::string>{};
        check_spaced_fw_rc_chunked_oracle<E, L, Checked, ChunkSizes, true, Validity>(
            collect, mask_sets, edge_seqs
        );
        check_spaced_fw_rc_chunked_oracle<E, L, Checked, ChunkSizes, true, Validity>(
            collect, mask_sets, n_stress_seqs
        );
        if (!Checked || mask == mirror) {
            continue;
        }
        std::size_t fw_only = 0;
        std::size_t rc_only = 0;
        std::size_t either_calls = 0;
        std::size_t both_calls = 0;
        std::size_t got_calls = 0;
        std::size_t opposite = 0;
        std::size_t got_opposite = 0;
        for (auto const& seq : n_stress_seqs) {
            auto const fw_rc = oracle_spaced_fw_rc_events<E, L>(seq, mask_sets.front(), true);
            for (auto const& e : fw_rc) {
                fw_only += e.strands == fisk::StrandValidity::kFwStrandValid;
                rc_only += e.strands == fisk::StrandValidity::kRcStrandValid;
            }
            either_calls
                += oracle_spaced_canonical_events<true, CanonicalValidity::kEitherStrand>(fw_rc)
                    .size();
            both_calls
                += oracle_spaced_canonical_events<true, CanonicalValidity::kBothStrands>(fw_rc)
                    .size();
            got_calls
                += collect.template operator()<E, L, 32>(seq, mask_sets.front()).front().size();

            // The positions where the mask is valid on one strand only, and its mirror image on
            // the other strand only, and the calls of the function with both masks there.
            auto const pair = oracle_spaced_fw_rc_events<E, L>(seq, mask_sets.back(), true);
            std::vector<bool> opposite_at(seq.size(), false);
            for (std::size_t i = 0; i + 1 < pair.size(); ++i) {
                auto const& a = pair[i];
                auto const& b = pair[i + 1];
                if (
                    a.pos == b.pos && a.mask_idx == 0 && b.mask_idx == 1 &&
                    a.strands != kBothStrands && b.strands == (kBothStrands ^ a.strands)
                ) {
                    opposite_at[a.pos] = true;
                    ++opposite;
                }
            }
            auto const got = collect.template operator()<E, L, 32>(seq, mask_sets.back());
            for (auto const& e : got.front()) {
                got_opposite += opposite_at[e.pos];
            }
        }
        bool const either = Validity == CanonicalValidity::kEitherStrand;
        EXPECT_TRUE(fw_only > 0);
        EXPECT_TRUE(rc_only > 0);
        EXPECT_EQ(either_calls, both_calls + fw_only + rc_only);
        EXPECT_EQ(got_calls, either ? either_calls : both_calls);
        EXPECT_TRUE(opposite > 0);
        EXPECT_EQ(got_opposite, either ? 2 * opposite : 0);
    }
}

// Checks the strand invariance through `collect`, for each chunk size of `ChunkSizes`: the reverse
// complement of a sequence has the same calls, each at the mirrored position, with the same
// value, as the strands of each window are swapped there, and their validity with them.
template <
    fisk::Encoding E, fisk::Layout L, typename ChunkSizes, typename Collect
>
inline void check_spaced_canonical_chunked_strand_invariance(
    Collect const& collect, std::vector<std::vector<std::string>> const& mask_sets,
    std::vector<std::string> const& seqs
) {
    for (auto const& mask_strings : mask_sets) {
        std::size_t const span_k = mask_strings.front().size();
        for (auto const& seq : seqs) {
            if (seq.size() < span_k) {
                continue;
            }
            std::string const rc_seq = oracle_reverse_complement_string(oracle_upper_string(seq));
            for_each_spaced_fw_rc_chunk_size(ChunkSizes{}, [&](auto chunk_size) {
                constexpr std::size_t ChunkSize = decltype(chunk_size)::value;
                if (fisk_testing::detail::current_test_failed()) {
                    return;
                }
                auto const a = collect.template operator()<E, L, ChunkSize>(seq, mask_strings);
                auto const b = collect.template operator()<E, L, ChunkSize>(rc_seq, mask_strings);
                std::vector<SpacedEvent> mirrored;
                for (auto const& e : a.front()) {
                    mirrored.push_back({seq.size() - span_k - e.pos, e.mask_idx, e.value});
                }
                sort_spaced_events_by_position(mirrored);
                check_spaced_events(b.front(), mirrored);
            });
        }
    }
}

// All checks of the canonical functions of `Family` for unchecked or checked input, `Checked`,
// with `Validity`, with `E` in `L`, for spans up to 32, with the chunk sizes `ChunkSizes` and the
// default chunk size `DefaultChunkSize`: against the oracle with the masks of
// spaced_canonical_mask_sets(), also on the palindromes above, around the ends of the chunks and
// on the invalid characters with the asymmetric masks, with the default chunk size, the strand
// invariance, also on the palindromes, and a nested call.
template <
    typename Family, bool Checked, fisk::CanonicalValidity Validity, typename ChunkSizes,
    std::size_t DefaultChunkSize, fisk::Encoding E, fisk::Layout L
>
inline void check_spaced_canonical_chunked()
{
    constexpr std::size_t MaxSpan = kNarrowMaxSpan;
    FwRcChunkedCollect<Family, Checked, MaxSpan, true, true, Validity> const collect;
    auto const& mask_sets = spaced_canonical_mask_sets(false);
    auto seqs = Checked ? fw_rc_checked_spaced_sequences(false)
        : Family::kPacked ? fw_rc_unchecked_spaced_sequences(false)
        : fw_rc_ascii_unchecked_spaced_sequences(false);
    auto const& palindromes = spaced_canonical_palindrome_sequences(Checked);
    seqs.insert(seqs.end(), palindromes.begin(), palindromes.end());
    check_spaced_fw_rc_chunked_oracle<E, L, Checked, ChunkSizes, true, Validity>(
        collect, mask_sets, seqs
    );
    check_spaced_canonical_chunked_edges<E, L, Checked, Validity, ChunkSizes>(
        collect, fw_rc_asymmetric_masks()
    );
    check_spaced_fw_rc_chunked_default<E, L, Checked, DefaultChunkSize, true, Validity>(
        collect, mask_sets
    );
    check_spaced_canonical_chunked_strand_invariance<E, L, ChunkSizes>(collect, mask_sets, seqs);
    check_spaced_fw_rc_chunked_nested<Family, Checked, MaxSpan, E, L, true, Validity>(
        {"1101011"}
    );
    check_spaced_fw_rc_chunked_nested<Family, Checked, MaxSpan, E, L, true, Validity>(
        {"110111", "101011", "111001"}
    );
}

// The checks above for spans above 32, with the masks of spaced_canonical_mask_sets(), also on the
// palindromes, through the overload for a std::span of masks with `mask_idx` only, as the other
// overloads and callback forms are those for spans up to 32.
template <
    typename Family, bool Checked, fisk::CanonicalValidity Validity, typename ChunkSizes,
    std::size_t DefaultChunkSize, fisk::Encoding E, fisk::Layout L
>
inline void check_spaced_canonical_chunked_wide()
{
    constexpr std::size_t MaxSpan = 128;
    FwRcChunkedCollect<Family, Checked, MaxSpan, false, true, Validity> const collect;
    auto const& mask_sets = spaced_canonical_mask_sets(true);
    auto const singles = fw_rc_single_masks(mask_sets);
    auto seqs = Checked ? fw_rc_checked_spaced_sequences(true)
        : Family::kPacked ? fw_rc_unchecked_spaced_sequences(true)
        : fw_rc_ascii_unchecked_spaced_sequences(true);
    auto const& palindromes = spaced_canonical_palindrome_sequences(Checked);
    seqs.insert(seqs.end(), palindromes.begin(), palindromes.end());
    check_spaced_fw_rc_chunked_oracle<E, L, Checked, ChunkSizes, true, Validity>(
        collect, mask_sets, seqs
    );
    check_spaced_canonical_chunked_edges<E, L, Checked, Validity, ChunkSizes>(collect, singles);
    check_spaced_fw_rc_chunked_default<E, L, Checked, DefaultChunkSize, true, Validity>(
        collect, mask_sets
    );
    check_spaced_canonical_chunked_strand_invariance<E, L, ChunkSizes>(collect, mask_sets, seqs);
    check_spaced_fw_rc_chunked_nested<Family, Checked, MaxSpan, E, L, true, Validity>(
        {singles.front()}
    );
}
