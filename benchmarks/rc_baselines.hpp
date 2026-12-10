#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string_view>
#include <vector>

#include "fisk/core/cast.hpp"
#include "fisk/core/char_encoder.hpp"
#include "fisk/core/kmer.hpp"
#include "fisk/core/types.hpp"
#include "fisk/extraction/for_each.hpp"
#include "fisk/bit_extract/bit_extract.hpp"
#include "seq_data.hpp"

// =================================================================================================
//     Canonical K-mers without the Functions of Both Strands
// =================================================================================================

// The baselines of the canonical suites (for_each_loops/): the ways to get canonical k-mers and
// spaced k-mers that tools use, or that a user of the forward functions writes, from checked ASCII
// input, ACGT, LSB. Each hands the sink the canonical value of each position where both strands
// are valid, one at a time, as for_each_kmer_canonical() and for_each_spaced_kmer_canonical() with
// CanonicalValidity::kBothStrands do, so that the sum mode compares them all. With ACGT, the
// complement of a code c is 3 - c, and with LSB, the first nucleotide of a value is in its lowest
// bits.

// -------------------------------------------------------------------------------------------------
//     K-mers
// -------------------------------------------------------------------------------------------------

/**
 * @brief The k-mers of both strands, rolled in two registers, one character at a time, as tools
 * such as minimap2 do: the forward k-mer takes the code of each character at its end, the rc
 * k-mer the complement at its start. Where the last k characters are valid, the smaller of the two
 * goes into the sink.
 */
template <typename Sink>
inline void rolling_both_strands_canonical(std::string_view seq, std::size_t k, Sink& sink)
{
    assert(k >= 1 && k <= 32);
    fisk::CharEncoderTable<fisk::Encoding::kACGT> const encoder;
    std::uint64_t const mask = k == 32 ? ~std::uint64_t{0} : (std::uint64_t{1} << (2 * k)) - 1;
    std::size_t const last = 2 * (k - 1);
    std::uint64_t fw = 0;
    std::uint64_t rc = 0;
    std::size_t valid = 0;
    for (char const ch : seq) {
        auto const c = static_cast<std::uint64_t>(encoder(ch));
        if (c > 3) {
            valid = 0;
            continue;
        }
        fw = (fw >> 2) | (c << last);
        rc = ((rc << 2) | (3 - c)) & mask;
        if (++valid >= k) {
            sink.consume(std::min(fw, rc));
        }
    }
}

/**
 * @brief The k-mers of for_each_kmer(), each with its reverse_complement(), of which the smaller
 * goes into the sink.
 */
template <typename Sink>
inline void rc_per_kmer_canonical(std::string_view seq, std::size_t k, Sink& sink)
{
    fisk::for_each_kmer<fisk::InputCheck::kChecked, fisk::Encoding::kACGT, fisk::Layout::kLSB>(
        seq, k, [&sink, k](std::size_t, auto kmer) FISK_ALWAYS_INLINE_LAMBDA {
            sink.consume(std::min(
                fisk::kmer_value(kmer), fisk::kmer_value(fisk::reverse_complement(kmer, k))
            ));
        }
    );
}

// -------------------------------------------------------------------------------------------------
//     Spaced K-mers
// -------------------------------------------------------------------------------------------------

/**
 * @brief The spaced k-mers of both strands, taken out of the windows of both strands, as CLARK-S
 * takes its spaced seeds out of the k-mers of both strands: the window of the mask, of `span`
 * nucleotides, and its reverse complement roll in two registers, as in
 * rolling_both_strands_canonical(), and `bit_ext` takes the kept `positions` out of both, as the
 * rc spaced k-mer is the mask applied to the rc window. Where both are valid, the smaller of the
 * two goes into the sink. `make_mask` makes the mask of `bit_ext` from the bits of the kept
 * positions, such as make_bit_extract_butterfly_mask().
 *
 * A third register marks the invalid characters of the window. As the rc spaced k-mer keeps the
 * mirrored positions, both strands are valid where neither the kept positions nor their mirrors
 * are invalid. This union is symmetric, so that its bit order does not matter. Invalid characters
 * enter the k-mer registers with the low bits of their code, which the bit extraction takes only
 * where a strand is invalid.
 */
template <typename BitExtract, typename MakeMask, typename Sink>
inline void rolling_both_strands_spaced_kmer_canonical(
    std::string_view seq, std::size_t span, std::vector<std::size_t> const& positions,
    BitExtract const& bit_ext, MakeMask const& make_mask, Sink& sink
) {
    assert(span >= 1 && span <= 32);
    fisk::CharEncoderTable<fisk::Encoding::kACGT> const encoder;
    std::uint64_t kept_bits = 0;
    std::uint64_t kept_both_strands = 0;
    for (auto const p : positions) {
        kept_bits |= std::uint64_t{3} << (2 * p);
        kept_both_strands |= (std::uint64_t{1} << p) | (std::uint64_t{1} << (span - 1 - p));
    }
    auto const mask = make_mask(kept_bits);
    std::size_t const last = 2 * (span - 1);

    // The bit extraction takes only the bits of the window, so that the rc register need not be
    // cut to it.
    std::uint64_t fw = 0;
    std::uint64_t rc = 0;
    std::uint64_t invalid = 0;
    for (std::size_t i = 0; i < seq.size(); ++i) {
        auto const code = static_cast<std::uint64_t>(encoder(seq[i]));
        auto const c = code & 3;
        fw = (fw >> 2) | (c << last);
        rc = (rc << 2) | (3 - c);
        invalid = (invalid << 1) | static_cast<std::uint64_t>(code > 3);
        if (i + 1 >= span && (invalid & kept_both_strands) == 0) {
            sink.consume(std::min(bit_ext(fw, mask), bit_ext(rc, mask)));
        }
    }
}

/**
 * @brief The spaced k-mers of one mask from for_each_spaced_kmer() with the set of the mask and
 * its reverse, `mask_and_reversed`, in one call: the reverse_complement() of the spaced k-mer of
 * the reversed mask, of `weight` nucleotides, is the rc spaced k-mer of the window. Where both are
 * valid, the smaller of the two goes into the sink.
 *
 * The spaced k-mers of the two masks are paired by their position. The loops hand out those of
 * the reversed mask after those of the mask at the same position: the scalar loops right after
 * it, the SIMD loops after a vector of positions, see for_each_spaced_kmer(). The forward ones
 * hence wait in a ring of the last positions, which holds more positions than any vector.
 */
template <typename MaskForms, typename Sink>
inline void by_hand_canonical(
    std::string_view seq, MaskForms const& mask_and_reversed, std::size_t weight, Sink& sink
) {
    assert(mask_and_reversed.size() == 2);
    struct Forward
    {
        std::size_t pos;
        std::uint64_t value;
    };
    std::array<Forward, 64> ring;
    ring.fill({ std::numeric_limits<std::size_t>::max(), 0 });
    fisk::for_each_spaced_kmer<
        fisk::InputCheck::kChecked, fisk::Encoding::kACGT, fisk::Layout::kLSB
    >(seq, mask_and_reversed, [&](
        std::size_t pos, std::size_t mask_idx, auto kmer
    ) FISK_ALWAYS_INLINE_LAMBDA {
        auto& slot = ring[pos % ring.size()];
        if (mask_idx == 0) {
            slot = { pos, fisk::kmer_value(kmer) };
        } else if (slot.pos == pos) {
            auto const rc = fisk::reverse_complement(
                fisk::KmerAcgtLsb{ fisk::kmer_value(kmer) }, weight
            );
            sink.consume(std::min(slot.value, fisk::kmer_value(rc)));
        }
    });
}

// -------------------------------------------------------------------------------------------------
//     Two Passes
// -------------------------------------------------------------------------------------------------

/**
 * @brief The buffers of two_passes_canonical(), for sequences of up to `max_length` nucleotides,
 * allocated once, outside of the timed calls: the reverse complement of the sequence, and the
 * forward values by position.
 */
struct TwoPassesBuffers
{
    explicit TwoPassesBuffers(std::size_t max_length)
        : rc_seq(max_length, 'N')
        , forward(max_length)
    {}

    InputSequence rc_seq;
    std::vector<std::uint64_t> forward;
};

/**
 * @brief The canonical values from two passes of a forward loop, `for_each`, which calls a callback
 * as `callback(pos, value)` with each valid value of a sequence, k-mer or spaced k-mer, of `width`
 * nucleotides and of the window `span`.
 *
 * The reverse complement of `seq` goes into the buffers, with N for all but ACGTacgt. The first
 * pass stores the values of `seq` by position, with all bits set for the invalid ones, which no
 * value of up to 31 nucleotides has. The second pass runs over the reverse complement, whose value
 * at position j is the rc value of the forward position n - span - j, and hands the smaller of the
 * two to the sink where both are valid.
 */
template <typename Sink, typename ForEach>
inline void two_passes_canonical(
    std::string_view seq, std::size_t span, [[maybe_unused]] std::size_t width,
    TwoPassesBuffers& buffers, Sink& sink, ForEach const& for_each
) {
    static constexpr auto complement = [] {
        std::string_view const from = "ACGTacgt";
        std::string_view const to = "TGCAtgca";
        std::array<char, 256> table{};
        table.fill('N');
        for (std::size_t i = 0; i < from.size(); ++i) {
            table[static_cast<unsigned char>(from[i])] = to[i];
        }
        return table;
    }();
    constexpr std::uint64_t none = ~std::uint64_t{0};
    assert(width <= 31);
    assert(seq.size() <= buffers.rc_seq.size());
    std::size_t const n = seq.size();
    if (n < span) {
        return;
    }

    char* const rc_seq = buffers.rc_seq.data();
    for (std::size_t i = 0; i < n; ++i) {
        rc_seq[i] = complement[static_cast<unsigned char>(seq[n - 1 - i])];
    }
    std::uint64_t* const forward = buffers.forward.data();
    std::fill_n(forward, n - span + 1, none);

    for_each(seq, [forward](std::size_t pos, std::uint64_t fw) FISK_ALWAYS_INLINE_LAMBDA {
        forward[pos] = fw;
    });
    for_each(std::string_view(rc_seq, n), [&](
        std::size_t pos, std::uint64_t rc
    ) FISK_ALWAYS_INLINE_LAMBDA {
        auto const fw = forward[n - span - pos];
        if (fw != none) {
            sink.consume(std::min(fw, rc));
        }
    });
}

/**
 * @brief The canonical k-mers from two passes of for_each_kmer(), see two_passes_canonical().
 */
template <typename Sink>
inline void two_passes_kmer_canonical(
    std::string_view seq, std::size_t k, TwoPassesBuffers& buffers, Sink& sink
) {
    two_passes_canonical(seq, k, k, buffers, sink, [k](
        std::string_view s, auto const& callback
    ) FISK_ALWAYS_INLINE_LAMBDA {
        fisk::for_each_kmer<fisk::InputCheck::kChecked, fisk::Encoding::kACGT, fisk::Layout::kLSB>(
            s, k, [&callback](std::size_t pos, auto kmer) FISK_ALWAYS_INLINE_LAMBDA {
                callback(pos, fisk::kmer_value(kmer));
            }
        );
    });
}

/**
 * @brief The canonical spaced k-mers of the one mask of `mask_forms` from two passes of
 * for_each_spaced_kmer(), see two_passes_canonical().
 */
template <typename MaskForms, typename Sink>
inline void two_passes_spaced_kmer_canonical(
    std::string_view seq, MaskForms const& mask_forms, std::size_t span, std::size_t weight,
    TwoPassesBuffers& buffers, Sink& sink
) {
    assert(mask_forms.size() == 1);
    two_passes_canonical(seq, span, weight, buffers, sink, [&mask_forms](
        std::string_view s, auto const& callback
    ) FISK_ALWAYS_INLINE_LAMBDA {
        fisk::for_each_spaced_kmer<
            fisk::InputCheck::kChecked, fisk::Encoding::kACGT, fisk::Layout::kLSB
        >(s, mask_forms, [&callback](
            std::size_t pos, std::size_t, auto kmer
        ) FISK_ALWAYS_INLINE_LAMBDA {
            callback(pos, fisk::kmer_value(kmer));
        });
    });
}
