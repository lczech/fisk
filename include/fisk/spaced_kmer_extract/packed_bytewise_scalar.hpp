#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <utility>

#include "fisk/util/intrinsics.hpp"
#include "fisk/core/kmer_callback.hpp"
#include "fisk/core/kmer_spaced.hpp"
#include "fisk/core/types.hpp"
#include "fisk/kmer_extract/ascii_chunked.hpp"
#include "fisk/kmer_extract/internal.hpp"
#include "fisk/sequence_pack/complement.hpp"
#include "fisk/spaced_kmer_extract/internal.hpp"
#include "fisk/spaced_kmer_extract/mask.hpp"

namespace fisk {

// =================================================================================================
//     Spaced K-mer Extraction from a PackedSequence, Bytewise, Scalar
// =================================================================================================

// Unlike for_each_spaced_kmer_ascii_checked_rolling_scalar() (ascii_rolling_scalar.hpp), which
// takes ASCII input and checks character validity, the functions here read directly from a
// PackedSequence (sequence_pack/pack_sequence.hpp), and assume that it holds only valid
// nucleotides. Their checked counterparts take a PackedSequenceWithValidity, and emit only the
// spaced k-mers whose kept positions are valid by its validity bits, as for ASCII input: an invalid
// nucleotide at a position that the mask skips does not make the spaced k-mer invalid. The masks
// need to have the Layout of the sequence, and the spaced k-mers are emitted with its Encoding and
// Layout.
//
// Each byte of the sequence holds four nucleotides, and a span starts at each of them. A span is
// taken in the pieces of its mask, see SpacedKmerMask (core/types.hpp): piece `j` of the span that
// starts at nucleotide `local` of byte `b` starts at nucleotide `local` of byte `b + 7 * j`, so
// that each piece is taken from the word of the 8 bytes loaded there, as a window whose lowest bits
// hold the piece, as for the rolling window of for_each_spaced_kmer_ascii_checked_rolling_scalar().
// The bit extraction masks of the pieces are hence used as they are. The leading pieces of 28
// nucleotides are within their word for all four nucleotides of the byte, and so is a tail of up to
// 29. A span of 30 to 32 is one piece, which can reach past its word, and takes the nucleotides
// after it from the next bytes. Above each piece, the window still holds the neighboring
// nucleotides. They need no clearing, as the bit extraction only takes the bits of the bit
// extraction mask of the piece, see `bit_ext` below. The spaced k-mer is the OR of the bits
// extracted from each piece, each shifted to its place by the mask shift of the piece.
//
// For kMSB, each load needs a byte swap, see load_packed_word() (kmer_extract/internal.hpp),
// which on Intel competes with PEXT for the same port. A step hence covers 8 bytes with one load
// per piece: the word of each following byte is the one of the byte before it, shifted by a byte,
// with the byte after its end shifted in, see spaced_kmer_packed_bytewise_step_bytes_v. Each step
// starts with a load of its own. For kLSB, and for kMSB in the loop over the pieces at runtime,
// whose words would be kept in memory, each piece is loaded where its bits are extracted.
//
// The loop has a copy of its own for each number of pieces up to `MaxCompiledPieces`, with the loop
// over the pieces unrolled, see kDefaultMaxCompiledPieces (internal.hpp). Masks with more pieces
// run in one loop over the pieces at runtime.
//
// The loop also extracts the spaced k-mers of both strands, the forward spaced k-mers and their
// reverse complements (rc), from a sequence with a complement buffer, see
// PackedSequenceWithComplementType (sequence_pack/complement.hpp). The rc spaced k-mer of a window
// is the mask applied to the rc strand of the window, see StrandValidity (core/types.hpp). The
// complement buffer read in its Layout at the window gives the rc strand of the window in the
// Layout of the sequence, see sequence_pack/complement.hpp, so that the same mask, with the same
// bit extraction masks and mask shifts of its pieces, extracts the rc spaced k-mer from it. Piece
// `j` of the rc strand is the mirror image of the positions `[s - 28 * (j + 1), s - 28 * j)` of
// the window of span `s`: the tail, of span `tail`, starts at the window itself, and leading piece
// `j` at `tail + 28 * (lead - 1 - j)` after it, where `lead` is the number of leading pieces. The
// leading pieces of the rc strand hence start at another position of their byte than those of the
// forward strand, `(local + tail) % 4` rather than `local`, and are loaded from the complement
// buffer where their bits are extracted, at the byte of their own start, so that they are within
// their word. Checked, the rc spaced k-mer is valid if the positions that it keeps are, see
// SpacedKmerRcValidity, and the spaced k-mers of a position are emitted where at least one strand
// is valid, with the StrandValidity of both. The functions of both strands below run the loop chunk
// by chunk, see for_each_packed_chunk_with_complement() (kmer_extract/ascii_chunked.hpp).
// The canonical functions below run those, and call back with the canonical spaced k-mer of each
// pair, see spaced_kmer_canonical_callback() (core/kmer_callback.hpp).

// -------------------------------------------------------------------------------------------------
//     Helpers
// -------------------------------------------------------------------------------------------------

namespace detail {

// The number of bytes of a step, see above. Other layouts than kMSB and kLSB fail the static_assert
// of the loop below.
template <Layout L>
inline constexpr std::size_t spaced_kmer_packed_bytewise_step_bytes_v = L == Layout::kMSB ? 8 : 1;

// Emit the spaced k-mers at `pos` of the masks that are valid by `valid(mask)`, with the spaced
// k-mer of each from `extract(mask, mask_idx)`.
template <
    bool SingleMask, Encoding E, Layout L,
    typename MaskOrMasks, typename Extract, typename Valid, typename Callback
>
FISK_ALWAYS_INLINE
inline void emit_spaced_kmers_packed_bytewise_scalar(
    MaskOrMasks const& masks, std::size_t pos, Extract const& extract, Valid const& valid,
    Callback& callback
) {
    std::size_t mask_idx = 0;
    for_each_mask(masks, [&](auto const& mask) FISK_ALWAYS_INLINE_LAMBDA {
        if (valid(mask)) {
            auto const word = extract(mask, mask_idx);
            assert_fits_width(word, spaced_kmer_weight(mask));
            invoke_spaced_kmer_callback<E, L, SingleMask>(callback, mask_idx, pos, word);
        }
        ++mask_idx;
    });
}

// Emit the spaced k-mers of both strands at `pos` of the masks, with the forward spaced k-mer of
// each from `extract(mask, mask_idx)` and the rc spaced k-mer from `rc_extract(mask, mask_idx)`.
// Checked, those where at least one strand is valid, by `valid(mask)` and `rc_valid(mask_idx)`,
// with their StrandValidity, and unchecked, all of them.
template <
    bool SingleMask, bool Checked, Encoding E, Layout L,
    typename MaskOrMasks, typename Extract, typename Valid, typename RcExtract, typename RcValid,
    typename Callback
>
FISK_ALWAYS_INLINE
inline void emit_spaced_kmers_fw_rc_packed_bytewise_scalar(
    MaskOrMasks const& masks, std::size_t pos, Extract const& extract, Valid const& valid,
    RcExtract const& rc_extract, RcValid const& rc_valid, Callback& callback
) {
    std::size_t mask_idx = 0;
    for_each_mask(masks, [&](auto const& mask) FISK_ALWAYS_INLINE_LAMBDA {
        auto const fw_word = extract(mask, mask_idx);
        auto const rc_word = rc_extract(mask, mask_idx);
        assert_fits_width(fw_word, spaced_kmer_weight(mask));
        assert_fits_width(rc_word, spaced_kmer_weight(mask));
        if constexpr (Checked) {
            auto const bits = static_cast<std::uint8_t>(
                (valid(mask) ? StrandValidity::kFwStrandValid : 0)
                | (rc_valid(mask_idx) ? StrandValidity::kRcStrandValid : 0)
            );
            if (bits != 0) {
                invoke_spaced_kmer_fw_rc_strand_validity_callback<E, L, SingleMask>(
                    callback, mask_idx, pos, fw_word, rc_word, StrandValidity{bits}
                );
            }
        } else {
            (void) valid;
            (void) rc_valid;
            invoke_spaced_kmer_fw_rc_callback<E, L, SingleMask>(
                callback, mask_idx, pos, fw_word, rc_word
            );
        }
        ++mask_idx;
    });
}

// The window of a span of 30 to 32 starting at nucleotide `Local` (0 to 3) of its byte, from the
// `word` loaded at that byte, and the nucleotides after it in `next`: for kMSB the ninth byte, and
// for kLSB the word loaded at the byte after `word`. Where the span reaches past `word`, the
// nucleotides from `next` are shifted in, such that the two shifts do not add up to 64, which
// compilers would turn into a double shift (shld, shrd), which on Intel competes with PEXT for the
// same port. For kLSB, the nucleotides of `next` that overlap with `word` are the same, so that the
// OR keeps them.
template <Layout L, unsigned K, unsigned Local>
FISK_ALWAYS_INLINE
inline std::uint64_t spaced_kmer_packed_bytewise_full_width_window(
    std::uint64_t word, std::uint64_t next
) {
    constexpr bool in_word = 2 * K + 2 * Local <= 64;
    if constexpr (L == Layout::kMSB) {
        if constexpr (in_word) {
            return word >> (64 - 2 * K - 2 * Local);
        } else {
            constexpr unsigned shift = 2 * K + 2 * Local - 64;
            return (word << shift) | (next >> (8 - shift));
        }
    } else if constexpr (L == Layout::kLSB) {
        if constexpr (in_word) {
            return word >> (2 * Local);
        } else {
            return (word >> (2 * Local)) | (next << (8 - 2 * Local));
        }
    } else {
        static_assert(
            dependent_false_v<L>,
            "Unhandled Layout in spaced_kmer_packed_bytewise_full_width_window()"
        );
    }
}

} // namespace detail

// -------------------------------------------------------------------------------------------------
//     Loop
// -------------------------------------------------------------------------------------------------

namespace detail {

// The loop over the spans of `Count` pieces, or of the piece count of the masks at runtime if
// `Count` is 0, see above. `Tail` is the span of a single piece of 30 to 32, known at compile time,
// so that it is known which positions need the nucleotides after their word; otherwise it is 0, and
// the tail, of up to 29 nucleotides, has its span at runtime, as the shifts per position do not
// depend on it. With validity bits, see PackedSequenceWithValidityType, only the valid spaced
// k-mers are emitted. With a complement buffer, see PackedSequenceWithComplementType, the spaced
// k-mers of both strands are, see above, and with validity bits as well, `rc_validity` is a
// std::span of the SpacedKmerRcValidity of each mask.
template <
    std::size_t Count, unsigned Tail, bool SingleMask, PackedSequenceType Seq,
    typename MaskOrMasks, typename BitExtract, typename Callback, typename... RcValidity
>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_packed_bytewise_scalar_loop(
    Seq const& seq, std::size_t span_k,
    MaskOrMasks const& masks, BitExtract& bit_ext, Callback& callback,
    RcValidity const&... rc_validity
) {
    using Mask = spaced_kmer_mask_of_t<MaskOrMasks>;
    static_assert(Tail == 0 || (Count == 1 && Tail >= 30 && Tail <= 32));
    constexpr Encoding E = Seq::encoding;
    constexpr Layout L = Seq::layout;
    static_assert(
        L == Layout::kMSB || L == Layout::kLSB,
        "Unhandled Layout in for_each_spaced_kmer_packed_bytewise_scalar_loop()"
    );
    constexpr bool Checked = PackedSequenceWithValidityType<Seq>;
    constexpr bool WithComplement = PackedSequenceWithComplementType<Seq>;
    static_assert(
        sizeof...(RcValidity) == (WithComplement && Checked ? 1 : 0),
        "The rc validity is given exactly for the spaced k-mers of both strands from checked input"
    );
    constexpr Layout Lc = complement_buffer_layout<L>;
    constexpr std::size_t StepBytes = spaced_kmer_packed_bytewise_step_bytes_v<L>;
    constexpr std::size_t Pieces = Count != 0 ? Count : Mask::max_pieces;
    constexpr std::size_t MaskCount = spaced_kmer_mask_of<MaskOrMasks>::count;
    constexpr std::size_t AccumulatedMasks = Count != 1 ? MaskCount : 1;
    std::size_t const count = Count != 0 ? Count : spaced_kmer_mask_piece_count(span_k);
    std::size_t const lead = count - 1;
    assert(count == spaced_kmer_mask_piece_count(span_k) && count <= Pieces);
    assert(Tail == 0 ? spaced_kmer_mask_tail_span(span_k) <= 29 : span_k == Tail);
    std::uint8_t const* const codes = seq.codes().data();

    // For kMSB, moves a tail of up to 29 at position 3 to the lowest bits, so that the shifts per
    // position are constants, as in for_each_kmer_packed_bytewise_scalar_narrow_width().
    [[maybe_unused]] unsigned const tail_align = static_cast<unsigned>(
        58 - 2 * spaced_kmer_mask_tail_span(span_k)
    );

    // For the spaced k-mers of both strands, the codes of the complement buffer, and the validity
    // pieces of the rc spaced k-mers of each mask, copied, so that the loop can keep them in
    // registers. The leading pieces of the rc strand at nucleotide `local` of a byte start
    // `rc_lead_bytes[local]` bytes after it, plus 7 bytes per piece, see above, at a position of
    // that byte that the right shift by `rc_lead_shifts[local]` moves to the lowest bits of the
    // word loaded there, as for the leading pieces of the forward strand below. The arrays that
    // the generic lambdas below name only in branches for both strands are empty otherwise, as
    // these lambdas capture them still, which changes the code of the forward loops.
    struct NoComplement {};
    [[maybe_unused]] std::uint8_t const* rc_codes = nullptr;
    [[maybe_unused]] std::conditional_t<
        WithComplement, std::array<std::array<std::uint32_t, Pieces>, MaskCount>, NoComplement
    > rc_validity_pieces{};
    [[maybe_unused]] std::array<std::size_t, 4> rc_lead_bytes{};
    [[maybe_unused]] std::array<unsigned, 4> rc_lead_shifts{};
    if constexpr (WithComplement) {
        rc_codes = seq.complement_codes().data();
        ([&](auto const& rc_validity_of) FISK_ALWAYS_INLINE_LAMBDA {
            static_assert(std::remove_cvref_t<decltype(rc_validity_of)>::extent == MaskCount);
            for (std::size_t m = 0; m < MaskCount; ++m) {
                for (std::size_t j = 0; j < Pieces; ++j) {
                    rc_validity_pieces[m][j] = rc_validity_of[m].validity_pieces[j];
                }
            }
        }(rc_validity), ...);
        std::size_t const tail = spaced_kmer_mask_tail_span(span_k);
        for (std::size_t local = 0; local < 4; ++local) {
            unsigned const in_byte = static_cast<unsigned>((local + tail) % 4);
            rc_lead_bytes[local] = (local + tail) / 4;
            rc_lead_shifts[local] = Lc == Layout::kMSB ? 8 - 2 * in_byte : 2 * in_byte;
        }
    }

    // One step of run_packed_bytewise_blocks() (kmer_extract/internal.hpp): the spans that start
    // in the `StepBytes` bytes from `b`, of which those that are valid by `validity_at` are
    // emitted. Unchecked, that is a test of the whole span, for all masks at once, and checked, a
    // test per mask, of each of its pieces.
    auto const step_ = [&](std::size_t b, auto const& validity_at) FISK_ALWAYS_INLINE_LAMBDA {
        // For kMSB with a compiled piece count, the words roll over the bytes of the step.
        constexpr bool Rolling = L == Layout::kMSB && Count != 0;
        [[maybe_unused]] std::array<std::uint64_t, Pieces> words;
        if constexpr (Rolling) {
            for (std::size_t j = 0; j < count; ++j) {
                words[j] = load_packed_word<L>(codes + b + 7 * j);
            }
        }
        for (std::size_t i = 0; i < StepBytes; ++i) {
            std::size_t const at = b + i;
            if constexpr (Rolling) {
                if (i > 0) {
                    for (std::size_t j = 0; j < count; ++j) {
                        words[j] = (words[j] << 8) | codes[at + 7 * j + 7];
                    }
                }
            }

            // The word of piece `j`: otherwise loaded where it is used.
            auto const word_ = [&](std::size_t j) FISK_ALWAYS_INLINE_LAMBDA {
                if constexpr (Rolling) {
                    return words[j];
                } else {
                    return load_packed_word<L>(codes + at + 7 * j);
                }
            };

            // The window of the tail at nucleotide `Local` of the byte, computed where it is used,
            // so that the bit extraction has the registers for its tables: with `Rc`, that of the
            // rc strand, from the complement buffer in its Layout, whose tail starts at the same
            // nucleotide. `Local` and `Rc` are passed as std::integral_constant, not as template
            // parameters, as Clang 13 fails on lambdas with template parameters here.
            std::uint64_t const tail_word = word_(lead);
            [[maybe_unused]] std::uint64_t next = 0;
            if constexpr (Tail != 0) {
                next = L == Layout::kMSB
                    ? std::uint64_t{codes[at + 8]} : load_packed_word<L>(codes + at + 1);
            }
            [[maybe_unused]] std::uint64_t rc_tail_word = 0;
            [[maybe_unused]] std::uint64_t rc_next = 0;
            if constexpr (WithComplement) {
                rc_tail_word = load_packed_word<Lc>(rc_codes + at);
                if constexpr (Tail != 0) {
                    rc_next = Lc == Layout::kMSB
                        ? std::uint64_t{rc_codes[at + 8]} : load_packed_word<Lc>(rc_codes + at + 1);
                }
            }
            auto const tail_window_ = [&](auto local, auto rc) FISK_ALWAYS_INLINE_LAMBDA {
                constexpr unsigned Local = decltype(local)::value;
                constexpr bool Rc = decltype(rc)::value;
                constexpr Layout X = Rc ? Lc : L;
                std::uint64_t const word = Rc ? rc_tail_word : tail_word;
                if constexpr (Tail != 0) {
                    return spaced_kmer_packed_bytewise_full_width_window<X, Tail, Local>(
                        word, Rc ? rc_next : next
                    );
                } else if constexpr (X == Layout::kMSB) {
                    return (word >> tail_align) >> (6 - 2 * Local);
                } else if constexpr (X == Layout::kLSB) {
                    return word >> (2 * Local);
                } else {
                    static_assert(
                        dependent_false_v<X>,
                        "Unhandled Layout in for_each_spaced_kmer_packed_bytewise_scalar_loop()"
                    );
                }
            };

            // For more than one piece, the spaced k-mers of all masks at the four nucleotides of
            // the byte, computed here ahead of emit_() below, from the tail and the leading pieces
            // of 28, one piece after the other, so that the word and the bit extraction mask of
            // each piece serve all four nucleotides at once. The windows of the leading pieces end
            // at bit `8 - 2 * local` of their word for kMSB, and start at bit `2 * local` for kLSB.
            std::array<std::array<std::uint64_t, 4>, AccumulatedMasks> spaced_kmers;
            if constexpr (Count != 1) {
                std::size_t m = 0;
                for_each_mask(masks, [&](auto const& mask) FISK_ALWAYS_INLINE_LAMBDA {
                    for (unsigned local = 0; local < 4; ++local) {
                        std::uint64_t const window = L == Layout::kMSB
                            ? (tail_word >> tail_align) >> (6 - 2 * local)
                            : tail_word >> (2 * local);
                        spaced_kmers[m][local] = bit_ext(
                            window, mask.mask_pieces[lead]
                        ) << mask.mask_shifts[lead];
                    }
                    for (std::size_t j = 0; j < lead; ++j) {
                        std::uint64_t const word = word_(j);
                        for (unsigned local = 0; local < 4; ++local) {
                            unsigned const shift = L == Layout::kMSB ? 8 - 2 * local : 2 * local;
                            spaced_kmers[m][local] |= bit_ext(
                                word >> shift, mask.mask_pieces[j]
                            ) << mask.mask_shifts[j];
                        }
                    }
                    ++m;
                });
            }

            // The same for the rc strand, from the complement buffer, whose tail starts at the
            // nucleotide itself, and whose leading pieces start after it, see above.
            [[maybe_unused]] std::conditional_t<
                WithComplement, std::array<std::array<std::uint64_t, 4>, AccumulatedMasks>,
                NoComplement
            > rc_spaced_kmers;
            if constexpr (WithComplement && Count != 1) {
                std::size_t m = 0;
                for_each_mask(masks, [&](auto const& mask) FISK_ALWAYS_INLINE_LAMBDA {
                    for (unsigned local = 0; local < 4; ++local) {
                        std::uint64_t const window = Lc == Layout::kMSB
                            ? (rc_tail_word >> tail_align) >> (6 - 2 * local)
                            : rc_tail_word >> (2 * local);
                        rc_spaced_kmers[m][local] = bit_ext(
                            window, mask.mask_pieces[lead]
                        ) << mask.mask_shifts[lead];
                    }
                    for (std::size_t j = 0; j < lead; ++j) {
                        for (unsigned local = 0; local < 4; ++local) {
                            std::uint64_t const word = load_packed_word<Lc>(
                                rc_codes + at + rc_lead_bytes[local] + 7 * (lead - 1 - j)
                            );
                            rc_spaced_kmers[m][local] |= bit_ext(
                                word >> rc_lead_shifts[local], mask.mask_pieces[j]
                            ) << mask.mask_shifts[j];
                        }
                    }
                    ++m;
                });
            }

            // The spaced k-mers at nucleotide `local` of the byte, from the `window` of a single
            // piece, and for both strands, from the `rc_window` of the rc strand. Not a template
            // over `local`, so that the four calls share one instantiation; each call is inlined,
            // with the extraction and the callbacks.
            auto const emit_ = [&](
                unsigned local, [[maybe_unused]] std::uint64_t window,
                [[maybe_unused]] auto... rc_window
            ) FISK_ALWAYS_INLINE_LAMBDA {
                std::size_t const pos = 4 * at + local;
                if constexpr (!Checked) {
                    if (!packed_kmer_is_valid(validity_at(pos))) {
                        return;
                    }
                }

                // The spaced k-mer of a mask: for one piece, the bits extracted here from the
                // window, and for more, the spaced k-mer computed ahead, see `spaced_kmers` above.
                auto const extract = [&](
                    auto const& mask, std::size_t mask_idx
                ) FISK_ALWAYS_INLINE_LAMBDA {
                    if constexpr (Count == 1) {
                        (void) mask_idx;
                        return bit_ext(window, mask.mask_pieces[0]);
                    } else {
                        (void) mask;
                        return spaced_kmers[mask_idx][local];
                    }
                };

                // Whether a spaced k-mer with the validity pieces `pieces` is valid: checked, and
                // outside of the blocks that are all valid, by its validity window at the start of
                // each piece. For the forward strand, those of its mask, and for the rc strand,
                // those of its SpacedKmerRcValidity, which has the same pieces.
                auto const valid_ = [&](auto const& pieces) FISK_ALWAYS_INLINE_LAMBDA {
                    using Validity = decltype(validity_at(pos));
                    if constexpr (!Checked || std::is_same_v<Validity, AllValid>) {
                        (void) pieces;
                        return true;
                    } else if constexpr (Count == 1) {
                        auto const v = pieces[0];
                        return (validity_at(pos) & v) == v;
                    } else {
                        bool all = true;
                        for (std::size_t j = 0; j < count; ++j) {
                            auto const v = pieces[j];
                            all &= (validity_at(pos + 28 * j) & v) == v;
                        }
                        return all;
                    }
                };
                auto const valid = [&](auto const& mask) FISK_ALWAYS_INLINE_LAMBDA {
                    return valid_(mask.validity_pieces);
                };
                if constexpr (!WithComplement) {
                    emit_spaced_kmers_packed_bytewise_scalar<SingleMask, E, L>(
                        masks, pos, extract, valid, callback
                    );
                } else {
                    // The rc spaced k-mer of a mask, as `extract` above, from the rc strand.
                    auto const rc_extract = [&](
                        auto const& mask, std::size_t mask_idx
                    ) FISK_ALWAYS_INLINE_LAMBDA {
                        if constexpr (Count == 1) {
                            (void) mask_idx;
                            return bit_ext((rc_window, ...), mask.mask_pieces[0]);
                        } else {
                            (void) mask;
                            return rc_spaced_kmers[mask_idx][local];
                        }
                    };
                    auto const rc_valid = [&](std::size_t mask_idx) FISK_ALWAYS_INLINE_LAMBDA {
                        return valid_(rc_validity_pieces[mask_idx]);
                    };
                    emit_spaced_kmers_fw_rc_packed_bytewise_scalar<SingleMask, Checked, E, L>(
                        masks, pos, extract, valid, rc_extract, rc_valid, callback
                    );
                }
            };
            [&]<unsigned... Locals>(
                std::integer_sequence<unsigned, Locals...>
            ) FISK_ALWAYS_INLINE_LAMBDA {
                using Fw = std::false_type;
                using Rc = std::true_type;
                if constexpr (WithComplement) {
                    (emit_(
                        Locals,
                        Count == 1
                            ? tail_window_(std::integral_constant<unsigned, Locals>{}, Fw{}) : 0,
                        Count == 1
                            ? tail_window_(std::integral_constant<unsigned, Locals>{}, Rc{}) : 0
                    ), ...);
                } else {
                    (emit_(
                        Locals,
                        Count == 1
                            ? tail_window_(std::integral_constant<unsigned, Locals>{}, Fw{}) : 0
                    ), ...);
                }
            }(std::make_integer_sequence<unsigned, 4>{});

            // GCC only: with a callback without stores, such as one that keeps its state in
            // registers, GCC computes the spaced k-mers of all bytes of an unrolled block up front,
            // and spills them. The barrier keeps the work of each byte in it, as the stores of a
            // callback would, as in the scalar k-mer loops
            // (kmer_extract/packed_bytewise_scalar.hpp).
            #if defined(__GNUC__) && !defined(__clang__)
            clobber_memory(codes + at);
            #endif
        }
    };

    // For more than one piece, the block test covers the longest span of `Count` pieces in a
    // number of validity words that is known at compile time.
    constexpr std::size_t BlockWords = Count <= 1 ? 0 : (31 + 28 * Count + 1 + 63) / 64;
    run_packed_bytewise_blocks<StepBytes, PackedValidity::kNucleotides, Count != 1, BlockWords>(
        seq, span_k, step_
    );
}

} // namespace detail

// -------------------------------------------------------------------------------------------------
//     Dispatch
// -------------------------------------------------------------------------------------------------

namespace detail {

/**
 * @brief Shared implementation behind the for_each_spaced_kmer_packed_unchecked_bytewise_scalar()
 * and for_each_spaced_kmer_packed_checked_bytewise_scalar() overloads below.
 *
 * `SingleMask` is set by each overload, as for
 * for_each_spaced_kmer_ascii_checked_rolling_scalar_loop(), and `span_k` is the common span of the
 * masks, as checked by the overloads. Each piece count up to `MaxCompiledPieces` has a copy of the
 * loop of its own, and so does each span of 30 to 32. With validity bits, see
 * PackedSequenceWithValidityType, only the valid spaced k-mers are emitted.
 *
 * With a complement buffer, see PackedSequenceWithComplementType (sequence_pack/complement.hpp),
 * the spaced k-mers of both strands are emitted, see the loop above, through the callback forms
 * SpacedKmerFwRcCallback, and with validity bits, SpacedKmerFwRcStrandValidityCallback, for which
 * `rc_validity` is a std::span of the SpacedKmerRcValidity of each mask, of the size of the set of
 * masks, or of 1 for a single mask.
 */
template <
    std::size_t MaxCompiledPieces, bool SingleMask, PackedSequenceType Seq,
    typename MaskOrMasks, typename BitExtract, typename Callback, typename... RcValidity
>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_packed_bytewise_scalar(
    Seq const& seq, std::size_t span_k,
    MaskOrMasks const& masks, BitExtract& bit_ext, Callback& callback,
    RcValidity const&... rc_validity
) {
    using Mask = spaced_kmer_mask_of_t<MaskOrMasks>;
    static_assert(MaxCompiledPieces >= 1, "MaxCompiledPieces must be at least 1");
    for_each_mask(masks, [&]([[maybe_unused]] auto const& mask) {
        assert(is_valid_spaced_kmer_mask(mask));
        assert(
            bit_ext(~std::uint64_t{0}, mask.mask_pieces[0])
            == bit_ext(spaced_kmer_mask_bits(mask), mask.mask_pieces[0])
        );
    });
    if (seq.length() < span_k) {
        return;
    }

    std::size_t const count = spaced_kmer_mask_piece_count(span_k);
    if (count == 1) {
        switch (span_k) {
            case 30: {
                for_each_spaced_kmer_packed_bytewise_scalar_loop<1, 30, SingleMask>(
                    seq, span_k, masks, bit_ext, callback, rc_validity...
                );
                break;
            }
            case 31: {
                for_each_spaced_kmer_packed_bytewise_scalar_loop<1, 31, SingleMask>(
                    seq, span_k, masks, bit_ext, callback, rc_validity...
                );
                break;
            }
            case 32: {
                for_each_spaced_kmer_packed_bytewise_scalar_loop<1, 32, SingleMask>(
                    seq, span_k, masks, bit_ext, callback, rc_validity...
                );
                break;
            }
            default: {
                for_each_spaced_kmer_packed_bytewise_scalar_loop<1, 0, SingleMask>(
                    seq, span_k, masks, bit_ext, callback, rc_validity...
                );
                break;
            }
        }
        return;
    }

    // The copies for 2 to MaxCompiledPieces pieces, as far as the masks can have that many, and the
    // loop over the pieces at runtime for masks that can have more.
    constexpr std::size_t Compiled = std::min(MaxCompiledPieces, Mask::max_pieces);
    bool const done = [&]<std::size_t... Is>(std::index_sequence<Is...>) FISK_ALWAYS_INLINE_LAMBDA {
        return ((
            count == Is + 1 && (
                for_each_spaced_kmer_packed_bytewise_scalar_loop<Is + 1, 0, SingleMask>(
                    seq, span_k, masks, bit_ext, callback, rc_validity...
                ), true
            )
        ) || ...);
    }(std::make_index_sequence<Compiled>{});
    if constexpr (Compiled < Mask::max_pieces) {
        if (!done) {
            for_each_spaced_kmer_packed_bytewise_scalar_loop<0, 0, SingleMask>(
                seq, span_k, masks, bit_ext, callback, rc_validity...
            );
        }
    } else {
        (void) done;
        assert(done);
    }
}

} // namespace detail

/**
 * @brief Iterate a PackedSequence, extract all spaced k-mers from it, and call a callback on each
 * spaced k-mer, for a single mask.
 *
 * The packed counterpart of for_each_spaced_kmer_ascii_checked_rolling_scalar() for ASCII input. As
 * the sequence holds only valid nucleotides, a spaced k-mer is emitted at every position. It has
 * the Encoding and Layout of the sequence. A PackedSequenceWithValidity is taken as well, ignoring
 * its validity bits, see for_each_spaced_kmer_packed_checked_bytewise_scalar() for its valid spaced
 * k-mers only.
 *
 * @tparam MaxCompiledPieces Largest number of pieces of the mask, see SpacedKmerMask, for which
 *                  the loop has a copy of its own, see kDefaultMaxCompiledPieces.
 * @tparam Mask     Spaced k-mer mask, see SpacedKmerMask and make_spaced_kmer_mask(), whose Layout
 *                  has to be the one of the sequence.
 * @tparam Callback Callback function called with each extracted spaced k-mer.
 *
 * @param seq       Input sequence.
 * @param mask      Spaced k-mer mask, in the form that `bit_ext` expects, such as
 *                  BitExtractMask, BitExtractBlockShiftMask, or BitExtractButterflyMask.
 *                  Its span must be in [1, Mask::max_span].
 * @param bit_ext   Bit extraction functor, called as bit_ext(word, piece) with the bit extraction
 *                  mask of each piece of `mask`. It must ignore all bits of `word` outside of that
 *                  bit extraction mask, as PEXT and all fisk bit extraction functions do.
 * @param callback  Callback functor, called as callback(pos, mask_idx, spaced_kmer), or as
 *                  callback(pos, spaced_kmer) or callback(spaced_kmer). `pos` is the start
 *                  position of the spaced k-mer's span in `seq`. See invoke_spaced_kmer_callback().
 */
template <
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces,
    PackedSequenceType Seq, typename Mask, typename BitExtract, typename Callback
>
    requires SpacedKmerMaskType<Mask> && (Mask::layout == Seq::layout)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_packed_unchecked_bytewise_scalar(
    Seq const& seq,
    Mask const& mask,
    BitExtract&& bit_ext,
    Callback&& callback
) {
    detail::for_each_spaced_kmer_packed_bytewise_scalar<MaxCompiledPieces, true>(
        detail::without_validity(seq), detail::check_spaced_kmer_span<Mask::max_span>(mask.span_k),
        mask, bit_ext, callback
    );
}

/**
 * @brief Iterate a PackedSequence, extract all spaced k-mers from it, and call a callback on each
 * spaced k-mer, across a set of masks.
 *
 * Same as the single-mask overload above, but for a set of masks, which all need to have the same
 * span, as a std::span of compile-time size, possibly of const masks; see dispatch_static_span()
 * for a std::vector of masks. At each position, the spaced k-mers of all
 * masks are emitted, in the order of the masks. The callback must be callable as callback(pos,
 * mask_idx, spaced_kmer); the shorthands callback(pos, spaced_kmer) and callback(spaced_kmer) are
 * only available for a single mask.
 */
template <
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces,
    PackedSequenceType Seq, typename Mask, std::size_t N, typename BitExtract, typename Callback
>
    requires SpacedKmerMaskType<std::remove_const_t<Mask>> && (Mask::layout == Seq::layout)
        && (N != std::dynamic_extent)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_packed_unchecked_bytewise_scalar(
    Seq const& seq,
    std::span<Mask, N> masks,
    BitExtract&& bit_ext,
    Callback&& callback
) {
    static_assert(N > 0, "Need at least one mask.");
    detail::for_each_spaced_kmer_packed_bytewise_scalar<MaxCompiledPieces, false>(
        detail::without_validity(seq), detail::common_spaced_kmer_span<Mask::max_span>(masks),
        masks, bit_ext, callback
    );
}

/**
 * @brief Iterate a PackedSequenceWithValidity, extract its valid spaced k-mers, and call a callback
 * on each, for a single mask.
 *
 * As for_each_spaced_kmer_packed_unchecked_bytewise_scalar(), emitting only the spaced k-mers whose
 * kept positions are valid by the validity bits of `seq`, see pack_sequence(). Invalid
 * nucleotides at the positions that the mask skips are allowed, as in
 * for_each_spaced_kmer_ascii_checked_rolling_scalar() for ASCII input. As in
 * for_each_kmer_packed_checked_bytewise_scalar(), the loop tests a block of 32 positions at once,
 * and the blocks whose nucleotides are all valid run without a test per spaced k-mer.
 */
template <
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces,
    PackedSequenceWithValidityType Seq, typename Mask, typename BitExtract, typename Callback
>
    requires SpacedKmerMaskType<Mask> && (Mask::layout == Seq::layout)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_packed_checked_bytewise_scalar(
    Seq const& seq,
    Mask const& mask,
    BitExtract&& bit_ext,
    Callback&& callback
) {
    detail::for_each_spaced_kmer_packed_bytewise_scalar<MaxCompiledPieces, true>(
        seq, detail::check_spaced_kmer_span<Mask::max_span>(mask.span_k), mask, bit_ext, callback
    );
}

/**
 * @brief Iterate a PackedSequenceWithValidity, extract its valid spaced k-mers, and call a callback
 * on each, across a set of masks.
 *
 * Same as the single-mask overload above, but for a set of masks, which all need to have the same
 * span, as a std::span of compile-time size, see the multi-mask overload of
 * for_each_spaced_kmer_packed_unchecked_bytewise_scalar(). The validity of each spaced k-mer is
 * that of the positions that its own mask keeps.
 */
template <
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces,
    PackedSequenceWithValidityType Seq, typename Mask, std::size_t N, typename BitExtract,
    typename Callback
>
    requires SpacedKmerMaskType<std::remove_const_t<Mask>> && (Mask::layout == Seq::layout)
        && (N != std::dynamic_extent)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_packed_checked_bytewise_scalar(
    Seq const& seq,
    std::span<Mask, N> masks,
    BitExtract&& bit_ext,
    Callback&& callback
) {
    static_assert(N > 0, "Need at least one mask.");
    detail::for_each_spaced_kmer_packed_bytewise_scalar<MaxCompiledPieces, false>(
        seq, detail::common_spaced_kmer_span<Mask::max_span>(masks), masks, bit_ext, callback
    );
}

// -------------------------------------------------------------------------------------------------
//     Forward and Reverse Complement
// -------------------------------------------------------------------------------------------------

namespace detail {

/**
 * @brief Shared implementation behind the overloads of
 * for_each_spaced_kmer_fw_rc_packed_unchecked_bytewise_scalar() and
 * for_each_spaced_kmer_fw_rc_packed_checked_bytewise_scalar() below.
 *
 * Runs the loop of both strands on `seq` chunk by chunk, see
 * for_each_packed_chunk_with_complement() (kmer_extract/ascii_chunked.hpp), with `span_k` the
 * common span of the masks, so that the chunks overlap by `span_k - 1` nucleotides, and with
 * validity bits, with the SpacedKmerRcValidity of each mask, see with_spaced_kmer_rc_validity()
 * (mask.hpp), computed here, or given as `precomputed`, as for_each_spaced_kmer_fw_rc()
 * (extraction/for_each.hpp) gives it.
 */
template <
    std::size_t ChunkSize, std::size_t MaxCompiledPieces, bool SingleMask, PackedSequenceType Seq,
    typename MaskOrMasks, typename BitExtract, typename Callback, typename... RcValidity
>
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_fw_rc_packed_bytewise_scalar(
    Seq const& seq, std::size_t span_k, MaskOrMasks const& masks, BitExtract& bit_ext,
    ComplementScratch<Seq::encoding, Seq::layout>& complement_scratch, Callback& callback,
    RcValidity const&... precomputed
) {
    with_spaced_kmer_rc_validity<PackedSequenceWithValidityType<Seq>>(
        masks, [&](auto const&... rc_validity) FISK_ALWAYS_INLINE_LAMBDA {
            for_each_packed_chunk_with_complement<ChunkSize>(
                seq, span_k, complement_scratch, callback,
                [&](auto const& chunk, auto const& chunk_func) FISK_ALWAYS_INLINE_LAMBDA {
                    for_each_spaced_kmer_packed_bytewise_scalar<MaxCompiledPieces, SingleMask>(
                        chunk, span_k, masks, bit_ext, chunk_func, rc_validity...
                    );
                }
            );
        },
        precomputed...
    );
}

} // namespace detail

/**
 * @brief Iterate a PackedSequence, extract all spaced k-mers from it, each with its reverse
 * complement, and call a callback on each pair, for a single mask, using caller-provided temporary
 * storage.
 *
 * As for_each_spaced_kmer_packed_unchecked_bytewise_scalar(), with the spaced k-mers of both
 * strands, see above: the complement buffer of the sequence, see sequence_pack/complement.hpp, is
 * built chunk by chunk of `ChunkSize` nucleotides into `complement_scratch`, and the spaced k-mers
 * of each chunk are read from the codes of `seq`, and their reverse complements, the rc spaced
 * k-mers, with the same mask from the complement buffer at the same positions. A
 * PackedSequenceWithValidity is taken as well, ignoring its validity bits.
 *
 * The callback receives two `SpacedKmer<E, L>`, the forward spaced k-mer and the rc spaced k-mer,
 * in the order of the forward spaced k-mers. It may be called as
 * `callback(pos, mask_idx, fw_spaced_kmer, rc_spaced_kmer)`, `callback(pos, fw_spaced_kmer,
 * rc_spaced_kmer)`, or `callback(fw_spaced_kmer, rc_spaced_kmer)`, where `pos` is the start
 * position of the span of the forward spaced k-mer in `seq`; see SpacedKmerFwRcCallback.
 * `complement_scratch` is reusable temporary storage; its contents after the call are unspecified.
 * Overlapping, nested, or concurrent calls must use distinct scratch buffers.
 *
 * @tparam ChunkSize Number of nucleotides per complement buffer; a multiple of 32.
 * @tparam MaxCompiledPieces Largest number of pieces of the mask, see SpacedKmerMask, for which
 *                  the loop has a copy of its own, see kDefaultMaxCompiledPieces.
 * @tparam Mask     Spaced k-mer mask, see SpacedKmerMask and make_spaced_kmer_mask(), whose Layout
 *                  has to be the one of the sequence.
 *
 * @param seq       Input sequence.
 * @param mask      Spaced k-mer mask, in the form that `bit_ext` expects, see
 *                  for_each_spaced_kmer_packed_unchecked_bytewise_scalar(). Its span must be in
 *                  [1, Mask::max_span].
 * @param bit_ext   Bit extraction functor, called as bit_ext(word, piece) with the bit extraction
 *                  mask of each piece of `mask`, see
 *                  for_each_spaced_kmer_packed_unchecked_bytewise_scalar().
 * @param complement_scratch Reusable temporary storage for the complement buffers of this call.
 * @param callback  Callback functor, called with each forward spaced k-mer and its rc spaced k-mer.
 */
template <
    std::size_t ChunkSize = kDefaultPackedChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces,
    PackedSequenceType Seq, typename Mask, typename BitExtract, typename Callback
>
    requires SpacedKmerMaskType<Mask> && (Mask::layout == Seq::layout)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_fw_rc_packed_unchecked_bytewise_scalar(
    Seq const& seq,
    Mask const& mask,
    BitExtract&& bit_ext,
    ComplementScratch<Seq::encoding, Seq::layout>& complement_scratch,
    Callback&& callback
) {
    // `callback` is called from every chunk, so it is passed on as an lvalue, never forwarded.
    detail::for_each_spaced_kmer_fw_rc_packed_bytewise_scalar<ChunkSize, MaxCompiledPieces, true>(
        detail::without_validity(seq), detail::check_spaced_kmer_span<Mask::max_span>(mask.span_k),
        mask, bit_ext, complement_scratch, callback
    );
}

/**
 * @brief Same as above, for a set of masks, which all need to have the same span, as a std::span
 * of compile-time size, see the multi-mask overload of
 * for_each_spaced_kmer_packed_unchecked_bytewise_scalar(). The callback must be callable as
 * callback(pos, mask_idx, fw_spaced_kmer, rc_spaced_kmer).
 */
template <
    std::size_t ChunkSize = kDefaultPackedChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces,
    PackedSequenceType Seq, typename Mask, std::size_t N, typename BitExtract, typename Callback
>
    requires SpacedKmerMaskType<std::remove_const_t<Mask>> && (Mask::layout == Seq::layout)
        && (N != std::dynamic_extent)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_fw_rc_packed_unchecked_bytewise_scalar(
    Seq const& seq,
    std::span<Mask, N> masks,
    BitExtract&& bit_ext,
    ComplementScratch<Seq::encoding, Seq::layout>& complement_scratch,
    Callback&& callback
) {
    static_assert(N > 0, "Need at least one mask.");
    // `callback` is called from every chunk, so it is passed on as an lvalue, never forwarded.
    detail::for_each_spaced_kmer_fw_rc_packed_bytewise_scalar<ChunkSize, MaxCompiledPieces, false>(
        detail::without_validity(seq), detail::common_spaced_kmer_span<Mask::max_span>(masks),
        masks, bit_ext, complement_scratch, callback
    );
}

/**
 * @brief Same as the single-mask overload above, using a thread-local buffer.
 *
 * The complement buffers are built into the one shared by all functions for the k-mers and spaced
 * k-mers of both strands on the same thread with the same Encoding and Layout, see
 * complement_chunk_buffer(). The callback hence must not call any of them again with the
 * thread-local buffer. Use the overload taking `complement_scratch` for nested calls.
 */
template <
    std::size_t ChunkSize = kDefaultPackedChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces,
    PackedSequenceType Seq, typename Mask, typename BitExtract, typename Callback
>
    requires SpacedKmerMaskType<Mask> && (Mask::layout == Seq::layout)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_fw_rc_packed_unchecked_bytewise_scalar(
    Seq const& seq,
    Mask const& mask,
    BitExtract&& bit_ext,
    Callback&& callback
) {
    for_each_spaced_kmer_fw_rc_packed_unchecked_bytewise_scalar<ChunkSize, MaxCompiledPieces>(
        seq, mask, std::forward<BitExtract>(bit_ext),
        detail::complement_chunk_buffer<Seq::encoding, Seq::layout>(),
        std::forward<Callback>(callback)
    );
}

/**
 * @brief Same as the multi-mask overload above, using a thread-local buffer, see the single-mask
 * overload.
 */
template <
    std::size_t ChunkSize = kDefaultPackedChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces,
    PackedSequenceType Seq, typename Mask, std::size_t N, typename BitExtract, typename Callback
>
    requires SpacedKmerMaskType<std::remove_const_t<Mask>> && (Mask::layout == Seq::layout)
        && (N != std::dynamic_extent)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_fw_rc_packed_unchecked_bytewise_scalar(
    Seq const& seq,
    std::span<Mask, N> masks,
    BitExtract&& bit_ext,
    Callback&& callback
) {
    for_each_spaced_kmer_fw_rc_packed_unchecked_bytewise_scalar<ChunkSize, MaxCompiledPieces>(
        seq, masks, std::forward<BitExtract>(bit_ext),
        detail::complement_chunk_buffer<Seq::encoding, Seq::layout>(),
        std::forward<Callback>(callback)
    );
}

/**
 * @brief Iterate a PackedSequenceWithValidity, extract its spaced k-mers where at least one strand
 * is valid, each with its reverse complement, and call a callback on each pair with the strands
 * that are valid, for a single mask, using caller-provided temporary storage.
 *
 * As for_each_spaced_kmer_fw_rc_packed_unchecked_bytewise_scalar(), with the validity of each
 * strand, see above: the forward spaced k-mer is valid if the positions that the mask keeps are
 * valid by the validity bits of `seq`, as for
 * for_each_spaced_kmer_packed_checked_bytewise_scalar(), and the rc spaced k-mer if the mirrored
 * positions are, see SpacedKmerRcValidity. The two can differ for a mask that is not its own
 * mirror image. The pairs where at least one strand is valid are emitted, and the callback
 * receives their StrandValidity as well. It may be called as
 * `callback(pos, mask_idx, fw_spaced_kmer, rc_spaced_kmer, strand_validity)`,
 * `callback(pos, fw_spaced_kmer, rc_spaced_kmer, strand_validity)`, or
 * `callback(fw_spaced_kmer, rc_spaced_kmer, strand_validity)`; see
 * SpacedKmerFwRcStrandValidityCallback. The spaced k-mer of a strand that is not valid is
 * unspecified.
 */
template <
    std::size_t ChunkSize = kDefaultPackedChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces,
    PackedSequenceWithValidityType Seq, typename Mask, typename BitExtract, typename Callback
>
    requires SpacedKmerMaskType<Mask> && (Mask::layout == Seq::layout)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_fw_rc_packed_checked_bytewise_scalar(
    Seq const& seq,
    Mask const& mask,
    BitExtract&& bit_ext,
    ComplementScratch<Seq::encoding, Seq::layout>& complement_scratch,
    Callback&& callback
) {
    // `callback` is called from every chunk, so it is passed on as an lvalue, never forwarded.
    detail::for_each_spaced_kmer_fw_rc_packed_bytewise_scalar<ChunkSize, MaxCompiledPieces, true>(
        seq, detail::check_spaced_kmer_span<Mask::max_span>(mask.span_k), mask, bit_ext,
        complement_scratch, callback
    );
}

/**
 * @brief Same as above, for a set of masks, as for the multi-mask overload of
 * for_each_spaced_kmer_fw_rc_packed_unchecked_bytewise_scalar(). The validity of each spaced k-mer
 * is that of the positions that its own mask keeps, and the callback must be callable as
 * callback(pos, mask_idx, fw_spaced_kmer, rc_spaced_kmer, strand_validity).
 */
template <
    std::size_t ChunkSize = kDefaultPackedChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces,
    PackedSequenceWithValidityType Seq, typename Mask, std::size_t N, typename BitExtract,
    typename Callback
>
    requires SpacedKmerMaskType<std::remove_const_t<Mask>> && (Mask::layout == Seq::layout)
        && (N != std::dynamic_extent)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_fw_rc_packed_checked_bytewise_scalar(
    Seq const& seq,
    std::span<Mask, N> masks,
    BitExtract&& bit_ext,
    ComplementScratch<Seq::encoding, Seq::layout>& complement_scratch,
    Callback&& callback
) {
    static_assert(N > 0, "Need at least one mask.");
    // `callback` is called from every chunk, so it is passed on as an lvalue, never forwarded.
    detail::for_each_spaced_kmer_fw_rc_packed_bytewise_scalar<ChunkSize, MaxCompiledPieces, false>(
        seq, detail::common_spaced_kmer_span<Mask::max_span>(masks), masks, bit_ext,
        complement_scratch, callback
    );
}

/**
 * @brief Same as the single-mask overload above, using a thread-local buffer, see the thread-local
 * overloads of for_each_spaced_kmer_fw_rc_packed_unchecked_bytewise_scalar().
 */
template <
    std::size_t ChunkSize = kDefaultPackedChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces,
    PackedSequenceWithValidityType Seq, typename Mask, typename BitExtract, typename Callback
>
    requires SpacedKmerMaskType<Mask> && (Mask::layout == Seq::layout)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_fw_rc_packed_checked_bytewise_scalar(
    Seq const& seq,
    Mask const& mask,
    BitExtract&& bit_ext,
    Callback&& callback
) {
    for_each_spaced_kmer_fw_rc_packed_checked_bytewise_scalar<ChunkSize, MaxCompiledPieces>(
        seq, mask, std::forward<BitExtract>(bit_ext),
        detail::complement_chunk_buffer<Seq::encoding, Seq::layout>(),
        std::forward<Callback>(callback)
    );
}

/**
 * @brief Same as the multi-mask overload above, using a thread-local buffer, see the thread-local
 * overloads of for_each_spaced_kmer_fw_rc_packed_unchecked_bytewise_scalar().
 */
template <
    std::size_t ChunkSize = kDefaultPackedChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces,
    PackedSequenceWithValidityType Seq, typename Mask, std::size_t N, typename BitExtract,
    typename Callback
>
    requires SpacedKmerMaskType<std::remove_const_t<Mask>> && (Mask::layout == Seq::layout)
        && (N != std::dynamic_extent)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_fw_rc_packed_checked_bytewise_scalar(
    Seq const& seq,
    std::span<Mask, N> masks,
    BitExtract&& bit_ext,
    Callback&& callback
) {
    for_each_spaced_kmer_fw_rc_packed_checked_bytewise_scalar<ChunkSize, MaxCompiledPieces>(
        seq, masks, std::forward<BitExtract>(bit_ext),
        detail::complement_chunk_buffer<Seq::encoding, Seq::layout>(),
        std::forward<Callback>(callback)
    );
}

// -------------------------------------------------------------------------------------------------
//     Canonical
// -------------------------------------------------------------------------------------------------

/**
 * @brief Iterate a PackedSequence, extract all canonical spaced k-mers from it, and call a callback
 * on each, for a single mask, using caller-provided temporary storage.
 *
 * As for_each_spaced_kmer_fw_rc_packed_unchecked_bytewise_scalar(), calling back with the
 * canonical spaced k-mer of each pair, the smaller of the forward spaced k-mer and the rc spaced
 * k-mer as unsigned 64-bit values, see spaced_kmer_canonical_callback() (core/kmer_callback.hpp),
 * instead of the pair. The rc spaced k-mer keeps the mirrored positions of the window, see
 * StrandValidity, so that the canonical spaced k-mers of a sequence and of its reverse complement
 * are the same, at mirrored positions, for any mask. A PackedSequenceWithValidity is taken as well,
 * ignoring its validity bits.
 *
 * The callback receives a `SpacedKmer<E, L>`, in the order of the forward spaced k-mers, as for
 * for_each_spaced_kmer_packed_unchecked_bytewise_scalar(): it may be called as
 * `callback(pos, mask_idx, spaced_kmer)`, `callback(pos, spaced_kmer)`, or `callback(spaced_kmer)`,
 * where `pos` is the start position of the span of the forward spaced k-mer in `seq`; see
 * SpacedKmerCallback. The other parameters are as for
 * for_each_spaced_kmer_fw_rc_packed_unchecked_bytewise_scalar().
 */
template <
    std::size_t ChunkSize = kDefaultPackedChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces,
    PackedSequenceType Seq, typename Mask, typename BitExtract, typename Callback
>
    requires SpacedKmerMaskType<Mask> && (Mask::layout == Seq::layout)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_canonical_packed_unchecked_bytewise_scalar(
    Seq const& seq,
    Mask const& mask,
    BitExtract&& bit_ext,
    ComplementScratch<Seq::encoding, Seq::layout>& complement_scratch,
    Callback&& callback
) {
    for_each_spaced_kmer_fw_rc_packed_unchecked_bytewise_scalar<ChunkSize, MaxCompiledPieces>(
        seq, mask, std::forward<BitExtract>(bit_ext), complement_scratch,
        detail::spaced_kmer_canonical_callback<Seq::encoding, Seq::layout, true>(callback)
    );
}

/**
 * @brief Same as above, for a set of masks, which all need to have the same span, as a std::span
 * of compile-time size, see the multi-mask overload of
 * for_each_spaced_kmer_packed_unchecked_bytewise_scalar(). The callback must be callable as
 * callback(pos, mask_idx, spaced_kmer).
 */
template <
    std::size_t ChunkSize = kDefaultPackedChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces,
    PackedSequenceType Seq, typename Mask, std::size_t N, typename BitExtract, typename Callback
>
    requires SpacedKmerMaskType<std::remove_const_t<Mask>> && (Mask::layout == Seq::layout)
        && (N != std::dynamic_extent)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_canonical_packed_unchecked_bytewise_scalar(
    Seq const& seq,
    std::span<Mask, N> masks,
    BitExtract&& bit_ext,
    ComplementScratch<Seq::encoding, Seq::layout>& complement_scratch,
    Callback&& callback
) {
    for_each_spaced_kmer_fw_rc_packed_unchecked_bytewise_scalar<ChunkSize, MaxCompiledPieces>(
        seq, masks, std::forward<BitExtract>(bit_ext), complement_scratch,
        detail::spaced_kmer_canonical_callback<Seq::encoding, Seq::layout, false>(callback)
    );
}

/**
 * @brief Same as the single-mask overload above, using a thread-local buffer, see the thread-local
 * overloads of for_each_spaced_kmer_fw_rc_packed_unchecked_bytewise_scalar().
 */
template <
    std::size_t ChunkSize = kDefaultPackedChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces,
    PackedSequenceType Seq, typename Mask, typename BitExtract, typename Callback
>
    requires SpacedKmerMaskType<Mask> && (Mask::layout == Seq::layout)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_canonical_packed_unchecked_bytewise_scalar(
    Seq const& seq,
    Mask const& mask,
    BitExtract&& bit_ext,
    Callback&& callback
) {
    for_each_spaced_kmer_canonical_packed_unchecked_bytewise_scalar<ChunkSize, MaxCompiledPieces>(
        seq, mask, std::forward<BitExtract>(bit_ext),
        detail::complement_chunk_buffer<Seq::encoding, Seq::layout>(),
        std::forward<Callback>(callback)
    );
}

/**
 * @brief Same as the multi-mask overload above, using a thread-local buffer, see the thread-local
 * overloads of for_each_spaced_kmer_fw_rc_packed_unchecked_bytewise_scalar().
 */
template <
    std::size_t ChunkSize = kDefaultPackedChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces,
    PackedSequenceType Seq, typename Mask, std::size_t N, typename BitExtract, typename Callback
>
    requires SpacedKmerMaskType<std::remove_const_t<Mask>> && (Mask::layout == Seq::layout)
        && (N != std::dynamic_extent)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_canonical_packed_unchecked_bytewise_scalar(
    Seq const& seq,
    std::span<Mask, N> masks,
    BitExtract&& bit_ext,
    Callback&& callback
) {
    for_each_spaced_kmer_canonical_packed_unchecked_bytewise_scalar<ChunkSize, MaxCompiledPieces>(
        seq, masks, std::forward<BitExtract>(bit_ext),
        detail::complement_chunk_buffer<Seq::encoding, Seq::layout>(),
        std::forward<Callback>(callback)
    );
}

/**
 * @brief Iterate a PackedSequenceWithValidity, extract its canonical spaced k-mers where the
 * strands are valid as `Validity` asks, and call a callback on each, for a single mask, using
 * caller-provided temporary storage.
 *
 * As for_each_spaced_kmer_canonical_packed_unchecked_bytewise_scalar(), with the validity of each
 * strand as for for_each_spaced_kmer_fw_rc_packed_checked_bytewise_scalar(): the forward spaced
 * k-mer is valid if the positions that the mask keeps are valid by the validity bits of `seq`, and
 * the rc spaced k-mer if the mirrored positions are. The two can differ for a mask that is not its
 * own mirror image. With CanonicalValidity::kBothStrands, the callback is called where both
 * strands are valid, with the smaller of the two; with CanonicalValidity::kEitherStrand, where at
 * least one is, with the smaller of the valid ones, see
 * spaced_kmer_canonical_strand_validity_callback() (core/kmer_callback.hpp). The callback forms
 * are those of the unchecked function.
 *
 * @tparam Validity  Which positions to call back for, where only one strand is valid, see
 *                   CanonicalValidity; to be given explicitly.
 */
template <
    CanonicalValidity Validity,
    std::size_t ChunkSize = kDefaultPackedChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces,
    PackedSequenceWithValidityType Seq, typename Mask, typename BitExtract, typename Callback
>
    requires SpacedKmerMaskType<Mask> && (Mask::layout == Seq::layout)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_canonical_packed_checked_bytewise_scalar(
    Seq const& seq,
    Mask const& mask,
    BitExtract&& bit_ext,
    ComplementScratch<Seq::encoding, Seq::layout>& complement_scratch,
    Callback&& callback
) {
    for_each_spaced_kmer_fw_rc_packed_checked_bytewise_scalar<ChunkSize, MaxCompiledPieces>(
        seq, mask, std::forward<BitExtract>(bit_ext), complement_scratch,
        detail::spaced_kmer_canonical_strand_validity_callback<
            Seq::encoding, Seq::layout, true, Validity
        >(callback)
    );
}

/**
 * @brief Same as above, for a set of masks, as for the multi-mask overload of
 * for_each_spaced_kmer_canonical_packed_unchecked_bytewise_scalar(). The validity of each spaced
 * k-mer is that of the positions that its own mask keeps, and the callback must be callable as
 * callback(pos, mask_idx, spaced_kmer).
 */
template <
    CanonicalValidity Validity,
    std::size_t ChunkSize = kDefaultPackedChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces,
    PackedSequenceWithValidityType Seq, typename Mask, std::size_t N, typename BitExtract,
    typename Callback
>
    requires SpacedKmerMaskType<std::remove_const_t<Mask>> && (Mask::layout == Seq::layout)
        && (N != std::dynamic_extent)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_canonical_packed_checked_bytewise_scalar(
    Seq const& seq,
    std::span<Mask, N> masks,
    BitExtract&& bit_ext,
    ComplementScratch<Seq::encoding, Seq::layout>& complement_scratch,
    Callback&& callback
) {
    for_each_spaced_kmer_fw_rc_packed_checked_bytewise_scalar<ChunkSize, MaxCompiledPieces>(
        seq, masks, std::forward<BitExtract>(bit_ext), complement_scratch,
        detail::spaced_kmer_canonical_strand_validity_callback<
            Seq::encoding, Seq::layout, false, Validity
        >(callback)
    );
}

/**
 * @brief Same as the single-mask overload above, using a thread-local buffer, see the thread-local
 * overloads of for_each_spaced_kmer_fw_rc_packed_unchecked_bytewise_scalar().
 */
template <
    CanonicalValidity Validity,
    std::size_t ChunkSize = kDefaultPackedChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces,
    PackedSequenceWithValidityType Seq, typename Mask, typename BitExtract, typename Callback
>
    requires SpacedKmerMaskType<Mask> && (Mask::layout == Seq::layout)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_canonical_packed_checked_bytewise_scalar(
    Seq const& seq,
    Mask const& mask,
    BitExtract&& bit_ext,
    Callback&& callback
) {
    for_each_spaced_kmer_canonical_packed_checked_bytewise_scalar<
        Validity, ChunkSize, MaxCompiledPieces
    >(
        seq, mask, std::forward<BitExtract>(bit_ext),
        detail::complement_chunk_buffer<Seq::encoding, Seq::layout>(),
        std::forward<Callback>(callback)
    );
}

/**
 * @brief Same as the multi-mask overload above, using a thread-local buffer, see the thread-local
 * overloads of for_each_spaced_kmer_fw_rc_packed_unchecked_bytewise_scalar().
 */
template <
    CanonicalValidity Validity,
    std::size_t ChunkSize = kDefaultPackedChunkSize,
    std::size_t MaxCompiledPieces = kDefaultMaxCompiledPieces,
    PackedSequenceWithValidityType Seq, typename Mask, std::size_t N, typename BitExtract,
    typename Callback
>
    requires SpacedKmerMaskType<std::remove_const_t<Mask>> && (Mask::layout == Seq::layout)
        && (N != std::dynamic_extent)
FISK_ALWAYS_INLINE_FOR_EACH
inline void for_each_spaced_kmer_canonical_packed_checked_bytewise_scalar(
    Seq const& seq,
    std::span<Mask, N> masks,
    BitExtract&& bit_ext,
    Callback&& callback
) {
    for_each_spaced_kmer_canonical_packed_checked_bytewise_scalar<
        Validity, ChunkSize, MaxCompiledPieces
    >(
        seq, masks, std::forward<BitExtract>(bit_ext),
        detail::complement_chunk_buffer<Seq::encoding, Seq::layout>(),
        std::forward<Callback>(callback)
    );
}

} // namespace fisk
