#pragma once

#include <algorithm>
#include <cctype>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "fisk/bit_extract/bit_extract.hpp"
#include "fisk/bit_extract/simd.hpp"
#include "fisk/core/kmer.hpp"
#include "fisk/core/cast.hpp"
#include "fisk/core/kmer_callback.hpp"
#include "fisk/core/types.hpp"
#include "fisk/sequence_pack/complement.hpp"
#include "fisk/sequence_pack/pack_sequence.hpp"
#include "fisk/sequence_pack/word_encoder.hpp"
#include "fisk/simd/scalar.hpp"
#include "fisk/spaced_kmer_extract/ascii_chunked_scalar.hpp"
#include "fisk/spaced_kmer_extract/ascii_chunked_simd.hpp"
#include "fisk/spaced_kmer_extract/mask.hpp"
#include "fisk/spaced_kmer_extract/packed_bytewise_scalar.hpp"
#include "fisk/spaced_kmer_extract/packed_bytewise_simd.hpp"
#include "fisk/util/random.hpp"
#include "complement_views.hpp"
#include "corpus.hpp"
#include "oracle.hpp"
#include "spaced_kmer_extract/ascii_chunked_simd_common.hpp"
#include "spaced_kmer_extract/common.hpp"
#include "spaced_kmer_extract/packed_fw_rc_common.hpp"
#include "testing.hpp"

// =================================================================================================
//     Spaced K-mers of Both Strands, Chunked: Shared Test Helpers
// =================================================================================================

// The functions for the spaced k-mers of both strands run the loops of both strands, see
// packed_fw_rc_common.hpp, chunk by chunk, see kmer_extract/ascii_chunked.hpp and
// packed_chunked.hpp: from ASCII input on each packed chunk with its complement buffer, and from
// packed input on the ranges of the sequence, which read its codes and validity bits in place.
// The chunks overlap by the span of the masks minus one. The checks take the functions under test
// as a callable `collect`, called as
// `collect.template operator()<E, L, ChunkSize>(seq, mask_strings)` with an ASCII sequence `seq`,
// which packs it for the functions that take packed input, runs the functions once for each of
// their callback forms and overloads, and returns the calls of each run, see FwRcChunkedCollect.
// The expected calls come from the oracle of packed_fw_rc_common.hpp, which works on the ASCII
// sequence, independent of the packing, the chunks, and the complement buffer. With `Canonical`,
// the collect, the run, and the checks against the oracle are those of the canonical functions,
// with `Validity` for checked input, see chunked_canonical_common.hpp.

// -------------------------------------------------------------------------------------------------
//     Oracle
// -------------------------------------------------------------------------------------------------

// The expected calls of the canonical functions, from the expected calls `fw_rc` of the functions
// of both strands: unchecked, and checked where both strands are valid, the smaller of the two
// values; checked, with kEitherStrand, also the windows where only one strand is valid, with the
// value of that strand, and with kBothStrands, without them.
template <bool Checked, fisk::CanonicalValidity Validity>
inline std::vector<SpacedEvent> oracle_spaced_canonical_events(
    std::vector<SpacedFwRcEvent> const& fw_rc
) {
    std::vector<SpacedEvent> out;
    for (auto const& e : fw_rc) {
        if (e.strands == kBothStrands) {
            out.push_back({e.pos, e.mask_idx, std::min(e.fw_value, e.rc_value)});
        } else if (Checked && Validity == fisk::CanonicalValidity::kEitherStrand) {
            bool const fw_valid = e.strands == fisk::StrandValidity::kFwStrandValid;
            out.push_back({e.pos, e.mask_idx, fw_valid ? e.fw_value : e.rc_value});
        }
    }
    return out;
}

template <fisk::Encoding E, fisk::Layout L, bool Checked, fisk::CanonicalValidity Validity>
inline std::vector<SpacedEvent> oracle_spaced_canonical_events(
    std::string const& seq, std::vector<std::string> const& mask_strings
) {
    return oracle_spaced_canonical_events<Checked, Validity>(
        oracle_spaced_fw_rc_events<E, L>(seq, mask_strings, Checked)
    );
}

// The expected calls of the functions of both strands, see oracle_spaced_fw_rc_events(), or with
// `Canonical`, of the canonical functions with `Validity`, see oracle_spaced_canonical_events().
template <
    fisk::Encoding E, fisk::Layout L, bool Checked, bool Canonical,
    fisk::CanonicalValidity Validity
>
inline auto oracle_spaced_chunked_events(
    std::string const& seq, std::vector<std::string> const& mask_strings
) {
    if constexpr (Canonical) {
        return oracle_spaced_canonical_events<E, L, Checked, Validity>(seq, mask_strings);
    } else {
        return oracle_spaced_fw_rc_events<E, L>(seq, mask_strings, Checked);
    }
}

// Checks the calls `got` of a function of both strands, see check_spaced_fw_rc_events(), or of a
// canonical function, see check_spaced_events(), against `expected`.
template <typename Event>
inline void check_spaced_chunked_events(
    std::vector<Event> const& got, std::vector<Event> const& expected
) {
    if constexpr (std::is_same_v<Event, SpacedEvent>) {
        check_spaced_events(got, expected);
    } else {
        check_spaced_fw_rc_events(got, expected);
    }
}

// -------------------------------------------------------------------------------------------------
//     Callbacks
// -------------------------------------------------------------------------------------------------

// The bits of a StrandValidity, whose accessors have to agree with them.
inline std::uint8_t fw_rc_strand_bits(fisk::StrandValidity sv)
{
    EXPECT_EQ(sv.fw_strand_valid(), (sv.bits & 1u) != 0);
    EXPECT_EQ(sv.rc_strand_valid(), (sv.bits & 2u) != 0);
    EXPECT_EQ(sv.both_strands_valid(), sv.bits == kBothStrands);
    EXPECT_TRUE(sv.bits != 0 && sv.bits <= kBothStrands);
    return sv.bits;
}

// The callbacks of single spaced k-mers of both strands, with `mask_idx`, with `pos` only, and with
// neither, for unchecked input, or with the StrandValidity for checked input, `Checked`. Named
// types rather than lambdas, for the reason given for ChunkedSpacedEventCollector
// (spaced_kmer_extract/common.hpp): the loops are then compiled once per callback form, not once
// per chunk size.
template <fisk::Encoding E, fisk::Layout L, bool Checked>
struct SpacedFwRcCollector
{
    using V = fisk::SpacedKmer<E, L>;
    std::vector<SpacedFwRcEvent>* events;

    void operator()(std::size_t pos, std::size_t mask_idx, V const& fw, V const& rc) const
        requires (!Checked)
    {
        events->push_back(
            {pos, mask_idx, fisk::kmer_value(fw), fisk::kmer_value(rc), kBothStrands}
        );
    }

    void operator()(
        std::size_t pos, std::size_t mask_idx, V const& fw, V const& rc, fisk::StrandValidity sv
    ) const requires Checked {
        events->push_back({
            pos, mask_idx, fisk::kmer_value(fw), fisk::kmer_value(rc), fw_rc_strand_bits(sv)
        });
    }
};

template <fisk::Encoding E, fisk::Layout L, bool Checked>
struct SpacedFwRcPosCollector
{
    using V = fisk::SpacedKmer<E, L>;
    std::vector<SpacedFwRcEvent>* events;

    void operator()(std::size_t pos, V const& fw, V const& rc) const requires (!Checked)
    {
        events->push_back({pos, 0, fisk::kmer_value(fw), fisk::kmer_value(rc), kBothStrands});
    }

    void operator()(std::size_t pos, V const& fw, V const& rc, fisk::StrandValidity sv) const
        requires Checked
    {
        events->push_back(
            {pos, 0, fisk::kmer_value(fw), fisk::kmer_value(rc), fw_rc_strand_bits(sv)}
        );
    }
};

template <fisk::Encoding E, fisk::Layout L, bool Checked>
struct SpacedFwRcValueCollector
{
    using V = fisk::SpacedKmer<E, L>;
    std::vector<SpacedFwRcEvent>* events;

    void operator()(V const& fw, V const& rc) const requires (!Checked)
    {
        events->push_back({0, 0, fisk::kmer_value(fw), fisk::kmer_value(rc), kBothStrands});
    }

    void operator()(V const& fw, V const& rc, fisk::StrandValidity sv) const requires Checked
    {
        events->push_back(
            {0, 0, fisk::kmer_value(fw), fisk::kmer_value(rc), fw_rc_strand_bits(sv)}
        );
    }
};

// The vector callback of the spaced k-mers of both strands of a single kernel, without `mask_idx`,
// which hands the pairs of its valid lanes on to SpacedFwRcPosCollector, with
// for_each_valid_lane_fw_rc(). A named type, as SpacedFwRcCollector.
template <typename Simd, fisk::Encoding E, fisk::Layout L, bool Checked>
struct SpacedFwRcLaneCollector
{
    using V = fisk::SpacedKmerVector<E, L, Simd>;
    using Lanes = fisk::SimdVectorValidLanes<Simd>;
    std::vector<SpacedFwRcEvent>* events;

    void operator()(std::size_t pos, V fw, V rc, std::size_t count) const requires (!Checked)
    {
        fisk::for_each_valid_lane_fw_rc(
            pos, fw, rc, count, SpacedFwRcPosCollector<E, L, Checked>{events}
        );
    }

    void operator()(std::size_t pos, V fw, V rc, Lanes fw_lanes, Lanes rc_lanes) const
        requires Checked
    {
        fisk::for_each_valid_lane_fw_rc(
            pos, fw, rc, fw_lanes, rc_lanes, SpacedFwRcPosCollector<E, L, Checked>{events}
        );
    }
};

// The vector callback of the canonical spaced k-mers of the arch `Simd`, with `mask_idx`, for
// unchecked or checked input, `Checked`, which appends the lanes to `run`, with the values in the
// `fw_value` of its calls, as SpacedFwRcVectorCollector does, which checks the shape of the vectors
// on the way. A named type, as SpacedFwRcCollector.
template <typename Simd, fisk::Encoding E, fisk::Layout L, bool Checked>
struct SpacedCanonicalVectorCollector
{
    using V = fisk::SpacedKmerVector<E, L, Simd>;
    using Lanes = fisk::SimdVectorValidLanes<Simd>;
    SpacedFwRcVectorRun* run;

    void operator()(std::size_t pos, std::size_t mask_idx, V kmers, std::size_t count) const
        requires (!Checked)
    {
        SpacedFwRcVectorCollector<Simd, E, L, Checked>{run}(pos, mask_idx, kmers, kmers, count);
    }

    void operator()(std::size_t pos, std::size_t mask_idx, V kmers, Lanes lanes) const
        requires Checked
    {
        SpacedFwRcVectorCollector<Simd, E, L, Checked>{run}(
            pos, mask_idx, kmers, kmers, lanes, lanes
        );
    }
};

// A callback that calls `callback` and then `nested()`, for check_spaced_fw_rc_chunked_nested().
template <typename Callback, typename Nested>
struct SpacedFwRcNestingCallback
{
    Callback callback;
    Nested const* nested;

    template <typename... Args>
        requires std::invocable<Callback const&, Args...>
    void operator()(Args&&... args) const
    {
        callback(std::forward<Args>(args)...);
        (*nested)();
    }
};

// -------------------------------------------------------------------------------------------------
//     Families
// -------------------------------------------------------------------------------------------------

// The functions under test, by family: from ASCII or packed input, scalar or SIMD. Each family
// gives the input of the functions for a sequence, `input<E, L, Checked>(seq)`, its masks or
// kernels of a std::vector of BitExtractMask, `convert(masks)`, and runs the function for unchecked
// or checked input, `Checked`, as `run<E, L, ChunkSize, Checked>(input, mask_or_masks, callback,
// buffers...)`, with the thread-local buffers without `buffers`, and with the given ones
// otherwise, see FwRcChunkedBuffers (complement_views.hpp); and the forward function, as
// `forward<E, L, ChunkSize, Checked>(input, mask_or_masks, callback)`. The scalar families take
// the bit extraction `BitExtract`, and the SIMD ones the kernel type `Kernel`.

template <typename BitExtract>
struct FwRcAsciiScalarFamily
{
    static constexpr bool kPacked = false;
    static constexpr bool kSimd = false;

    template <fisk::Encoding E, fisk::Layout L, bool Checked>
    static std::string const& input(std::string const& seq)
    {
        return seq;
    }

    template <typename Masks>
    static auto convert(Masks const& masks)
    {
        return masks;
    }

    template <
        fisk::Encoding E, fisk::Layout L, std::size_t ChunkSize, bool Checked,
        typename MaskOrMasks, typename Callback, typename... Buffers
    >
    static void run(
        std::string const& seq, MaskOrMasks const& masks, Callback const& callback,
        Buffers&... buffers
    ) {
        fisk::WordEncoderButterfly<E, L> const encoder;
        if constexpr (Checked) {
            fisk::for_each_spaced_kmer_fw_rc_ascii_checked_chunked_scalar<ChunkSize>(
                seq, masks, encoder, BitExtract{}, buffers..., callback
            );
        } else {
            fisk::for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_scalar<ChunkSize>(
                seq, masks, encoder, BitExtract{}, buffers..., callback
            );
        }
    }

    template <
        fisk::Encoding E, fisk::Layout L, std::size_t ChunkSize, bool Checked,
        typename MaskOrMasks, typename Callback
    >
    static void forward(std::string const& seq, MaskOrMasks const& masks, Callback const& callback)
    {
        fisk::WordEncoderButterfly<E, L> const encoder;
        if constexpr (Checked) {
            fisk::for_each_spaced_kmer_ascii_checked_chunked_scalar<ChunkSize>(
                seq, masks, encoder, BitExtract{}, callback
            );
        } else {
            fisk::for_each_spaced_kmer_ascii_unchecked_chunked_scalar<ChunkSize>(
                seq, masks, encoder, BitExtract{}, callback
            );
        }
    }
};

template <typename BitExtract>
struct FwRcPackedScalarFamily
{
    static constexpr bool kPacked = true;
    static constexpr bool kSimd = false;

    template <fisk::Encoding E, fisk::Layout L, bool Checked>
    static auto input(std::string const& seq)
    {
        return pack_for_fw_rc<E, L, Checked>(seq);
    }

    template <typename Masks>
    static auto convert(Masks const& masks)
    {
        return masks;
    }

    template <
        fisk::Encoding E, fisk::Layout L, std::size_t ChunkSize, bool Checked, typename Seq,
        typename MaskOrMasks, typename Callback, typename... Buffers
    >
    static void run(
        Seq const& packed, MaskOrMasks const& masks, Callback const& callback, Buffers&... buffers
    ) {
        if constexpr (Checked) {
            fisk::for_each_spaced_kmer_fw_rc_packed_checked_bytewise_scalar<ChunkSize>(
                packed, masks, BitExtract{}, buffers..., callback
            );
        } else {
            fisk::for_each_spaced_kmer_fw_rc_packed_unchecked_bytewise_scalar<ChunkSize>(
                packed, masks, BitExtract{}, buffers..., callback
            );
        }
    }

    template <
        fisk::Encoding E, fisk::Layout L, std::size_t ChunkSize, bool Checked, typename Seq,
        typename MaskOrMasks, typename Callback
    >
    static void forward(Seq const& packed, MaskOrMasks const& masks, Callback const& callback)
    {
        if constexpr (Checked) {
            fisk::for_each_spaced_kmer_packed_checked_bytewise_scalar(
                packed, masks, BitExtract{}, callback
            );
        } else {
            fisk::for_each_spaced_kmer_packed_unchecked_bytewise_scalar(
                packed, masks, BitExtract{}, callback
            );
        }
    }
};

template <typename Kernel>
struct FwRcAsciiSimdFamily
{
    using Simd = typename Kernel::simd_arch;
    static constexpr bool kPacked = false;
    static constexpr bool kSimd = true;

    template <fisk::Encoding E, fisk::Layout L, bool Checked>
    static std::string const& input(std::string const& seq)
    {
        return seq;
    }

    template <typename Masks>
    static auto convert(Masks const& masks)
    {
        return fisk::make_spaced_kmer_kernels<Kernel>(masks);
    }

    template <
        fisk::Encoding E, fisk::Layout L, std::size_t ChunkSize, bool Checked,
        typename MaskOrMasks, typename Callback, typename... Buffers
    >
    static void run(
        std::string const& seq, MaskOrMasks const& kernels, Callback const& callback,
        Buffers&... buffers
    ) {
        fisk::WordEncoderButterfly<E, L> const encoder;
        if constexpr (Checked) {
            fisk::for_each_spaced_kmer_fw_rc_ascii_checked_chunked_simd<ChunkSize>(
                seq, kernels, encoder, buffers..., callback
            );
        } else {
            fisk::for_each_spaced_kmer_fw_rc_ascii_unchecked_chunked_simd<ChunkSize>(
                seq, kernels, encoder, buffers..., callback
            );
        }
    }

    template <
        fisk::Encoding E, fisk::Layout L, std::size_t ChunkSize, bool Checked,
        typename MaskOrMasks, typename Callback
    >
    static void forward(
        std::string const& seq, MaskOrMasks const& kernels, Callback const& callback
    ) {
        fisk::WordEncoderButterfly<E, L> const encoder;
        if constexpr (Checked) {
            fisk::for_each_spaced_kmer_ascii_checked_chunked_simd<ChunkSize>(
                seq, kernels, encoder, SpacedLaneCallback<Callback>{callback}
            );
        } else {
            fisk::for_each_spaced_kmer_ascii_unchecked_chunked_simd<ChunkSize>(
                seq, kernels, encoder, SpacedLaneCallback<Callback>{callback}
            );
        }
    }
};

template <typename Kernel>
struct FwRcPackedSimdFamily
{
    using Simd = typename Kernel::simd_arch;
    static constexpr bool kPacked = true;
    static constexpr bool kSimd = true;

    template <fisk::Encoding E, fisk::Layout L, bool Checked>
    static auto input(std::string const& seq)
    {
        return pack_for_fw_rc<E, L, Checked>(seq);
    }

    template <typename Masks>
    static auto convert(Masks const& masks)
    {
        return fisk::make_spaced_kmer_kernels<Kernel>(masks);
    }

    template <
        fisk::Encoding E, fisk::Layout L, std::size_t ChunkSize, bool Checked, typename Seq,
        typename MaskOrMasks, typename Callback, typename... Buffers
    >
    static void run(
        Seq const& packed, MaskOrMasks const& kernels, Callback const& callback,
        Buffers&... buffers
    ) {
        if constexpr (Checked) {
            fisk::for_each_spaced_kmer_fw_rc_packed_checked_bytewise_simd<ChunkSize>(
                packed, kernels, buffers..., callback
            );
        } else {
            fisk::for_each_spaced_kmer_fw_rc_packed_unchecked_bytewise_simd<ChunkSize>(
                packed, kernels, buffers..., callback
            );
        }
    }

    template <
        fisk::Encoding E, fisk::Layout L, std::size_t ChunkSize, bool Checked, typename Seq,
        typename MaskOrMasks, typename Callback
    >
    static void forward(Seq const& packed, MaskOrMasks const& kernels, Callback const& callback)
    {
        if constexpr (Checked) {
            fisk::for_each_spaced_kmer_packed_checked_bytewise_simd(
                packed, kernels, SpacedLaneCallback<Callback>{callback}
            );
        } else {
            fisk::for_each_spaced_kmer_packed_unchecked_bytewise_simd(
                packed, kernels, SpacedLaneCallback<Callback>{callback}
            );
        }
    }
};

// -------------------------------------------------------------------------------------------------
//     Collect
// -------------------------------------------------------------------------------------------------

// Calls `f(mask_span)` with `masks` as a std::span of fixed size of 1 to 3 masks, the sizes of the
// sets of masks of the checks: fewer sizes than dispatch_static_span<kMaxTestMasks>(), as each
// compiles all loops once more.
template <typename Masks, typename F>
inline void with_fw_rc_mask_span(Masks const& masks, F&& f)
{
    using Mask = typename Masks::value_type;
    if (masks.size() == 1) {
        f(std::span<Mask const, 1>(masks.data(), 1));
    } else if (masks.size() == 2) {
        f(std::span<Mask const, 2>(masks.data(), 2));
    } else if (masks.size() == 3) {
        f(std::span<Mask const, 3>(masks.data(), 3));
    } else {
        EXPECT_TRUE(false);
    }
}

// The calls of one run of the function of `Family` on `input` with `mask_or_masks`, or with
// `Canonical`, of its canonical function with `Validity`, through the callback form `Form`: for
// the scalar families, 0 with `mask_idx`, 1 with `pos` only, 2 with neither; for the SIMD
// families, 0 the vectors with `mask_idx`, see SpacedFwRcVectorCollector and
// SpacedCanonicalVectorCollector, and 1 their lanes without it, see SpacedFwRcLaneCollector and
// SpacedLaneShorthandCallback; sorted by position and mask. As SpacedFwRcEvent, or with
// `Canonical`, as SpacedEvent.
template <
    typename Family, fisk::Encoding E, fisk::Layout L, std::size_t ChunkSize, bool Checked,
    int Form, bool Canonical = false,
    fisk::CanonicalValidity Validity = fisk::CanonicalValidity::kBothStrands, typename Input,
    typename MaskOrMasks, typename... Buffers
>
inline auto collect_fw_rc_chunked_run(
    Input const& input, MaskOrMasks const& mask_or_masks, std::size_t mask_count,
    std::size_t positions, Buffers&... buffers
) {
    std::vector<std::conditional_t<Canonical, SpacedEvent, SpacedFwRcEvent>> events;
    auto const run = [&](auto const& callback) {
        if constexpr (Canonical) {
            Family::template canonical<E, L, ChunkSize, Checked, Validity>(
                input, mask_or_masks, callback, buffers...
            );
        } else {
            Family::template run<E, L, ChunkSize, Checked>(
                input, mask_or_masks, callback, buffers...
            );
        }
    };
    if constexpr (!Family::kSimd && Canonical) {
        if constexpr (Form == 0) {
            run(ChunkedSpacedEventCollector<E, L>{&events});
        } else if constexpr (Form == 1) {
            run(ChunkedSpacedPosCollector<E, L>{&events});
        } else {
            run(ChunkedSpacedValueCollector<E, L>{&events});
        }
    } else if constexpr (!Family::kSimd) {
        if constexpr (Form == 0) {
            run(SpacedFwRcCollector<E, L, Checked>{&events});
        } else if constexpr (Form == 1) {
            run(SpacedFwRcPosCollector<E, L, Checked>{&events});
        } else {
            run(SpacedFwRcValueCollector<E, L, Checked>{&events});
        }
    } else {
        using Simd = typename Family::Simd;
        if constexpr (Form == 0) {
            SpacedFwRcVectorRun vectors;
            vectors.next_pos.assign(mask_count, 0);
            vectors.positions = positions;
            vectors.check_shape = ChunkSize % 32 == 0;
            if constexpr (Canonical) {
                run(SpacedCanonicalVectorCollector<Simd, E, L, Checked>{&vectors});
                for (auto const& e : vectors.events) {
                    events.push_back({e.pos, e.mask_idx, e.fw_value});
                }
            } else {
                run(SpacedFwRcVectorCollector<Simd, E, L, Checked>{&vectors});
                events = std::move(vectors.events);
            }
            SpacedFwRcVectorCollector<Simd, E, L, Checked>{&vectors}.check_end();
        } else if constexpr (Canonical) {
            ChunkedSpacedPosCollector<E, L> const single{&events};
            run(SpacedLaneShorthandCallback<ChunkedSpacedPosCollector<E, L>>{single});
        } else {
            run(SpacedFwRcLaneCollector<Simd, E, L, Checked>{&events});
        }
        sort_spaced_events_by_position(events);
    }
    return events;
}

// The functions of `Family` for unchecked or checked input, `Checked`, with masks of `MaxSpan`, or
// with `Canonical`, its canonical functions with `Validity` for checked input, which the functions
// for unchecked input do not take, as a `collect`, see above. The runs, each against the oracle:
// with the thread-local buffers, through the overload for a std::span of masks, with `mask_idx`;
// the same with buffers of its own, filled with other sequences before, which have to hold the
// last chunk after, see FwRcChunkedBuffers; for a single mask, with `AllForms`, also through the
// overload for a single mask, in all callback forms, see collect_fw_rc_chunked_run(), where the
// form without positions takes them from the first run, so that it checks the values and their
// order, and with `Canonical`, with `mask_idx` also with the buffers; and with `AllForms`, the
// functions for unchecked packed input also on the sequence packed with its validity, which they
// ignore.
template <
    typename Family, bool Checked, std::size_t MaxSpan, bool AllForms = true,
    bool Canonical = false, fisk::CanonicalValidity Validity = fisk::CanonicalValidity::kBothStrands
>
struct FwRcChunkedCollect
{
    using Event = std::conditional_t<Canonical, SpacedEvent, SpacedFwRcEvent>;

    template <fisk::Encoding E, fisk::Layout L, std::size_t ChunkSize>
    std::vector<std::vector<Event>> operator()(
        std::string const& seq, std::vector<std::string> const& mask_strings
    ) const {
        auto const& input = Family::template input<E, L, Checked>(seq);
        auto const masks = Family::convert(fisk::make_spaced_kmer_masks<L, MaxSpan>(mask_strings));
        std::size_t const span_k = mask_strings.front().size();
        std::size_t const n = mask_strings.size();
        std::size_t const positions = seq.size() < span_k ? 0 : seq.size() - span_k + 1;
        fisk::Splitmix64 rng(1 + seq.size() + 1000 * span_k);
        FwRcChunkedBuffers<E, L, Checked, Family::kPacked> buffers;
        buffers.fill(rng);

        std::vector<std::vector<Event>> runs;
        with_fw_rc_mask_span(masks, [&](auto mask_span) {
            runs.push_back(collect_fw_rc_chunked_run<
                Family, E, L, ChunkSize, Checked, 0, Canonical, Validity
            >(input, mask_span, n, positions));
            buffers.apply([&](auto&... b) {
                runs.push_back(collect_fw_rc_chunked_run<
                    Family, E, L, ChunkSize, Checked, 0, Canonical, Validity
                >(input, mask_span, n, positions, b...));
            });
            buffers.template check<ChunkSize>(seq, span_k);
            if constexpr (AllForms && Family::kPacked && !Checked) {
                auto const with_validity = pack_for_fw_rc<E, L, true>(seq);
                runs.push_back(collect_fw_rc_chunked_run<
                    Family, E, L, ChunkSize, false, 0, Canonical, Validity
                >(with_validity, mask_span, n, positions));
            }
        });
        if constexpr (AllForms) {
            if (n == 1) {
                auto const& mask = masks.front();
                runs.push_back(collect_fw_rc_chunked_run<
                    Family, E, L, ChunkSize, Checked, 0, Canonical, Validity
                >(input, mask, 1, positions));
                if constexpr (Canonical) {
                    buffers.apply([&](auto&... b) {
                        runs.push_back(collect_fw_rc_chunked_run<
                            Family, E, L, ChunkSize, Checked, 0, Canonical, Validity
                        >(input, mask, 1, positions, b...));
                    });
                }
                runs.push_back(collect_fw_rc_chunked_run<
                    Family, E, L, ChunkSize, Checked, 1, Canonical, Validity
                >(input, mask, 1, positions));
                if constexpr (!Family::kSimd) {
                    auto values = collect_fw_rc_chunked_run<
                        Family, E, L, ChunkSize, Checked, 2, Canonical, Validity
                    >(input, mask, 1, positions);
                    for (std::size_t i = 0; i < std::min(values.size(), runs[0].size()); ++i) {
                        values[i].pos = runs[0][i].pos;
                    }
                    runs.push_back(std::move(values));
                }
            }
        }
        return runs;
    }
};

// The forward function of `Family` for unchecked or checked input, `Checked`, with masks of
// `MaxSpan`, called as a `collect`, which returns the forward spaced k-mers, sorted by position
// and mask, for check_spaced_fw_rc_chunked_forward_unchanged().
template <typename Family, bool Checked, std::size_t MaxSpan>
struct FwRcChunkedForward
{
    template <fisk::Encoding E, fisk::Layout L, std::size_t ChunkSize>
    std::vector<SpacedEvent> operator()(
        std::string const& seq, std::vector<std::string> const& mask_strings
    ) const {
        auto const& input = Family::template input<E, L, Checked>(seq);
        auto const masks = Family::convert(fisk::make_spaced_kmer_masks<L, MaxSpan>(mask_strings));
        std::vector<SpacedEvent> events;
        with_fw_rc_mask_span(masks, [&](auto mask_span) {
            Family::template forward<E, L, ChunkSize, Checked>(
                input, mask_span, ChunkedSpacedEventCollector<E, L>{&events}
            );
        });
        sort_spaced_events_by_position(events);
        return events;
    }
};

// -------------------------------------------------------------------------------------------------
//     Chunk Sizes, Masks, and Sequences
// -------------------------------------------------------------------------------------------------

// The sets of masks of spans up to 32 of the checks against the oracle: each mask of
// fw_rc_asymmetric_masks() alone, some of fw_rc_symmetric_masks(), and for the spans of the loops
// of one piece, around 29 to 32 (the full-width loops), a random mask alone and a set of three, as
// chunked_mask_sets() for the forward spaced k-mers. Fewer than fw_rc_mask_sets(), as each set runs
// with every chunk size.
inline std::vector<std::vector<std::string>> const& fw_rc_chunked_mask_sets()
{
    static std::vector<std::vector<std::string>> const sets = [] {
        std::vector<std::vector<std::string>> out;
        for (auto const& mask : fw_rc_asymmetric_masks()) {
            out.push_back({mask});
        }
        auto const& symmetric = fw_rc_symmetric_masks();
        for (std::size_t i = 0; i < symmetric.size(); i += 3) {
            out.push_back({symmetric[i]});
        }
        fisk::Splitmix64 rng(14205);
        for (std::size_t const span_k : {1u, 2u, 5u, 7u, 15u, 28u, 29u, 30u, 31u, 32u}) {
            out.push_back({random_fw_rc_mask(rng, span_k)});
            out.push_back({
                random_fw_rc_mask(rng, span_k), random_fw_rc_mask(rng, span_k),
                random_fw_rc_mask(rng, span_k)
            });
        }
        return out;
    }();
    return sets;
}

// The sets of masks of spans above 32 of the checks against the oracle: those of
// fw_rc_wide_mask_sets() of some of its spans, around the ends of the pieces of 28 positions and
// up to five pieces.
inline std::vector<std::vector<std::string>> const& fw_rc_chunked_wide_mask_sets()
{
    static std::vector<std::vector<std::string>> const sets = [] {
        std::vector<std::vector<std::string>> out;
        for (auto const& mask_strings : fw_rc_wide_mask_sets()) {
            switch (mask_strings.front().size()) {
                case 33: case 57: case 59: case 60: case 61: case 86: case 113: case 128:
                    out.push_back(mask_strings);
                    break;
                default:
                    break;
            }
        }
        return out;
    }();
    return sets;
}

// The chunk sizes of the checks: for packed input, the multiples of 32 of one, two, and three
// blocks of the loops, and the default; for ASCII input also chunks of fewer nucleotides than the
// span, and of sizes that are not a multiple of 32. The sequences of the checks span several chunks
// of all but the default sizes, see check_spaced_fw_rc_chunked_default() for that.
using SpacedFwRcPackedChunkSizes = std::index_sequence<32, 64, 96, fisk::kDefaultPackedChunkSize>;
using SpacedFwRcAsciiChunkSizes = std::index_sequence<
    1, 7, 32, 33, 96, fisk::kDefaultAsciiChunkSize
>;

// Calls `f(std::integral_constant<std::size_t, ChunkSize>{})` for each chunk size of `Sizes`,
// see for_each_chunk_size() (kmer_extract/common.hpp).
template <std::size_t... Sizes, typename F>
inline void for_each_spaced_fw_rc_chunk_size(std::index_sequence<Sizes...>, F&& f)
{
    (f(std::integral_constant<std::size_t, Sizes>{}), ...);
}

// The sequences of the unchecked checks of ASCII input: those of the loops, see
// fw_rc_unchecked_spaced_sequences(), every fifth one also in lower case, as the encoders read
// both.
inline std::vector<std::string> fw_rc_ascii_unchecked_spaced_sequences(bool wide)
{
    std::vector<std::string> out = fw_rc_unchecked_spaced_sequences(wide);
    std::size_t const n = out.size();
    for (std::size_t i = 0; i < n; i += 5) {
        std::string lower = out[i];
        for (char& c : lower) {
            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        }
        out.push_back(std::move(lower));
    }
    return out;
}

// The sequences of the checks around the ends of the chunks for masks of span `span_k`: sequences
// of the lengths `32 * m + r`, for `m` in [1, 4] and `r` around 0, the span, and 32, whose last
// windows end at the end of a chunk or just after it; for checked input, with runs of N across the
// multiples of 32, as for fw_rc_n_stress_sequences().
inline std::vector<std::string> fw_rc_chunk_edge_spaced_sequences(std::size_t span_k, bool checked)
{
    fisk::Splitmix64 rng(14201 + span_k);
    std::vector<std::string> out;
    for (std::size_t m = 1; m <= 4; ++m) {
        for (std::size_t const r : {
            std::size_t{0}, std::size_t{1}, span_k - 1, span_k, span_k + 1, std::size_t{31}
        }) {
            out.push_back(random_sequence(rng, 32 * m + r));
        }
    }
    if (checked) {
        for (std::size_t const at : {std::size_t{29}, std::size_t{62}, std::size_t{94}}) {
            for (std::size_t const run : {std::size_t{1}, std::size_t{3}, span_k}) {
                std::string seq = random_sequence(rng, 3 * 96 + span_k);
                seq.replace(at, run, run, 'N');
                out.push_back(std::move(seq));
            }
        }
    }
    return out;
}

// -------------------------------------------------------------------------------------------------
//     Checks
// -------------------------------------------------------------------------------------------------

// Checks `collect` with each set of masks of `mask_sets` on each sequence of `seqs` against the
// oracle, unchecked or checked, or with `Canonical`, that of the canonical functions with
// `Validity`, see oracle_spaced_chunked_events(), for each chunk size of `ChunkSizes`. Stops at
// the first failure.
template <
    fisk::Encoding E, fisk::Layout L, bool Checked, typename ChunkSizes, bool Canonical = false,
    fisk::CanonicalValidity Validity = fisk::CanonicalValidity::kBothStrands, typename Collect
>
inline void check_spaced_fw_rc_chunked_oracle(
    Collect const& collect, std::vector<std::vector<std::string>> const& mask_sets,
    std::vector<std::string> const& seqs
) {
    for (auto const& mask_strings : mask_sets) {
        for (auto const& seq : seqs) {
            auto const expected = oracle_spaced_chunked_events<E, L, Checked, Canonical, Validity>(
                seq, mask_strings
            );
            for_each_spaced_fw_rc_chunk_size(ChunkSizes{}, [&](auto chunk_size) {
                constexpr std::size_t ChunkSize = decltype(chunk_size)::value;
                if (fisk_testing::detail::current_test_failed()) {
                    return;
                }
                for (auto const& run : collect.template operator()<E, L, ChunkSize>(
                    seq, mask_strings
                )) {
                    check_spaced_chunked_events(run, expected);
                }
            });
        }
    }
}

// Checks `collect` around the ends of the chunks against the oracle, for each mask of `masks`:
// alone, with its mirror image, so that the rc strand of one is the forward strand of the other,
// and with those two and a random third mask, on the sequences of
// fw_rc_chunk_edge_spaced_sequences(), and checked also alone on those of
// fw_rc_n_stress_sequences(), with one invalid character at each position. Checked, for the masks
// that are not their own mirror image, some windows across the multiples of 32, the ends of the
// chunks of all but the default chunk sizes of packed input, have to be valid on the forward strand
// only, and some on the rc strand only, and for the masks that skip a position and its mirrored
// one, some have to be valid on both strands with an invalid character in the window.
template <
    fisk::Encoding E, fisk::Layout L, bool Checked, typename ChunkSizes, typename Collect
>
inline void check_spaced_fw_rc_chunked_edges(
    Collect const& collect, std::vector<std::string> const& masks
) {
    fisk::Splitmix64 rng(14202);
    for (auto const& mask : masks) {
        std::string const mirror(mask.rbegin(), mask.rend());
        std::size_t const span_k = mask.size();
        std::vector<std::vector<std::string>> const mask_sets = {
            {mask}, {mask, mirror}, {mask, mirror, random_fw_rc_mask(rng, span_k, 8)}
        };
        auto const edge_seqs = fw_rc_chunk_edge_spaced_sequences(span_k, Checked);
        std::vector<std::string> const n_stress_seqs
            = Checked ? fw_rc_n_stress_sequences(span_k) : std::vector<std::string>{};
        std::vector<std::string> seqs = edge_seqs;
        seqs.insert(seqs.end(), n_stress_seqs.begin(), n_stress_seqs.end());
        std::size_t fw_only = 0;
        std::size_t rc_only = 0;
        std::size_t skipped_invalid = 0;
        std::vector<std::string> const single = {mask};
        for (auto const& seq : seqs) {
            auto const expected = oracle_spaced_fw_rc_events<E, L>(seq, single, Checked);
            for (auto const& e : expected) {
                if (e.pos / 32 == (e.pos + span_k - 1) / 32) {
                    continue;
                }
                fw_only += e.strands == fisk::StrandValidity::kFwStrandValid;
                rc_only += e.strands == fisk::StrandValidity::kRcStrandValid;
                bool const any_invalid = std::any_of(
                    seq.begin() + static_cast<std::ptrdiff_t>(e.pos),
                    seq.begin() + static_cast<std::ptrdiff_t>(e.pos + span_k),
                    [](char c) { return oracle_code<E>(c) >= fisk::kInvalidNucleotide; }
                );
                skipped_invalid += e.strands == kBothStrands && any_invalid;
            }
        }
        check_spaced_fw_rc_chunked_oracle<E, L, Checked, ChunkSizes>(collect, mask_sets, edge_seqs);
        check_spaced_fw_rc_chunked_oracle<E, L, Checked, ChunkSizes>(
            collect, {mask_sets.front()}, n_stress_seqs
        );
        if (Checked && mask != mirror) {
            EXPECT_TRUE(fw_only > 0);
            EXPECT_TRUE(rc_only > 0);
        }
        bool skips_both = false;
        for (std::size_t i = 0; i < span_k; ++i) {
            skips_both = skips_both || (mask[i] == '0' && mirror[i] == '0');
        }
        if (Checked && skips_both) {
            EXPECT_TRUE(skipped_invalid > 0);
        }
    }
}

// Checks the symmetry of the strands through `collect`, as check_spaced_fw_rc_symmetry()
// (packed_fw_rc_common.hpp) does for the loops, for each chunk size of `ChunkSizes`: the reverse
// complement of a sequence has its calls at the mirrored positions, with the values of the two
// strands and their validity swapped.
template <
    fisk::Encoding E, fisk::Layout L, bool Checked, typename ChunkSizes, typename Collect
>
inline void check_spaced_fw_rc_chunked_symmetry(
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
                check_spaced_fw_rc_events(
                    b.front(), mirror_spaced_fw_rc_events(a.front(), seq.size(), span_k)
                );
            });
        }
    }
}

// Checks the rc spaced k-mers through `collect` with fisk::reverse_complement(): for each mask of
// `masks` together with its mirror image, as a set of two masks, the rc spaced k-mer of each at a
// position is the reverse complement of the forward spaced k-mer of the other there, as the rc
// strand of a window keeps the mirrored positions, and so are their validities. Hence both masks
// are called at the same positions. For each chunk size of `ChunkSizes`.
template <
    fisk::Encoding E, fisk::Layout L, bool Checked, typename ChunkSizes, typename Collect
>
inline void check_spaced_fw_rc_chunked_mirror(
    Collect const& collect, std::vector<std::string> const& masks,
    std::vector<std::string> const& seqs
) {
    for (auto const& mask : masks) {
        std::string const mirror(mask.rbegin(), mask.rend());
        auto const weight = static_cast<std::size_t>(std::count(mask.begin(), mask.end(), '1'));
        if (weight > 32) {
            continue;
        }
        auto const rc_of = [&](std::uint64_t value) {
            return fisk::kmer_value(
                fisk::reverse_complement(fisk::kmer_cast<E, L>(value, weight), weight)
            );
        };
        for (auto const& seq : seqs) {
            for_each_spaced_fw_rc_chunk_size(ChunkSizes{}, [&](auto chunk_size) {
                constexpr std::size_t ChunkSize = decltype(chunk_size)::value;
                if (fisk_testing::detail::current_test_failed()) {
                    return;
                }
                auto const run = collect.template operator()<E, L, ChunkSize>(
                    seq, {mask, mirror}
                ).front();
                EXPECT_EQ(run.size() % 2, std::size_t{0});
                for (std::size_t i = 0; i + 1 < run.size(); i += 2) {
                    auto const& a = run[i];
                    auto const& b = run[i + 1];
                    bool const ok = a.pos == b.pos && a.mask_idx == 0 && b.mask_idx == 1
                        && a.strands == (((b.strands & 1u) << 1) | ((b.strands >> 1) & 1u))
                        && (!(a.strands & 2u) || a.rc_value == rc_of(b.fw_value))
                        && (!(a.strands & 1u) || b.rc_value == rc_of(a.fw_value));
                    if (!ok) {
                        EXPECT_TRUE(ok);
                        EXPECT_EQ(a.pos, b.pos);
                        return;
                    }
                }
            });
        }
    }
}

// Checks that the forward spaced k-mers of `collect` are those of the forward function `forward`,
// see FwRcChunkedForward, for each chunk size of `ChunkSizes`.
template <
    fisk::Encoding E, fisk::Layout L, typename ChunkSizes, typename Collect, typename Forward
>
inline void check_spaced_fw_rc_chunked_forward_unchanged(
    Collect const& collect, Forward const& forward,
    std::vector<std::vector<std::string>> const& mask_sets, std::vector<std::string> const& seqs
) {
    for (auto const& mask_strings : mask_sets) {
        for (auto const& seq : seqs) {
            for_each_spaced_fw_rc_chunk_size(ChunkSizes{}, [&](auto chunk_size) {
                constexpr std::size_t ChunkSize = decltype(chunk_size)::value;
                if (fisk_testing::detail::current_test_failed()) {
                    return;
                }
                check_spaced_events(
                    forward_spaced_events(
                        collect.template operator()<E, L, ChunkSize>(seq, mask_strings).front()
                    ),
                    forward.template operator()<E, L, ChunkSize>(seq, mask_strings)
                );
            });
        }
    }
}

// Checks `collect` with the default chunk size `ChunkSize` on a sequence longer than one chunk
// against the oracle, or with `Canonical`, that of the canonical functions with `Validity`, with
// each set of masks of `mask_sets`: checked, with invalid characters around the end of the first
// chunk, at positions that each window across it keeps and skips.
template <
    fisk::Encoding E, fisk::Layout L, bool Checked, std::size_t ChunkSize, bool Canonical = false,
    fisk::CanonicalValidity Validity = fisk::CanonicalValidity::kBothStrands, typename Collect
>
inline void check_spaced_fw_rc_chunked_default(
    Collect const& collect, std::vector<std::vector<std::string>> const& mask_sets
) {
    fisk::Splitmix64 rng(Canonical ? 14233 : 14203);
    std::string seq = random_sequence(rng, ChunkSize + 200);
    if constexpr (Checked) {
        inject_invalid(seq, rng, 0.001, kHandPickedInvalid);
        for (std::size_t const at : {
            ChunkSize - 40, ChunkSize - 3, ChunkSize - 1, ChunkSize, ChunkSize + 2, ChunkSize + 50
        }) {
            seq[at] = 'N';
        }
    }
    for (auto const& mask_strings : mask_sets) {
        if (fisk_testing::detail::current_test_failed()) {
            return;
        }
        auto const expected = oracle_spaced_chunked_events<E, L, Checked, Canonical, Validity>(
            seq, mask_strings
        );
        for (auto const& run : collect.template operator()<E, L, ChunkSize>(seq, mask_strings)) {
            check_spaced_chunked_events(run, expected);
        }
    }
}

// Checks a nested call of the functions of `Family` for unchecked or checked input, `Checked`,
// or with `Canonical`, of its canonical functions with `Validity`, with masks of `MaxSpan`, with a
// chunk size of 32: a run with the thread-local buffers on one sequence has a callback that runs
// the function with buffers of its own on another sequence at each call, as the overloads that
// take them allow. Both runs have to give the calls of the oracle: a nested run that wrote into
// the thread-local buffers would change those of the outer run, as it reads them. Checked, the
// sequences have invalid characters.
template <
    typename Family, bool Checked, std::size_t MaxSpan, fisk::Encoding E, fisk::Layout L,
    bool Canonical = false, fisk::CanonicalValidity Validity = fisk::CanonicalValidity::kBothStrands
>
inline void check_spaced_fw_rc_chunked_nested(std::vector<std::string> const& mask_strings)
{
    fisk::Splitmix64 rng(Canonical ? 14234 : 14204);
    std::string outer_seq = random_sequence(rng, 150);
    std::string inner_seq = random_sequence(rng, 100);
    if constexpr (Checked) {
        inject_invalid(outer_seq, rng, 0.05, kHandPickedInvalid);
        inject_invalid(inner_seq, rng, 0.05, kHandPickedInvalid);
    }
    auto const& outer = Family::template input<E, L, Checked>(outer_seq);
    auto const& inner = Family::template input<E, L, Checked>(inner_seq);
    auto const masks = Family::convert(fisk::make_spaced_kmer_masks<L, MaxSpan>(mask_strings));
    std::size_t const span_k = mask_strings.front().size();
    std::size_t const n = mask_strings.size();
    auto const outer_expected = oracle_spaced_chunked_events<E, L, Checked, Canonical, Validity>(
        outer_seq, mask_strings
    );
    auto const inner_expected = oracle_spaced_chunked_events<E, L, Checked, Canonical, Validity>(
        inner_seq, mask_strings
    );
    FwRcChunkedBuffers<E, L, Checked, Family::kPacked> buffers;
    buffers.fill(rng);
    with_fw_rc_mask_span(masks, [&](auto mask_span) {
        std::size_t inner_runs = 0;
        std::size_t outer_calls = 0;
        auto const nested = [&] {
            ++outer_calls;
            if (fisk_testing::detail::current_test_failed()) {
                return;
            }
            buffers.apply([&](auto&... b) {
                check_spaced_chunked_events(
                    collect_fw_rc_chunked_run<Family, E, L, 32, Checked, 0, Canonical, Validity>(
                        inner, mask_span, n, inner_seq.size() - span_k + 1, b...
                    ),
                    inner_expected
                );
            });
            ++inner_runs;
        };
        auto const run = [&](auto const& callback) {
            if constexpr (Canonical) {
                Family::template canonical<E, L, 32, Checked, Validity>(
                    outer, mask_span, callback
                );
            } else {
                Family::template run<E, L, 32, Checked>(outer, mask_span, callback);
            }
        };
        std::vector<std::conditional_t<Canonical, SpacedEvent, SpacedFwRcEvent>> events;
        if constexpr (Family::kSimd) {
            using Simd = typename Family::Simd;
            SpacedFwRcVectorRun vectors;
            vectors.next_pos.assign(n, 0);
            vectors.positions = outer_seq.size() - span_k + 1;
            using Callback = std::conditional_t<
                Canonical, SpacedCanonicalVectorCollector<Simd, E, L, Checked>,
                SpacedFwRcVectorCollector<Simd, E, L, Checked>
            >;
            run(SpacedFwRcNestingCallback<Callback, decltype(nested)>{{&vectors}, &nested});
            if constexpr (Canonical) {
                for (auto const& e : vectors.events) {
                    events.push_back({e.pos, e.mask_idx, e.fw_value});
                }
            } else {
                events = std::move(vectors.events);
            }
            sort_spaced_events_by_position(events);
        } else {
            using Callback = std::conditional_t<
                Canonical, ChunkedSpacedEventCollector<E, L>, SpacedFwRcCollector<E, L, Checked>
            >;
            run(SpacedFwRcNestingCallback<Callback, decltype(nested)>{{&events}, &nested});
        }
        check_spaced_chunked_events(events, outer_expected);
        EXPECT_TRUE(outer_calls > 0);
        EXPECT_EQ(inner_runs, outer_calls);
    });
}

// Checks the functions of `Family` for unchecked or checked input, `Checked`, with masks of
// `MaxSpan`, with buffers that have not been used before, so that their storage has the size of
// their first chunk, and the reads and writes past it show under a sanitizer: with the chunk size
// `ChunkSize`, once with new buffers of FwRcChunkedBuffers, which have to hold the last chunk
// after, and once on a new thread with the thread-local buffers of that thread, against the
// oracle, on sequences of the lengths `32 * m - 1`, `32 * m`, and `32 * m + 1` for `m` in [1, 4],
// and of as many windows, around the ends of the chunks, checked with invalid characters, through
// the overload for a std::span of masks with `mask_idx`.
template <
    typename Family, bool Checked, std::size_t MaxSpan, fisk::Encoding E, fisk::Layout L,
    std::size_t ChunkSize
>
inline void check_spaced_fw_rc_chunked_fresh_buffers(std::vector<std::string> const& mask_strings)
{
    fisk::Splitmix64 rng(14206 + ChunkSize);
    auto const masks = Family::convert(fisk::make_spaced_kmer_masks<L, MaxSpan>(mask_strings));
    std::size_t const span_k = mask_strings.front().size();
    std::size_t const n = mask_strings.size();
    for (std::size_t m = 1; m <= 4; ++m) {
        for (std::size_t const windows : {32 * m - 1, 32 * m, 32 * m + 1}) {
            for (std::size_t const len : {windows, windows + span_k - 1}) {
                if (fisk_testing::detail::current_test_failed()) {
                    return;
                }
                std::string seq = random_sequence(rng, len);
                if constexpr (Checked) {
                    inject_invalid(seq, rng, 0.03, kHandPickedInvalid);
                }
                auto const expected = oracle_spaced_fw_rc_events<E, L>(seq, mask_strings, Checked);
                std::size_t const positions = len < span_k ? 0 : len - span_k + 1;
                auto const& input = Family::template input<E, L, Checked>(seq);
                with_fw_rc_mask_span(masks, [&](auto mask_span) {
                    FwRcChunkedBuffers<E, L, Checked, Family::kPacked> buffers;
                    buffers.apply([&](auto&... b) {
                        check_spaced_fw_rc_events(
                            collect_fw_rc_chunked_run<Family, E, L, ChunkSize, Checked, 0>(
                                input, mask_span, n, positions, b...
                            ),
                            expected
                        );
                    });
                    buffers.template check<ChunkSize>(seq, span_k);
                    std::vector<SpacedFwRcEvent> events;
                    std::thread([&] {
                        events = collect_fw_rc_chunked_run<Family, E, L, ChunkSize, Checked, 0>(
                            input, mask_span, n, positions
                        );
                    }).join();
                    check_spaced_fw_rc_events(events, expected);
                });
            }
        }
    }
}

// The checks above with chunks of 32, 64, and 96 nucleotides, with ACGT in `L`, for a set of two
// masks, or with `Wide`, for a mask of span 57 alone, of two pieces, whose loops read words of the
// leading pieces as well.
template <typename Family, bool Checked, fisk::Layout L, bool Wide = false>
inline void check_spaced_fw_rc_chunked_fresh_buffers_all()
{
    constexpr fisk::Encoding E = fisk::Encoding::kACGT;
    constexpr std::size_t MaxSpan = Wide ? 128 : kNarrowMaxSpan;
    std::vector<std::string> const mask_strings = Wide
        ? std::vector<std::string>{std::string("1101011").append(43, '0').append("1110011")}
        : std::vector<std::string>{"1101011", "1110011"};
    check_spaced_fw_rc_chunked_fresh_buffers<Family, Checked, MaxSpan, E, L, 32>(mask_strings);
    check_spaced_fw_rc_chunked_fresh_buffers<Family, Checked, MaxSpan, E, L, 64>(mask_strings);
    check_spaced_fw_rc_chunked_fresh_buffers<Family, Checked, MaxSpan, E, L, 96>(mask_strings);
}

// Checks the functions of `Family` for unchecked or checked input, `Checked`, with `E` in `L`, for
// spans up to 32, with the chunk sizes `ChunkSizes` and the default chunk size `DefaultChunkSize`:
// against the oracle, around the ends of the chunks, with the default chunk size, the symmetry of
// the strands, the masks with their mirror image, the forward spaced k-mers, and nested calls. For
// the scalar families, whose test files split the input checks.
template <
    typename Family, bool Checked, typename ChunkSizes, std::size_t DefaultChunkSize,
    fisk::Encoding E, fisk::Layout L
>
inline void check_spaced_fw_rc_chunked()
{
    FwRcChunkedCollect<Family, Checked, kNarrowMaxSpan> const collect;
    auto const& mask_sets = fw_rc_chunked_mask_sets();
    auto const seqs = Checked ? fw_rc_checked_spaced_sequences(false)
        : Family::kPacked ? fw_rc_unchecked_spaced_sequences(false)
        : fw_rc_ascii_unchecked_spaced_sequences(false);
    check_spaced_fw_rc_chunked_oracle<E, L, Checked, ChunkSizes>(collect, mask_sets, seqs);
    check_spaced_fw_rc_chunked_edges<E, L, Checked, ChunkSizes>(collect, fw_rc_asymmetric_masks());
    check_spaced_fw_rc_chunked_default<E, L, Checked, DefaultChunkSize>(collect, mask_sets);
    check_spaced_fw_rc_chunked_symmetry<E, L, Checked, ChunkSizes>(collect, mask_sets, seqs);
    check_spaced_fw_rc_chunked_mirror<E, L, Checked, ChunkSizes>(
        collect, fw_rc_single_masks(mask_sets), seqs
    );
    check_spaced_fw_rc_chunked_forward_unchanged<E, L, ChunkSizes>(
        collect, FwRcChunkedForward<Family, Checked, kNarrowMaxSpan>{}, mask_sets, seqs
    );
    check_spaced_fw_rc_chunked_nested<Family, Checked, kNarrowMaxSpan, E, L>({"1101011"});
    check_spaced_fw_rc_chunked_nested<Family, Checked, kNarrowMaxSpan, E, L>(
        {"110111", "101011", "111001"}
    );
}

// Checks the functions of `Family` for unchecked or checked input, `Checked`, with `L`, for spans
// above 32, with the chunk sizes `ChunkSizes` and the default chunk size `DefaultChunkSize`:
// against the oracle, around the ends of the chunks, with the default chunk size, the symmetry of
// the strands, and a nested call; through the overload for a std::span of masks with `mask_idx`
// only, as the other overloads and callback forms are those for spans up to 32. For the SIMD
// families, whose test files split the archs.
template <
    typename Family, bool Checked, typename ChunkSizes, std::size_t DefaultChunkSize, fisk::Layout L
>
inline void check_spaced_fw_rc_chunked_wide()
{
    constexpr fisk::Encoding E = fisk::Encoding::kACGT;
    constexpr std::size_t MaxSpan = 128;
    FwRcChunkedCollect<Family, Checked, MaxSpan, false> const collect;
    auto const& mask_sets = fw_rc_chunked_wide_mask_sets();
    auto const singles = fw_rc_single_masks(mask_sets);
    auto const seqs = Checked ? fw_rc_checked_spaced_sequences(true)
        : Family::kPacked ? fw_rc_unchecked_spaced_sequences(true)
        : fw_rc_ascii_unchecked_spaced_sequences(true);
    check_spaced_fw_rc_chunked_oracle<E, L, Checked, ChunkSizes>(collect, mask_sets, seqs);
    check_spaced_fw_rc_chunked_edges<E, L, Checked, ChunkSizes>(collect, singles);
    check_spaced_fw_rc_chunked_default<E, L, Checked, DefaultChunkSize>(collect, mask_sets);
    check_spaced_fw_rc_chunked_symmetry<E, L, Checked, ChunkSizes>(collect, mask_sets, seqs);
    check_spaced_fw_rc_chunked_nested<Family, Checked, MaxSpan, E, L>({singles.front()});
}

// Checks that the functions of `Family` for unchecked or checked input, `Checked`, or with
// `Canonical`, its canonical functions with `Validity`, reject spans outside of [1, MaxSpan] and
// masks of different spans, through the overload for a single mask and for a set of masks, with
// the thread-local buffers and with buffers of their own, see
// check_spaced_ascii_chunked_error_contract() (spaced_kmer_extract/common.hpp).
template <
    typename Family, bool Checked, std::size_t MaxSpan, bool Canonical = false,
    fisk::CanonicalValidity Validity = fisk::CanonicalValidity::kBothStrands
>
inline void check_spaced_fw_rc_chunked_throws()
{
    constexpr fisk::Encoding E = fisk::Encoding::kACGT;
    constexpr fisk::Layout L = fisk::Layout::kMSB;
    FwRcChunkedBuffers<E, L, Checked, Family::kPacked> buffers;
    auto const convert = [](auto const& masks) { return Family::convert(masks); };
    check_spaced_ascii_chunked_error_contract<MaxSpan>(convert, [&](
        std::string const& seq, auto const& mask_or_masks
    ) {
        auto const& input = Family::template input<E, L, Checked>(seq);
        std::size_t const n = fisk::detail::spaced_kmer_mask_of<
            std::remove_cvref_t<decltype(mask_or_masks)>
        >::count;
        std::size_t const positions = 0;
        EXPECT_THROW(
            (collect_fw_rc_chunked_run<Family, E, L, 32, Checked, 0, Canonical, Validity>(
                input, mask_or_masks, n, positions
            )),
            std::invalid_argument
        );
        buffers.apply([&](auto&... b) {
            EXPECT_THROW(
                (collect_fw_rc_chunked_run<Family, E, L, 32, Checked, 0, Canonical, Validity>(
                    input, mask_or_masks, n, positions, b...
                )),
                std::invalid_argument
            );
        });
    });
}
