#pragma once

#include <concepts>
#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "fisk/util/cpu_runtime.hpp"
#include "fisk/util/intrinsics.hpp"
#include "fisk/core/kmer_callback.hpp"
#include "fisk/core/types.hpp"
#include "fisk/extraction/estimate.hpp"
#include "fisk/kmer_extract/ascii_chunked_scalar.hpp"
#include "fisk/kmer_extract/ascii_chunked_simd.hpp"
#include "fisk/kmer_extract/packed_bytewise_scalar.hpp"
#include "fisk/kmer_extract/packed_bytewise_simd.hpp"

namespace fisk {

// =================================================================================================
//     K-mer Candidates
// =================================================================================================

// The candidate algorithms of for_each_kmer(), see TypeList for their shape. Each calls one of the
// k-mer extraction functions, and is named after it, followed by the SIMD arch.

namespace detail {

// The callback that a SIMD candidate hands its vectors to: the vectors as they are, if `callback`
// takes them, else their valid k-mers one by one.
template <typename Callback>
FISK_ALWAYS_INLINE inline auto kmer_candidate_vector_callback(Callback& callback)
{
    return [&callback](std::size_t pos, auto kmers, auto valid) FISK_ALWAYS_INLINE_LAMBDA {
        if constexpr (std::invocable<Callback&, std::size_t, decltype(kmers), decltype(valid)>) {
            callback(pos, kmers, valid);
        } else {
            for_each_valid_lane(pos, kmers, valid, callback);
        }
    };
}

} // namespace detail

// -------------------------------------------------------------------------------------------------
//     ASCII
// -------------------------------------------------------------------------------------------------

namespace detail {

template <InputCheck C, Encoding E, Layout L>
struct KmerCandidateAsciiChunkedScalar
{
    static std::string name()
    {
        return "for_each_kmer_ascii_" + input_check_name(C) + "_chunked_scalar";
    }
    static bool available() { return true; }

    template <typename Callback>
    FISK_ALWAYS_INLINE void run(
        std::size_t k, std::string_view seq, Callback& callback
    ) const
    {
        DefaultWordEncoder<E, L> const encoder{};
        if constexpr (C == InputCheck::kChecked) {
            for_each_kmer_ascii_checked_chunked_scalar(seq, k, encoder, callback);
        } else {
            for_each_kmer_ascii_unchecked_chunked_scalar(seq, k, encoder, callback);
        }
    }
};

template <InputCheck C, Encoding E, Layout L, typename Simd>
struct KmerCandidateAsciiChunkedSimd
{
    static std::string name()
    {
        return "for_each_kmer_ascii_" + input_check_name(C) + "_chunked_simd_" +
            simd_arch_name<Simd>();
    }
    static bool available() { return simd_arch_enabled<Simd>(); }

    template <typename Callback>
    FISK_ALWAYS_INLINE void run(
        std::size_t k, std::string_view seq, Callback& callback
    ) const
    {
        DefaultWordEncoder<E, L> const encoder{};
        auto vector_callback = kmer_candidate_vector_callback(callback);
        if constexpr (C == InputCheck::kChecked) {
            for_each_kmer_ascii_checked_chunked_simd<Simd>(
                seq, k, encoder, vector_callback
            );
        } else {
            for_each_kmer_ascii_unchecked_chunked_simd<Simd>(
                seq, k, encoder, vector_callback
            );
        }
    }
};

} // namespace detail

// -------------------------------------------------------------------------------------------------
//     Packed
// -------------------------------------------------------------------------------------------------

namespace detail {

template <InputCheck C, Encoding E, Layout L>
struct KmerCandidatePackedBytewiseScalar
{
    static std::string name()
    {
        return "for_each_kmer_packed_" + input_check_name(C) + "_bytewise_scalar";
    }
    static bool available() { return true; }

    template <typename Seq, typename Callback>
    FISK_ALWAYS_INLINE void run(
        std::size_t k, Seq const& seq, Callback& callback
    ) const
    {
        if constexpr (C == InputCheck::kChecked) {
            for_each_kmer_packed_checked_bytewise_scalar(seq, k, callback);
        } else {
            for_each_kmer_packed_unchecked_bytewise_scalar(seq, k, callback);
        }
    }
};

template <InputCheck C, Encoding E, Layout L, typename Simd>
struct KmerCandidatePackedBytewiseSimd
{
    static std::string name()
    {
        return "for_each_kmer_packed_" + input_check_name(C) + "_bytewise_simd_" +
            simd_arch_name<Simd>();
    }
    static bool available() { return simd_arch_enabled<Simd>(); }

    template <typename Seq, typename Callback>
    FISK_ALWAYS_INLINE void run(
        std::size_t k, Seq const& seq, Callback& callback
    ) const
    {
        auto vector_callback = kmer_candidate_vector_callback(callback);
        if constexpr (C == InputCheck::kChecked) {
            for_each_kmer_packed_checked_bytewise_simd<Simd>(seq, k, vector_callback);
        } else {
            for_each_kmer_packed_unchecked_bytewise_simd<Simd>(seq, k, vector_callback);
        }
    }
};

} // namespace detail

// -------------------------------------------------------------------------------------------------
//     Candidate Lists
// -------------------------------------------------------------------------------------------------

namespace detail {

// The estimate of for_each_kmer(), see visit_estimate(): the SIMD loop of the arch of the `Simds`,
// a TypeList, see CandidateSimdArchs, where the CPU has it, else the scalar loop, for all
// callbacks.
template <
    InputFormat I, InputCheck C, Encoding E, Layout L, typename Simds = CandidateSimdArchs
>
struct KmerEstimate;

template <InputFormat I, InputCheck C, Encoding E, Layout L, typename... Simd>
struct KmerEstimate<I, C, E, L, TypeList<Simd...>>
{
    using Ascii = TypeList<
        KmerCandidateAsciiChunkedSimd<C, E, L, Simd>..., KmerCandidateAsciiChunkedScalar<C, E, L>
    >;

    using Packed = TypeList<
        KmerCandidatePackedBytewiseSimd<C, E, L, Simd>...,
        KmerCandidatePackedBytewiseScalar<C, E, L>
    >;

    using type = std::conditional_t<I == InputFormat::kAscii, Ascii, Packed>;
};

} // namespace detail

// =================================================================================================
//     K-mer Candidates of Both Strands
// =================================================================================================

// The candidate algorithms of for_each_kmer_fw_rc() and for_each_kmer_canonical(): the twin of
// each candidate of for_each_kmer() above, KmerFwRcCandidate<Candidate, Canonical>, which calls the
// function of the k-mers of both strands, or, if `Canonical`, of the canonical k-mers, of the same
// input, loop, and SIMD arch, and is named after it, followed by the SIMD arch. Each twin derives
// from its candidate, for its available(), so that the estimates of both strands choose as that of
// for_each_kmer() does, see KmerFwRcEstimate.

namespace detail {

// The callback that a SIMD candidate of the k-mers of both strands hands its pairs of vectors to:
// the vectors as they are, if `callback` takes them, else their valid pairs of k-mers one by one.
template <typename Callback>
FISK_ALWAYS_INLINE inline auto kmer_fw_rc_candidate_vector_callback(Callback& callback)
{
    return [&callback](
        std::size_t pos, auto fw_kmers, auto rc_kmers, auto valid
    ) FISK_ALWAYS_INLINE_LAMBDA {
        using Kmers = decltype(fw_kmers);
        if constexpr (std::invocable<Callback&, std::size_t, Kmers, Kmers, decltype(valid)>) {
            callback(pos, fw_kmers, rc_kmers, valid);
        } else {
            for_each_valid_lane_fw_rc(pos, fw_kmers, rc_kmers, valid, callback);
        }
    };
}

template <typename Candidate, bool Canonical>
struct KmerFwRcCandidate;

} // namespace detail

// -------------------------------------------------------------------------------------------------
//     ASCII
// -------------------------------------------------------------------------------------------------

namespace detail {

template <InputCheck C, Encoding E, Layout L, bool Canonical>
struct KmerFwRcCandidate<KmerCandidateAsciiChunkedScalar<C, E, L>, Canonical>
    : KmerCandidateAsciiChunkedScalar<C, E, L>
{
    static std::string name()
    {
        return "for_each_kmer_" + candidate_strands_name(Canonical) + "_ascii_" +
            input_check_name(C) + "_chunked_scalar";
    }

    template <typename Callback>
    FISK_ALWAYS_INLINE void run(
        std::size_t k, std::string_view seq, Callback& callback
    ) const
    {
        DefaultWordEncoder<E, L> const encoder{};
        if constexpr (Canonical && C == InputCheck::kChecked) {
            for_each_kmer_canonical_ascii_checked_chunked_scalar(seq, k, encoder, callback);
        } else if constexpr (Canonical) {
            for_each_kmer_canonical_ascii_unchecked_chunked_scalar(seq, k, encoder, callback);
        } else if constexpr (C == InputCheck::kChecked) {
            for_each_kmer_fw_rc_ascii_checked_chunked_scalar(seq, k, encoder, callback);
        } else {
            for_each_kmer_fw_rc_ascii_unchecked_chunked_scalar(seq, k, encoder, callback);
        }
    }
};

template <InputCheck C, Encoding E, Layout L, typename Simd, bool Canonical>
struct KmerFwRcCandidate<KmerCandidateAsciiChunkedSimd<C, E, L, Simd>, Canonical>
    : KmerCandidateAsciiChunkedSimd<C, E, L, Simd>
{
    static std::string name()
    {
        return "for_each_kmer_" + candidate_strands_name(Canonical) + "_ascii_" +
            input_check_name(C) + "_chunked_simd_" + simd_arch_name<Simd>();
    }

    // The canonical functions hand out vectors of single k-mers, as those of for_each_kmer() do.
    template <typename Callback>
    FISK_ALWAYS_INLINE void run(
        std::size_t k, std::string_view seq, Callback& callback
    ) const
    {
        DefaultWordEncoder<E, L> const encoder{};
        if constexpr (Canonical) {
            auto vector_callback = kmer_candidate_vector_callback(callback);
            if constexpr (C == InputCheck::kChecked) {
                for_each_kmer_canonical_ascii_checked_chunked_simd<Simd>(
                    seq, k, encoder, vector_callback
                );
            } else {
                for_each_kmer_canonical_ascii_unchecked_chunked_simd<Simd>(
                    seq, k, encoder, vector_callback
                );
            }
        } else {
            auto vector_callback = kmer_fw_rc_candidate_vector_callback(callback);
            if constexpr (C == InputCheck::kChecked) {
                for_each_kmer_fw_rc_ascii_checked_chunked_simd<Simd>(
                    seq, k, encoder, vector_callback
                );
            } else {
                for_each_kmer_fw_rc_ascii_unchecked_chunked_simd<Simd>(
                    seq, k, encoder, vector_callback
                );
            }
        }
    }
};

} // namespace detail

// -------------------------------------------------------------------------------------------------
//     Packed
// -------------------------------------------------------------------------------------------------

namespace detail {

template <InputCheck C, Encoding E, Layout L, bool Canonical>
struct KmerFwRcCandidate<KmerCandidatePackedBytewiseScalar<C, E, L>, Canonical>
    : KmerCandidatePackedBytewiseScalar<C, E, L>
{
    static std::string name()
    {
        return "for_each_kmer_" + candidate_strands_name(Canonical) + "_packed_" +
            input_check_name(C) + "_bytewise_scalar";
    }

    template <typename Seq, typename Callback>
    FISK_ALWAYS_INLINE void run(
        std::size_t k, Seq const& seq, Callback& callback
    ) const
    {
        if constexpr (Canonical && C == InputCheck::kChecked) {
            for_each_kmer_canonical_packed_checked_bytewise_scalar(seq, k, callback);
        } else if constexpr (Canonical) {
            for_each_kmer_canonical_packed_unchecked_bytewise_scalar(seq, k, callback);
        } else if constexpr (C == InputCheck::kChecked) {
            for_each_kmer_fw_rc_packed_checked_bytewise_scalar(seq, k, callback);
        } else {
            for_each_kmer_fw_rc_packed_unchecked_bytewise_scalar(seq, k, callback);
        }
    }
};

template <InputCheck C, Encoding E, Layout L, typename Simd, bool Canonical>
struct KmerFwRcCandidate<KmerCandidatePackedBytewiseSimd<C, E, L, Simd>, Canonical>
    : KmerCandidatePackedBytewiseSimd<C, E, L, Simd>
{
    static std::string name()
    {
        return "for_each_kmer_" + candidate_strands_name(Canonical) + "_packed_" +
            input_check_name(C) + "_bytewise_simd_" + simd_arch_name<Simd>();
    }

    // The canonical functions hand out vectors of single k-mers, as those of for_each_kmer() do.
    template <typename Seq, typename Callback>
    FISK_ALWAYS_INLINE void run(
        std::size_t k, Seq const& seq, Callback& callback
    ) const
    {
        if constexpr (Canonical) {
            auto vector_callback = kmer_candidate_vector_callback(callback);
            if constexpr (C == InputCheck::kChecked) {
                for_each_kmer_canonical_packed_checked_bytewise_simd<Simd>(
                    seq, k, vector_callback
                );
            } else {
                for_each_kmer_canonical_packed_unchecked_bytewise_simd<Simd>(
                    seq, k, vector_callback
                );
            }
        } else {
            auto vector_callback = kmer_fw_rc_candidate_vector_callback(callback);
            if constexpr (C == InputCheck::kChecked) {
                for_each_kmer_fw_rc_packed_checked_bytewise_simd<Simd>(seq, k, vector_callback);
            } else {
                for_each_kmer_fw_rc_packed_unchecked_bytewise_simd<Simd>(seq, k, vector_callback);
            }
        }
    }
};

} // namespace detail

// -------------------------------------------------------------------------------------------------
//     Candidate Lists
// -------------------------------------------------------------------------------------------------

namespace detail {

// The estimate of for_each_kmer_fw_rc() and, if `Canonical`, of for_each_kmer_canonical(), see
// visit_estimate(): the twins of the candidates of the estimate of for_each_kmer(), the
// `Preference`, in the same order, so that it chooses the same input, loop, and SIMD arch. The
// k-mers of both strands exist for the loops of for_each_kmer(), and only for these, so that a
// candidate without a twin, an incomplete KmerFwRcCandidate, fails to compile where the estimate
// runs.
template <
    InputFormat I, InputCheck C, Encoding E, Layout L, bool Canonical,
    typename Preference = typename KmerEstimate<I, C, E, L>::type
>
struct KmerFwRcEstimate;

template <
    InputFormat I, InputCheck C, Encoding E, Layout L, bool Canonical, typename... Candidates
>
struct KmerFwRcEstimate<I, C, E, L, Canonical, TypeList<Candidates...>>
{
    using type = TypeList<KmerFwRcCandidate<Candidates, Canonical>...>;
};

} // namespace detail

} // namespace fisk
