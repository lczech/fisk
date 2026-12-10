#pragma once

#include <algorithm>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>

#include "fisk/core/cast.hpp"
#include "fisk/util/intrinsics.hpp"
#include "fisk/simd/simd.hpp"
#include "fisk/core/types.hpp"

namespace fisk {

// =================================================================================================
//     K-mer Extraction Callback Concepts
// =================================================================================================

// The forms of callbacks that the k-mer extraction functions accept, as dispatched by the
// invoke_*() functions below. The vector forms take a KmerVector or a SpacedKmerVector, and always
// take the position: the forms of single k-mers and of vectors are then told apart by their number
// of arguments alone, also for generic lambdas.
//
// The forms of the extraction of forward and reverse complement (fw_rc) k-mers, see StrandValidity,
// take the k-mers of both strands in place of the one k-mer, and their vector forms a vector of
// each. The exceptions to the rule above are the single-mask shorthands of the vector forms of
// spaced k-mers, of the forward and of the fw_rc extraction: without `mask_idx`, they take as many
// arguments as the single forms with `mask_idx`, and a generic lambda with that many parameters
// passes as both. Each extraction function calls one of the two, single k-mers or vectors, so that
// this is never ambiguous. Code that can hand out either kind, as the extraction with the estimate
// does, see for_each_spaced_kmer(), takes the forms with `mask_idx` only.

// -------------------------------------------------------------------------------------------------
//     Parameter Widths
// -------------------------------------------------------------------------------------------------

// Positions, mask indices, and counts are std::size_t, and a callback that takes one of them as a
// narrower integer, such as `int` or `std::uint32_t`, would silently truncate it, for example the
// positions beyond 2^32 of a long sequence. check_callback_parameters() rejects such callbacks at
// compile time, where their parameter types can be read from their type: functions, function
// pointers, and classes with one `operator()` that is not a template, such as lambdas without
// `auto` parameters and std::function. The parts of a callback_overload are checked each. Not
// checked are lambdas with an `auto` parameter, even where another one is a narrow integer, and
// classes with several `operator()`: their `operator()` is a template or an overload set, whose
// parameters cannot be read from the type, and trying them with other argument types would
// compile the bodies of generic lambdas with those types. An `auto` position takes the
// std::size_t as it is passed.

namespace detail {

// Whether any parameter of a function type is an integer narrower than 64 bits.
template <typename F>
struct callback_narrow_parameters : std::false_type {};

template <typename R, typename... Args>
struct callback_narrow_parameters<R(Args...)>
    : std::bool_constant<(
        (std::integral<std::remove_cvref_t<Args>> && sizeof(std::remove_cvref_t<Args>) < 8) || ...
    )>
{};

template <typename R, typename... Args>
struct callback_narrow_parameters<R(Args...) noexcept>
    : callback_narrow_parameters<R(Args...)>
{};

template <typename R, typename C, typename... Args>
struct callback_narrow_parameters<R (C::*)(Args...)> : callback_narrow_parameters<R(Args...)> {};

template <typename R, typename C, typename... Args>
struct callback_narrow_parameters<R (C::*)(Args...) const>
    : callback_narrow_parameters<R(Args...)>
{};

template <typename R, typename C, typename... Args>
struct callback_narrow_parameters<R (C::*)(Args...) noexcept>
    : callback_narrow_parameters<R(Args...)>
{};

template <typename R, typename C, typename... Args>
struct callback_narrow_parameters<R (C::*)(Args...) const noexcept>
    : callback_narrow_parameters<R(Args...)>
{};

// Whether `F` has one `operator()` that is not a template. A trait instead of a requires-expression:
// Clang 13 reports the address of a template or overloaded `operator()` as a hard error there.
template <typename F, typename = void>
struct callback_has_single_call_operator : std::false_type {};

template <typename F>
struct callback_has_single_call_operator<F, std::void_t<decltype(&F::operator())>>
    : std::true_type
{};

// Whether `Callback` takes an integer narrower than 64 bits, as far as its type tells, see above.
template <typename Callback>
consteval bool callback_has_narrow_parameters()
{
    using F = std::remove_pointer_t<std::remove_cvref_t<Callback>>;
    if constexpr (std::is_function_v<F>) {
        return callback_narrow_parameters<F>::value;
    } else if constexpr (callback_has_single_call_operator<F>::value) {
        return callback_narrow_parameters<decltype(&F::operator())>::value;
    } else {
        return false;
    }
}

// Reject a callback that takes an integer narrower than 64 bits, see above.
template <typename Callback>
FISK_ALWAYS_INLINE
constexpr void check_callback_parameters() noexcept
{
    static_assert(
        !callback_has_narrow_parameters<Callback>(),
        "Callback parameters for positions, mask indices, and counts must be 64-bit integers, "
        "such as std::size_t: a narrower type would truncate them."
    );
}

} // namespace detail

// -------------------------------------------------------------------------------------------------
//     Contiguous K-mers
// -------------------------------------------------------------------------------------------------

/**
 * @brief A callback for single k-mers, as `callback(pos, kmer)` or `callback(kmer)`.
 */
template <typename Callback, Encoding E, Layout L>
concept KmerCallback =
    std::invocable<Callback, std::size_t, Kmer<E, L> const&> ||
    std::invocable<Callback, Kmer<E, L> const&>;

/**
 * @brief A callback for vectors of k-mers, as `callback(pos, kmers, valid_count)`, see KmerVector.
 */
template <typename Callback, Encoding E, Layout L, typename Simd>
concept KmerVectorCallback =
    std::invocable<Callback, std::size_t, KmerVector<E, L, Simd>, std::size_t>;

/**
 * @brief A callback for vectors of k-mers with their valid lanes, as
 * `callback(pos, kmers, valid_lanes)`, see KmerVector and SimdVectorValidLanes.
 */
template <typename Callback, Encoding E, Layout L, typename Simd>
concept KmerVectorValidLanesCallback =
    std::invocable<Callback, std::size_t, KmerVector<E, L, Simd>, SimdVectorValidLanes<Simd>>;

// -------------------------------------------------------------------------------------------------
//     Spaced K-mers
// -------------------------------------------------------------------------------------------------

/**
 * @brief A callback for single spaced k-mers, as `callback(pos, mask_idx, spaced_kmer)`, or, when
 * `SingleMask` is true, also as `callback(pos, spaced_kmer)` or `callback(spaced_kmer)`.
 */
template <typename Callback, Encoding E, Layout L, bool SingleMask>
concept SpacedKmerCallback =
    std::invocable<Callback, std::size_t, std::size_t, SpacedKmer<E, L> const&> ||
    (SingleMask && std::invocable<Callback, std::size_t, SpacedKmer<E, L> const&>) ||
    (SingleMask && std::invocable<Callback, SpacedKmer<E, L> const&>);

/**
 * @brief A callback for vectors of spaced k-mers, as `callback(pos, mask_idx, vec, valid_count)`,
 * or, when `SingleMask` is true, also as `callback(pos, vec, valid_count)`, see SpacedKmerVector.
 */
template <typename Callback, Encoding E, Layout L, typename Simd, bool SingleMask>
concept SpacedKmerVectorCallback =
    std::invocable<Callback, std::size_t, std::size_t, SpacedKmerVector<E, L, Simd>, std::size_t> ||
    (
        SingleMask &&
        std::invocable<Callback, std::size_t, SpacedKmerVector<E, L, Simd>, std::size_t>
    );

/**
 * @brief A callback for vectors of spaced k-mers with their valid lanes, as
 * `callback(pos, mask_idx, vec, valid_lanes)`, or, when `SingleMask` is true, also as
 * `callback(pos, vec, valid_lanes)`, see SpacedKmerVector and SimdVectorValidLanes.
 */
template <typename Callback, Encoding E, Layout L, typename Simd, bool SingleMask>
concept SpacedKmerVectorValidLanesCallback =
    std::invocable<
        Callback, std::size_t, std::size_t, SpacedKmerVector<E, L, Simd>, SimdVectorValidLanes<Simd>
    > ||
    (
        SingleMask && std::invocable<
            Callback, std::size_t, SpacedKmerVector<E, L, Simd>, SimdVectorValidLanes<Simd>
        >
    );

/**
 * @brief A callback for the single k-mers or spaced k-mers in the lanes of a vector `V`, as
 * `func(pos, kmer)` or `func(kmer)`, see for_each_valid_lane().
 */
template <typename Func, typename V>
concept KmerVectorLaneCallback =
    std::invocable<Func, std::size_t, typename V::kmer_type const&> ||
    std::invocable<Func, typename V::kmer_type const&>;

// -------------------------------------------------------------------------------------------------
//     Contiguous K-mers, Forward and Reverse Complement
// -------------------------------------------------------------------------------------------------

/**
 * @brief A callback for single k-mers of both strands, as `callback(pos, fw_kmer, rc_kmer)` or
 * `callback(fw_kmer, rc_kmer)`, where `rc_kmer` is the reverse complement of `fw_kmer`.
 */
template <typename Callback, Encoding E, Layout L>
concept KmerFwRcCallback =
    std::invocable<Callback, std::size_t, Kmer<E, L> const&, Kmer<E, L> const&> ||
    std::invocable<Callback, Kmer<E, L> const&, Kmer<E, L> const&>;

/**
 * @brief A callback for vectors of k-mers of both strands, as
 * `callback(pos, fw_kmers, rc_kmers, valid_count)`, see KmerVectorCallback.
 */
template <typename Callback, Encoding E, Layout L, typename Simd>
concept KmerFwRcVectorCallback = std::invocable<
    Callback, std::size_t, KmerVector<E, L, Simd>, KmerVector<E, L, Simd>, std::size_t
>;

/**
 * @brief A callback for vectors of k-mers of both strands with their valid lanes, as
 * `callback(pos, fw_kmers, rc_kmers, valid_lanes)`, see KmerVectorValidLanesCallback. Both strands
 * cover the same nucleotides, so that one set of valid lanes serves both.
 */
template <typename Callback, Encoding E, Layout L, typename Simd>
concept KmerFwRcVectorValidLanesCallback = std::invocable<
    Callback, std::size_t, KmerVector<E, L, Simd>, KmerVector<E, L, Simd>,
    SimdVectorValidLanes<Simd>
>;

// -------------------------------------------------------------------------------------------------
//     Spaced K-mers, Forward and Reverse Complement
// -------------------------------------------------------------------------------------------------

/**
 * @brief A callback for single spaced k-mers of both strands, as
 * `callback(pos, mask_idx, fw_spaced_kmer, rc_spaced_kmer)`, or, when `SingleMask` is true, also
 * as `callback(pos, fw_spaced_kmer, rc_spaced_kmer)` or `callback(fw_spaced_kmer, rc_spaced_kmer)`,
 * see SpacedKmerCallback and StrandValidity.
 */
template <typename Callback, Encoding E, Layout L, bool SingleMask>
concept SpacedKmerFwRcCallback =
    std::invocable<
        Callback, std::size_t, std::size_t, SpacedKmer<E, L> const&, SpacedKmer<E, L> const&
    > ||
    (
        SingleMask &&
        std::invocable<Callback, std::size_t, SpacedKmer<E, L> const&, SpacedKmer<E, L> const&>
    ) ||
    (SingleMask && std::invocable<Callback, SpacedKmer<E, L> const&, SpacedKmer<E, L> const&>);

/**
 * @brief A callback for single spaced k-mers of both strands from checked input, with the strands
 * that are valid, as `callback(pos, mask_idx, fw_spaced_kmer, rc_spaced_kmer, strand_validity)`,
 * or, when `SingleMask` is true, also as
 * `callback(pos, fw_spaced_kmer, rc_spaced_kmer, strand_validity)` or
 * `callback(fw_spaced_kmer, rc_spaced_kmer, strand_validity)`, see StrandValidity.
 *
 * The checked counterpart of SpacedKmerFwRcCallback, as SpacedKmerVectorValidLanesCallback is that
 * of SpacedKmerVectorCallback. The forward extraction from checked input calls back with valid
 * spaced k-mers only, in the form for unchecked input. The two strands of a spaced k-mer can
 * differ in their validity, so that the fw_rc extraction from checked input calls back where
 * either is valid, and with this form, which tells which.
 */
template <typename Callback, Encoding E, Layout L, bool SingleMask>
concept SpacedKmerFwRcStrandValidityCallback =
    std::invocable<
        Callback, std::size_t, std::size_t, SpacedKmer<E, L> const&, SpacedKmer<E, L> const&,
        StrandValidity
    > ||
    (
        SingleMask && std::invocable<
            Callback, std::size_t, SpacedKmer<E, L> const&, SpacedKmer<E, L> const&,
            StrandValidity
        >
    ) ||
    (
        SingleMask && std::invocable<
            Callback, SpacedKmer<E, L> const&, SpacedKmer<E, L> const&, StrandValidity
        >
    );

/**
 * @brief A callback for vectors of spaced k-mers of both strands, as
 * `callback(pos, mask_idx, fw_spaced_kmers, rc_spaced_kmers, valid_count)`, or, when `SingleMask`
 * is true, also as `callback(pos, fw_spaced_kmers, rc_spaced_kmers, valid_count)`, see
 * SpacedKmerVectorCallback.
 */
template <typename Callback, Encoding E, Layout L, typename Simd, bool SingleMask>
concept SpacedKmerFwRcVectorCallback =
    std::invocable<
        Callback, std::size_t, std::size_t, SpacedKmerVector<E, L, Simd>,
        SpacedKmerVector<E, L, Simd>, std::size_t
    > ||
    (
        SingleMask && std::invocable<
            Callback, std::size_t, SpacedKmerVector<E, L, Simd>, SpacedKmerVector<E, L, Simd>,
            std::size_t
        >
    );

/**
 * @brief A callback for vectors of spaced k-mers of both strands with the valid lanes of each, as
 * `callback(pos, mask_idx, fw_spaced_kmers, rc_spaced_kmers, fw_lanes, rc_lanes)`, or, when
 * `SingleMask` is true, also as `callback(pos, fw_spaced_kmers, rc_spaced_kmers, fw_lanes,
 * rc_lanes)`, see SpacedKmerVectorValidLanesCallback and StrandValidity. The lanes where both
 * strands are valid are those of `fw_lanes.bits & rc_lanes.bits`.
 */
template <typename Callback, Encoding E, Layout L, typename Simd, bool SingleMask>
concept SpacedKmerFwRcVectorValidLanesCallback =
    std::invocable<
        Callback, std::size_t, std::size_t, SpacedKmerVector<E, L, Simd>,
        SpacedKmerVector<E, L, Simd>, SimdVectorValidLanes<Simd>, SimdVectorValidLanes<Simd>
    > ||
    (
        SingleMask && std::invocable<
            Callback, std::size_t, SpacedKmerVector<E, L, Simd>, SpacedKmerVector<E, L, Simd>,
            SimdVectorValidLanes<Simd>, SimdVectorValidLanes<Simd>
        >
    );

/**
 * @brief A callback for the single k-mers or spaced k-mers of both strands in the lanes of a pair
 * of vectors `V`, as `func(pos, fw_kmer, rc_kmer)` or `func(fw_kmer, rc_kmer)`, see
 * for_each_valid_lane_fw_rc().
 */
template <typename Func, typename V>
concept KmerFwRcVectorLaneCallback =
    std::invocable<Func, std::size_t, typename V::kmer_type const&, typename V::kmer_type const&> ||
    std::invocable<Func, typename V::kmer_type const&, typename V::kmer_type const&>;

/**
 * @brief A callback for the single k-mers or spaced k-mers of both strands in the lanes of a pair
 * of vectors `V`, with the strands that are valid, as `func(pos, fw_kmer, rc_kmer,
 * strand_validity)` or `func(fw_kmer, rc_kmer, strand_validity)`, see for_each_valid_lane_fw_rc().
 */
template <typename Func, typename V>
concept KmerFwRcVectorLaneStrandValidityCallback =
    std::invocable<
        Func, std::size_t, typename V::kmer_type const&, typename V::kmer_type const&,
        StrandValidity
    > ||
    std::invocable<
        Func, typename V::kmer_type const&, typename V::kmer_type const&, StrandValidity
    >;

// =================================================================================================
//     K-mer Extraction Callback Dispatch
// =================================================================================================

// -------------------------------------------------------------------------------------------------
//     Contiguous K-mers
// -------------------------------------------------------------------------------------------------

namespace detail {

/**
 * @brief Invoke a k-mer extraction callback with the k-mer of a raw word, with or without a leading
 * position argument.
 *
 * Accepts either `callback(pos, kmer)` or `callback(kmer)`, see KmerCallback. This is resolved at
 * compile time, so a callback without `pos` does not pay for it. The word must already be a valid
 * k-mer, see kmer_cast_unchecked().
 */
template <Encoding E, Layout L, typename Callback>
FISK_ALWAYS_INLINE
inline void invoke_kmer_callback(Callback&& callback, std::size_t pos, std::uint64_t raw)
{
    check_callback_parameters<Callback>();
    using Value = Kmer<E, L>;
    auto const value = kmer_cast_unchecked<E, L>(raw);
    if constexpr (std::invocable<Callback, std::size_t, Value const&>) {
        callback(pos, value);
    } else if constexpr (std::invocable<Callback, Value const&>) {
        callback(value);
    } else {
        static_assert(
            KmerCallback<Callback, E, L>,
            "Callback must be callable as callback(pos, kmer) or callback(kmer)."
        );
    }
}

/**
 * @brief Invoke a k-mer extraction callback with a vector of consecutive k-mers.
 *
 * Accepts `callback(pos, kmers, valid_count)`, see KmerVectorCallback. `pos` is the start position
 * of the k-mer in lane 0; lane `j` holds the k-mer starting at `pos + j`, for `j < valid_count`.
 * As for invoke_kmer_callback(), a callback that ignores the position costs nothing.
 */
template <Encoding E, Layout L, SimdArch Simd, typename Callback>
FISK_ALWAYS_INLINE
inline void invoke_kmer_vector_callback(
    Callback&& callback, std::size_t pos, KmerVector<E, L, Simd> kmers, std::size_t valid_count
) {
    check_callback_parameters<Callback>();
    if constexpr (KmerVectorCallback<Callback, E, L, Simd>) {
        callback(pos, kmers, valid_count);
    } else {
        static_assert(
            KmerVectorCallback<Callback, E, L, Simd>,
            "Callback must be callable as callback(pos, kmers, valid_count)."
        );
    }
}

/**
 * @brief Invoke a k-mer extraction callback with a vector of consecutive k-mers and its valid
 * lanes.
 *
 * Accepts `callback(pos, kmers, valid_lanes)`, see KmerVectorValidLanesCallback, where lane `j` of
 * `kmers` holds the k-mer starting at `pos + j`, valid if bit `j` of `valid_lanes.bits` is set.
 */
template <Encoding E, Layout L, SimdArch Simd, typename Callback>
FISK_ALWAYS_INLINE
inline void invoke_kmer_vector_valid_lanes_callback(
    Callback&& callback, std::size_t pos, KmerVector<E, L, Simd> kmers,
    SimdVectorValidLanes<Simd> valid_lanes
) {
    check_callback_parameters<Callback>();
    if constexpr (KmerVectorValidLanesCallback<Callback, E, L, Simd>) {
        callback(pos, kmers, valid_lanes);
    } else {
        static_assert(
            KmerVectorValidLanesCallback<Callback, E, L, Simd>,
            "Callback must be callable as callback(pos, kmers, valid_lanes)."
        );
    }
}

} // namespace detail

// -------------------------------------------------------------------------------------------------
//     Spaced K-mers
// -------------------------------------------------------------------------------------------------

namespace detail {

/**
 * @brief Invoke a spaced k-mer extraction callback with the spaced k-mer of a raw word, with
 * optional shorthands for a single mask.
 *
 * Accepts `callback(pos, mask_idx, spaced_kmer)`. When `SingleMask` is true (exactly one mask,
 * known at compile time), the shorthands `callback(pos, spaced_kmer)` and `callback(spaced_kmer)`
 * are also accepted, as `mask_idx` is always 0 then, see SpacedKmerCallback. As for
 * invoke_kmer_callback(), a callback without `pos` does not pay for it. The word must already be a
 * valid spaced k-mer, see spaced_kmer_cast_unchecked().
 *
 * @tparam SingleMask Whether the caller is known at compile time to iterate exactly one mask.
 */
template <Encoding E, Layout L, bool SingleMask, typename Callback>
FISK_ALWAYS_INLINE
inline void invoke_spaced_kmer_callback(
    Callback&& callback, std::size_t mask_idx, std::size_t pos, std::uint64_t raw
) {
    check_callback_parameters<Callback>();
    using Value = SpacedKmer<E, L>;
    auto const value = spaced_kmer_cast_unchecked<E, L>(raw);

    // There is no `callback(mask_idx, spaced_kmer)` shorthand for multiple masks: it would have the
    // same shape as the single-mask shorthand, so a `(std::size_t, Value)` callback would receive
    // either pos or mask_idx, depending on how many masks are used at the call site. And
    // `callback(spaced_kmer)` is only accepted for a single mask, as with multiple masks it would
    // lose which mask a spaced k-mer belongs to.
    if constexpr (std::invocable<Callback, std::size_t, std::size_t, Value const&>) {
        callback(pos, mask_idx, value);
    } else if constexpr (SingleMask && std::invocable<Callback, std::size_t, Value const&>) {
        callback(pos, value);
    } else if constexpr (SingleMask && std::invocable<Callback, Value const&>) {
        callback(value);
    } else if constexpr (SingleMask) {
        static_assert(
            SpacedKmerCallback<Callback, E, L, SingleMask>,
            "Callback must be callable as callback(pos, mask_idx, value), callback(pos, value), "
            "or callback(value)."
        );
    } else {
        static_assert(
            SpacedKmerCallback<Callback, E, L, SingleMask>,
            "Callback must be callable as callback(pos, mask_idx, value). The shorthands "
            "callback(pos, value) and callback(value) are only available for a single mask (known "
            "at compile time), since with multiple masks the mask index must be explicit."
        );
    }
}

/**
 * @brief Invoke a spaced k-mer extraction callback with a vector of the spaced k-mers of one mask
 * at consecutive positions.
 *
 * Accepts `callback(pos, mask_idx, spaced_kmers, valid_count)`, and, when `SingleMask` is true,
 * also the shorthand `callback(pos, spaced_kmers, valid_count)`, see SpacedKmerVectorCallback.
 * Lane `j` holds the spaced k-mer of mask `mask_idx` starting at `pos + j`, for `j < valid_count`;
 * a vector never mixes masks.
 */
template <Encoding E, Layout L, SimdArch Simd, bool SingleMask, typename Callback>
FISK_ALWAYS_INLINE
inline void invoke_spaced_kmer_vector_callback(
    Callback&& callback, std::size_t mask_idx, std::size_t pos,
    SpacedKmerVector<E, L, Simd> spaced_kmers, std::size_t valid_count
) {
    check_callback_parameters<Callback>();
    using V = SpacedKmerVector<E, L, Simd>;
    if constexpr (std::invocable<Callback, std::size_t, std::size_t, V, std::size_t>) {
        callback(pos, mask_idx, spaced_kmers, valid_count);
    } else if constexpr (SingleMask && std::invocable<Callback, std::size_t, V, std::size_t>) {
        callback(pos, spaced_kmers, valid_count);
    } else {
        static_assert(
            SpacedKmerVectorCallback<Callback, E, L, Simd, SingleMask>,
            "Callback must be callable as callback(pos, mask_idx, spaced_kmers, valid_count), or, "
            "for a single mask, as callback(pos, spaced_kmers, valid_count)."
        );
    }
}

/**
 * @brief Invoke a spaced k-mer extraction callback with a vector of the spaced k-mers of one mask
 * at consecutive positions and its valid lanes.
 *
 * Accepts `callback(pos, mask_idx, spaced_kmers, valid_lanes)`, and, when `SingleMask` is true,
 * also the shorthand `callback(pos, spaced_kmers, valid_lanes)`, see
 * SpacedKmerVectorValidLanesCallback. Lane `j` holds the spaced k-mer of mask `mask_idx` starting
 * at `pos + j`, valid if bit `j` of `valid_lanes.bits` is set.
 */
template <Encoding E, Layout L, SimdArch Simd, bool SingleMask, typename Callback>
FISK_ALWAYS_INLINE
inline void invoke_spaced_kmer_vector_valid_lanes_callback(
    Callback&& callback, std::size_t mask_idx, std::size_t pos,
    SpacedKmerVector<E, L, Simd> spaced_kmers, SimdVectorValidLanes<Simd> valid_lanes
) {
    check_callback_parameters<Callback>();
    using V = SpacedKmerVector<E, L, Simd>;
    using Lanes = SimdVectorValidLanes<Simd>;
    if constexpr (std::invocable<Callback, std::size_t, std::size_t, V, Lanes>) {
        callback(pos, mask_idx, spaced_kmers, valid_lanes);
    } else if constexpr (SingleMask && std::invocable<Callback, std::size_t, V, Lanes>) {
        callback(pos, spaced_kmers, valid_lanes);
    } else {
        static_assert(
            SpacedKmerVectorValidLanesCallback<Callback, E, L, Simd, SingleMask>,
            "Callback must be callable as callback(pos, mask_idx, spaced_kmers, valid_lanes), or, "
            "for a single mask, as callback(pos, spaced_kmers, valid_lanes)."
        );
    }
}

} // namespace detail

// -------------------------------------------------------------------------------------------------
//     Contiguous K-mers, Forward and Reverse Complement
// -------------------------------------------------------------------------------------------------

namespace detail {

/**
 * @brief Invoke a fw_rc k-mer extraction callback with the k-mers of two raw words, the forward
 * k-mer and its reverse complement, with or without a leading position argument.
 *
 * Accepts either `callback(pos, fw_kmer, rc_kmer)` or `callback(fw_kmer, rc_kmer)`, see
 * KmerFwRcCallback, and is otherwise the same as invoke_kmer_callback().
 */
template <Encoding E, Layout L, typename Callback>
FISK_ALWAYS_INLINE
inline void invoke_kmer_fw_rc_callback(
    Callback&& callback, std::size_t pos, std::uint64_t fw_raw, std::uint64_t rc_raw
) {
    check_callback_parameters<Callback>();
    using Value = Kmer<E, L>;
    auto const fw_kmer = kmer_cast_unchecked<E, L>(fw_raw);
    auto const rc_kmer = kmer_cast_unchecked<E, L>(rc_raw);
    if constexpr (std::invocable<Callback, std::size_t, Value const&, Value const&>) {
        callback(pos, fw_kmer, rc_kmer);
    } else if constexpr (std::invocable<Callback, Value const&, Value const&>) {
        callback(fw_kmer, rc_kmer);
    } else {
        static_assert(
            KmerFwRcCallback<Callback, E, L>,
            "Callback must be callable as callback(pos, fw_kmer, rc_kmer) or "
            "callback(fw_kmer, rc_kmer)."
        );
    }
}

/**
 * @brief Invoke a fw_rc k-mer extraction callback with a vector of consecutive forward k-mers and
 * the vector of their reverse complements.
 *
 * Accepts `callback(pos, fw_kmers, rc_kmers, valid_count)`, see KmerFwRcVectorCallback. Lane `j`
 * of both vectors belongs to the position `pos + j`, for `j < valid_count`, as for
 * invoke_kmer_vector_callback().
 */
template <Encoding E, Layout L, SimdArch Simd, typename Callback>
FISK_ALWAYS_INLINE
inline void invoke_kmer_fw_rc_vector_callback(
    Callback&& callback, std::size_t pos, KmerVector<E, L, Simd> fw_kmers,
    KmerVector<E, L, Simd> rc_kmers, std::size_t valid_count
) {
    check_callback_parameters<Callback>();
    if constexpr (KmerFwRcVectorCallback<Callback, E, L, Simd>) {
        callback(pos, fw_kmers, rc_kmers, valid_count);
    } else {
        static_assert(
            KmerFwRcVectorCallback<Callback, E, L, Simd>,
            "Callback must be callable as callback(pos, fw_kmers, rc_kmers, valid_count)."
        );
    }
}

/**
 * @brief Invoke a fw_rc k-mer extraction callback with a vector of consecutive forward k-mers, the
 * vector of their reverse complements, and their valid lanes.
 *
 * Accepts `callback(pos, fw_kmers, rc_kmers, valid_lanes)`, see KmerFwRcVectorValidLanesCallback.
 * Lane `j` of both vectors belongs to the position `pos + j`, valid if bit `j` of
 * `valid_lanes.bits` is set, as for invoke_kmer_vector_valid_lanes_callback().
 */
template <Encoding E, Layout L, SimdArch Simd, typename Callback>
FISK_ALWAYS_INLINE
inline void invoke_kmer_fw_rc_vector_valid_lanes_callback(
    Callback&& callback, std::size_t pos, KmerVector<E, L, Simd> fw_kmers,
    KmerVector<E, L, Simd> rc_kmers, SimdVectorValidLanes<Simd> valid_lanes
) {
    check_callback_parameters<Callback>();
    if constexpr (KmerFwRcVectorValidLanesCallback<Callback, E, L, Simd>) {
        callback(pos, fw_kmers, rc_kmers, valid_lanes);
    } else {
        static_assert(
            KmerFwRcVectorValidLanesCallback<Callback, E, L, Simd>,
            "Callback must be callable as callback(pos, fw_kmers, rc_kmers, valid_lanes)."
        );
    }
}

} // namespace detail

// -------------------------------------------------------------------------------------------------
//     Spaced K-mers, Forward and Reverse Complement
// -------------------------------------------------------------------------------------------------

namespace detail {

/**
 * @brief Invoke a fw_rc spaced k-mer extraction callback with the spaced k-mers of two raw words,
 * of the forward and the reverse complement strand, with optional shorthands for a single mask.
 *
 * Accepts `callback(pos, mask_idx, fw_spaced_kmer, rc_spaced_kmer)`, and, when `SingleMask` is
 * true, also the shorthands `callback(pos, fw_spaced_kmer, rc_spaced_kmer)` and
 * `callback(fw_spaced_kmer, rc_spaced_kmer)`, see SpacedKmerFwRcCallback, for the reasons given in
 * invoke_spaced_kmer_callback().
 */
template <Encoding E, Layout L, bool SingleMask, typename Callback>
FISK_ALWAYS_INLINE
inline void invoke_spaced_kmer_fw_rc_callback(
    Callback&& callback, std::size_t mask_idx, std::size_t pos, std::uint64_t fw_raw,
    std::uint64_t rc_raw
) {
    check_callback_parameters<Callback>();
    using Value = SpacedKmer<E, L>;
    auto const fw_value = spaced_kmer_cast_unchecked<E, L>(fw_raw);
    auto const rc_value = spaced_kmer_cast_unchecked<E, L>(rc_raw);
    if constexpr (std::invocable<Callback, std::size_t, std::size_t, Value const&, Value const&>) {
        callback(pos, mask_idx, fw_value, rc_value);
    } else if constexpr (
        SingleMask && std::invocable<Callback, std::size_t, Value const&, Value const&>
    ) {
        callback(pos, fw_value, rc_value);
    } else if constexpr (SingleMask && std::invocable<Callback, Value const&, Value const&>) {
        callback(fw_value, rc_value);
    } else if constexpr (SingleMask) {
        static_assert(
            SpacedKmerFwRcCallback<Callback, E, L, SingleMask>,
            "Callback must be callable as callback(pos, mask_idx, fw_value, rc_value), "
            "callback(pos, fw_value, rc_value), or callback(fw_value, rc_value)."
        );
    } else {
        static_assert(
            SpacedKmerFwRcCallback<Callback, E, L, SingleMask>,
            "Callback must be callable as callback(pos, mask_idx, fw_value, rc_value). The "
            "shorthands callback(pos, fw_value, rc_value) and callback(fw_value, rc_value) are "
            "only available for a single mask (known at compile time), since with multiple masks "
            "the mask index must be explicit."
        );
    }
}

/**
 * @brief Invoke a fw_rc spaced k-mer extraction callback for checked input with the spaced k-mers
 * of two raw words, of the forward and the reverse complement strand, and the strands that are
 * valid, with optional shorthands for a single mask.
 *
 * Accepts `callback(pos, mask_idx, fw_spaced_kmer, rc_spaced_kmer, strand_validity)`, and, when
 * `SingleMask` is true, also the shorthands without `mask_idx`, and without `mask_idx` and `pos`,
 * see SpacedKmerFwRcStrandValidityCallback. The word of an invalid strand can be any spaced k-mer.
 */
template <Encoding E, Layout L, bool SingleMask, typename Callback>
FISK_ALWAYS_INLINE
inline void invoke_spaced_kmer_fw_rc_strand_validity_callback(
    Callback&& callback, std::size_t mask_idx, std::size_t pos, std::uint64_t fw_raw,
    std::uint64_t rc_raw, StrandValidity strand_validity
) {
    check_callback_parameters<Callback>();
    using Value = SpacedKmer<E, L>;
    using SV = StrandValidity;
    auto const fw_value = spaced_kmer_cast_unchecked<E, L>(fw_raw);
    auto const rc_value = spaced_kmer_cast_unchecked<E, L>(rc_raw);
    if constexpr (
        std::invocable<Callback, std::size_t, std::size_t, Value const&, Value const&, SV>
    ) {
        callback(pos, mask_idx, fw_value, rc_value, strand_validity);
    } else if constexpr (
        SingleMask && std::invocable<Callback, std::size_t, Value const&, Value const&, SV>
    ) {
        callback(pos, fw_value, rc_value, strand_validity);
    } else if constexpr (SingleMask && std::invocable<Callback, Value const&, Value const&, SV>) {
        callback(fw_value, rc_value, strand_validity);
    } else if constexpr (SingleMask) {
        static_assert(
            SpacedKmerFwRcStrandValidityCallback<Callback, E, L, SingleMask>,
            "Callback must be callable as callback(pos, mask_idx, fw_value, rc_value, "
            "strand_validity), callback(pos, fw_value, rc_value, strand_validity), or "
            "callback(fw_value, rc_value, strand_validity)."
        );
    } else {
        static_assert(
            SpacedKmerFwRcStrandValidityCallback<Callback, E, L, SingleMask>,
            "Callback must be callable as callback(pos, mask_idx, fw_value, rc_value, "
            "strand_validity). The shorthands without mask_idx are only available for a single "
            "mask (known at compile time), since with multiple masks the mask index must be "
            "explicit."
        );
    }
}

/**
 * @brief Invoke a fw_rc spaced k-mer extraction callback with a vector of the forward spaced
 * k-mers of one mask at consecutive positions and the vector of their reverse complement strands.
 *
 * Accepts `callback(pos, mask_idx, fw_spaced_kmers, rc_spaced_kmers, valid_count)`, and, when
 * `SingleMask` is true, also the shorthand `callback(pos, fw_spaced_kmers, rc_spaced_kmers,
 * valid_count)`, see SpacedKmerFwRcVectorCallback. Lane `j` of both vectors belongs to the
 * position `pos + j`, for `j < valid_count`, as for invoke_spaced_kmer_vector_callback().
 */
template <Encoding E, Layout L, SimdArch Simd, bool SingleMask, typename Callback>
FISK_ALWAYS_INLINE
inline void invoke_spaced_kmer_fw_rc_vector_callback(
    Callback&& callback, std::size_t mask_idx, std::size_t pos,
    SpacedKmerVector<E, L, Simd> fw_spaced_kmers, SpacedKmerVector<E, L, Simd> rc_spaced_kmers,
    std::size_t valid_count
) {
    check_callback_parameters<Callback>();
    using V = SpacedKmerVector<E, L, Simd>;
    if constexpr (std::invocable<Callback, std::size_t, std::size_t, V, V, std::size_t>) {
        callback(pos, mask_idx, fw_spaced_kmers, rc_spaced_kmers, valid_count);
    } else if constexpr (SingleMask && std::invocable<Callback, std::size_t, V, V, std::size_t>) {
        callback(pos, fw_spaced_kmers, rc_spaced_kmers, valid_count);
    } else {
        static_assert(
            SpacedKmerFwRcVectorCallback<Callback, E, L, Simd, SingleMask>,
            "Callback must be callable as callback(pos, mask_idx, fw_spaced_kmers, "
            "rc_spaced_kmers, valid_count), or, for a single mask, as callback(pos, "
            "fw_spaced_kmers, rc_spaced_kmers, valid_count)."
        );
    }
}

/**
 * @brief Invoke a fw_rc spaced k-mer extraction callback with a vector of the forward spaced
 * k-mers of one mask at consecutive positions, the vector of their reverse complement strands, and
 * the valid lanes of each.
 *
 * Accepts `callback(pos, mask_idx, fw_spaced_kmers, rc_spaced_kmers, fw_lanes, rc_lanes)`, and,
 * when `SingleMask` is true, also the shorthand without `mask_idx`, see
 * SpacedKmerFwRcVectorValidLanesCallback. Lane `j` of both vectors belongs to the position
 * `pos + j`; the forward spaced k-mer in it is valid if bit `j` of `fw_lanes.bits` is set, and the
 * rc one if bit `j` of `rc_lanes.bits` is.
 */
template <Encoding E, Layout L, SimdArch Simd, bool SingleMask, typename Callback>
FISK_ALWAYS_INLINE
inline void invoke_spaced_kmer_fw_rc_vector_valid_lanes_callback(
    Callback&& callback, std::size_t mask_idx, std::size_t pos,
    SpacedKmerVector<E, L, Simd> fw_spaced_kmers, SpacedKmerVector<E, L, Simd> rc_spaced_kmers,
    SimdVectorValidLanes<Simd> fw_lanes, SimdVectorValidLanes<Simd> rc_lanes
) {
    check_callback_parameters<Callback>();
    using V = SpacedKmerVector<E, L, Simd>;
    using Lanes = SimdVectorValidLanes<Simd>;
    if constexpr (std::invocable<Callback, std::size_t, std::size_t, V, V, Lanes, Lanes>) {
        callback(pos, mask_idx, fw_spaced_kmers, rc_spaced_kmers, fw_lanes, rc_lanes);
    } else if constexpr (SingleMask && std::invocable<Callback, std::size_t, V, V, Lanes, Lanes>) {
        callback(pos, fw_spaced_kmers, rc_spaced_kmers, fw_lanes, rc_lanes);
    } else {
        static_assert(
            SpacedKmerFwRcVectorValidLanesCallback<Callback, E, L, Simd, SingleMask>,
            "Callback must be callable as callback(pos, mask_idx, fw_spaced_kmers, "
            "rc_spaced_kmers, fw_lanes, rc_lanes), or, for a single mask, as callback(pos, "
            "fw_spaced_kmers, rc_spaced_kmers, fw_lanes, rc_lanes)."
        );
    }
}

} // namespace detail

// -------------------------------------------------------------------------------------------------
//     Canonical K-mers
// -------------------------------------------------------------------------------------------------

// The canonical extraction runs the fw_rc extraction with one of the callbacks below, which takes
// the k-mers of both strands, and calls the callback of the caller in a form of the forward
// extraction, with the canonical k-mer, the smaller of the two as unsigned 64-bit values, in place
// of the forward k-mer. For spaced k-mers from checked input, where the strands can differ in
// their validity, see StrandValidity, `Validity` selects the positions to call back for, see
// CanonicalValidity: with kBothStrands, the positions where both strands are valid, and with
// kEitherStrand, those where at least one is, with the smaller of the valid ones, that is, the one
// valid strand alone where only one is. The vector forms do the same per lane: the valid lanes are
// those of both strands or of either, and lane `j` of the canonical vector is the minimum of the
// lanes `j` of the two vectors, each replaced by the other where it is not valid, so that a lane
// where only one strand is valid holds that strand twice.
//
// Each callback takes the full form of the fw_rc extraction, with `pos` and `mask_idx`, which every
// fw_rc extraction function accepts, and leaves the choice of the form of the caller's callback,
// including the shorthands of a single mask, to the invoke_*() functions above. The callbacks hold
// a reference to that of the caller, and are made and used within one call of an extraction.

namespace detail {

/**
 * @brief The callback of the fw_rc extraction of single k-mers that calls `callback`, see
 * KmerCallback, with the canonical k-mer of each pair, see above.
 */
template <Encoding E, Layout L, typename Callback>
FISK_ALWAYS_INLINE
inline auto kmer_canonical_callback(Callback& callback)
{
    using K = Kmer<E, L>;
    return [&callback](
        std::size_t pos, K const& fw_kmer, K const& rc_kmer
    ) FISK_ALWAYS_INLINE_LAMBDA {
        invoke_kmer_callback<E, L>(callback, pos, std::min(fw_kmer.value, rc_kmer.value));
    };
}

/**
 * @brief The callback of the fw_rc extraction of vectors of k-mers that calls `callback`, see
 * KmerVectorCallback and KmerVectorValidLanesCallback, with the vector of the canonical k-mers of
 * each pair of vectors, see above, and their count of k-mers or valid lanes, which hold for both
 * strands.
 */
template <Encoding E, Layout L, SimdArch Simd, typename Callback>
FISK_ALWAYS_INLINE
inline auto kmer_canonical_vector_callback(Callback& callback)
{
    using V = KmerVector<E, L, Simd>;
    return [&callback]<typename Valid>(
        std::size_t pos, V fw_kmers, V rc_kmers, Valid valid
    ) FISK_ALWAYS_INLINE_LAMBDA -> void
        requires std::same_as<Valid, std::size_t> || std::same_as<Valid, SimdVectorValidLanes<Simd>>
    {
        auto const kmers = kmer_vector_cast_unchecked<E, L, Simd>(
            Simd::min_lanes(fw_kmers.value, rc_kmers.value)
        );
        if constexpr (std::same_as<Valid, std::size_t>) {
            invoke_kmer_vector_callback(callback, pos, kmers, valid);
        } else {
            invoke_kmer_vector_valid_lanes_callback(callback, pos, kmers, valid);
        }
    };
}

/**
 * @brief The callback of the fw_rc extraction of single spaced k-mers from unchecked input that
 * calls `callback`, see SpacedKmerCallback, with the canonical spaced k-mer of each pair, see
 * above.
 */
template <Encoding E, Layout L, bool SingleMask, typename Callback>
FISK_ALWAYS_INLINE
inline auto spaced_kmer_canonical_callback(Callback& callback)
{
    using K = SpacedKmer<E, L>;
    return [&callback](
        std::size_t pos, std::size_t mask_idx, K const& fw_spaced_kmer, K const& rc_spaced_kmer
    ) FISK_ALWAYS_INLINE_LAMBDA {
        invoke_spaced_kmer_callback<E, L, SingleMask>(
            callback, mask_idx, pos, std::min(fw_spaced_kmer.value, rc_spaced_kmer.value)
        );
    };
}

/**
 * @brief The callback of the fw_rc extraction of single spaced k-mers from checked input that
 * calls `callback`, see SpacedKmerCallback, with the canonical spaced k-mer of each pair whose
 * strands are valid as `Validity` asks, see above.
 */
template <
    Encoding E, Layout L, bool SingleMask, CanonicalValidity Validity, typename Callback
>
FISK_ALWAYS_INLINE
inline auto spaced_kmer_canonical_strand_validity_callback(Callback& callback)
{
    using K = SpacedKmer<E, L>;
    return [&callback](
        std::size_t pos, std::size_t mask_idx, K const& fw_spaced_kmer, K const& rc_spaced_kmer,
        StrandValidity strand_validity
    ) FISK_ALWAYS_INLINE_LAMBDA {
        std::uint64_t const fw = fw_spaced_kmer.value;
        std::uint64_t const rc = rc_spaced_kmer.value;
        if constexpr (Validity == CanonicalValidity::kBothStrands) {
            if (strand_validity.both_strands_valid()) {
                invoke_spaced_kmer_callback<E, L, SingleMask>(
                    callback, mask_idx, pos, std::min(fw, rc)
                );
            }
        } else if constexpr (Validity == CanonicalValidity::kEitherStrand) {
            // The fw_rc extraction calls back where at least one strand is valid.
            invoke_spaced_kmer_callback<E, L, SingleMask>(
                callback, mask_idx, pos, std::min(
                    strand_validity.fw_strand_valid() ? fw : rc,
                    strand_validity.rc_strand_valid() ? rc : fw
                )
            );
        } else {
            static_assert(
                dependent_false_v<Validity>,
                "Unhandled CanonicalValidity in spaced_kmer_canonical_strand_validity_callback()"
            );
        }
    };
}

/**
 * @brief The callback of the fw_rc extraction of vectors of spaced k-mers from unchecked input
 * that calls `callback`, see SpacedKmerVectorCallback, with the vector of the canonical spaced
 * k-mers of each pair of vectors, see above.
 */
template <Encoding E, Layout L, SimdArch Simd, bool SingleMask, typename Callback>
FISK_ALWAYS_INLINE
inline auto spaced_kmer_canonical_vector_callback(Callback& callback)
{
    using V = SpacedKmerVector<E, L, Simd>;
    return [&callback](
        std::size_t pos, std::size_t mask_idx, V fw_spaced_kmers, V rc_spaced_kmers,
        std::size_t valid_count
    ) FISK_ALWAYS_INLINE_LAMBDA {
        invoke_spaced_kmer_vector_callback<E, L, Simd, SingleMask>(
            callback, mask_idx, pos, spaced_kmer_vector_cast_unchecked<E, L, Simd>(
                Simd::min_lanes(fw_spaced_kmers.value, rc_spaced_kmers.value)
            ), valid_count
        );
    };
}

/**
 * @brief The callback of the fw_rc extraction of vectors of spaced k-mers from checked input that
 * calls `callback`, see SpacedKmerVectorValidLanesCallback, with the vector of the canonical
 * spaced k-mers of each pair of vectors and the lanes whose strands are valid as `Validity` asks,
 * see above.
 */
template <
    Encoding E, Layout L, SimdArch Simd, bool SingleMask, CanonicalValidity Validity,
    typename Callback
>
FISK_ALWAYS_INLINE
inline auto spaced_kmer_canonical_vector_valid_lanes_callback(Callback& callback)
{
    using V = SpacedKmerVector<E, L, Simd>;
    using Lanes = SimdVectorValidLanes<Simd>;
    return [&callback](
        std::size_t pos, std::size_t mask_idx, V fw_spaced_kmers, V rc_spaced_kmers,
        Lanes fw_lanes, Lanes rc_lanes
    ) FISK_ALWAYS_INLINE_LAMBDA {
        auto const fw = fw_spaced_kmers.value;
        auto const rc = rc_spaced_kmers.value;
        if constexpr (Validity == CanonicalValidity::kBothStrands) {
            invoke_spaced_kmer_vector_valid_lanes_callback<E, L, Simd, SingleMask>(
                callback, mask_idx, pos,
                spaced_kmer_vector_cast_unchecked<E, L, Simd>(Simd::min_lanes(fw, rc)),
                Lanes{fw_lanes.bits & rc_lanes.bits}
            );
        } else if constexpr (Validity == CanonicalValidity::kEitherStrand) {
            invoke_spaced_kmer_vector_valid_lanes_callback<E, L, Simd, SingleMask>(
                callback, mask_idx, pos, spaced_kmer_vector_cast_unchecked<E, L, Simd>(
                    Simd::min_lanes(
                        Simd::select_lanes(fw_lanes.lane_mask(), fw, rc),
                        Simd::select_lanes(rc_lanes.lane_mask(), rc, fw)
                    )
                ),
                Lanes{fw_lanes.bits | rc_lanes.bits}
            );
        } else {
            static_assert(
                dependent_false_v<Validity>,
                "Unhandled CanonicalValidity in spaced_kmer_canonical_vector_valid_lanes_callback()"
            );
        }
    };
}

} // namespace detail

// =================================================================================================
//     Valid Lanes of K-mer Vectors
// =================================================================================================

namespace detail {

// Call `func` with the single k-mer or spaced k-mer `raw` of a vector `V`, with or without `pos`.
template <KmerVectorType V, typename Func>
FISK_ALWAYS_INLINE
inline void invoke_kmer_vector_lane_callback(Func& func, std::size_t pos, std::uint64_t raw)
{
    check_callback_parameters<Func>();
    using K = typename V::kmer_type;
    K const kmer{raw};
    if constexpr (std::invocable<Func&, std::size_t, K const&>) {
        func(pos, kmer);
    } else {
        func(kmer);
    }
}

// Copy the lanes of a vector of k-mers or spaced k-mers into `words`. Clang 16 and older (but
// not Apple Clang) crash in their SLP vectorizer on some loops that sum the lanes of these
// vectors, for several vectors per iteration; there, an empty asm keeps the lanes in memory,
// which avoids that.
template <KmerVectorType V>
FISK_ALWAYS_INLINE
inline void copy_kmer_vector_lanes(V const& kmers, std::uint64_t (&words)[V::lanes])
{
    std::memcpy(words, &kmers.value, sizeof(words));
    #if defined(__clang__) && !defined(__apple_build_version__) && __clang_major__ <= 16
    __asm__ volatile("" : "+m"(words));
    #endif
}

} // namespace detail

/**
 * @brief Call `func` with each of the first `valid_count` k-mers of a vector of k-mers or spaced
 * k-mers, in lane order, as handed out by for_each_kmer_packed_unchecked_bytewise_simd() or
 * for_each_spaced_kmer_packed_unchecked_bytewise_simd().
 *
 * `func` takes single k-mers or spaced k-mers, as `func(pos, kmer)` or `func(kmer)`, see
 * KmerVectorLaneCallback, where the k-mer in lane `j` starts at `pos + j`.
 */
template <KmerVectorType V, typename Func>
    requires KmerVectorLaneCallback<Func, V>
FISK_ALWAYS_INLINE
inline void for_each_valid_lane(std::size_t pos, V kmers, std::size_t valid_count, Func&& func)
{
    assert(valid_count <= V::lanes);
    std::uint64_t words[V::lanes];
    detail::copy_kmer_vector_lanes(kmers, words);
    for (std::size_t j = 0; j < valid_count; ++j) {
        detail::invoke_kmer_vector_lane_callback<V>(func, pos + j, words[j]);
    }
}

/**
 * @brief Call `func` with each valid k-mer or spaced k-mer of a vector, in lane order, as handed
 * out by for_each_kmer_packed_checked_bytewise_simd() or
 * for_each_spaced_kmer_ascii_checked_rolling_simd().
 *
 * As the overload for a count of valid lanes, for the k-mers in the lanes whose bits are set in
 * `valid_lanes.bits`.
 */
template <KmerVectorType V, typename Func>
    requires KmerVectorLaneCallback<Func, V>
FISK_ALWAYS_INLINE
inline void for_each_valid_lane(
    std::size_t pos, V kmers, SimdVectorValidLanes<typename V::simd> valid_lanes, Func&& func
) {
    std::uint64_t words[V::lanes];
    detail::copy_kmer_vector_lanes(kmers, words);
    std::uint64_t const bits = valid_lanes.bits;

    // A loop with a fixed count over all lanes, which tests the bit of each, rather than a loop
    // over the set bits, whose number of iterations depends on the valid lanes.
    for (std::size_t j = 0; j < V::lanes; ++j) {
        if ((bits >> j) & 1u) {
            detail::invoke_kmer_vector_lane_callback<V>(func, pos + j, words[j]);
        }
    }
}

/**
 * @brief Store the valid k-mers or spaced k-mers of a vector at `out`, in lane order, and return
 * how many were stored.
 *
 * `valid` is the count of valid lanes or the SimdVectorValidLanes that the vector was handed out
 * with, see for_each_valid_lane(). `out` must have room for `V::lanes` k-mers. The positions are
 * not stored: with a count, the stored k-mer `i` starts at `pos + i`, but valid lanes can leave
 * gaps, so for their positions, use for_each_valid_lane() with `func(pos, kmer)` instead.
 */
template <KmerVectorType V, typename Valid>
    requires std::same_as<Valid, std::size_t> ||
             std::same_as<Valid, SimdVectorValidLanes<typename V::simd>>
inline std::size_t store_valid_lanes(
    V kmers, Valid valid, typename V::kmer_type* out
) noexcept {
    using K = typename V::kmer_type;
    std::size_t count = 0;
    for_each_valid_lane(0, kmers, valid, [&](K const& kmer) FISK_ALWAYS_INLINE_LAMBDA {
        out[count++] = kmer;
    });
    return count;
}

// -------------------------------------------------------------------------------------------------
//     Forward and Reverse Complement
// -------------------------------------------------------------------------------------------------

namespace detail {

// Call `func` with the single k-mers or spaced k-mers `fw_raw` and `rc_raw` of a pair of vectors
// `V`, with or without `pos`, followed by the StrandValidity, if given.
template <KmerVectorType V, typename Func, typename... Validity>
FISK_ALWAYS_INLINE
inline void invoke_kmer_fw_rc_vector_lane_callback(
    Func& func, std::size_t pos, std::uint64_t fw_raw, std::uint64_t rc_raw,
    Validity... strand_validity
) {
    check_callback_parameters<Func>();
    using K = typename V::kmer_type;
    K const fw_kmer{fw_raw};
    K const rc_kmer{rc_raw};
    if constexpr (std::invocable<Func&, std::size_t, K const&, K const&, Validity...>) {
        func(pos, fw_kmer, rc_kmer, strand_validity...);
    } else {
        func(fw_kmer, rc_kmer, strand_validity...);
    }
}

} // namespace detail

/**
 * @brief Call `func` with each of the first `valid_count` pairs of k-mers or spaced k-mers of a
 * forward vector and its reverse complement vector, in lane order, as handed out by the fw_rc
 * extraction functions for unchecked input.
 *
 * `func` takes the single k-mers or spaced k-mers of both strands, as
 * `func(pos, fw_kmer, rc_kmer)` or `func(fw_kmer, rc_kmer)`, see KmerFwRcVectorLaneCallback, where
 * lane `j` of both vectors belongs to the position `pos + j`, as for_each_valid_lane() does for
 * one vector.
 */
template <KmerVectorType V, typename Func>
    requires KmerFwRcVectorLaneCallback<Func, V>
FISK_ALWAYS_INLINE
inline void for_each_valid_lane_fw_rc(
    std::size_t pos, V fw_kmers, V rc_kmers, std::size_t valid_count, Func&& func
) {
    assert(valid_count <= V::lanes);
    std::uint64_t fw_words[V::lanes];
    std::uint64_t rc_words[V::lanes];
    detail::copy_kmer_vector_lanes(fw_kmers, fw_words);
    detail::copy_kmer_vector_lanes(rc_kmers, rc_words);
    for (std::size_t j = 0; j < valid_count; ++j) {
        detail::invoke_kmer_fw_rc_vector_lane_callback<V>(func, pos + j, fw_words[j], rc_words[j]);
    }
}

/**
 * @brief Call `func` with each valid pair of k-mers of a forward vector and its reverse complement
 * vector, in lane order, as handed out by the fw_rc extraction functions of contiguous k-mers for
 * checked input.
 *
 * As the overload for a count of valid lanes, for the pairs in the lanes whose bits are set in
 * `valid_lanes.bits`, which holds for both strands.
 */
template <KmerVectorType V, typename Func>
    requires KmerFwRcVectorLaneCallback<Func, V>
FISK_ALWAYS_INLINE
inline void for_each_valid_lane_fw_rc(
    std::size_t pos, V fw_kmers, V rc_kmers, SimdVectorValidLanes<typename V::simd> valid_lanes,
    Func&& func
) {
    std::uint64_t fw_words[V::lanes];
    std::uint64_t rc_words[V::lanes];
    detail::copy_kmer_vector_lanes(fw_kmers, fw_words);
    detail::copy_kmer_vector_lanes(rc_kmers, rc_words);
    std::uint64_t const bits = valid_lanes.bits;

    // A loop with a fixed count over all lanes, as in for_each_valid_lane().
    for (std::size_t j = 0; j < V::lanes; ++j) {
        if ((bits >> j) & 1u) {
            detail::invoke_kmer_fw_rc_vector_lane_callback<V>(
                func, pos + j, fw_words[j], rc_words[j]
            );
        }
    }
}

/**
 * @brief Call `func` with each pair of spaced k-mers of a forward vector and its reverse
 * complement vector in which at least one strand is valid, in lane order, with the strands that
 * are valid, as handed out by the fw_rc extraction functions of spaced k-mers for checked input.
 *
 * As the overload for one set of valid lanes, for the pairs in the lanes whose bits are set in
 * `fw_lanes.bits` or `rc_lanes.bits`. `func` takes the StrandValidity of each pair as well, as
 * `func(pos, fw_kmer, rc_kmer, strand_validity)` or `func(fw_kmer, rc_kmer, strand_validity)`,
 * see KmerFwRcVectorLaneStrandValidityCallback.
 */
template <KmerVectorType V, typename Func>
    requires KmerFwRcVectorLaneStrandValidityCallback<Func, V>
FISK_ALWAYS_INLINE
inline void for_each_valid_lane_fw_rc(
    std::size_t pos, V fw_kmers, V rc_kmers, SimdVectorValidLanes<typename V::simd> fw_lanes,
    SimdVectorValidLanes<typename V::simd> rc_lanes, Func&& func
) {
    std::uint64_t fw_words[V::lanes];
    std::uint64_t rc_words[V::lanes];
    detail::copy_kmer_vector_lanes(fw_kmers, fw_words);
    detail::copy_kmer_vector_lanes(rc_kmers, rc_words);
    std::uint64_t const fw_bits = fw_lanes.bits;
    std::uint64_t const rc_bits = rc_lanes.bits;
    for (std::size_t j = 0; j < V::lanes; ++j) {
        auto const strand_bits = static_cast<std::uint8_t>(
            ((fw_bits >> j) & 1u) * StrandValidity::kFwStrandValid |
            ((rc_bits >> j) & 1u) * StrandValidity::kRcStrandValid
        );
        if (strand_bits != 0) {
            detail::invoke_kmer_fw_rc_vector_lane_callback<V>(
                func, pos + j, fw_words[j], rc_words[j], StrandValidity{strand_bits}
            );
        }
    }
}

// =================================================================================================
//     Callback Overload Sets
// =================================================================================================

/**
 * @brief A callback made of several callables, such as lambdas, with the `operator()` of each.
 *
 * For instance, a callback for single k-mers and one for vectors of k-mers, for the extraction
 * functions that hand vectors to callbacks that take them, see for_each_kmer():
 *
 *     auto callback = callback_overload{
 *         [&](std::size_t pos, KmerAcgtMsb kmer) { ... },
 *         [&](std::size_t pos, auto kmers, auto valid) { ... }
 *     };
 */
template <typename... Fs>
struct callback_overload : Fs...
{
    // Each part on its own, see check_callback_parameters(): the overload set as a whole has no
    // single `operator()`.
    static_assert(
        (!detail::callback_has_narrow_parameters<Fs>() && ...),
        "Callback parameters for positions, mask indices, and counts must be 64-bit integers, "
        "such as std::size_t: a narrower type would truncate them."
    );

    using Fs::operator()...;
};

// Deduction guide, for compilers without the deduction for aggregates of C++20, such as Clang
// before 17.
template <typename... Fs>
callback_overload(Fs...) -> callback_overload<Fs...>;

} // namespace fisk
