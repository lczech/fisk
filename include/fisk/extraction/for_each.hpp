#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <type_traits>

#include "fisk/core/kmer_callback.hpp"
#include "fisk/core/types.hpp"
#include "fisk/extraction/estimate.hpp"
#include "fisk/extraction/kmer_estimate.hpp"
#include "fisk/extraction/spaced_kmer_estimate.hpp"
#include "fisk/extraction/spaced_kmer_mask_forms.hpp"

namespace fisk {

// =================================================================================================
//     For Each K-mer
// =================================================================================================

// The k-mer extraction with the estimate: the algorithm that is likely the fastest by what this
// build and CPU support, see KmerEstimate. Each overload takes one kind of input; the
// internal functions do the work for all of them.

namespace detail {

template <InputFormat I, InputCheck C, Encoding E, Layout L, typename Seq, typename Callback>
FISK_ALWAYS_INLINE inline void for_each_kmer_estimate(
    Seq const& seq, std::size_t k, Callback& callback
) {
    using Preference = typename KmerEstimate<I, C, E, L>::type;
    visit_estimate<Preference>([&](auto const& candidate) FISK_ALWAYS_INLINE_LAMBDA {
        candidate.run(k, seq, callback);
    });
}

template <InputFormat I, InputCheck C, Encoding E, Layout L>
inline std::string for_each_kmer_estimate_name()
{
    using Preference = typename KmerEstimate<I, C, E, L>::type;
    return visit_estimate<Preference>([](auto const& candidate) {
        return std::remove_cvref_t<decltype(candidate)>::name();
    });
}

} // namespace detail

/**
 * @brief Call `callback` with each k-mer of `seq`, with the algorithm that is likely the fastest on
 * this hardware.
 *
 * One call, with the choices that change the result as template arguments, and the algorithm
 * chosen by what this build and CPU support, the estimate: the SIMD loop of the widest SIMD arch
 * of the build of AVX2, SSE2, and Neon, where the CPU has it, else the scalar loop, see
 * CandidateSimdArchs:
 *
 *     using namespace fisk;
 *     for_each_kmer<InputCheck::kChecked, Encoding::kACGT, Layout::kMSB>(
 *         seq, 31, [&](std::size_t pos, KmerAcgtMsb kmer) { ... }
 *     );
 *
 * The overloads for packed input take the Encoding, Layout, and InputCheck from the type of the
 * sequence. for_each_kmer_algorithm_name() names the algorithm. To call another algorithm, see the
 * functions in kmer_extract/, such as for_each_kmer_ascii_checked_chunked_scalar().
 *
 * The callback takes single k-mers, as `callback(pos, kmer)` or `callback(kmer)`, see
 * KmerCallback. It can in addition take the vectors of k-mers of the SIMD algorithms, see
 * KmerVectorCallback and KmerVectorValidLanesCallback, for instance as a callback_overload, or a
 * struct with several `operator()`. The SIMD algorithms then hand it their vectors, and else their
 * k-mers one by one; for the vectors of AVX512, call its functions directly, see
 * CandidateSimdArchs. Positions and counts are std::size_t, as sequences can exceed 2^32
 * nucleotides: a callback that takes them as a narrower integer, such as `int`, fails to compile,
 * where its type tells its parameter types, which a lambda with an `auto` parameter and a struct
 * with several `operator()` do not; take std::size_t (or `auto`) there as well. The callback is a
 * template parameter, so that it can be inlined into the loop; each callback type compiles all
 * algorithms that the estimate can choose.
 *
 * The k-mers are handed out in order of their positions. The function can run on several threads
 * at once; ASCII input is packed chunk by chunk into a buffer per thread, see
 * ascii_chunked_buffer(). For ASCII input, the callback hence must not call a function that uses
 * this buffer, such as this one; the functions in kmer_extract/ take a buffer of the caller for
 * nested calls.
 *
 * @tparam C InputCheck: kChecked skips the k-mers with invalid characters; kUnchecked trusts the
 *         input to be valid.
 * @tparam E Encoding of the k-mers.
 * @tparam L Layout of the k-mers.
 * @throws std::invalid_argument if `k` is not in [1, 32].
 */
template <InputCheck C, Encoding E, Layout L, typename Callback>
    requires KmerCallback<std::remove_reference_t<Callback>&, E, L>
FISK_ALWAYS_INLINE inline void for_each_kmer(
    std::string_view seq, std::size_t k, Callback&& callback
) {
    detail::for_each_kmer_estimate<InputFormat::kAscii, C, E, L>(seq, k, callback);
}

/**
 * @brief Call `callback` with each k-mer of a PackedSequence.
 *
 * @see for_each_kmer(std::string_view, std::size_t, Callback&&) for ASCII input.
 */
template <InputCheck C = InputCheck::kUnchecked, Encoding E, Layout L, typename Callback>
    requires KmerCallback<std::remove_reference_t<Callback>&, E, L>
FISK_ALWAYS_INLINE inline void for_each_kmer(
    PackedSequence<E, L> const& seq, std::size_t k, Callback&& callback
) {
    detail::packed_sequence_unchecked_assert<C>();
    detail::for_each_kmer_estimate<InputFormat::kPacked, InputCheck::kUnchecked, E, L>(
        seq, k, callback
    );
}

/**
 * @brief Call `callback` with each valid k-mer of a PackedSequenceWithValidity.
 *
 * @see for_each_kmer(std::string_view, std::size_t, Callback&&) for ASCII input.
 */
template <InputCheck C = InputCheck::kChecked, Encoding E, Layout L, typename Callback>
    requires KmerCallback<std::remove_reference_t<Callback>&, E, L>
FISK_ALWAYS_INLINE inline void for_each_kmer(
    PackedSequenceWithValidity<E, L> const& seq, std::size_t k, Callback&& callback
) {
    detail::packed_sequence_checked_assert<C>();
    detail::for_each_kmer_estimate<InputFormat::kPacked, InputCheck::kChecked, E, L>(
        seq, k, callback
    );
}

/**
 * @brief The name of the algorithm that for_each_kmer() runs with these arguments, which are
 * not used otherwise: the name of the k-mer extraction function, followed by the SIMD arch, such
 * as "for_each_kmer_ascii_checked_chunked_simd_avx2". The same for all callbacks.
 */
template <InputCheck C, Encoding E, Layout L>
inline std::string for_each_kmer_algorithm_name(std::string_view, std::size_t)
{
    return detail::for_each_kmer_estimate_name<InputFormat::kAscii, C, E, L>();
}

template <InputCheck C = InputCheck::kUnchecked, Encoding E, Layout L>
inline std::string for_each_kmer_algorithm_name(PackedSequence<E, L> const&, std::size_t)
{
    detail::packed_sequence_unchecked_assert<C>();
    return detail::for_each_kmer_estimate_name<
        InputFormat::kPacked, InputCheck::kUnchecked, E, L
    >();
}

template <InputCheck C = InputCheck::kChecked, Encoding E, Layout L>
inline std::string for_each_kmer_algorithm_name(
    PackedSequenceWithValidity<E, L> const&, std::size_t
) {
    detail::packed_sequence_checked_assert<C>();
    return detail::for_each_kmer_estimate_name<InputFormat::kPacked, InputCheck::kChecked, E, L>();
}

// =================================================================================================
//     For Each K-mer, Forward and Reverse Complement
// =================================================================================================

// The extraction of the k-mers of both strands, and of the canonical k-mers, with the estimate,
// see KmerFwRcEstimate, as for for_each_kmer().

namespace detail {

template <
    InputFormat I, InputCheck C, Encoding E, Layout L, bool Canonical, typename Seq,
    typename Callback
>
FISK_ALWAYS_INLINE inline void for_each_kmer_fw_rc_estimate(
    Seq const& seq, std::size_t k, Callback& callback
) {
    using Preference = typename KmerFwRcEstimate<I, C, E, L, Canonical>::type;
    visit_estimate<Preference>([&](auto const& candidate) FISK_ALWAYS_INLINE_LAMBDA {
        candidate.run(k, seq, callback);
    });
}

template <InputFormat I, InputCheck C, Encoding E, Layout L, bool Canonical>
inline std::string for_each_kmer_fw_rc_estimate_name()
{
    using Preference = typename KmerFwRcEstimate<I, C, E, L, Canonical>::type;
    return visit_estimate<Preference>([](auto const& candidate) {
        return std::remove_cvref_t<decltype(candidate)>::name();
    });
}

} // namespace detail

/**
 * @brief Call `callback` with each k-mer of `seq` and its reverse complement, with the algorithm
 * that is likely the fastest on this hardware.
 *
 * As for_each_kmer(), with the k-mers of both strands: the estimate chooses the same input, loop,
 * and SIMD arch as for for_each_kmer(), and runs the function of both strands of that loop, such as
 * for_each_kmer_fw_rc_ascii_checked_chunked_simd(), see KmerFwRcEstimate:
 *
 *     using namespace fisk;
 *     for_each_kmer_fw_rc<InputCheck::kChecked, Encoding::kACGT, Layout::kMSB>(
 *         seq, 31, [&](std::size_t pos, KmerAcgtMsb fw_kmer, KmerAcgtMsb rc_kmer) { ... }
 *     );
 *
 * The overloads for packed input take the Encoding, Layout, and InputCheck from the type of the
 * sequence. for_each_kmer_fw_rc_algorithm_name() names the algorithm.
 *
 * The callback takes the single k-mers of both strands, as `callback(pos, fw_kmer, rc_kmer)` or
 * `callback(fw_kmer, rc_kmer)`, where `rc_kmer` is the reverse complement of `fw_kmer`, see
 * KmerFwRcCallback. It can in addition take the pairs of vectors of the SIMD algorithms, see
 * KmerFwRcVectorCallback and KmerFwRcVectorValidLanesCallback. The SIMD algorithms then hand it
 * their vectors, and else their pairs of k-mers one by one, see for_each_valid_lane_fw_rc(). A
 * k-mer and its reverse complement cover the same nucleotides, so that from checked input, both
 * are valid or neither. Positions and counts are std::size_t, and the callback is compiled for
 * each algorithm that the estimate can choose, see for_each_kmer().
 *
 * The pairs are handed out in order of the positions of the forward k-mers. The function can run
 * on several threads at once; ASCII input is packed chunk by chunk into a buffer per thread, see
 * ascii_chunked_buffer(), and the complement of each chunk is built into another, see
 * complement_chunk_buffer(). The callback hence must not call a function that uses these
 * buffers, such as this one; the functions in kmer_extract/ take buffers of the caller for nested
 * calls.
 *
 * @tparam C InputCheck: kChecked skips the k-mers with invalid characters; kUnchecked trusts the
 *         input to be valid.
 * @tparam E Encoding of the k-mers.
 * @tparam L Layout of the k-mers.
 * @throws std::invalid_argument if `k` is not in [1, 32].
 */
template <InputCheck C, Encoding E, Layout L, typename Callback>
    requires KmerFwRcCallback<std::remove_reference_t<Callback>&, E, L>
FISK_ALWAYS_INLINE inline void for_each_kmer_fw_rc(
    std::string_view seq, std::size_t k, Callback&& callback
) {
    detail::for_each_kmer_fw_rc_estimate<InputFormat::kAscii, C, E, L, false>(seq, k, callback);
}

/**
 * @brief Call `callback` with each k-mer of a PackedSequence and its reverse complement.
 *
 * @see for_each_kmer_fw_rc(std::string_view, std::size_t, Callback&&) for ASCII input.
 */
template <InputCheck C = InputCheck::kUnchecked, Encoding E, Layout L, typename Callback>
    requires KmerFwRcCallback<std::remove_reference_t<Callback>&, E, L>
FISK_ALWAYS_INLINE inline void for_each_kmer_fw_rc(
    PackedSequence<E, L> const& seq, std::size_t k, Callback&& callback
) {
    detail::packed_sequence_unchecked_assert<C>();
    detail::for_each_kmer_fw_rc_estimate<
        InputFormat::kPacked, InputCheck::kUnchecked, E, L, false
    >(seq, k, callback);
}

/**
 * @brief Call `callback` with each valid k-mer of a PackedSequenceWithValidity and its reverse
 * complement.
 *
 * @see for_each_kmer_fw_rc(std::string_view, std::size_t, Callback&&) for ASCII input.
 */
template <InputCheck C = InputCheck::kChecked, Encoding E, Layout L, typename Callback>
    requires KmerFwRcCallback<std::remove_reference_t<Callback>&, E, L>
FISK_ALWAYS_INLINE inline void for_each_kmer_fw_rc(
    PackedSequenceWithValidity<E, L> const& seq, std::size_t k, Callback&& callback
) {
    detail::packed_sequence_checked_assert<C>();
    detail::for_each_kmer_fw_rc_estimate<
        InputFormat::kPacked, InputCheck::kChecked, E, L, false
    >(seq, k, callback);
}

/**
 * @brief The name of the algorithm that for_each_kmer_fw_rc() runs with these arguments, which
 * are not used otherwise: the name of the k-mer extraction function, followed by the SIMD arch,
 * such as "for_each_kmer_fw_rc_ascii_checked_chunked_simd_avx2". The same for all callbacks.
 */
template <InputCheck C, Encoding E, Layout L>
inline std::string for_each_kmer_fw_rc_algorithm_name(std::string_view, std::size_t)
{
    return detail::for_each_kmer_fw_rc_estimate_name<InputFormat::kAscii, C, E, L, false>();
}

template <InputCheck C = InputCheck::kUnchecked, Encoding E, Layout L>
inline std::string for_each_kmer_fw_rc_algorithm_name(PackedSequence<E, L> const&, std::size_t)
{
    detail::packed_sequence_unchecked_assert<C>();
    return detail::for_each_kmer_fw_rc_estimate_name<
        InputFormat::kPacked, InputCheck::kUnchecked, E, L, false
    >();
}

template <InputCheck C = InputCheck::kChecked, Encoding E, Layout L>
inline std::string for_each_kmer_fw_rc_algorithm_name(
    PackedSequenceWithValidity<E, L> const&, std::size_t
) {
    detail::packed_sequence_checked_assert<C>();
    return detail::for_each_kmer_fw_rc_estimate_name<
        InputFormat::kPacked, InputCheck::kChecked, E, L, false
    >();
}

// =================================================================================================
//     For Each Canonical K-mer
// =================================================================================================

/**
 * @brief Call `callback` with the canonical k-mer of each k-mer of `seq`, with the algorithm that
 * is likely the fastest on this hardware.
 *
 * As for_each_kmer_fw_rc(), calling back with the canonical k-mer of each pair, the smaller of the
 * k-mer and its reverse complement as unsigned 64-bit values: the estimate runs the canonical
 * function of the loop of for_each_kmer_fw_rc(), such as
 * for_each_kmer_canonical_ascii_checked_chunked_simd(), see KmerFwRcEstimate:
 *
 *     using namespace fisk;
 *     for_each_kmer_canonical<InputCheck::kChecked, Encoding::kACGT, Layout::kMSB>(
 *         seq, 31, [&](std::size_t pos, KmerAcgtMsb kmer) { ... }
 *     );
 *
 * The callback takes the forms of for_each_kmer(), see KmerCallback, KmerVectorCallback, and
 * KmerVectorValidLanesCallback, with the canonical k-mers, at the positions of the forward k-mers.
 * for_each_kmer_canonical_algorithm_name() names the algorithm. Otherwise as for_each_kmer_fw_rc().
 *
 * @tparam C InputCheck: kChecked skips the k-mers with invalid characters; kUnchecked trusts the
 *         input to be valid.
 * @tparam E Encoding of the k-mers.
 * @tparam L Layout of the k-mers.
 * @throws std::invalid_argument if `k` is not in [1, 32].
 */
template <InputCheck C, Encoding E, Layout L, typename Callback>
    requires KmerCallback<std::remove_reference_t<Callback>&, E, L>
FISK_ALWAYS_INLINE inline void for_each_kmer_canonical(
    std::string_view seq, std::size_t k, Callback&& callback
) {
    detail::for_each_kmer_fw_rc_estimate<InputFormat::kAscii, C, E, L, true>(seq, k, callback);
}

/**
 * @brief Call `callback` with the canonical k-mer of each k-mer of a PackedSequence.
 *
 * @see for_each_kmer_canonical(std::string_view, std::size_t, Callback&&) for ASCII input.
 */
template <InputCheck C = InputCheck::kUnchecked, Encoding E, Layout L, typename Callback>
    requires KmerCallback<std::remove_reference_t<Callback>&, E, L>
FISK_ALWAYS_INLINE inline void for_each_kmer_canonical(
    PackedSequence<E, L> const& seq, std::size_t k, Callback&& callback
) {
    detail::packed_sequence_unchecked_assert<C>();
    detail::for_each_kmer_fw_rc_estimate<
        InputFormat::kPacked, InputCheck::kUnchecked, E, L, true
    >(seq, k, callback);
}

/**
 * @brief Call `callback` with the canonical k-mer of each valid k-mer of a
 * PackedSequenceWithValidity.
 *
 * @see for_each_kmer_canonical(std::string_view, std::size_t, Callback&&) for ASCII input.
 */
template <InputCheck C = InputCheck::kChecked, Encoding E, Layout L, typename Callback>
    requires KmerCallback<std::remove_reference_t<Callback>&, E, L>
FISK_ALWAYS_INLINE inline void for_each_kmer_canonical(
    PackedSequenceWithValidity<E, L> const& seq, std::size_t k, Callback&& callback
) {
    detail::packed_sequence_checked_assert<C>();
    detail::for_each_kmer_fw_rc_estimate<
        InputFormat::kPacked, InputCheck::kChecked, E, L, true
    >(seq, k, callback);
}

/**
 * @brief The name of the algorithm that for_each_kmer_canonical() runs with these arguments,
 * which are not used otherwise, as for for_each_kmer_fw_rc_algorithm_name(), such as
 * "for_each_kmer_canonical_ascii_checked_chunked_simd_avx2".
 */
template <InputCheck C, Encoding E, Layout L>
inline std::string for_each_kmer_canonical_algorithm_name(std::string_view, std::size_t)
{
    return detail::for_each_kmer_fw_rc_estimate_name<InputFormat::kAscii, C, E, L, true>();
}

template <InputCheck C = InputCheck::kUnchecked, Encoding E, Layout L>
inline std::string for_each_kmer_canonical_algorithm_name(
    PackedSequence<E, L> const&, std::size_t
) {
    detail::packed_sequence_unchecked_assert<C>();
    return detail::for_each_kmer_fw_rc_estimate_name<
        InputFormat::kPacked, InputCheck::kUnchecked, E, L, true
    >();
}

template <InputCheck C = InputCheck::kChecked, Encoding E, Layout L>
inline std::string for_each_kmer_canonical_algorithm_name(
    PackedSequenceWithValidity<E, L> const&, std::size_t
) {
    detail::packed_sequence_checked_assert<C>();
    return detail::for_each_kmer_fw_rc_estimate_name<
        InputFormat::kPacked, InputCheck::kChecked, E, L, true
    >();
}

// =================================================================================================
//     For Each Spaced K-mer
// =================================================================================================

// The spaced k-mer extraction with the estimate, see SpacedKmerEstimate, as for
// for_each_kmer().
// The overloads take masks of any Layout `MasksLayout`, so that masks of another Layout than the
// spaced k-mers fail here, with a message, instead of leaving no overload to match. The extraction
// then only runs with matching ones, so that a failed check is the only error.

namespace detail {

template <Layout L, Layout MasksLayout>
inline constexpr void for_each_spaced_kmer_layout_assert()
{
    static_assert(
        MasksLayout == L,
        "The masks are for another Layout than the spaced k-mers. Make them as "
        "SpacedKmerMaskForms<L> with the Layout of the extraction."
    );
}

template <
    InputFormat I, InputCheck C, Encoding E, Layout L, Layout MasksLayout, std::size_t MaxMasks,
    std::size_t MaxSpan, typename Seq, typename Callback
>
FISK_ALWAYS_INLINE inline void for_each_spaced_kmer_estimate(
    Seq const& seq, SpacedKmerMaskForms<MasksLayout, MaxMasks, MaxSpan> const& mask_forms,
    Callback& callback
) {
    for_each_spaced_kmer_layout_assert<L, MasksLayout>();
    if constexpr (MasksLayout == L) {
        using Preference = typename SpacedKmerEstimate<I, C, E, L, MaxMasks>::type;
        visit_estimate<Preference>([&](auto const& candidate) FISK_ALWAYS_INLINE_LAMBDA {
            candidate.run(mask_forms, seq, callback);
        });
    }
}

template <
    InputFormat I, InputCheck C, Encoding E, Layout L, Layout MasksLayout, std::size_t MaxMasks
>
inline std::string for_each_spaced_kmer_estimate_name()
{
    for_each_spaced_kmer_layout_assert<L, MasksLayout>();
    if constexpr (MasksLayout == L) {
        using Preference = typename SpacedKmerEstimate<I, C, E, L, MaxMasks>::type;
        return visit_estimate<Preference>([](auto const& candidate) {
            return std::remove_cvref_t<decltype(candidate)>::name();
        });
    } else {
        return {};
    }
}

} // namespace detail

/**
 * @brief Call `callback` with each spaced k-mer of `seq` for each of the masks of `mask_forms`,
 * with the algorithm that is likely the fastest on this hardware.
 *
 * As for_each_kmer(), for a set of spaced k-mer masks instead of a k-mer size, prepared in all
 * forms of the algorithms, see SpacedKmerMaskForms. The set is prepared once, and can then be used
 * for as many sequences as needed:
 *
 *     using namespace fisk;
 *     SpacedKmerMaskForms<Layout::kMSB> const mask_forms({
 *         "1101101101101101101101101101101",
 *         "1011011011011011011011011011011"
 *     });
 *     for_each_spaced_kmer<InputCheck::kChecked, Encoding::kACGT, Layout::kMSB>(
 *         seq, mask_forms,
 *         [&](std::size_t pos, std::size_t mask_idx, SpacedKmerAcgtMsb kmer) { ... }
 *     );
 *
 * The estimate is the scalar loop with PEXT, unless the CPU is known for a slow PEXT, see
 * pext_likely_fast(), else the SIMD loop with the butterfly bit extraction of the SIMD arch of
 * for_each_kmer(), where the CPU has it, else the scalar loop with the butterfly.
 * for_each_spaced_kmer_algorithm_name() names it. To call another algorithm, see the functions in
 * spaced_kmer_extract/.
 *
 * The callback takes single spaced k-mers, as `callback(pos, mask_idx, spaced_kmer)`. It can in
 * addition take the vectors of the SIMD algorithms, as
 * `callback(pos, mask_idx, spaced_kmers, valid_count)` when unchecked, or
 * `callback(pos, mask_idx, spaced_kmers, valid_lanes)` when checked, see SpacedKmerVectorCallback
 * and SpacedKmerVectorValidLanesCallback. The SIMD algorithms then hand it their vectors, and else
 * their spaced k-mers one by one. As the estimate prefers PEXT, which hands out single spaced
 * k-mers, a callback that takes vectors can be faster with a SIMD algorithm called directly on some
 * CPUs. Positions, mask indices, and counts are std::size_t, see for_each_kmer().
 *
 * The spaced k-mers of each mask are handed out in order of their positions; the order between
 * masks differs between the algorithms: the scalar loops hand out the spaced k-mers of all masks
 * at one position before going on to the next position, while the SIMD loops hand out those of
 * one mask for a whole vector of positions, then those of the next mask for the same positions.
 * As for for_each_kmer(), ASCII input is packed chunk by chunk into a buffer per thread, so that
 * the callback must not call a function that uses this buffer, such as this one, for ASCII input;
 * the functions in spaced_kmer_extract/ take a buffer of the caller for nested calls.
 * The callback is compiled for each algorithm that the estimate can choose, and each number of
 * masks up to the `MaxMasks` of the SpacedKmerMaskForms; a smaller `MaxMasks`, such as the number
 * of masks that are used, hence shortens the compile time.
 *
 * @tparam C InputCheck: kChecked skips the spaced k-mers with invalid characters at the kept
 *         positions; kUnchecked trusts the input to be valid.
 * @tparam E Encoding of the spaced k-mers.
 * @tparam L Layout of the spaced k-mers, and of the masks.
 */
template <
    InputCheck C, Encoding E, Layout L, Layout MasksLayout, std::size_t MaxMasks,
    std::size_t MaxSpan, typename Callback
>
    requires SpacedKmerCallback<std::remove_reference_t<Callback>&, E, L, false>
FISK_ALWAYS_INLINE inline void for_each_spaced_kmer(
    std::string_view seq, SpacedKmerMaskForms<MasksLayout, MaxMasks, MaxSpan> const& mask_forms,
    Callback&& callback
) {
    detail::for_each_spaced_kmer_estimate<InputFormat::kAscii, C, E, L>(seq, mask_forms, callback);
}

/**
 * @brief Call `callback` with each spaced k-mer of a PackedSequence.
 *
 * @see for_each_spaced_kmer(std::string_view, SpacedKmerMaskForms const&, Callback&&) for ASCII
 * input.
 */
template <
    InputCheck C = InputCheck::kUnchecked, Encoding E, Layout L, Layout MasksLayout,
    std::size_t MaxMasks, std::size_t MaxSpan, typename Callback
>
    requires SpacedKmerCallback<std::remove_reference_t<Callback>&, E, L, false>
FISK_ALWAYS_INLINE inline void for_each_spaced_kmer(
    PackedSequence<E, L> const& seq,
    SpacedKmerMaskForms<MasksLayout, MaxMasks, MaxSpan> const& mask_forms, Callback&& callback
) {
    detail::packed_sequence_unchecked_assert<C>();
    detail::for_each_spaced_kmer_estimate<InputFormat::kPacked, InputCheck::kUnchecked, E, L>(
        seq, mask_forms, callback
    );
}

/**
 * @brief Call `callback` with each valid spaced k-mer of a PackedSequenceWithValidity.
 *
 * @see for_each_spaced_kmer(std::string_view, SpacedKmerMaskForms const&, Callback&&) for ASCII
 * input.
 */
template <
    InputCheck C = InputCheck::kChecked, Encoding E, Layout L, Layout MasksLayout,
    std::size_t MaxMasks, std::size_t MaxSpan, typename Callback
>
    requires SpacedKmerCallback<std::remove_reference_t<Callback>&, E, L, false>
FISK_ALWAYS_INLINE inline void for_each_spaced_kmer(
    PackedSequenceWithValidity<E, L> const& seq,
    SpacedKmerMaskForms<MasksLayout, MaxMasks, MaxSpan> const& mask_forms, Callback&& callback
) {
    detail::packed_sequence_checked_assert<C>();
    detail::for_each_spaced_kmer_estimate<InputFormat::kPacked, InputCheck::kChecked, E, L>(
        seq, mask_forms, callback
    );
}

/**
 * @brief The name of the algorithm that for_each_spaced_kmer() runs with these arguments, which
 * are not used otherwise: the name of the spaced k-mer extraction function, followed by the bit
 * extraction, such as "for_each_spaced_kmer_ascii_checked_chunked_scalar_pext". The same for all
 * callbacks.
 */
template <
    InputCheck C, Encoding E, Layout L, Layout MasksLayout, std::size_t MaxMasks,
    std::size_t MaxSpan
>
inline std::string for_each_spaced_kmer_algorithm_name(
    std::string_view, SpacedKmerMaskForms<MasksLayout, MaxMasks, MaxSpan> const&
) {
    return detail::for_each_spaced_kmer_estimate_name<
        InputFormat::kAscii, C, E, L, MasksLayout, MaxMasks
    >();
}

template <
    InputCheck C = InputCheck::kUnchecked, Encoding E, Layout L, Layout MasksLayout,
    std::size_t MaxMasks, std::size_t MaxSpan
>
inline std::string for_each_spaced_kmer_algorithm_name(
    PackedSequence<E, L> const&, SpacedKmerMaskForms<MasksLayout, MaxMasks, MaxSpan> const&
) {
    detail::packed_sequence_unchecked_assert<C>();
    return detail::for_each_spaced_kmer_estimate_name<
        InputFormat::kPacked, InputCheck::kUnchecked, E, L, MasksLayout, MaxMasks
    >();
}

template <
    InputCheck C = InputCheck::kChecked, Encoding E, Layout L, Layout MasksLayout,
    std::size_t MaxMasks, std::size_t MaxSpan
>
inline std::string for_each_spaced_kmer_algorithm_name(
    PackedSequenceWithValidity<E, L> const&,
    SpacedKmerMaskForms<MasksLayout, MaxMasks, MaxSpan> const&
) {
    detail::packed_sequence_checked_assert<C>();
    return detail::for_each_spaced_kmer_estimate_name<
        InputFormat::kPacked, InputCheck::kChecked, E, L, MasksLayout, MaxMasks
    >();
}

// =================================================================================================
//     For Each Spaced K-mer, Forward and Reverse Complement
// =================================================================================================

// The extraction of the spaced k-mers of both strands, and of the canonical spaced k-mers, with the
// estimate, see SpacedKmerFwRcEstimate, as for for_each_spaced_kmer(). `Validity` is the
// CanonicalValidity of the canonical spaced k-mers from checked input; elsewhere, it is
// kBothStrands, which makes no difference there.

namespace detail {

template <
    InputFormat I, InputCheck C, Encoding E, Layout L, bool Canonical, CanonicalValidity Validity,
    Layout MasksLayout, std::size_t MaxMasks, std::size_t MaxSpan, typename Seq, typename Callback
>
FISK_ALWAYS_INLINE inline void for_each_spaced_kmer_fw_rc_estimate(
    Seq const& seq, SpacedKmerMaskForms<MasksLayout, MaxMasks, MaxSpan> const& mask_forms,
    Callback& callback
) {
    for_each_spaced_kmer_layout_assert<L, MasksLayout>();
    if constexpr (MasksLayout == L) {
        using Preference = typename SpacedKmerFwRcEstimate<
            I, C, E, L, MaxMasks, Canonical, Validity
        >::type;
        visit_estimate<Preference>([&](auto const& candidate) FISK_ALWAYS_INLINE_LAMBDA {
            candidate.run(mask_forms, seq, callback);
        });
    }
}

template <
    InputFormat I, InputCheck C, Encoding E, Layout L, bool Canonical, CanonicalValidity Validity,
    Layout MasksLayout, std::size_t MaxMasks
>
inline std::string for_each_spaced_kmer_fw_rc_estimate_name()
{
    for_each_spaced_kmer_layout_assert<L, MasksLayout>();
    if constexpr (MasksLayout == L) {
        using Preference = typename SpacedKmerFwRcEstimate<
            I, C, E, L, MaxMasks, Canonical, Validity
        >::type;
        return visit_estimate<Preference>([](auto const& candidate) {
            return std::remove_cvref_t<decltype(candidate)>::name();
        });
    } else {
        return {};
    }
}

// The callback of for_each_spaced_kmer_fw_rc() with the InputCheck `C`.
template <typename Callback, InputCheck C, Encoding E, Layout L>
concept SpacedKmerFwRcInputCheckCallback =
    (C == InputCheck::kUnchecked && SpacedKmerFwRcCallback<Callback, E, L, false>) ||
    (C == InputCheck::kChecked && SpacedKmerFwRcStrandValidityCallback<Callback, E, L, false>);

} // namespace detail

/**
 * @brief Call `callback` with each spaced k-mer of `seq` and its reverse complement for each of
 * the masks of `mask_forms`, with the algorithm that is likely the fastest on this hardware.
 *
 * As for_each_spaced_kmer(), with the spaced k-mers of both strands: the reverse complement of a
 * spaced k-mer, the rc spaced k-mer, keeps the mirrored positions of the window, see
 * StrandValidity. The estimate chooses the same input, loop, and bit extraction as for
 * for_each_spaced_kmer(), and runs the extraction of both strands of that loop, as the function of
 * it does, such as for_each_spaced_kmer_fw_rc_ascii_checked_chunked_scalar(), see
 * SpacedKmerFwRcEstimate:
 *
 *     using namespace fisk;
 *     SpacedKmerMaskForms<Layout::kMSB> const mask_forms({"1101101101101101101101101101101"});
 *     for_each_spaced_kmer_fw_rc<InputCheck::kChecked, Encoding::kACGT, Layout::kMSB>(
 *         seq, mask_forms, [&](
 *             std::size_t pos, std::size_t mask_idx, SpacedKmerAcgtMsb fw_spaced_kmer,
 *             SpacedKmerAcgtMsb rc_spaced_kmer, StrandValidity strand_validity
 *         ) { ... }
 *     );
 *
 * The overloads for packed input take the Encoding, Layout, and InputCheck from the type of the
 * sequence. for_each_spaced_kmer_fw_rc_algorithm_name() names the algorithm. For checked input,
 * the positions of the window that the rc spaced k-mers keep are those of
 * SpacedKmerMaskForms::rc_validity(), prepared with the masks, whereas the functions that it calls
 * otherwise prepare them on each call.
 *
 * The callback takes the single spaced k-mers of both strands, as
 * `callback(pos, mask_idx, fw_spaced_kmer, rc_spaced_kmer)` when unchecked, see
 * SpacedKmerFwRcCallback. The two strands of a spaced k-mer can differ in their validity, so that
 * from checked input, the pairs where at least one strand is valid are handed out, with their
 * StrandValidity, as `callback(pos, mask_idx, fw_spaced_kmer, rc_spaced_kmer, strand_validity)`,
 * see SpacedKmerFwRcStrandValidityCallback; the spaced k-mer of a strand that is not valid is
 * unspecified. The callback can in addition take the pairs of vectors of the SIMD algorithms, as
 * `callback(pos, mask_idx, fw_spaced_kmers, rc_spaced_kmers, valid_count)` when unchecked, or
 * `callback(pos, mask_idx, fw_spaced_kmers, rc_spaced_kmers, fw_lanes, rc_lanes)` when checked,
 * see SpacedKmerFwRcVectorCallback and SpacedKmerFwRcVectorValidLanesCallback. The SIMD algorithms
 * then hand it their vectors, and else their pairs one by one, see for_each_valid_lane_fw_rc().
 * The order of the pairs, and the compile time, are as for for_each_spaced_kmer(), and the buffers
 * as for for_each_kmer_fw_rc(), with the functions in spaced_kmer_extract/ for nested calls.
 *
 * @tparam C InputCheck: kChecked hands out the pairs of spaced k-mers where at least one strand
 *         has valid characters at the kept positions; kUnchecked trusts the input to be valid.
 * @tparam E Encoding of the spaced k-mers.
 * @tparam L Layout of the spaced k-mers, and of the masks.
 */
template <
    InputCheck C, Encoding E, Layout L, Layout MasksLayout, std::size_t MaxMasks,
    std::size_t MaxSpan, typename Callback
>
    requires detail::SpacedKmerFwRcInputCheckCallback<std::remove_reference_t<Callback>&, C, E, L>
FISK_ALWAYS_INLINE inline void for_each_spaced_kmer_fw_rc(
    std::string_view seq, SpacedKmerMaskForms<MasksLayout, MaxMasks, MaxSpan> const& mask_forms,
    Callback&& callback
) {
    detail::for_each_spaced_kmer_fw_rc_estimate<
        InputFormat::kAscii, C, E, L, false, CanonicalValidity::kBothStrands
    >(seq, mask_forms, callback);
}

/**
 * @brief Call `callback` with each spaced k-mer of a PackedSequence and its reverse complement.
 *
 * @see for_each_spaced_kmer_fw_rc(std::string_view, SpacedKmerMaskForms const&, Callback&&) for
 * ASCII input.
 */
template <
    InputCheck C = InputCheck::kUnchecked, Encoding E, Layout L, Layout MasksLayout,
    std::size_t MaxMasks, std::size_t MaxSpan, typename Callback
>
    requires SpacedKmerFwRcCallback<std::remove_reference_t<Callback>&, E, L, false>
FISK_ALWAYS_INLINE inline void for_each_spaced_kmer_fw_rc(
    PackedSequence<E, L> const& seq,
    SpacedKmerMaskForms<MasksLayout, MaxMasks, MaxSpan> const& mask_forms, Callback&& callback
) {
    detail::packed_sequence_unchecked_assert<C>();
    detail::for_each_spaced_kmer_fw_rc_estimate<
        InputFormat::kPacked, InputCheck::kUnchecked, E, L, false, CanonicalValidity::kBothStrands
    >(seq, mask_forms, callback);
}

/**
 * @brief Call `callback` with each spaced k-mer of a PackedSequenceWithValidity and its reverse
 * complement where at least one of them is valid, with their StrandValidity.
 *
 * @see for_each_spaced_kmer_fw_rc(std::string_view, SpacedKmerMaskForms const&, Callback&&) for
 * ASCII input.
 */
template <
    InputCheck C = InputCheck::kChecked, Encoding E, Layout L, Layout MasksLayout,
    std::size_t MaxMasks, std::size_t MaxSpan, typename Callback
>
    requires SpacedKmerFwRcStrandValidityCallback<std::remove_reference_t<Callback>&, E, L, false>
FISK_ALWAYS_INLINE inline void for_each_spaced_kmer_fw_rc(
    PackedSequenceWithValidity<E, L> const& seq,
    SpacedKmerMaskForms<MasksLayout, MaxMasks, MaxSpan> const& mask_forms, Callback&& callback
) {
    detail::packed_sequence_checked_assert<C>();
    detail::for_each_spaced_kmer_fw_rc_estimate<
        InputFormat::kPacked, InputCheck::kChecked, E, L, false, CanonicalValidity::kBothStrands
    >(seq, mask_forms, callback);
}

/**
 * @brief The name of the algorithm that for_each_spaced_kmer_fw_rc() runs with these arguments,
 * which are not used otherwise: the name of the spaced k-mer extraction function, followed by the
 * bit extraction, such as "for_each_spaced_kmer_fw_rc_ascii_checked_chunked_scalar_pext". The same
 * for all callbacks.
 */
template <
    InputCheck C, Encoding E, Layout L, Layout MasksLayout, std::size_t MaxMasks,
    std::size_t MaxSpan
>
inline std::string for_each_spaced_kmer_fw_rc_algorithm_name(
    std::string_view, SpacedKmerMaskForms<MasksLayout, MaxMasks, MaxSpan> const&
) {
    return detail::for_each_spaced_kmer_fw_rc_estimate_name<
        InputFormat::kAscii, C, E, L, false, CanonicalValidity::kBothStrands, MasksLayout, MaxMasks
    >();
}

template <
    InputCheck C = InputCheck::kUnchecked, Encoding E, Layout L, Layout MasksLayout,
    std::size_t MaxMasks, std::size_t MaxSpan
>
inline std::string for_each_spaced_kmer_fw_rc_algorithm_name(
    PackedSequence<E, L> const&, SpacedKmerMaskForms<MasksLayout, MaxMasks, MaxSpan> const&
) {
    detail::packed_sequence_unchecked_assert<C>();
    return detail::for_each_spaced_kmer_fw_rc_estimate_name<
        InputFormat::kPacked, InputCheck::kUnchecked, E, L, false, CanonicalValidity::kBothStrands,
        MasksLayout, MaxMasks
    >();
}

template <
    InputCheck C = InputCheck::kChecked, Encoding E, Layout L, Layout MasksLayout,
    std::size_t MaxMasks, std::size_t MaxSpan
>
inline std::string for_each_spaced_kmer_fw_rc_algorithm_name(
    PackedSequenceWithValidity<E, L> const&,
    SpacedKmerMaskForms<MasksLayout, MaxMasks, MaxSpan> const&
) {
    detail::packed_sequence_checked_assert<C>();
    return detail::for_each_spaced_kmer_fw_rc_estimate_name<
        InputFormat::kPacked, InputCheck::kChecked, E, L, false, CanonicalValidity::kBothStrands,
        MasksLayout, MaxMasks
    >();
}

// =================================================================================================
//     For Each Canonical Spaced K-mer
// =================================================================================================

// The canonical spaced k-mers from checked input take the CanonicalValidity as their first
// template argument, as the canonical functions that the estimate runs, and those from unchecked
// input do not. Each overload for ASCII input hence takes one InputCheck.

namespace detail {

template <InputCheck C, bool WithValidity>
inline constexpr void spaced_kmer_canonical_input_check_assert()
{
    static_assert(
        WithValidity || C == InputCheck::kUnchecked,
        "The canonical spaced k-mers from checked input need a CanonicalValidity as the first "
        "template argument: which positions to call back for, where only one strand is valid."
    );
    static_assert(
        !WithValidity || C == InputCheck::kChecked,
        "A CanonicalValidity is for checked input only: from unchecked input, both strands of "
        "each spaced k-mer are valid."
    );
}

} // namespace detail

/**
 * @brief Call `callback` with the canonical spaced k-mer of each spaced k-mer of `seq` for each of
 * the masks of `mask_forms`, from unchecked input, with the algorithm that is likely the fastest
 * on this hardware.
 *
 * As for_each_spaced_kmer_fw_rc(), calling back with the canonical spaced k-mer of each pair, the
 * smaller of the forward spaced k-mer and the rc spaced k-mer as unsigned 64-bit values, as the
 * canonical function of the loop of for_each_spaced_kmer_fw_rc() does, such as
 * for_each_spaced_kmer_canonical_ascii_unchecked_chunked_scalar(), see SpacedKmerFwRcEstimate.
 * The rc spaced k-mer keeps the mirrored positions of the window, so that the canonical spaced
 * k-mers of a sequence and of its reverse complement are the same, at mirrored positions, for any
 * mask:
 *
 *     using namespace fisk;
 *     SpacedKmerMaskForms<Layout::kMSB> const mask_forms({"1101101101101101101101101101101"});
 *     for_each_spaced_kmer_canonical<InputCheck::kUnchecked, Encoding::kACGT, Layout::kMSB>(
 *         seq, mask_forms, [&](std::size_t pos, std::size_t mask_idx, SpacedKmerAcgtMsb kmer) {}
 *     );
 *
 * The callback takes the forms of for_each_spaced_kmer(), see SpacedKmerCallback,
 * SpacedKmerVectorCallback, and SpacedKmerVectorValidLanesCallback, with the canonical spaced
 * k-mers, at the positions of the forward spaced k-mers.
 * for_each_spaced_kmer_canonical_algorithm_name() names the algorithm. Otherwise as
 * for_each_spaced_kmer_fw_rc().
 *
 * @tparam C InputCheck: kUnchecked, as checked input takes the overload below.
 * @tparam E Encoding of the spaced k-mers.
 * @tparam L Layout of the spaced k-mers, and of the masks.
 */
template <
    InputCheck C, Encoding E, Layout L, Layout MasksLayout, std::size_t MaxMasks,
    std::size_t MaxSpan, typename Callback
>
    requires SpacedKmerCallback<std::remove_reference_t<Callback>&, E, L, false>
FISK_ALWAYS_INLINE inline void for_each_spaced_kmer_canonical(
    std::string_view seq, SpacedKmerMaskForms<MasksLayout, MaxMasks, MaxSpan> const& mask_forms,
    Callback&& callback
) {
    detail::spaced_kmer_canonical_input_check_assert<C, false>();
    detail::for_each_spaced_kmer_fw_rc_estimate<
        InputFormat::kAscii, InputCheck::kUnchecked, E, L, true, CanonicalValidity::kBothStrands
    >(seq, mask_forms, callback);
}

/**
 * @brief Call `callback` with the canonical spaced k-mer of each spaced k-mer of `seq` for each of
 * the masks of `mask_forms` whose strands are valid as `Validity` asks, from checked input.
 *
 * As the overload above, with the validity of each strand as for for_each_spaced_kmer_fw_rc():
 * with CanonicalValidity::kBothStrands, the callback is called where both strands are valid, with
 * the smaller of the two; with CanonicalValidity::kEitherStrand, where at least one is, with the
 * smaller of the valid ones, as the canonical function of the loop does, such as
 * for_each_spaced_kmer_canonical_ascii_checked_chunked_scalar():
 *
 *     for_each_spaced_kmer_canonical<
 *         CanonicalValidity::kBothStrands, InputCheck::kChecked, Encoding::kACGT, Layout::kMSB
 *     >(seq, mask_forms, [&](std::size_t pos, std::size_t mask_idx, SpacedKmerAcgtMsb kmer) {});
 *
 * @tparam Validity Which positions to call back for, where only one strand is valid, see
 *         CanonicalValidity.
 * @tparam C InputCheck: kChecked, as unchecked input takes the overload above.
 */
template <
    CanonicalValidity Validity, InputCheck C, Encoding E, Layout L, Layout MasksLayout,
    std::size_t MaxMasks, std::size_t MaxSpan, typename Callback
>
    requires SpacedKmerCallback<std::remove_reference_t<Callback>&, E, L, false>
FISK_ALWAYS_INLINE inline void for_each_spaced_kmer_canonical(
    std::string_view seq, SpacedKmerMaskForms<MasksLayout, MaxMasks, MaxSpan> const& mask_forms,
    Callback&& callback
) {
    detail::spaced_kmer_canonical_input_check_assert<C, true>();
    detail::for_each_spaced_kmer_fw_rc_estimate<
        InputFormat::kAscii, InputCheck::kChecked, E, L, true, Validity
    >(seq, mask_forms, callback);
}

/**
 * @brief Call `callback` with the canonical spaced k-mer of each spaced k-mer of a PackedSequence.
 *
 * @see for_each_spaced_kmer_canonical(std::string_view, SpacedKmerMaskForms const&, Callback&&)
 * for ASCII input.
 */
template <
    InputCheck C = InputCheck::kUnchecked, Encoding E, Layout L, Layout MasksLayout,
    std::size_t MaxMasks, std::size_t MaxSpan, typename Callback
>
    requires SpacedKmerCallback<std::remove_reference_t<Callback>&, E, L, false>
FISK_ALWAYS_INLINE inline void for_each_spaced_kmer_canonical(
    PackedSequence<E, L> const& seq,
    SpacedKmerMaskForms<MasksLayout, MaxMasks, MaxSpan> const& mask_forms, Callback&& callback
) {
    detail::packed_sequence_unchecked_assert<C>();
    detail::for_each_spaced_kmer_fw_rc_estimate<
        InputFormat::kPacked, InputCheck::kUnchecked, E, L, true, CanonicalValidity::kBothStrands
    >(seq, mask_forms, callback);
}

/**
 * @brief Call `callback` with the canonical spaced k-mer of each spaced k-mer of a
 * PackedSequenceWithValidity whose strands are valid as `Validity` asks.
 *
 * @see for_each_spaced_kmer_canonical(std::string_view, SpacedKmerMaskForms const&, Callback&&)
 * for ASCII input, with its CanonicalValidity.
 */
template <
    CanonicalValidity Validity, InputCheck C = InputCheck::kChecked, Encoding E, Layout L,
    Layout MasksLayout, std::size_t MaxMasks, std::size_t MaxSpan, typename Callback
>
    requires SpacedKmerCallback<std::remove_reference_t<Callback>&, E, L, false>
FISK_ALWAYS_INLINE inline void for_each_spaced_kmer_canonical(
    PackedSequenceWithValidity<E, L> const& seq,
    SpacedKmerMaskForms<MasksLayout, MaxMasks, MaxSpan> const& mask_forms, Callback&& callback
) {
    detail::packed_sequence_checked_assert<C>();
    detail::for_each_spaced_kmer_fw_rc_estimate<
        InputFormat::kPacked, InputCheck::kChecked, E, L, true, Validity
    >(seq, mask_forms, callback);
}

/**
 * @brief The name of the algorithm that for_each_spaced_kmer_canonical() runs with these
 * arguments, which are not used otherwise, as for for_each_spaced_kmer_fw_rc_algorithm_name(),
 * such as "for_each_spaced_kmer_canonical_ascii_checked_chunked_scalar_pext". The template
 * arguments are those of for_each_spaced_kmer_canonical(), with the CanonicalValidity for checked
 * input, which does not change the name.
 */
template <
    InputCheck C, Encoding E, Layout L, Layout MasksLayout, std::size_t MaxMasks,
    std::size_t MaxSpan
>
inline std::string for_each_spaced_kmer_canonical_algorithm_name(
    std::string_view, SpacedKmerMaskForms<MasksLayout, MaxMasks, MaxSpan> const&
) {
    detail::spaced_kmer_canonical_input_check_assert<C, false>();
    return detail::for_each_spaced_kmer_fw_rc_estimate_name<
        InputFormat::kAscii, InputCheck::kUnchecked, E, L, true, CanonicalValidity::kBothStrands,
        MasksLayout, MaxMasks
    >();
}

template <
    CanonicalValidity Validity, InputCheck C, Encoding E, Layout L, Layout MasksLayout,
    std::size_t MaxMasks, std::size_t MaxSpan
>
inline std::string for_each_spaced_kmer_canonical_algorithm_name(
    std::string_view, SpacedKmerMaskForms<MasksLayout, MaxMasks, MaxSpan> const&
) {
    detail::spaced_kmer_canonical_input_check_assert<C, true>();
    return detail::for_each_spaced_kmer_fw_rc_estimate_name<
        InputFormat::kAscii, InputCheck::kChecked, E, L, true, Validity, MasksLayout, MaxMasks
    >();
}

template <
    InputCheck C = InputCheck::kUnchecked, Encoding E, Layout L, Layout MasksLayout,
    std::size_t MaxMasks, std::size_t MaxSpan
>
inline std::string for_each_spaced_kmer_canonical_algorithm_name(
    PackedSequence<E, L> const&, SpacedKmerMaskForms<MasksLayout, MaxMasks, MaxSpan> const&
) {
    detail::packed_sequence_unchecked_assert<C>();
    return detail::for_each_spaced_kmer_fw_rc_estimate_name<
        InputFormat::kPacked, InputCheck::kUnchecked, E, L, true, CanonicalValidity::kBothStrands,
        MasksLayout, MaxMasks
    >();
}

template <
    CanonicalValidity Validity, InputCheck C = InputCheck::kChecked, Encoding E, Layout L,
    Layout MasksLayout, std::size_t MaxMasks, std::size_t MaxSpan
>
inline std::string for_each_spaced_kmer_canonical_algorithm_name(
    PackedSequenceWithValidity<E, L> const&,
    SpacedKmerMaskForms<MasksLayout, MaxMasks, MaxSpan> const&
) {
    detail::packed_sequence_checked_assert<C>();
    return detail::for_each_spaced_kmer_fw_rc_estimate_name<
        InputFormat::kPacked, InputCheck::kChecked, E, L, true, Validity, MasksLayout, MaxMasks
    >();
}

} // namespace fisk
