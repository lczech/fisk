#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "fisk/bit_extract/bit_extract.hpp"
#include "fisk/bit_extract/simd.hpp"
#include "fisk/core/kmer_spaced.hpp"
#include "fisk/core/types.hpp"
#include "fisk/extraction/estimate.hpp"
#include "fisk/spaced_kmer_extract/mask.hpp"

namespace fisk {

// =================================================================================================
//     Forms Tuple
// =================================================================================================

namespace detail {

/**
 * @brief The masks of a SpacedKmerMaskForms, as a std::tuple of one std::array of
 * `MaxMasks` spaced k-mer masks of a span up to `MaxSpan` per form: the masks as given, in the
 * form BitExtractMask, for PEXT, of the butterfly, BitExtractButterflyMask, and of the butterfly
 * kernels of the `Simds`, a TypeList.
 */
template <
    Layout L, std::size_t MaxMasks, std::size_t MaxSpan, typename Simds = CandidateSimdArchs
>
struct spaced_kmer_mask_forms_tuple;

template <Layout L, std::size_t MaxMasks, std::size_t MaxSpan, typename... Simd>
struct spaced_kmer_mask_forms_tuple<L, MaxMasks, MaxSpan, TypeList<Simd...>>
{
    template <typename BitExtractForm>
    using MaskForms = std::array<SpacedKmerMask<L, BitExtractForm, MaxSpan>, MaxMasks>;

    using type = std::tuple<
        MaskForms<BitExtractMask>,
        MaskForms<BitExtractButterflyMask>,
        MaskForms<BitExtractKernelButterfly<Simd>>...
    >;
};

} // namespace detail

// =================================================================================================
//     Spaced K-mer Mask Forms
// =================================================================================================

/**
 * @brief A set of spaced k-mer masks of the same span, each prepared in all forms that the
 * algorithms of for_each_spaced_kmer() take.
 *
 * Unlike a std::vector or std::span of SpacedKmerMask, which holds its masks in one form, this
 * holds them in all of these forms, as the extraction chooses its algorithm, and hence the form,
 * at runtime. The set is checked and prepared once, on construction, so that the extraction can
 * use it as it is, for as many sequences as needed:
 *
 *     SpacedKmerMaskForms<Layout::kMSB> const mask_forms({
 *         "1101101101101101101101101101101",
 *         "1011011011011011011011011011011"
 *     });
 *
 * get() returns all masks of the set in one of the forms, as a std::span of SpacedKmerMask:
 * BitExtractMask, the masks as given, for PEXT; BitExtractButterflyMask; and
 * BitExtractKernelButterfly of the SIMD arch of the algorithms, see CandidateSimdArchs. For other
 * forms, see the functions of spaced_kmer_extract/mask.hpp. rc_validity() returns the positions
 * that the reverse complement spaced k-mers of each mask keep, see SpacedKmerRcValidity, for the
 * extraction of the spaced k-mers of both strands from checked input.
 *
 * @tparam L Layout of the spaced k-mers.
 * @tparam MaxMasks The largest number of masks of the set. The extraction compiles its loops for
 *         each number of masks up to it, so that a smaller `MaxMasks`, such as the number of masks
 *         that are used, shortens the compile time. Where the users of a program choose the masks,
 *         set it to the most that the program accepts.
 * @tparam MaxSpan The largest span of the masks, see SpacedKmerMask. Spans above 32 are cut into
 *         pieces, and the extraction compiles its loops for each number of pieces that a mask of
 *         this span can have, see kDefaultMaxCompiledPieces, so that a smaller `MaxSpan`, such
 *         as 32 for masks that are not wider, shortens the compile time.
 */
template <
    Layout L, std::size_t MaxMasks = kDefaultMaxMasks, std::size_t MaxSpan = kDefaultMaxSpan
>
class SpacedKmerMaskForms
{
    static_assert(MaxMasks >= 1, "SpacedKmerMaskForms needs MaxMasks >= 1.");

    using Forms = typename detail::spaced_kmer_mask_forms_tuple<L, MaxMasks, MaxSpan>::type;

    template <typename BitExtractForm>
    using MaskForms =
        typename detail::spaced_kmer_mask_forms_tuple<L, MaxMasks, MaxSpan>::template MaskForms<
            BitExtractForm
        >;

public:

    using mask_type = SpacedKmerMask<L, BitExtractMask, MaxSpan>;

    static constexpr Layout layout = L;
    static constexpr std::size_t max_masks = MaxMasks;
    static constexpr std::size_t max_span = MaxSpan;

    // -------------------------------------------------------------------------
    //     Constructors
    // -------------------------------------------------------------------------

    /**
     * @brief Prepare a set of masks, given as strings of `0` and `1`, see make_spaced_kmer_mask().
     *
     * @throws std::invalid_argument if the set is empty, has more than `MaxMasks` masks,
     * a mask is invalid or of a span above `MaxSpan`, or the masks differ in span.
     */
    explicit SpacedKmerMaskForms(std::vector<std::string> const& masks)
        : SpacedKmerMaskForms(make_spaced_kmer_masks<L, MaxSpan>(masks))
    {}

    /**
     * @brief Prepare a set of masks, such as a std::vector of them, see make_spaced_kmer_masks().
     */
    explicit SpacedKmerMaskForms(std::span<mask_type const> masks)
        : size_(masks.size())
    {
        check_(masks);
        std::apply([&](auto&... forms) { (prepare_(masks, forms), ...); }, forms_);
        for (std::size_t i = 0; i < masks.size(); ++i) {
            rc_validity_[i] = make_spaced_kmer_rc_validity(masks[i]);
        }
    }

    // -------------------------------------------------------------------------
    //     Access
    // -------------------------------------------------------------------------

    /**
     * @brief The number of masks.
     */
    std::size_t size() const noexcept
    {
        return size_;
    }

    /**
     * @brief The masks in the form `BitExtractForm`, such as BitExtractButterflyMask.
     */
    template <typename BitExtractForm>
    std::span<SpacedKmerMask<L, BitExtractForm, MaxSpan> const> get() const noexcept
    {
        static_assert(
            has_form_<BitExtractForm>(),
            "SpacedKmerMaskForms does not hold the masks in this form; make them with the "
            "functions of spaced_kmer_extract/mask.hpp, such as make_spaced_kmer_kernels()."
        );
        return { std::get<MaskForms<BitExtractForm>>(forms_).data(), size_ };
    }

    /**
     * @brief The positions that the reverse complement spaced k-mers of each mask keep, in the
     * order of the masks, see SpacedKmerRcValidity.
     */
    std::span<SpacedKmerRcValidity<MaxSpan> const> rc_validity() const noexcept
    {
        return { rc_validity_.data(), size_ };
    }

private:

    template <typename BitExtractForm>
    static constexpr bool has_form_()
    {
        return []<typename... F>(std::tuple<F...> const*) {
            return (std::same_as<F, MaskForms<BitExtractForm>> || ...);
        }(static_cast<Forms const*>(nullptr));
    }

    static void check_(std::span<mask_type const> masks)
    {
        if (masks.empty()) {
            throw std::invalid_argument("SpacedKmerMaskForms: no masks given");
        }
        if (masks.size() > MaxMasks) {
            throw std::invalid_argument(
                "SpacedKmerMaskForms: " + std::to_string(masks.size()) + " masks given, but the "
                "compile-time maximum is " + std::to_string(MaxMasks) + ". Raise the template "
                "parameter MaxMasks of SpacedKmerMaskForms, or its "
                "default, the CMake option or macro FISK_DEFAULT_MAX_MASKS."
            );
        }
        for (auto const& mask : masks) {
            if (!is_valid_spaced_kmer_mask(mask)) {
                throw std::invalid_argument("SpacedKmerMaskForms: invalid mask");
            }
            if (mask.span_k != masks.front().span_k) {
                throw std::invalid_argument("SpacedKmerMaskForms: masks differ in span");
            }
        }
    }

    // Fill the `forms` of one type with the `masks` in that form.
    template <typename BitExtractForm>
    static void prepare_(
        std::span<mask_type const> masks, MaskForms<BitExtractForm>& forms
    ) {
        for (std::size_t i = 0; i < masks.size(); ++i) {
            if constexpr (std::same_as<BitExtractForm, BitExtractMask>) {
                forms[i] = masks[i];
            } else if constexpr (std::same_as<BitExtractForm, BitExtractButterflyMask>) {
                forms[i] = make_spaced_kmer_butterfly_mask(masks[i]);
            } else {
                forms[i] = make_spaced_kmer_kernel<BitExtractForm>(masks[i]);
            }
        }
    }

    std::size_t size_;
    Forms forms_;
    std::array<SpacedKmerRcValidity<MaxSpan>, MaxMasks> rc_validity_{};
};

} // namespace fisk
