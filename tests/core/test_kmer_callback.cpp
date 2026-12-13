#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <type_traits>
#include <vector>

#include "fisk/core/kmer_callback.hpp"
#include "fisk/simd/scalar.hpp"
#include "fisk/core/types.hpp"
#include "corpus.hpp"
#include "simd_lanes.hpp"
#include "testing.hpp"

using namespace fisk;

// =================================================================================================
//     Helpers
// =================================================================================================

// The vector forms are checked with the words of SimdScalar, whose raw vector `Vec` has the type of
// a raw k-mer: spelling out a vector type such as __m256i as a template argument makes GCC warn
// about its ignored attributes.
using Vec = std::uint64_t;
// Not named `K`, the name of local aliases in the library: MSVC warns when they hide a global one.
using Km = Kmer<Encoding::kACGT, Layout::kMSB>;
using S = SpacedKmer<Encoding::kACGT, Layout::kMSB>;
using KV = KmerVector<Encoding::kACGT, Layout::kMSB, SimdScalar>;
using SV = SpacedKmerVector<Encoding::kACGT, Layout::kMSB, SimdScalar>;
using Lanes = SimdVectorValidLanes<SimdScalar>;

template <typename T>
concept KmerCb = KmerCallback<T, Encoding::kACGT, Layout::kMSB>;
template <typename T>
concept VectorCb = KmerVectorCallback<T, Encoding::kACGT, Layout::kMSB, SimdScalar>;
template <typename T>
concept LanesCb = KmerVectorValidLanesCallback<T, Encoding::kACGT, Layout::kMSB, SimdScalar>;
template <typename T>
concept SpacedCb = SpacedKmerCallback<T, Encoding::kACGT, Layout::kMSB, false>;
template <typename T>
concept SpacedSingleCb = SpacedKmerCallback<T, Encoding::kACGT, Layout::kMSB, true>;
template <typename T>
concept SpacedVectorCb =
    SpacedKmerVectorCallback<T, Encoding::kACGT, Layout::kMSB, SimdScalar, false>;
template <typename T>
concept SpacedVectorSingleCb =
    SpacedKmerVectorCallback<T, Encoding::kACGT, Layout::kMSB, SimdScalar, true>;
template <typename T>
concept SpacedLanesCb =
    SpacedKmerVectorValidLanesCallback<T, Encoding::kACGT, Layout::kMSB, SimdScalar, false>;
template <typename T>
concept SpacedLanesSingleCb =
    SpacedKmerVectorValidLanesCallback<T, Encoding::kACGT, Layout::kMSB, SimdScalar, true>;

template <typename T>
concept FwRcCb = KmerFwRcCallback<T, Encoding::kACGT, Layout::kMSB>;
template <typename T>
concept FwRcVectorCb = KmerFwRcVectorCallback<T, Encoding::kACGT, Layout::kMSB, SimdScalar>;
template <typename T>
concept FwRcLanesCb =
    KmerFwRcVectorValidLanesCallback<T, Encoding::kACGT, Layout::kMSB, SimdScalar>;
template <typename T>
concept SpacedFwRcCb = SpacedKmerFwRcCallback<T, Encoding::kACGT, Layout::kMSB, false>;
template <typename T>
concept SpacedFwRcSingleCb = SpacedKmerFwRcCallback<T, Encoding::kACGT, Layout::kMSB, true>;
template <typename T>
concept SpacedFwRcStrandCb =
    SpacedKmerFwRcStrandValidityCallback<T, Encoding::kACGT, Layout::kMSB, false>;
template <typename T>
concept SpacedFwRcStrandSingleCb =
    SpacedKmerFwRcStrandValidityCallback<T, Encoding::kACGT, Layout::kMSB, true>;
template <typename T>
concept SpacedFwRcVectorCb =
    SpacedKmerFwRcVectorCallback<T, Encoding::kACGT, Layout::kMSB, SimdScalar, false>;
template <typename T>
concept SpacedFwRcVectorSingleCb =
    SpacedKmerFwRcVectorCallback<T, Encoding::kACGT, Layout::kMSB, SimdScalar, true>;
template <typename T>
concept SpacedFwRcLanesCb =
    SpacedKmerFwRcVectorValidLanesCallback<T, Encoding::kACGT, Layout::kMSB, SimdScalar, false>;
template <typename T>
concept SpacedFwRcLanesSingleCb =
    SpacedKmerFwRcVectorValidLanesCallback<T, Encoding::kACGT, Layout::kMSB, SimdScalar, true>;

// The arguments of one call of a fw_rc callback, with kNone for those that it does not take, and
// the bits of the StrandValidity, or 0 without one.
inline constexpr std::size_t kNone = ~std::size_t{0};

struct FwRcCall
{
    std::size_t pos = kNone;
    std::size_t mask_idx = kNone;
    std::uint64_t fw = kNone;
    std::uint64_t rc = kNone;
    std::uint64_t valid = kNone;
    std::uint8_t strand_bits = 0;

    bool operator==(FwRcCall const&) const = default;
};

// =================================================================================================
//     Contiguous K-mers
// =================================================================================================

static_assert(KmerCb<decltype([](std::size_t, Km const&) {})>);
static_assert(KmerCb<decltype([](Km const&) {})>);
static_assert(KmerCb<decltype([](auto const&) {})>);
static_assert(!KmerCb<decltype([](std::size_t, std::size_t, Km const&) {})>);
static_assert(!KmerCb<decltype([](std::string const&) {})>);
static_assert(!KmerCb<decltype([](std::size_t, S const&) {})>);

static_assert(VectorCb<decltype([](std::size_t, KV, std::size_t) {})>);
static_assert(!VectorCb<decltype([](KV, std::size_t) {})>);
static_assert(!VectorCb<decltype([](KV) {})>);
static_assert(!VectorCb<decltype([](std::size_t, std::size_t, KV, std::size_t) {})>);

// The vectors are tagged as the k-mers are: a callback for raw vectors, or for vectors of other
// conventions, does not take them.
static_assert(!VectorCb<decltype([](std::size_t, Vec, std::size_t) {})>);
static_assert(!VectorCb<decltype(
    [](std::size_t, KmerVector<Encoding::kACTG, Layout::kMSB, SimdScalar>, std::size_t) {}
)>);
static_assert(!VectorCb<decltype(
    [](std::size_t, KmerVector<Encoding::kACGT, Layout::kLSB, SimdScalar>, std::size_t) {}
)>);

// The valid lanes are a type of their own, so that a callback for a count of valid lanes does not
// take them, which the mask register of AVX512 would convert to.
static_assert(LanesCb<decltype([](std::size_t, KV, Lanes) {})>);
static_assert(!LanesCb<decltype([](KV, Lanes) {})>);
static_assert(!LanesCb<decltype([](std::size_t, KV, std::size_t) {})>);
static_assert(!LanesCb<decltype([](std::size_t, Vec, Lanes) {})>);

// The forms of single k-mers and of vectors differ in their number of arguments, so that generic
// lambdas are only one of them.
static_assert(KmerCb<decltype([](auto, auto) {})>);
static_assert(!LanesCb<decltype([](auto, auto) {})>);
static_assert(!KmerCb<decltype([](auto, auto, auto) {})>);
static_assert(LanesCb<decltype([](auto, auto, auto) {})>);
static_assert(VectorCb<decltype([](auto, auto, auto) {})>);

// =================================================================================================
//     Spaced K-mers
// =================================================================================================

// The shorthands without mask_idx, with or without pos, are only accepted for a single mask.
static_assert(SpacedCb<decltype([](std::size_t, std::size_t, S const&) {})>);
static_assert(SpacedSingleCb<decltype([](std::size_t, std::size_t, S const&) {})>);
static_assert(!SpacedCb<decltype([](std::size_t, S const&) {})>);
static_assert(SpacedSingleCb<decltype([](std::size_t, S const&) {})>);
static_assert(!SpacedCb<decltype([](S const&) {})>);
static_assert(SpacedSingleCb<decltype([](S const&) {})>);
static_assert(!SpacedSingleCb<decltype([](Km const&) {})>);
static_assert(!SpacedCb<decltype([](std::size_t, std::size_t, Km const&) {})>);

// The same holds for the vector forms.
static_assert(SpacedVectorCb<decltype([](std::size_t, std::size_t, SV, std::size_t) {})>);
static_assert(SpacedVectorSingleCb<decltype([](std::size_t, std::size_t, SV, std::size_t) {})>);
static_assert(!SpacedVectorCb<decltype([](std::size_t, SV, std::size_t) {})>);
static_assert(SpacedVectorSingleCb<decltype([](std::size_t, SV, std::size_t) {})>);

// The vectors are tagged: a callback for raw vectors, or for vectors of k-mers, does not take them.
// That keeps the vector shorthand apart from the scalar form with mask_idx, even for SimdScalar,
// whose raw vectors are words, and the scalar and vector forms do not pass as each other.
static_assert(!SpacedVectorCb<decltype([](std::size_t, std::size_t, Vec, std::size_t) {})>);
static_assert(!SpacedVectorSingleCb<decltype([](std::size_t, Vec, std::size_t) {})>);
static_assert(!SpacedVectorCb<decltype([](std::size_t, std::size_t, KV, std::size_t) {})>);
static_assert(!SpacedVectorSingleCb<decltype([](std::size_t, std::size_t, S const&) {})>);
static_assert(!SpacedSingleCb<decltype([](std::size_t, SV, std::size_t) {})>);
static_assert(!SpacedSingleCb<decltype([](std::size_t, std::size_t, SV, std::size_t) {})>);

// The same for the vector forms with valid lanes, which take neither a count of valid lanes nor
// vectors of k-mers.
static_assert(SpacedLanesCb<decltype([](std::size_t, std::size_t, SV, Lanes) {})>);
static_assert(SpacedLanesSingleCb<decltype([](std::size_t, std::size_t, SV, Lanes) {})>);
static_assert(!SpacedLanesCb<decltype([](std::size_t, SV, Lanes) {})>);
static_assert(SpacedLanesSingleCb<decltype([](std::size_t, SV, Lanes) {})>);
static_assert(!SpacedLanesCb<decltype([](std::size_t, std::size_t, SV, std::size_t) {})>);
static_assert(!SpacedLanesSingleCb<decltype([](std::size_t, SV, std::size_t) {})>);
static_assert(!SpacedLanesCb<decltype([](std::size_t, std::size_t, KV, Lanes) {})>);
static_assert(!SpacedVectorCb<decltype([](std::size_t, std::size_t, SV, Lanes) {})>);

// =================================================================================================
//     Contiguous K-mers, Forward and Reverse Complement
// =================================================================================================

// -------------------------------------------------------------------------------------------------
//     Concepts
// -------------------------------------------------------------------------------------------------

// The fw_rc forms take the k-mers of both strands, with or without pos, and the forward forms do
// not pass as them, nor the other way round.
static_assert(FwRcCb<decltype([](std::size_t, Km const&, Km const&) {})>);
static_assert(FwRcCb<decltype([](Km const&, Km const&) {})>);
static_assert(FwRcCb<decltype([](auto const&, auto const&) {})>);
static_assert(FwRcCb<void (*)(std::size_t, Km, Km)>);
static_assert(!FwRcCb<decltype([](std::size_t, Km const&) {})>);
static_assert(!FwRcCb<decltype([](Km const&) {})>);
static_assert(!FwRcCb<decltype([](std::size_t, S const&, S const&) {})>);
static_assert(!FwRcCb<decltype([](std::size_t, std::size_t, Km const&, Km const&) {})>);
static_assert(!KmerCb<decltype([](std::size_t, Km const&, Km const&) {})>);
static_assert(!KmerCb<decltype([](Km const&, Km const&) {})>);

// The vector forms take tagged vectors of k-mers of both strands, with a count of valid lanes or
// the valid lanes, which hold for both strands.
static_assert(FwRcVectorCb<decltype([](std::size_t, KV, KV, std::size_t) {})>);
static_assert(!FwRcVectorCb<decltype([](std::size_t, KV, std::size_t) {})>);
static_assert(!FwRcVectorCb<decltype([](std::size_t, KV, KV, Lanes) {})>);
static_assert(!FwRcVectorCb<decltype([](std::size_t, Vec, Vec, std::size_t) {})>);
static_assert(!FwRcVectorCb<decltype([](std::size_t, SV, SV, std::size_t) {})>);
static_assert(FwRcLanesCb<decltype([](std::size_t, KV, KV, Lanes) {})>);
static_assert(!FwRcLanesCb<decltype([](std::size_t, KV, KV, std::size_t) {})>);
static_assert(!FwRcLanesCb<decltype([](std::size_t, KV, Lanes) {})>);
static_assert(!FwRcLanesCb<decltype([](std::size_t, KV, KV, Lanes, Lanes) {})>);

// As for the forward forms, the single and vector forms differ in their number of arguments, so
// that generic lambdas are only one of them.
static_assert(FwRcCb<decltype([](auto, auto) {})>);
static_assert(FwRcCb<decltype([](auto, auto, auto) {})>);
static_assert(!FwRcVectorCb<decltype([](auto, auto, auto) {})>);
static_assert(!FwRcLanesCb<decltype([](auto, auto, auto) {})>);
static_assert(!FwRcCb<decltype([](auto, auto, auto, auto) {})>);
static_assert(FwRcVectorCb<decltype([](auto, auto, auto, auto) {})>);
static_assert(FwRcLanesCb<decltype([](auto, auto, auto, auto) {})>);

// -------------------------------------------------------------------------------------------------
//     Dispatch
// -------------------------------------------------------------------------------------------------

// The words of the forward and rc k-mers, and the callback functions, which store their call.
inline constexpr std::uint64_t kFwWord = 0x1B;
inline constexpr std::uint64_t kRcWord = 0x24;
inline FwRcCall function_call_;

inline void fw_rc_function_(std::size_t pos, Km const& fw_kmer, Km const& rc_kmer)
{
    function_call_ = {pos, kNone, fw_kmer.value, rc_kmer.value};
}

inline void spaced_fw_rc_function_(
    std::size_t pos, std::size_t mask_idx, S const& fw_kmer, S const& rc_kmer
) {
    function_call_ = {pos, mask_idx, fw_kmer.value, rc_kmer.value};
}

inline void spaced_fw_rc_strand_function_(
    std::size_t pos, std::size_t mask_idx, S const& fw_kmer, S const& rc_kmer,
    StrandValidity strand_validity
) {
    function_call_ = {pos, mask_idx, fw_kmer.value, rc_kmer.value, kNone, strand_validity.bits};
}

TEST(CoreKmerCallback, FwRcDispatch)
{
    constexpr Encoding E = Encoding::kACGT;
    constexpr Layout L = Layout::kMSB;
    FwRcCall call;
    FwRcCall const with_pos{7, kNone, kFwWord, kRcWord};
    FwRcCall const without_pos{kNone, kNone, kFwWord, kRcWord};

    // Single k-mers, with and without pos, as lambdas, generic lambdas, and functions.
    detail::invoke_kmer_fw_rc_callback<E, L>(
        [&](std::size_t pos, Km const& fw_kmer, Km const& rc_kmer) {
            call = {pos, kNone, fw_kmer.value, rc_kmer.value};
        }, 7, kFwWord, kRcWord
    );
    EXPECT_EQ(call, with_pos);
    detail::invoke_kmer_fw_rc_callback<E, L>(
        [&](Km fw_kmer, Km rc_kmer) { call = {kNone, kNone, fw_kmer.value, rc_kmer.value}; },
        7, kFwWord, kRcWord
    );
    EXPECT_EQ(call, without_pos);
    detail::invoke_kmer_fw_rc_callback<E, L>(
        [&](auto pos, auto const& fw_kmer, auto const& rc_kmer) {
            static_assert(std::is_same_v<decltype(pos), std::size_t>);
            static_assert(std::is_same_v<std::remove_cvref_t<decltype(fw_kmer)>, Km>);
            call = {pos, kNone, fw_kmer.value, rc_kmer.value};
        }, 7, kFwWord, kRcWord
    );
    EXPECT_EQ(call, with_pos);
    detail::invoke_kmer_fw_rc_callback<E, L>(
        [&](auto fw_kmer, auto rc_kmer) {
            static_assert(std::is_same_v<decltype(fw_kmer), Km>);
            call = {kNone, kNone, fw_kmer.value, rc_kmer.value};
        }, 7, kFwWord, kRcWord
    );
    EXPECT_EQ(call, without_pos);
    function_call_ = {};
    detail::invoke_kmer_fw_rc_callback<E, L>(&fw_rc_function_, 7, kFwWord, kRcWord);
    EXPECT_EQ(function_call_, with_pos);
    function_call_ = {};
    detail::invoke_kmer_fw_rc_callback<E, L>(fw_rc_function_, 7, kFwWord, kRcWord);
    EXPECT_EQ(function_call_, with_pos);

    // Vectors, with a count and with valid lanes, typed and generic.
    FwRcCall const vector_call{7, kNone, kFwWord, kRcWord, 1};
    call = {};
    detail::invoke_kmer_fw_rc_vector_callback(
        [&](std::size_t pos, KV fw_kmers, KV rc_kmers, std::size_t valid_count) {
            call = {pos, kNone, fw_kmers.value, rc_kmers.value, valid_count};
        }, 7, KV{kFwWord}, KV{kRcWord}, std::size_t{1}
    );
    EXPECT_EQ(call, vector_call);
    call = {};
    detail::invoke_kmer_fw_rc_vector_valid_lanes_callback(
        [&](std::size_t pos, KV fw_kmers, KV rc_kmers, Lanes valid_lanes) {
            call = {pos, kNone, fw_kmers.value, rc_kmers.value, valid_lanes.bits};
        }, 7, KV{kFwWord}, KV{kRcWord}, Lanes{1}
    );
    EXPECT_EQ(call, vector_call);
    call = {};
    detail::invoke_kmer_fw_rc_vector_valid_lanes_callback(
        [&](auto pos, auto fw_kmers, auto rc_kmers, auto valid_lanes) {
            static_assert(std::is_same_v<decltype(fw_kmers), KV>);
            static_assert(std::is_same_v<decltype(valid_lanes), Lanes>);
            call = {pos, kNone, fw_kmers.value, rc_kmers.value, valid_lanes.bits};
        }, 7, KV{kFwWord}, KV{kRcWord}, Lanes{1}
    );
    EXPECT_EQ(call, vector_call);
}

// =================================================================================================
//     Spaced K-mers, Forward and Reverse Complement
// =================================================================================================

// -------------------------------------------------------------------------------------------------
//     Concepts
// -------------------------------------------------------------------------------------------------

// The shorthands without mask_idx, with or without pos, are only accepted for a single mask. The
// forward forms, and those of contiguous k-mers, do not pass as the fw_rc forms.
static_assert(SpacedFwRcCb<decltype([](std::size_t, std::size_t, S const&, S const&) {})>);
static_assert(SpacedFwRcSingleCb<decltype([](std::size_t, std::size_t, S const&, S const&) {})>);
static_assert(SpacedFwRcCb<void (*)(std::size_t, std::size_t, S, S)>);
static_assert(!SpacedFwRcCb<decltype([](std::size_t, S const&, S const&) {})>);
static_assert(SpacedFwRcSingleCb<decltype([](std::size_t, S const&, S const&) {})>);
static_assert(!SpacedFwRcCb<decltype([](S const&, S const&) {})>);
static_assert(SpacedFwRcSingleCb<decltype([](S const&, S const&) {})>);
static_assert(!SpacedFwRcSingleCb<decltype([](std::size_t, std::size_t, S const&) {})>);
static_assert(!SpacedFwRcSingleCb<decltype([](std::size_t, S const&) {})>);
static_assert(!SpacedFwRcSingleCb<decltype([](std::size_t, std::size_t, Km const&, Km const&) {})>);
static_assert(!SpacedSingleCb<decltype([](std::size_t, S const&, S const&) {})>);

// The same for the form with the StrandValidity of checked input, and the unchecked and checked
// forms do not pass as each other. StrandValidity is a type of its own, not an integer.
static_assert(SpacedFwRcStrandCb<
    decltype([](std::size_t, std::size_t, S const&, S const&, StrandValidity) {})
>);
static_assert(SpacedFwRcStrandCb<void (*)(std::size_t, std::size_t, S, S, StrandValidity)>);
static_assert(!SpacedFwRcStrandCb<
    decltype([](std::size_t, S const&, S const&, StrandValidity) {})
>);
static_assert(SpacedFwRcStrandSingleCb<
    decltype([](std::size_t, S const&, S const&, StrandValidity) {})
>);
static_assert(!SpacedFwRcStrandCb<decltype([](S const&, S const&, StrandValidity) {})>);
static_assert(SpacedFwRcStrandSingleCb<decltype([](S const&, S const&, StrandValidity) {})>);
static_assert(!SpacedFwRcStrandSingleCb<
    decltype([](std::size_t, std::size_t, S const&, S const&) {})
>);
static_assert(!SpacedFwRcSingleCb<
    decltype([](std::size_t, std::size_t, S const&, S const&, StrandValidity) {})
>);
static_assert(!SpacedFwRcStrandCb<
    decltype([](std::size_t, std::size_t, S const&, S const&, std::uint8_t) {})
>);
static_assert(!SpacedFwRcStrandCb<
    decltype([](std::size_t, std::size_t, S const&, S const&, bool, bool) {})
>);

// The vector forms, with a count, or with the valid lanes of each strand.
static_assert(SpacedFwRcVectorCb<decltype([](std::size_t, std::size_t, SV, SV, std::size_t) {})>);
static_assert(!SpacedFwRcVectorCb<decltype([](std::size_t, SV, SV, std::size_t) {})>);
static_assert(SpacedFwRcVectorSingleCb<decltype([](std::size_t, SV, SV, std::size_t) {})>);
static_assert(!SpacedFwRcVectorCb<
    decltype([](std::size_t, std::size_t, Vec, Vec, std::size_t) {})
>);
static_assert(!SpacedFwRcVectorCb<decltype([](std::size_t, std::size_t, KV, KV, std::size_t) {})>);
static_assert(!SpacedFwRcVectorCb<decltype([](std::size_t, std::size_t, SV, std::size_t) {})>);
static_assert(!SpacedFwRcVectorCb<decltype([](std::size_t, std::size_t, SV, SV, Lanes) {})>);
static_assert(SpacedFwRcLanesCb<
    decltype([](std::size_t, std::size_t, SV, SV, Lanes, Lanes) {})
>);
static_assert(!SpacedFwRcLanesCb<decltype([](std::size_t, SV, SV, Lanes, Lanes) {})>);
static_assert(SpacedFwRcLanesSingleCb<decltype([](std::size_t, SV, SV, Lanes, Lanes) {})>);
static_assert(!SpacedFwRcLanesCb<decltype([](std::size_t, std::size_t, SV, SV, Lanes) {})>);
static_assert(!SpacedFwRcLanesCb<
    decltype([](std::size_t, std::size_t, SV, SV, std::size_t) {})
>);

// The tagged types keep the single forms with mask_idx apart from the vector shorthands, which
// take as many arguments.
static_assert(!SpacedFwRcVectorSingleCb<
    decltype([](std::size_t, std::size_t, S const&, S const&) {})
>);
static_assert(!SpacedFwRcSingleCb<decltype([](std::size_t, SV, SV, std::size_t) {})>);
static_assert(!SpacedFwRcLanesSingleCb<
    decltype([](std::size_t, std::size_t, S const&, S const&, StrandValidity) {})
>);
static_assert(!SpacedFwRcStrandSingleCb<decltype([](std::size_t, SV, SV, Lanes, Lanes) {})>);

// Generic lambdas: the forms with mask_idx differ in their number of arguments, single and vector,
// unchecked and checked, each. As for the forward forms, a generic lambda with as many parameters
// as a single form with mask_idx also passes as the vector shorthand for a single mask; each
// extraction function calls one of the two, see the dispatch test below.
static_assert(SpacedFwRcCb<decltype([](auto, auto, auto, auto) {})>);
static_assert(!SpacedFwRcVectorCb<decltype([](auto, auto, auto, auto) {})>);
static_assert(SpacedFwRcVectorCb<decltype([](auto, auto, auto, auto, auto) {})>);
static_assert(!SpacedFwRcCb<decltype([](auto, auto, auto, auto, auto) {})>);
static_assert(SpacedFwRcStrandCb<decltype([](auto, auto, auto, auto, auto) {})>);
static_assert(!SpacedFwRcLanesCb<decltype([](auto, auto, auto, auto, auto) {})>);
static_assert(SpacedFwRcLanesCb<decltype([](auto, auto, auto, auto, auto, auto) {})>);
static_assert(!SpacedFwRcStrandCb<decltype([](auto, auto, auto, auto, auto, auto) {})>);
static_assert(SpacedFwRcVectorSingleCb<decltype([](auto, auto, auto, auto) {})>);
static_assert(SpacedFwRcLanesSingleCb<decltype([](auto, auto, auto, auto, auto) {})>);
static_assert(SpacedSingleCb<decltype([](auto, auto, auto) {})>);
static_assert(SpacedVectorSingleCb<decltype([](auto, auto, auto) {})>);

// -------------------------------------------------------------------------------------------------
//     Dispatch
// -------------------------------------------------------------------------------------------------

// The single forms, unchecked, for multiple masks and a single mask.
template <bool SingleMask>
static void check_spaced_fw_rc_dispatch()
{
    constexpr Encoding E = Encoding::kACGT;
    constexpr Layout L = Layout::kMSB;
    FwRcCall call;
    FwRcCall const full{7, 3, kFwWord, kRcWord};
    auto const invoke = [](auto&& callback) {
        detail::invoke_spaced_kmer_fw_rc_callback<E, L, SingleMask>(
            callback, 3, 7, kFwWord, kRcWord
        );
    };

    invoke([&](std::size_t pos, std::size_t mask_idx, S const& fw_kmer, S const& rc_kmer) {
        call = {pos, mask_idx, fw_kmer.value, rc_kmer.value};
    });
    EXPECT_EQ(call, full);
    call = {};
    invoke([&](auto pos, auto mask_idx, auto fw_kmer, auto rc_kmer) {
        static_assert(std::is_same_v<decltype(mask_idx), std::size_t>);
        static_assert(std::is_same_v<decltype(fw_kmer), S>);
        call = {pos, mask_idx, fw_kmer.value, rc_kmer.value};
    });
    EXPECT_EQ(call, full);
    function_call_ = {};
    invoke(&spaced_fw_rc_function_);
    EXPECT_EQ(function_call_, full);
    if constexpr (SingleMask) {
        invoke([&](std::size_t pos, S const& fw_kmer, S const& rc_kmer) {
            call = {pos, kNone, fw_kmer.value, rc_kmer.value};
        });
        EXPECT_EQ(call, (FwRcCall{7, kNone, kFwWord, kRcWord}));
        invoke([&](auto pos, auto fw_kmer, auto rc_kmer) {
            static_assert(std::is_same_v<decltype(fw_kmer), S>);
            call = {pos, kNone, fw_kmer.value, rc_kmer.value};
        });
        EXPECT_EQ(call, (FwRcCall{7, kNone, kFwWord, kRcWord}));
        invoke([&](auto fw_kmer, auto rc_kmer) {
            call = {kNone, kNone, fw_kmer.value, rc_kmer.value};
        });
        EXPECT_EQ(call, (FwRcCall{kNone, kNone, kFwWord, kRcWord}));
    }
}

// The single forms with the StrandValidity of checked input, for each StrandValidity.
template <bool SingleMask>
static void check_spaced_fw_rc_strand_validity_dispatch()
{
    constexpr Encoding E = Encoding::kACGT;
    constexpr Layout L = Layout::kMSB;
    for (std::uint8_t bits = 1; bits < 4; ++bits) {
        FwRcCall call;
        FwRcCall const full{7, 3, kFwWord, kRcWord, kNone, bits};
        auto const invoke = [&](auto&& callback) {
            detail::invoke_spaced_kmer_fw_rc_callback<E, L, SingleMask>(
                callback, 3, 7, kFwWord, kRcWord, StrandValidity{bits}
            );
        };

        invoke([&](
            std::size_t pos, std::size_t mask_idx, S const& fw_kmer, S const& rc_kmer,
            StrandValidity strand_validity
        ) {
            call = {pos, mask_idx, fw_kmer.value, rc_kmer.value, kNone, strand_validity.bits};
        });
        EXPECT_EQ(call, full);
        call = {};
        invoke([&](auto pos, auto mask_idx, auto fw_kmer, auto rc_kmer, auto strand_validity) {
            static_assert(std::is_same_v<decltype(mask_idx), std::size_t>);
            static_assert(std::is_same_v<decltype(fw_kmer), S>);
            static_assert(std::is_same_v<decltype(strand_validity), StrandValidity>);
            call = {pos, mask_idx, fw_kmer.value, rc_kmer.value, kNone, strand_validity.bits};
        });
        EXPECT_EQ(call, full);
        function_call_ = {};
        invoke(spaced_fw_rc_strand_function_);
        EXPECT_EQ(function_call_, full);
        if constexpr (SingleMask) {
            invoke([&](std::size_t pos, S fw_kmer, S rc_kmer, StrandValidity strand_validity) {
                call = {pos, kNone, fw_kmer.value, rc_kmer.value, kNone, strand_validity.bits};
            });
            EXPECT_EQ(call, (FwRcCall{7, kNone, kFwWord, kRcWord, kNone, bits}));
            invoke([&](auto fw_kmer, auto rc_kmer, auto strand_validity) {
                static_assert(std::is_same_v<decltype(fw_kmer), S>);
                call = {kNone, kNone, fw_kmer.value, rc_kmer.value, kNone, strand_validity.bits};
            });
            EXPECT_EQ(call, (FwRcCall{kNone, kNone, kFwWord, kRcWord, kNone, bits}));
        }
    }
}

// The vector forms, with a count and with the valid lanes of each strand. A generic lambda with
// as many parameters as the single forms with mask_idx gets the vectors here, as the shorthand.
template <bool SingleMask>
static void check_spaced_fw_rc_vector_dispatch()
{
    constexpr Encoding E = Encoding::kACGT;
    constexpr Layout L = Layout::kMSB;
    FwRcCall call;
    auto const invoke = [](auto&& callback) {
        detail::invoke_spaced_kmer_fw_rc_vector_callback<E, L, SimdScalar, SingleMask>(
            callback, 3, 7, SV{kFwWord}, SV{kRcWord}, std::size_t{1}
        );
    };
    auto const invoke_lanes = [](auto&& callback) {
        detail::invoke_spaced_kmer_fw_rc_vector_valid_lanes_callback<E, L, SimdScalar, SingleMask>(
            callback, 3, 7, SV{kFwWord}, SV{kRcWord}, Lanes{1}, Lanes{0}
        );
    };

    invoke([&](std::size_t pos, std::size_t mask_idx, SV fw_kmers, SV rc_kmers, std::size_t n) {
        call = {pos, mask_idx, fw_kmers.value, rc_kmers.value, n};
    });
    EXPECT_EQ(call, (FwRcCall{7, 3, kFwWord, kRcWord, 1}));
    call = {};
    invoke([&](auto pos, auto mask_idx, auto fw_kmers, auto rc_kmers, auto n) {
        static_assert(std::is_same_v<decltype(fw_kmers), SV>);
        call = {pos, mask_idx, fw_kmers.value, rc_kmers.value, n};
    });
    EXPECT_EQ(call, (FwRcCall{7, 3, kFwWord, kRcWord, 1}));

    // The lanes of the two strands arrive in their own parameters: fw 1, rc 0, as 0b01.
    invoke_lanes([&](
        std::size_t pos, std::size_t mask_idx, SV fw_kmers, SV rc_kmers, Lanes fw_lanes,
        Lanes rc_lanes
    ) {
        call = {
            pos, mask_idx, fw_kmers.value, rc_kmers.value, fw_lanes.bits | (rc_lanes.bits << 1)
        };
    });
    EXPECT_EQ(call, (FwRcCall{7, 3, kFwWord, kRcWord, 1}));
    call = {};
    invoke_lanes([&](auto pos, auto mask_idx, auto fw_kmers, auto rc_kmers, auto fw_lanes,
        auto rc_lanes
    ) {
        static_assert(std::is_same_v<decltype(rc_lanes), Lanes>);
        call = {
            pos, mask_idx, fw_kmers.value, rc_kmers.value, fw_lanes.bits | (rc_lanes.bits << 1)
        };
    });
    EXPECT_EQ(call, (FwRcCall{7, 3, kFwWord, kRcWord, 1}));

    if constexpr (SingleMask) {
        invoke([&](auto pos, auto fw_kmers, auto rc_kmers, auto n) {
            static_assert(std::is_same_v<decltype(fw_kmers), SV>);
            call = {pos, kNone, fw_kmers.value, rc_kmers.value, n};
        });
        EXPECT_EQ(call, (FwRcCall{7, kNone, kFwWord, kRcWord, 1}));
        invoke_lanes([&](auto pos, auto fw_kmers, auto rc_kmers, auto fw_lanes, auto rc_lanes) {
            static_assert(std::is_same_v<decltype(fw_lanes), Lanes>);
            call = {
                pos, kNone, fw_kmers.value, rc_kmers.value, fw_lanes.bits | (rc_lanes.bits << 1)
            };
        });
        EXPECT_EQ(call, (FwRcCall{7, kNone, kFwWord, kRcWord, 1}));
    }
}

TEST(CoreKmerCallback, SpacedFwRcDispatch)
{
    check_spaced_fw_rc_dispatch<false>();
    check_spaced_fw_rc_dispatch<true>();
    check_spaced_fw_rc_strand_validity_dispatch<false>();
    check_spaced_fw_rc_strand_validity_dispatch<true>();
    check_spaced_fw_rc_vector_dispatch<false>();
    check_spaced_fw_rc_vector_dispatch<true>();
}

// =================================================================================================
//     Valid Lanes, Forward and Reverse Complement
// =================================================================================================

// for_each_valid_lane_fw_rc() hands out exactly the pairs of the valid lanes, in lane order, with
// their positions, for each count of valid lanes, each mask of valid lanes, and each pair of masks
// of valid lanes of the two strands, with their StrandValidity, in the callback forms with and
// without pos, typed and generic. The forward vector is `fw_vec`, whose lane `j` holds seqs[j]
// with `width` nucleotides, and the rc vector its complement, so that the two differ in each lane.
template <typename K, typename Simd>
static void check_fw_rc_lanes(
    typename Simd::simd_vector fw_vec, std::vector<std::string> const& seqs, std::size_t width
) {
    constexpr std::size_t lanes = Simd::lanes;
    std::uint64_t const all = (std::uint64_t{1} << (2 * width)) - 1;
    auto const fw_kmers = kmer_vector_cast_unchecked_of<K, Simd>(fw_vec);
    auto const rc_kmers = kmer_vector_cast_unchecked_of<K, Simd>(
        Simd::bitwise_xor(fw_vec, Simd::broadcast(all))
    );
    std::size_t const pos = 100;

    // The calls for the lanes of `fw_bits` and `rc_bits`, in lane order, with their strand bits,
    // or 0 for the forms without StrandValidity, which get the same bits for both strands.
    auto const expected = [&](std::uint64_t fw_bits, std::uint64_t rc_bits, bool strands) {
        std::vector<FwRcCall> calls;
        for (std::size_t j = 0; j < lanes; ++j) {
            auto const bits = static_cast<std::uint8_t>(
                ((fw_bits >> j) & 1) | (((rc_bits >> j) & 1) << 1)
            );
            if (bits != 0) {
                std::uint64_t const fw = lane_word<K::encoding, K::layout>(seqs, j);
                calls.push_back({
                    pos + j, kNone, fw, fw ^ all, kNone, strands ? bits : std::uint8_t{0}
                });
            }
        }
        return calls;
    };
    auto const without_pos = [](std::vector<FwRcCall> calls) {
        for (auto& call : calls) {
            call.pos = kNone;
        }
        return calls;
    };

    // A count, and valid lanes for both strands.
    auto const check = [&](auto const& valid, std::uint64_t bits) {
        std::vector<FwRcCall> typed;
        std::vector<FwRcCall> generic;
        std::vector<FwRcCall> no_pos;
        for_each_valid_lane_fw_rc(pos, fw_kmers, rc_kmers, valid, [&](
            std::size_t p, K const& fw_kmer, K const& rc_kmer
        ) {
            typed.push_back({p, kNone, fw_kmer.value, rc_kmer.value});
        });
        for_each_valid_lane_fw_rc(pos, fw_kmers, rc_kmers, valid, [&](
            auto p, auto fw_kmer, auto rc_kmer
        ) {
            static_assert(std::is_same_v<decltype(fw_kmer), K>);
            generic.push_back({p, kNone, fw_kmer.value, rc_kmer.value});
        });
        for_each_valid_lane_fw_rc(pos, fw_kmers, rc_kmers, valid, [&](K fw_kmer, K rc_kmer) {
            no_pos.push_back({kNone, kNone, fw_kmer.value, rc_kmer.value});
        });
        EXPECT_EQ(typed, expected(bits, bits, false));
        EXPECT_EQ(generic, typed);
        EXPECT_EQ(no_pos, without_pos(typed));
    };
    for (std::size_t count = 0; count <= lanes; ++count) {
        check(count, (std::uint64_t{1} << count) - 1);
    }
    for (std::uint64_t bits = 0; bits < (std::uint64_t{1} << lanes); ++bits) {
        check(SimdVectorValidLanes<Simd>{bits}, bits);
    }

    // The valid lanes of each strand, called where either is valid.
    for (std::uint64_t fw_bits = 0; fw_bits < (std::uint64_t{1} << lanes); ++fw_bits) {
        for (std::uint64_t rc_bits = 0; rc_bits < (std::uint64_t{1} << lanes); ++rc_bits) {
            SimdVectorValidLanes<Simd> const fw_lanes{fw_bits};
            SimdVectorValidLanes<Simd> const rc_lanes{rc_bits};
            std::vector<FwRcCall> typed;
            std::vector<FwRcCall> generic;
            std::vector<FwRcCall> no_pos;
            for_each_valid_lane_fw_rc(pos, fw_kmers, rc_kmers, fw_lanes, rc_lanes, [&](
                std::size_t p, K const& fw_kmer, K const& rc_kmer, StrandValidity strand_validity
            ) {
                typed.push_back({
                    p, kNone, fw_kmer.value, rc_kmer.value, kNone, strand_validity.bits
                });
            });
            for_each_valid_lane_fw_rc(pos, fw_kmers, rc_kmers, fw_lanes, rc_lanes, [&](
                auto p, auto fw_kmer, auto rc_kmer, auto strand_validity
            ) {
                static_assert(std::is_same_v<decltype(strand_validity), StrandValidity>);
                generic.push_back({
                    p, kNone, fw_kmer.value, rc_kmer.value, kNone, strand_validity.bits
                });
            });
            for_each_valid_lane_fw_rc(pos, fw_kmers, rc_kmers, fw_lanes, rc_lanes, [&](
                auto fw_kmer, auto rc_kmer, auto strand_validity
            ) {
                no_pos.push_back({
                    kNone, kNone, fw_kmer.value, rc_kmer.value, kNone, strand_validity.bits
                });
            });
            EXPECT_EQ(typed, expected(fw_bits, rc_bits, true));
            EXPECT_EQ(generic, typed);
            EXPECT_EQ(no_pos, without_pos(typed));
        }
    }
}

// For SimdScalar, and once per vector ISA compiled in, see for_each_lane_vector().
template <typename K>
static void check_fw_rc_lanes_all_archs(std::uint64_t seed)
{
    std::size_t const width = 10;
    auto const seqs = random_seqs(width, 1, seed);
    check_fw_rc_lanes<K, SimdScalar>(lane_word<K::encoding, K::layout>(seqs, 0), seqs, width);
    for_each_lane_vector<K::encoding, K::layout>(
        width, seed, [&]<typename Simd>(Simd, auto vec, auto const& lane_seqs) {
            check_fw_rc_lanes<K, Simd>(vec, lane_seqs, width);
        }
    );
}

TEST(CoreKmerCallback, FwRcValidLanes)
{
    check_fw_rc_lanes_all_archs<Kmer<Encoding::kACGT, Layout::kMSB>>(929290);
    check_fw_rc_lanes_all_archs<Kmer<Encoding::kACTG, Layout::kLSB>>(929291);
    check_fw_rc_lanes_all_archs<SpacedKmer<Encoding::kACGT, Layout::kLSB>>(929292);
    check_fw_rc_lanes_all_archs<SpacedKmer<Encoding::kACTG, Layout::kMSB>>(929293);
}

// =================================================================================================
//     Callback Overload Sets
// =================================================================================================

// A callback_overload takes the forms of all of its callables, each by its own.
using Both = decltype(callback_overload{
    [](std::size_t, Km const&) { return 1; },
    [](std::size_t, KV, std::size_t) { return 2; }
});
static_assert(KmerCallback<Both, Encoding::kACGT, Layout::kMSB>);
static_assert(KmerVectorCallback<Both, Encoding::kACGT, Layout::kMSB, SimdScalar>);
static_assert(!KmerVectorValidLanesCallback<Both, Encoding::kACGT, Layout::kMSB, SimdScalar>);

TEST(CoreKmerCallback, CallbackOverload)
{
    std::size_t single = 0;
    std::size_t vectors = 0;
    auto const callback = callback_overload{
        [&](std::size_t, Km const&) { ++single; },
        [&](std::size_t, auto, auto) { ++vectors; }
    };
    callback(0, Km{});
    callback(0, KV{}, std::size_t{1});
    callback(0, SV{}, Lanes{});
    EXPECT_EQ(single, std::size_t{1});
    EXPECT_EQ(vectors, std::size_t{2});
}

// The same for the fw_rc forms: single k-mers of both strands, and vectors of both strands.
using FwRcBoth = decltype(callback_overload{
    [](std::size_t, Km const&, Km const&) {},
    [](std::size_t, KV, KV, auto) {}
});
static_assert(FwRcCb<FwRcBoth>);
static_assert(FwRcVectorCb<FwRcBoth>);
static_assert(FwRcLanesCb<FwRcBoth>);
static_assert(!KmerCb<FwRcBoth>);

TEST(CoreKmerCallback, FwRcCallbackOverload)
{
    std::size_t single = 0;
    std::size_t vectors = 0;
    auto const callback = callback_overload{
        [&](std::size_t, Km const&, Km const&) { ++single; },
        [&](std::size_t, auto, auto, auto) { ++vectors; }
    };
    detail::invoke_kmer_fw_rc_callback<Encoding::kACGT, Layout::kMSB>(callback, 0, 1, 2);
    detail::invoke_kmer_fw_rc_vector_callback(callback, 0, KV{1}, KV{2}, std::size_t{1});
    detail::invoke_kmer_fw_rc_vector_valid_lanes_callback(callback, 0, KV{1}, KV{2}, Lanes{1});
    for_each_valid_lane_fw_rc(0, KV{1}, KV{2}, std::size_t{1}, callback);
    EXPECT_EQ(single, std::size_t{2});
    EXPECT_EQ(vectors, std::size_t{2});
}

// =================================================================================================
//     Parameter Widths
// =================================================================================================

// Callbacks with an integer narrower than 64 bits are rejected where their parameter types can be
// read from their type, see check_callback_parameters(): functions and function pointers, lambdas
// (also mutable and noexcept), and std::function. Lambdas with an `auto` parameter are not
// checked.

using detail::callback_has_narrow_parameters;

inline void narrow_function_(std::uint32_t, Km const&) {}
inline void wide_function_(std::size_t, Km const&) noexcept {}

static_assert(callback_has_narrow_parameters<decltype(narrow_function_)>());
static_assert(callback_has_narrow_parameters<decltype(&narrow_function_)>());
static_assert(!callback_has_narrow_parameters<decltype(wide_function_)>());
static_assert(!callback_has_narrow_parameters<decltype(&wide_function_)>());

static_assert(callback_has_narrow_parameters<decltype([](int, Km const&) {})>());
static_assert(callback_has_narrow_parameters<decltype([](unsigned, Km const&) mutable {})>());
static_assert(callback_has_narrow_parameters<decltype([](std::uint32_t, Km) noexcept {})>());
static_assert(callback_has_narrow_parameters<
    decltype([](std::uint32_t, Km) mutable noexcept {})
>());
static_assert(callback_has_narrow_parameters<std::function<void(std::uint32_t, Km const&)>>());
static_assert(!callback_has_narrow_parameters<std::function<void(std::size_t, Km const&)>>());

// Each parameter counts: the position, the mask index, and the count of valid lanes.
static_assert(callback_has_narrow_parameters<decltype([](std::size_t, KV, unsigned) {})>());
static_assert(callback_has_narrow_parameters<
    decltype([](std::size_t, std::uint16_t, S const&) {})
>());
static_assert(!callback_has_narrow_parameters<decltype([](std::size_t, KV, std::size_t) {})>());
static_assert(!callback_has_narrow_parameters<decltype([](std::size_t, KV, Lanes) {})>());

// The same for the fw_rc forms, whose StrandValidity is no integer.
static_assert(callback_has_narrow_parameters<
    decltype([](std::uint32_t, Km const&, Km const&) {})
>());
static_assert(!callback_has_narrow_parameters<
    decltype([](std::size_t, Km const&, Km const&) {})
>());
static_assert(callback_has_narrow_parameters<decltype([](std::size_t, KV, KV, unsigned) {})>());
static_assert(callback_has_narrow_parameters<
    decltype([](std::size_t, int, S const&, S const&, StrandValidity) {})
>());
static_assert(!callback_has_narrow_parameters<
    decltype([](std::size_t, std::size_t, S const&, S const&, StrandValidity) {})
>());
static_assert(!callback_has_narrow_parameters<
    decltype([](S const&, S const&, StrandValidity) {})
>());
static_assert(!callback_has_narrow_parameters<
    decltype([](std::size_t, std::size_t, SV, SV, Lanes, Lanes) {})
>());
static_assert(callback_has_narrow_parameters<
    decltype([](std::size_t, std::uint16_t, SV, SV, Lanes, Lanes) {})
>());

// Any 64-bit integer type is accepted, as are callbacks without integers.
static_assert(!callback_has_narrow_parameters<decltype([](std::uint64_t, Km const&) {})>());
static_assert(!callback_has_narrow_parameters<decltype([](std::int64_t, Km const&) {})>());
static_assert(!callback_has_narrow_parameters<decltype([](Km const&) {})>());

// Not checked: lambdas with an `auto` parameter, also with a narrow one next to it, and overload
// sets as a whole, whose parts callback_overload checks each.
static_assert(!callback_has_narrow_parameters<decltype([](auto, auto const&) {})>());
static_assert(!callback_has_narrow_parameters<decltype([](std::uint32_t, auto const&) {})>());
static_assert(!callback_has_narrow_parameters<callback_overload<
    decltype([](std::size_t, Km const&) {}), decltype([](std::size_t, auto, auto) {})
>>());
