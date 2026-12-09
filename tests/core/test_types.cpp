#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "fisk/bit_extract/bit_extract.hpp"
#include "fisk/bit_extract/simd.hpp"
#include "fisk/core/cast.hpp"
#include "fisk/core/kmer.hpp"
#include "fisk/simd/scalar.hpp"
#include "fisk/core/types.hpp"
#include "corpus.hpp"
#include "oracle.hpp"
#include "testing.hpp"

using namespace fisk;

// =================================================================================================
//     K-mers
// =================================================================================================

// -------------------------------------------------------------------------------------------------
//     Compile-Time Guarantees
// -------------------------------------------------------------------------------------------------

// All four instantiations are distinct types, and none of them converts to another or to a raw
// word in either direction. This is the guarantee the whole type exists for.
static_assert(!std::is_same_v<KmerAcgtMsb, KmerAcgtLsb>);
static_assert(!std::is_same_v<KmerAcgtMsb, KmerActgMsb>);
static_assert(!std::is_convertible_v<KmerAcgtMsb, KmerActgMsb>);
static_assert(!std::is_convertible_v<KmerAcgtMsb, KmerAcgtLsb>);
static_assert(!std::is_convertible_v<KmerAcgtMsb, std::uint64_t>);
static_assert(!std::is_convertible_v<std::uint64_t, KmerAcgtMsb>);

// A vector of k-mers is not a k-mer, also not with the single word of SimdScalar, so that the
// operations on k-mers do not take it.
using KmerVectorScalar = KmerVector<Encoding::kACGT, Layout::kMSB, SimdScalar>;
static_assert(!KmerType<KmerVectorScalar>);
static_assert(KmerVectorType<KmerVectorScalar>);
static_assert(ContiguousKmerVectorType<KmerVectorScalar>);
static_assert(!SpacedKmerVectorType<KmerVectorScalar>);
static_assert(!KmerVectorType<KmerAcgtMsb>);
static_assert(!std::is_convertible_v<KmerVectorScalar, KmerAcgtMsb>);

namespace {

template <typename A, typename B>
concept AssignableFrom = requires(A a, B b) { a = b; };

template <typename A>
concept Addable = requires(A a, A b) { a + b; };

template <typename A>
concept Shiftable = requires(A a) { a << 2; };

} // namespace

// Mixing conventions must not compile even through assignment.
static_assert( AssignableFrom<KmerAcgtMsb, KmerAcgtMsb>);
static_assert(!AssignableFrom<KmerAcgtMsb, KmerActgMsb>);
static_assert(!AssignableFrom<KmerAcgtMsb, KmerAcgtLsb>);
static_assert(!AssignableFrom<KmerAcgtMsb, std::uint64_t>);

// Raw integer manipulation is deliberately not available on the type: such operations have no
// k-mer meaning and would not preserve the invariant that only the lowest 2*width bits are set.
// They go through kmer_value() instead, where they are visibly low level.
static_assert(!Addable<KmerAcgtMsb>);
static_assert(!Shiftable<KmerAcgtMsb>);

// The k-mer-like concept accepts k-mers and nothing accidental.
static_assert(KmerType<KmerAcgtMsb>);
static_assert(KmerType<KmerActgLsb>);
static_assert(!KmerType<std::uint64_t>);
static_assert(!KmerType<PackedSequence<Encoding::kACGT, Layout::kMSB>>);

// Any convention-tagged container yields its matching k-mer type through the trait, without the
// container itself having to know that k-mers exist.
static_assert(
    std::is_same_v<kmer_type_of<PackedSequence<Encoding::kACGT, Layout::kMSB>>, KmerAcgtMsb>
);
static_assert(
    std::is_same_v<kmer_type_of<PackedSequence<Encoding::kACTG, Layout::kLSB>>, KmerActgLsb>
);
static_assert(
    std::is_same_v<kmer_type_of<KmerAcgtLsb>, KmerAcgtLsb>
);

// -------------------------------------------------------------------------------------------------
//     Ordering
// -------------------------------------------------------------------------------------------------

// Only ACGT combined with MSB orders k-mers the way the decoded strings order: ACTG because its
// codes are not alphabetical, LSB because the first nucleotide sits in the low bits.
TEST(CoreTypes, LexicographicOrderOnlyForAcgtMsb)
{
    std::size_t const width = 8;
    auto seqs = random_seqs(width, 40, 123123);
    std::sort(seqs.begin(), seqs.end());

    bool acgt_msb_ordered = true;
    bool acgt_lsb_ordered = true;
    bool actg_msb_ordered = true;
    for (std::size_t i = 1; i < seqs.size(); ++i) {
        acgt_msb_ordered &= oracle_kmer<KmerAcgtMsb>(seqs[i - 1]) < oracle_kmer<KmerAcgtMsb>(seqs[i]);
        acgt_lsb_ordered &= oracle_kmer<KmerAcgtLsb>(seqs[i - 1]) < oracle_kmer<KmerAcgtLsb>(seqs[i]);
        actg_msb_ordered &= oracle_kmer<KmerActgMsb>(seqs[i - 1]) < oracle_kmer<KmerActgMsb>(seqs[i]);
    }
    EXPECT_TRUE(acgt_msb_ordered);
    EXPECT_FALSE(acgt_lsb_ordered);
    EXPECT_FALSE(actg_msb_ordered);
}

// Equality and ordering are by raw word, and both are usable without naming a comparator.
TEST(CoreTypes, Comparison)
{
    auto const a = KmerAcgtMsb{7};
    auto const b = KmerAcgtMsb{9};
    EXPECT_TRUE(a == a);
    EXPECT_TRUE(a != b);
    EXPECT_TRUE(a < b);
    EXPECT_TRUE(b > a);
    EXPECT_TRUE(a <= a);
}

// =================================================================================================
//     Spaced K-mers
// =================================================================================================

// -------------------------------------------------------------------------------------------------
//     Spaced K-mer Type
// -------------------------------------------------------------------------------------------------

static_assert(KmerType<SpacedKmerAcgtMsb>);
static_assert(!ContiguousKmerType<SpacedKmerAcgtMsb>);
static_assert(ContiguousKmerType<KmerAcgtMsb>);
static_assert(SpacedKmerType<SpacedKmerActgLsb>);
static_assert(!SpacedKmerType<KmerAcgtMsb>);
static_assert(!SpacedKmerType<std::uint64_t>);
static_assert(std::is_same_v<SpacedKmerActgLsb, SpacedKmer<Encoding::kACTG, Layout::kLSB>>);

using SpacedKmerVectorScalar = SpacedKmerVector<Encoding::kACGT, Layout::kMSB, SimdScalar>;
static_assert(KmerVectorType<SpacedKmerVectorScalar>);
static_assert(SpacedKmerVectorType<SpacedKmerVectorScalar>);
static_assert(!ContiguousKmerVectorType<SpacedKmerVectorScalar>);
static_assert(!KmerType<SpacedKmerVectorScalar>);

static_assert(SpacedKmerMaskType<SpacedKmerMask<Layout::kMSB, BitExtractMask>>);
static_assert(
    SpacedKmerMaskType<SpacedKmerMask<Layout::kLSB, BitExtractKernelButterfly<SimdScalar>>>
);
static_assert(!SpacedKmerMaskType<BitExtractMask>);
static_assert(!SpacedKmerMaskType<BitExtractKernelButterfly<SimdScalar>>);
static_assert(!std::is_aggregate_v<SpacedKmerMask<Layout::kMSB, BitExtractMask>>);

TEST(CoreTypes, SpacedComparison)
{
    auto const a = SpacedKmerAcgtMsb{7};
    auto const b = SpacedKmerAcgtMsb{9};
    EXPECT_TRUE(a == a);
    EXPECT_TRUE(a != b);
    EXPECT_TRUE(a < b);
    EXPECT_TRUE(b > a);
    EXPECT_TRUE(a <= a);
}

// =================================================================================================
//     Strands
// =================================================================================================

// StrandValidity is a byte, passed as one, and converts neither from nor to an integer.
static_assert(sizeof(StrandValidity) == 1);
static_assert(std::is_trivially_copyable_v<StrandValidity>);
static_assert(std::is_aggregate_v<StrandValidity>);
static_assert(!std::is_convertible_v<std::uint8_t, StrandValidity>);
static_assert(!std::is_convertible_v<StrandValidity, std::uint8_t>);
static_assert(!std::is_convertible_v<StrandValidity, bool>);
static_assert(StrandValidity::kFwStrandValid == 1);
static_assert(StrandValidity::kRcStrandValid == 2);
static_assert(StrandValidity{3}.both_strands_valid());
static_assert(CanonicalValidity::kBothStrands != CanonicalValidity::kEitherStrand);

TEST(CoreTypes, StrandValidity)
{
    // The accessors for each of the four bit patterns.
    struct Expected
    {
        std::uint8_t bits;
        bool fw;
        bool rc;
        bool both;
    };
    Expected const expected[] = {
        {0, false, false, false},
        {1, true,  false, false},
        {2, false, true,  false},
        {3, true,  true,  true }
    };
    for (auto const& e : expected) {
        StrandValidity const strand_validity{e.bits};
        EXPECT_EQ(strand_validity.fw_strand_valid(), e.fw);
        EXPECT_EQ(strand_validity.rc_strand_valid(), e.rc);
        EXPECT_EQ(strand_validity.both_strands_valid(), e.both);
    }
    StrandValidity const fw{StrandValidity::kFwStrandValid};
    StrandValidity const rc{StrandValidity::kRcStrandValid};
    EXPECT_TRUE(fw.fw_strand_valid() && !fw.rc_strand_valid());
    EXPECT_TRUE(rc.rc_strand_valid() && !rc.fw_strand_valid());
}

// =================================================================================================
//     Packed Sequences
// =================================================================================================

// -------------------------------------------------------------------------------------------------
//     Packed Sequence Classes
// -------------------------------------------------------------------------------------------------

// Construction, resize() and moves of a sequence with validity, which resizes its codes as a
// PackedSequence does: codes that remain keep their values, new ones are zero, and everything
// beyond the length is zero, see check_zero_beyond_length().
template <Layout L>
static void check_construct_resize_move()
{
    using Packed = PackedSequenceWithValidity<Encoding::kACGT, L>;
    auto const fill = [](std::span<std::uint8_t> bytes) {
        std::fill(bytes.begin(), bytes.end(), std::uint8_t{0xFF});
    };

    // Empty without storage, and of the given length with all codes 0 and all invalid.
    Packed const empty;
    EXPECT_EQ(empty.length(), std::size_t{0});
    EXPECT_TRUE(empty.codes().empty());
    EXPECT_TRUE(empty.validity().empty());
    Packed packed(9);
    EXPECT_EQ(packed.length(), std::size_t{9});
    auto const all_zero = [](std::span<std::uint8_t const> bytes) {
        return std::all_of(bytes.begin(), bytes.end(), [](auto b) { return b == 0; });
    };
    EXPECT_TRUE(all_zero(packed.codes()));
    EXPECT_TRUE(all_zero(packed.validity()));
    check_zero_beyond_length(packed);

    // Shrinking clears the bits beyond the new length, and the codes after it, which are now
    // padding: 6 nucleotides use 2 bits of the second byte, at its top for kMSB.
    fill(packed.codes());
    fill(packed.validity());
    packed.resize(6);
    std::uint8_t const second = (L == Layout::kMSB) ? 0xF0 : 0x0F;
    ASSERT_EQ(packed.codes().size(), std::size_t{2});
    EXPECT_EQ(packed.codes()[0], 0xFFu);
    EXPECT_EQ(packed.codes()[1], second);
    ASSERT_EQ(packed.validity().size(), std::size_t{1});
    EXPECT_EQ(packed.validity()[0], 0x3Fu);
    check_zero_beyond_length(packed);

    // Growing keeps those, and adds zero codes and invalid nucleotides.
    packed.resize(13);
    ASSERT_EQ(packed.codes().size(), std::size_t{4});
    EXPECT_EQ(packed.codes()[1], second);
    EXPECT_EQ(packed.codes()[2], 0u);
    EXPECT_EQ(packed.codes()[3], 0u);
    ASSERT_EQ(packed.validity().size(), std::size_t{2});
    EXPECT_EQ(packed.validity()[0], 0x3Fu);
    EXPECT_EQ(packed.validity()[1], 0u);
    check_zero_beyond_length(packed);

    // The codes and the validity bits start at a cache line, see AlignedAllocator.
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(packed.codes().data()) % 64, 0u);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(packed.validity().data()) % 64, 0u);

    // A move leaves the moved-from sequence empty.
    Packed moved = std::move(packed);
    EXPECT_EQ(moved.length(), std::size_t{13});
    EXPECT_EQ(packed.length(), std::size_t{0});
    EXPECT_TRUE(packed.codes().empty());
    EXPECT_TRUE(packed.validity().empty());
    packed = std::move(moved);
    EXPECT_EQ(packed.length(), std::size_t{13});
    EXPECT_EQ(moved.length(), std::size_t{0});
    EXPECT_TRUE(moved.codes().empty());
    check_zero_beyond_length(packed);

    packed.resize(0);
    EXPECT_EQ(packed.length(), std::size_t{0});
    EXPECT_TRUE(packed.codes().empty());
    EXPECT_TRUE(packed.validity().empty());
}

TEST(CoreTypes, PackedSequenceConstructResizeMoveMsb)
{
    check_construct_resize_move<Layout::kMSB>();
}

TEST(CoreTypes, PackedSequenceConstructResizeMoveLsb)
{
    check_construct_resize_move<Layout::kLSB>();
}

// -------------------------------------------------------------------------------------------------
//     Compile-Time Conventions
// -------------------------------------------------------------------------------------------------

namespace {

// Encoding and Layout are part of PackedSequence's type, so mixing them up between producer and
// consumer is rejected by the compiler. These checks pin that guarantee down.
using AcgtMsb = PackedSequence<Encoding::kACGT, Layout::kMSB>;
using ActgMsb = PackedSequence<Encoding::kACTG, Layout::kMSB>;

} // namespace

// Nor can a sequence of one encoding be passed where another is expected.
static_assert(!std::is_convertible_v<ActgMsb const&, AcgtMsb const&>);

// A sequence with validity is not a plain one, so that its codes cannot be resized without its
// validity bits, but it gives one with sequence().
using AcgtMsbWithValidity = PackedSequenceWithValidity<Encoding::kACGT, Layout::kMSB>;
static_assert(!std::is_convertible_v<AcgtMsbWithValidity&, AcgtMsb&>);
static_assert(!std::is_convertible_v<AcgtMsbWithValidity const&, AcgtMsb const&>);
static_assert(std::is_same_v<
    decltype(std::declval<AcgtMsbWithValidity const&>().sequence()), AcgtMsb const&
>);

// Both are packed sequences, and only the one with validity has validity bits. A type with
// validity bits but without the rest of a packed sequence is neither.
struct OnlyValidityBits
{
    std::span<std::uint8_t const> validity() const;
};

static_assert( PackedSequenceType<AcgtMsb>);
static_assert( PackedSequenceType<AcgtMsbWithValidity>);
static_assert(!PackedSequenceType<std::vector<std::uint8_t>>);
static_assert(!PackedSequenceType<OnlyValidityBits>);
static_assert(!PackedSequenceWithValidityType<AcgtMsb>);
static_assert( PackedSequenceWithValidityType<AcgtMsbWithValidity>);
static_assert(!PackedSequenceWithValidityType<OnlyValidityBits>);
