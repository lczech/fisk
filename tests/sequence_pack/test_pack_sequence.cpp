#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "fisk/util/random.hpp"
#include "fisk/simd/avx2.hpp"
#include "fisk/simd/avx512.hpp"
#include "fisk/simd/neon.hpp"
#include "fisk/simd/scalar.hpp"
#include "fisk/simd/sse2.hpp"
#include "fisk/core/types.hpp"
#include "fisk/sequence_pack/pack_sequence.hpp"
#include "fisk/sequence_pack/word_encoder.hpp"
#include "sequence_pack/common.hpp"
#include "corpus.hpp"
#include "oracle.hpp"
#include "testing.hpp"

using namespace fisk;

// =================================================================================================
//     Helpers and Oracle
// =================================================================================================

// -------------------------------------------------------------------------------------------------
//     Validity
// -------------------------------------------------------------------------------------------------

// Every length up to 520, which covers the end of a word (8), of a vector of each arch (16, 32,
// 64), and of one and two steps of two and four vectors (up to 256 and 512) with both of their
// neighbors, and a longer one. Each length comes valid only, with invalid bytes of the whole range,
// and with many hand-picked ones.
static std::vector<std::string> const& validity_sequences()
{
    static std::vector<std::string> const seqs = [] {
        std::vector<std::string> out;
        Splitmix64 rng(3006);
        std::vector<std::size_t> lengths;
        for (std::size_t len = 0; len <= 520; ++len) {
            lengths.push_back(len);
        }
        lengths.push_back(1000);
        for (std::size_t const len : lengths) {
            out.push_back(random_sequence(rng, len));
            std::string seq = random_sequence(rng, len);
            inject_invalid(seq, rng, 0.1, all_invalid_bytes());
            out.push_back(seq);
            seq = random_sequence(rng, len);
            inject_invalid(seq, rng, 0.5, kHandPickedInvalid);
            out.push_back(seq);
        }
        return out;
    }();
    return seqs;
}

// Checks the validity bits of a PackedSequenceWithValidity against `seq`: one bit per character,
// no more bytes than these need, and zeros beyond the end, see check_zero_beyond_length().
template <Encoding E, Layout L>
static void check_validity(std::string const& seq, PackedSequenceWithValidity<E, L> const& packed)
{
    auto const validity = packed.validity();
    ASSERT_EQ(validity.size(), (seq.size() + 7) / 8);
    for (std::size_t i = 0; i < 8 * validity.size(); ++i) {
        bool const bit = (validity[i / 8] >> (i % 8)) & 1;
        EXPECT_EQ(bit, i < seq.size() && is_valid_nucleotide(seq[i]));
    }
    check_zero_beyond_length(packed);
}

// Checks pack_sequence_checked() -- both overloads, the overload of pack_sequence_unchecked() that
// forwards to it, and reuse across calls -- for a given word encoder. Its codes have to be the
// same as those of pack_sequence_unchecked(), including the unspecified ones of invalid characters.
template <typename Encoder>
static void check_pack_sequence_checked()
{
    Encoder encoder{};
    PackedSequence<Encoder::encoding, Encoder::layout> plain;
    PackedSequenceWithValidity<Encoder::encoding, Encoder::layout> out;

    for (auto const& seq : validity_sequences()) {
        pack_sequence_unchecked(seq, encoder, plain);

        pack_sequence_checked(seq, encoder, out);
        check_packed(seq, out);
        check_validity(seq, out);
        EXPECT_EQ(out.length(), plain.length());
        auto const out_codes = out.codes();
        auto const plain_codes = plain.codes();
        EXPECT_TRUE(std::equal(
            out_codes.begin(), out_codes.end(), plain_codes.begin(), plain_codes.end()
        ));

        auto const out2 = pack_sequence_checked(seq, encoder);
        check_packed(seq, out2);
        check_validity(seq, out2);
    }

    // Reuse must not leak stale bits from a previous, larger pack.
    pack_sequence_checked(std::string(100, 'T'), encoder, out);
    pack_sequence_checked(std::string("ANC"), encoder, out);
    check_packed(std::string("ANC"), out);
    check_validity(std::string("ANC"), out);
}

// Runs check_pack_sequence_checked() for all four combinations of Encoding and Layout.
template <template <Encoding, Layout, typename> class Encoder, typename Simd>
static void check_pack_sequence_checked_all()
{
    check_pack_sequence_checked<Encoder<Encoding::kACGT, Layout::kLSB, Simd>>();
    check_pack_sequence_checked<Encoder<Encoding::kACGT, Layout::kMSB, Simd>>();
    check_pack_sequence_checked<Encoder<Encoding::kACTG, Layout::kLSB, Simd>>();
    check_pack_sequence_checked<Encoder<Encoding::kACTG, Layout::kMSB, Simd>>();
}

// WordEncoderDirect with `Vectors` vectors per step, as a template of the Encoding, Layout, and
// arch, for check_pack_sequence_checked_all().
template <std::size_t Vectors>
struct DirectWith
{
    template <Encoding E, Layout L, typename Simd>
    using type = WordEncoderDirect<E, L, Simd, Vectors>;
};

// =================================================================================================
//     Compile-Time Conventions
// =================================================================================================

namespace {

// Encoding and Layout are part of PackedSequence's type, so mixing them up between producer and
// consumer is rejected by the compiler. These checks pin that guarantee down.
using AcgtMsb = PackedSequence<Encoding::kACGT, Layout::kMSB>;
using AcgtLsb = PackedSequence<Encoding::kACGT, Layout::kLSB>;
using ActgMsb = PackedSequence<Encoding::kACTG, Layout::kMSB>;

template <typename Encoder, typename Out>
concept UncheckedPackableInto = requires(std::string_view seq, Encoder encoder, Out& out) {
    pack_sequence_unchecked(seq, encoder, out);
};

template <typename Encoder, typename Out>
concept CheckedPackableInto = requires(std::string_view seq, Encoder encoder, Out& out) {
    pack_sequence_checked(seq, encoder, out);
};

using UntaggedWordEncoder = decltype([](std::uint64_t word) -> std::uint64_t { return word; });

} // namespace

static_assert(!UncheckedPackableInto<UntaggedWordEncoder, AcgtMsb>);

// The packed sequence type follows the encoder's tags.
static_assert(std::is_same_v<
    decltype(pack_sequence_unchecked("", WordEncoderButterfly<Encoding::kACGT, Layout::kMSB>{})),
    AcgtMsb
>);

// Packing into an existing sequence of a different encoding or layout does not compile.
static_assert( UncheckedPackableInto<WordEncoderButterfly<Encoding::kACGT, Layout::kMSB>, AcgtMsb>);
static_assert(!UncheckedPackableInto<WordEncoderButterfly<Encoding::kACGT, Layout::kMSB>, ActgMsb>);
static_assert(!UncheckedPackableInto<WordEncoderButterfly<Encoding::kACGT, Layout::kMSB>, AcgtLsb>);

// Only pack_sequence_checked() packs a sequence with validity, so that its validity is always
// filled (see check_pack_sequence_checked()), and it packs nothing else.
using AcgtMsbWithValidity = PackedSequenceWithValidity<Encoding::kACGT, Layout::kMSB>;

static_assert(std::is_same_v<
    decltype(pack_sequence_checked("", WordEncoderDirect<Encoding::kACGT, Layout::kMSB>{})),
    AcgtMsbWithValidity
>);
static_assert(
    CheckedPackableInto<WordEncoderDirect<Encoding::kACGT, Layout::kMSB>, AcgtMsbWithValidity>
);
static_assert(
    !CheckedPackableInto<WordEncoderDirect<Encoding::kACGT, Layout::kLSB>, AcgtMsbWithValidity>
);
static_assert(
    !UncheckedPackableInto<WordEncoderDirect<Encoding::kACGT, Layout::kMSB>, AcgtMsbWithValidity>
);
static_assert(!CheckedPackableInto<WordEncoderDirect<Encoding::kACGT, Layout::kMSB>, AcgtMsb>);

// =================================================================================================
//     Pack Sequence Checked
// =================================================================================================

TEST(SequencePackPackSequence, CheckedScalar)
{
    check_pack_sequence_checked_all<WordEncoderButterfly, SimdScalar>();
    check_pack_sequence_checked_all<WordEncoderFold, SimdScalar>();
    check_pack_sequence_checked_all<DirectWith<1>::type, SimdScalar>();
    #if defined(FISK_HAS_BMI2)
    check_pack_sequence_checked_all<WordEncoderPext, SimdScalar>();
    #endif
}

#if defined(FISK_HAS_SSE2)

TEST(SequencePackPackSequence, CheckedSse2)
{
    check_pack_sequence_checked_all<WordEncoderButterfly, SimdSSE2>();
    check_pack_sequence_checked_all<WordEncoderFold, SimdSSE2>();
    check_pack_sequence_checked_all<DirectWith<1>::type, SimdSSE2>();
    #if defined(FISK_HAS_SSSE3)
    check_pack_sequence_checked_all<DirectWith<2>::type, SimdSSE2>();
    check_pack_sequence_checked_all<DirectWith<4>::type, SimdSSE2>();
    #endif
    #if defined(FISK_HAS_BMI2)
    check_pack_sequence_checked_all<WordEncoderPext, SimdSSE2>();
    #endif
}

#endif

#if defined(FISK_HAS_AVX2)

TEST(SequencePackPackSequence, CheckedAvx2)
{
    check_pack_sequence_checked_all<WordEncoderButterfly, SimdAVX2>();
    check_pack_sequence_checked_all<WordEncoderFold, SimdAVX2>();
    check_pack_sequence_checked_all<DirectWith<1>::type, SimdAVX2>();
    check_pack_sequence_checked_all<DirectWith<2>::type, SimdAVX2>();
    check_pack_sequence_checked_all<DirectWith<4>::type, SimdAVX2>();
    #if defined(FISK_HAS_BMI2)
    check_pack_sequence_checked_all<WordEncoderPext, SimdAVX2>();
    #endif
}

#endif

#if defined(FISK_HAS_AVX512)

TEST(SequencePackPackSequence, CheckedAvx512)
{
    check_pack_sequence_checked_all<WordEncoderButterfly, SimdAVX512>();
    check_pack_sequence_checked_all<WordEncoderFold, SimdAVX512>();
    check_pack_sequence_checked_all<DirectWith<1>::type, SimdAVX512>();
    check_pack_sequence_checked_all<DirectWith<2>::type, SimdAVX512>();
    check_pack_sequence_checked_all<DirectWith<4>::type, SimdAVX512>();
    #if defined(FISK_HAS_BMI2)
    check_pack_sequence_checked_all<WordEncoderPext, SimdAVX512>();
    #endif
}

#endif

#if defined(FISK_HAS_NEON)

TEST(SequencePackPackSequence, CheckedNeon)
{
    check_pack_sequence_checked_all<WordEncoderButterfly, SimdNEON>();
    check_pack_sequence_checked_all<WordEncoderFold, SimdNEON>();
    check_pack_sequence_checked_all<DirectWith<1>::type, SimdNEON>();
    check_pack_sequence_checked_all<DirectWith<2>::type, SimdNEON>();
    check_pack_sequence_checked_all<DirectWith<4>::type, SimdNEON>();
}

#endif

// =================================================================================================
//     Steps and Tails
// =================================================================================================

// The lengths around one and two steps of every width of WordEncoderDirect (8 to 256 bytes), where
// the full steps, the step that covers the rest, the narrower encoders, the chunks of one word,
// and the last nucleotides meet.
static std::vector<std::size_t> const& step_boundary_lengths()
{
    static std::vector<std::size_t> const lengths = [] {
        std::vector<std::size_t> out;
        for (std::size_t step = 8; step <= 256; step *= 2) {
            for (std::size_t end = step; end <= 2 * step; end += step) {
                for (std::size_t len = end - 8; len <= end + 9; ++len) {
                    out.push_back(len);
                }
            }
        }
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
        return out;
    }();
    return lengths;
}

// Checks pack_sequence_checked() with one invalid character at each position in turn, for the
// step_boundary_lengths(): the codes of the valid nucleotides and all validity bits, also where
// the step that covers the rest packs chunks a second time.
template <typename Encoder>
static void check_pack_sequence_invalid_positions()
{
    Encoder encoder{};
    PackedSequenceWithValidity<Encoder::encoding, Encoder::layout> out;
    Splitmix64 rng(3007);
    for (std::size_t const len : step_boundary_lengths()) {
        std::string const valid_seq = random_sequence(rng, len);
        for (std::size_t pos = 0; pos < len; ++pos) {
            std::string seq = valid_seq;
            seq[pos] = kHandPickedInvalid[pos % kHandPickedInvalid.size()];
            pack_sequence_checked(seq, encoder, out);
            check_packed(seq, out);
            check_validity(seq, out);
        }
    }
}

// Checks pack_sequence_checked() of the step_boundary_lengths() at each offset from 0 to 63 into
// a buffer, as the steps load without alignment.
template <typename Encoder>
static void check_pack_sequence_offsets()
{
    Encoder encoder{};
    PackedSequenceWithValidity<Encoder::encoding, Encoder::layout> out;
    Splitmix64 rng(3008);
    std::string buffer = random_sequence(rng, 64 + step_boundary_lengths().back());
    inject_invalid(buffer, rng, 0.05, kHandPickedInvalid);
    for (std::size_t offset = 0; offset < 64; ++offset) {
        for (std::size_t const len : step_boundary_lengths()) {
            std::string_view const view = std::string_view(buffer).substr(offset, len);
            pack_sequence_checked(view, encoder, out);
            check_packed(std::string(view), out);
            check_validity(std::string(view), out);
        }
    }
}

// Checks that the packing loop writes the bytes of the codes, and with `WithValidity` of the
// validity, that a sequence needs, and none before or after them, for every length up to two steps
// of four AVX512 vectors. Without `WithValidity`, it writes no byte of the validity.
template <bool WithValidity, typename Encoder>
static void check_pack_sequence_loop_bounds()
{
    constexpr std::size_t guard_bytes = 64;
    constexpr std::uint8_t guard = 0xAB;
    Encoder encoder{};
    Splitmix64 rng(3009);
    for (std::size_t len = 0; len <= 520; ++len) {
        std::string seq = random_sequence(rng, len);
        inject_invalid(seq, rng, 0.05, kHandPickedInvalid);
        std::size_t const code_bytes = (len + 3) / 4;
        std::size_t const valid_bytes = (len + 7) / 8;
        std::vector<std::uint8_t> codes(guard_bytes + code_bytes + guard_bytes, guard);
        std::vector<std::uint8_t> valid(guard_bytes + valid_bytes + guard_bytes, guard);
        detail::pack_sequence_loop<WithValidity>(
            seq, encoder, codes.data() + guard_bytes, valid.data() + guard_bytes
        );

        auto const expected = pack_sequence_checked(seq, encoder);
        EXPECT_TRUE(std::equal(
            codes.begin() + guard_bytes, codes.end() - guard_bytes,
            expected.codes().begin(), expected.codes().end()
        ));
        if constexpr (WithValidity) {
            EXPECT_TRUE(std::equal(
                valid.begin() + guard_bytes, valid.end() - guard_bytes,
                expected.validity().begin(), expected.validity().end()
            ));
        } else {
            EXPECT_TRUE(valid == std::vector<std::uint8_t>(valid.size(), guard));
        }
        for (std::size_t i = 0; i < guard_bytes; ++i) {
            EXPECT_EQ(codes[i], guard);
            EXPECT_EQ(codes[guard_bytes + code_bytes + i], guard);
            EXPECT_EQ(valid[i], guard);
            EXPECT_EQ(valid[guard_bytes + valid_bytes + i], guard);
        }
    }
}

// Checks which encoders pack_steps() and pack_covering_step() use, see NarrowerWordEncoder, as the
// output is the same with any of them. For every length up to two steps, pack_steps() packs the
// full chunks of a sequence of at least one vector of the narrowest encoder (16 bytes, of SSE2 or
// Neon), and leaves those of shorter ones to the chunks of one word. The step that covers the rest
// of a sequence before the end of its full chunks writes the bytes of the fewest vectors of the
// arch that cover the rest, and none before them.
template <typename Encoder>
static void check_pack_sequence_narrower()
{
    constexpr std::size_t step = Encoder::lanes * 8;
    constexpr std::size_t vector_bytes = step / Encoder::vectors;
    Encoder encoder{};
    for (std::size_t len = 0; len <= 2 * step; ++len) {
        std::string const seq(len, 'A');
        std::vector<std::uint8_t> codes((len + 3) / 4);
        std::vector<std::uint8_t> valid((len + 7) / 8);
        std::size_t const packed_end = detail::pack_steps<true>(
            seq, encoder, reinterpret_cast<char*>(codes.data()), valid.data()
        );
        EXPECT_EQ(packed_end, len < 16 ? 0 : len - len % 8);
    }

    // The rest of a sequence of one step of 'A', whose codes are zero and whose validity bits are
    // set, unlike the guard.
    constexpr std::uint8_t guard = 0xAB;
    std::string const seq(step, 'A');
    for (std::size_t rest = 8; rest < step; rest += 8) {
        std::size_t covering = vector_bytes;
        while (covering < rest) {
            covering *= 2;
        }
        std::vector<std::uint8_t> codes(step / 4, guard);
        std::vector<std::uint8_t> valid(step / 8, guard);
        detail::pack_covering_step<true>(
            seq, encoder, rest, step, reinterpret_cast<char*>(codes.data()), valid.data()
        );
        for (std::size_t i = 0; i < step / 4; ++i) {
            EXPECT_EQ(codes[i], i < (step - covering) / 4 ? guard : 0x00);
        }
        for (std::size_t i = 0; i < step / 8; ++i) {
            EXPECT_EQ(valid[i], i < (step - covering) / 8 ? guard : 0xFF);
        }
    }
}

// Runs the checks of the steps and tails for WordEncoderDirect with `Vectors` vectors per step of
// the arch, if it has them, with two of the combinations of Encoding and Layout, and the check of
// the narrower encoders, which do not depend on these, with one.
template <typename Simd, std::size_t Vectors>
static void check_pack_sequence_steps()
{
    if constexpr (SimdArchWithTwoBitStore<Simd, Vectors>) {
        using DirectAcgtLsb = WordEncoderDirect<Encoding::kACGT, Layout::kLSB, Simd, Vectors>;
        using DirectActgMsb = WordEncoderDirect<Encoding::kACTG, Layout::kMSB, Simd, Vectors>;
        check_pack_sequence_invalid_positions<DirectAcgtLsb>();
        check_pack_sequence_invalid_positions<DirectActgMsb>();
        check_pack_sequence_offsets<DirectAcgtLsb>();
        check_pack_sequence_offsets<DirectActgMsb>();
        check_pack_sequence_loop_bounds<true, DirectAcgtLsb>();
        check_pack_sequence_loop_bounds<true, DirectActgMsb>();
        check_pack_sequence_loop_bounds<false, DirectAcgtLsb>();
        check_pack_sequence_loop_bounds<false, DirectActgMsb>();
        check_pack_sequence_narrower<DirectAcgtLsb>();
    }
}

#if defined(FISK_HAS_SSE2)

TEST(SequencePackPackSequence, StepsSse2)
{
    check_pack_sequence_steps<SimdSSE2, 1>();
    check_pack_sequence_steps<SimdSSE2, 2>();
    check_pack_sequence_steps<SimdSSE2, 4>();
}

#endif

#if defined(FISK_HAS_AVX2)

TEST(SequencePackPackSequence, StepsAvx2)
{
    check_pack_sequence_steps<SimdAVX2, 1>();
    check_pack_sequence_steps<SimdAVX2, 2>();
    check_pack_sequence_steps<SimdAVX2, 4>();
}

#endif

#if defined(FISK_HAS_AVX512)

TEST(SequencePackPackSequence, StepsAvx512)
{
    check_pack_sequence_steps<SimdAVX512, 1>();
    check_pack_sequence_steps<SimdAVX512, 2>();
    check_pack_sequence_steps<SimdAVX512, 4>();
}

#endif

#if defined(FISK_HAS_NEON)

TEST(SequencePackPackSequence, StepsNeon)
{
    check_pack_sequence_steps<SimdNEON, 1>();
    check_pack_sequence_steps<SimdNEON, 2>();
    check_pack_sequence_steps<SimdNEON, 4>();
}

#endif

// =================================================================================================
//     Pack Sequence with the Default Word Encoder
// =================================================================================================

// DefaultWordEncoder is WordEncoderDirect with four vectors per step of the widest arch of the
// build, or the butterfly without one whose stores of several vectors exist.
#if defined(FISK_HAS_AVX512)
static_assert(std::is_same_v<
    DefaultWordEncoder<Encoding::kACTG, Layout::kLSB>,
    WordEncoderDirect<Encoding::kACTG, Layout::kLSB, SimdAVX512, 4>
>);
#elif defined(FISK_HAS_AVX2)
static_assert(std::is_same_v<
    DefaultWordEncoder<Encoding::kACTG, Layout::kLSB>,
    WordEncoderDirect<Encoding::kACTG, Layout::kLSB, SimdAVX2, 4>
>);
#elif defined(FISK_HAS_SSSE3)
static_assert(std::is_same_v<
    DefaultWordEncoder<Encoding::kACTG, Layout::kLSB>,
    WordEncoderDirect<Encoding::kACTG, Layout::kLSB, SimdSSE2, 4>
>);
#elif defined(FISK_HAS_NEON)
static_assert(std::is_same_v<
    DefaultWordEncoder<Encoding::kACTG, Layout::kLSB>,
    WordEncoderDirect<Encoding::kACTG, Layout::kLSB, SimdNEON, 4>
>);
#else
static_assert(std::is_same_v<
    DefaultWordEncoder<Encoding::kACTG, Layout::kLSB>,
    WordEncoderButterfly<Encoding::kACTG, Layout::kLSB>
>);
#endif

// Checks that the overloads without an encoder argument pack as DefaultWordEncoder does.
template <Encoding E, Layout L>
static void check_pack_sequence_default()
{
    static_assert(std::is_same_v<
        decltype(pack_sequence_unchecked<E, L>("")), PackedSequence<E, L>
    >);
    static_assert(std::is_same_v<
        decltype(pack_sequence_checked<E, L>("")), PackedSequenceWithValidity<E, L>
    >);

    using Plain = PackedSequence<E, L>;
    using Checked = PackedSequenceWithValidity<E, L>;
    DefaultWordEncoder<E, L> const encoder{};
    Plain plain;
    Checked checked;

    // std::ranges::equal is missing from libc++ before LLVM 16.
    auto const equal = [](auto const& a, auto const& b) {
        return std::equal(a.begin(), a.end(), b.begin(), b.end());
    };

    for (auto const& seq : validity_sequences()) {
        auto const expected_plain = pack_sequence_unchecked(seq, encoder);
        auto const expected_checked = pack_sequence_checked(seq, encoder);

        pack_sequence_unchecked(seq, plain);
        pack_sequence_checked(seq, checked);
        auto const plain2 = pack_sequence_unchecked<E, L>(seq);
        auto const checked2 = pack_sequence_checked<E, L>(seq);

        for (auto const* out : std::initializer_list<Plain const*>{&plain, &plain2}) {
            EXPECT_EQ(out->length(), expected_plain.length());
            EXPECT_TRUE(equal(out->codes(), expected_plain.codes()));
        }
        for (auto const* out : std::initializer_list<Checked const*>{&checked, &checked2}) {
            EXPECT_EQ(out->length(), expected_checked.length());
            EXPECT_TRUE(equal(out->codes(), expected_checked.codes()));
            EXPECT_TRUE(equal(out->validity(), expected_checked.validity()));
        }
    }
}

TEST(SequencePackPackSequence, DefaultWordEncoder)
{
    check_pack_sequence_default<Encoding::kACGT, Layout::kLSB>();
    check_pack_sequence_default<Encoding::kACGT, Layout::kMSB>();
    check_pack_sequence_default<Encoding::kACTG, Layout::kLSB>();
    check_pack_sequence_default<Encoding::kACTG, Layout::kMSB>();
}

// =================================================================================================
//     Pack Sequence with the InputCheck
// =================================================================================================

// pack_sequence() forwards to the functions tested above, so that only its overloads are checked
// here: the type that the InputCheck selects, and that each overload compiles.
template <Encoding E, Layout L>
static void check_pack_sequence_input_check()
{
    static_assert(std::is_same_v<
        decltype(pack_sequence<InputCheck::kUnchecked, E, L>("")), PackedSequence<E, L>
    >);
    static_assert(std::is_same_v<
        decltype(pack_sequence<InputCheck::kChecked, E, L>("")), PackedSequenceWithValidity<E, L>
    >);

    PackedSequence<E, L> plain;
    PackedSequenceWithValidity<E, L> checked;
    pack_sequence(std::string_view("ACGT"), plain);
    pack_sequence(std::string_view("ACGT"), checked);
    pack_sequence<InputCheck::kUnchecked>(std::string_view("ACGT"), plain);
    pack_sequence<InputCheck::kChecked>(std::string_view("ACGT"), checked);
    EXPECT_EQ(plain.length(), 4u);
    EXPECT_EQ(checked.length(), 4u);
}

TEST(SequencePackPackSequence, InputCheck)
{
    check_pack_sequence_input_check<Encoding::kACGT, Layout::kLSB>();
    check_pack_sequence_input_check<Encoding::kACGT, Layout::kMSB>();
    check_pack_sequence_input_check<Encoding::kACTG, Layout::kLSB>();
    check_pack_sequence_input_check<Encoding::kACTG, Layout::kMSB>();
}
