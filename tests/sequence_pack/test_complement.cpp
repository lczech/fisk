#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "fisk/util/random.hpp"
#include "fisk/simd/avx2.hpp"
#include "fisk/simd/avx512.hpp"
#include "fisk/simd/neon.hpp"
#include "fisk/simd/scalar.hpp"
#include "fisk/simd/sse2.hpp"
#include "fisk/core/types.hpp"
#include "fisk/kmer_extract/ascii_chunked.hpp"
#include "fisk/kmer_extract/internal.hpp"
#include "fisk/sequence_pack/complement.hpp"
#include "fisk/sequence_pack/pack_sequence.hpp"
#include "sequence_pack/common.hpp"
#include "corpus.hpp"
#include "oracle.hpp"
#include "testing.hpp"

using namespace fisk;

// =================================================================================================
//     Helpers and Oracle
// =================================================================================================

// Every length up to 300, which covers the end of a word (32 nucleotides), of a vector of each arch
// (64, 128, 256), and the bytes after them, and some longer ones around two and four vectors of
// the widest arch.
static std::vector<std::size_t> const& complement_lengths()
{
    static std::vector<std::size_t> const lengths = [] {
        std::vector<std::size_t> out;
        for (std::size_t len = 0; len <= 300; ++len) {
            out.push_back(len);
        }
        for (std::size_t const len : std::initializer_list<std::size_t>{
            383, 384, 385, 511, 512, 513, 514, 515, 516, 1023, 1024, 2001
        }) {
            out.push_back(len);
        }
        return out;
    }();
    return lengths;
}

// The ranges of a sequence of `n` nucleotides that the tests build the complement buffer of, as
// pairs of start and length: starts at several multiples of 4, which also move the codes off the
// alignment of the vectors, each with lengths that end at the end of the sequence, in the bytes
// before it, and around the end of a word and of the vectors.
static std::vector<std::pair<std::size_t, std::size_t>> complement_ranges(std::size_t n)
{
    std::vector<std::pair<std::size_t, std::size_t>> out;
    for (std::size_t const start : std::initializer_list<std::size_t>{
        0, 4, 8, 28, 32, 36, 60, 64, 68, 124, 128, 252, 256, 260
    }) {
        if (start > n) {
            continue;
        }
        std::size_t const rest = n - start;
        std::vector<std::size_t> lens = {rest / 2};
        for (std::size_t back = 0; back <= 5 && back <= rest; ++back) {
            lens.push_back(rest - back);
        }
        for (std::size_t const len : std::initializer_list<std::size_t>{
            1, 2, 3, 4, 5, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257
        }) {
            if (len <= rest) {
                lens.push_back(len);
            }
        }
        std::sort(lens.begin(), lens.end());
        lens.erase(std::unique(lens.begin(), lens.end()), lens.end());
        for (std::size_t const len : lens) {
            out.emplace_back(start, len);
        }
    }
    return out;
}

// The code of the complement of the nucleotide of code `code` under E, via the oracle.
template <Encoding E>
static int oracle_complement_code(int code)
{
    for (char const c : {'A', 'C', 'G', 'T'}) {
        if (oracle_code<E>(c) == code) {
            return oracle_code<E>(oracle_complement_char(c));
        }
    }
    return -1;
}

// Checks the complement buffer `out` of the `len` nucleotides from `start` of `packed`, packed
// from `seq`, per nucleotide: the code at each position of `out`, read in its own Layout, is the
// complement of the code at that position of the range. Invalid characters have unspecified codes
// in `packed`, whose complement is expected then. Also checks the zeros beyond the length.
template <PackedSequenceType Seq, typename Out>
static void check_complement_codes(
    std::string const& seq, Seq const& packed, std::size_t start, std::size_t len, Out const& out
) {
    static_assert(Out::encoding == Seq::encoding && Out::layout != Seq::layout);
    ASSERT_EQ(out.length(), len);
    ASSERT_EQ(out.codes().size(), (len + 3) / 4);
    for (std::size_t i = 0; i < len; ++i) {
        int const code = decode_nucleotide(packed, start + i);
        if (is_valid_nucleotide(seq[start + i])) {
            ASSERT_EQ(code, static_cast<int>(oracle_code<Seq::encoding>(seq[start + i])));
        }
        ASSERT_EQ(decode_nucleotide(out, i), oracle_complement_code<Seq::encoding>(code));
    }
    check_zero_beyond_length(out);
}

// Checks the decisive property of the complement buffer `out` of `range`, a string of the
// nucleotides `ACGT`: for every k and position q, the k-mer at q of `out`, read in the Layout of
// `out`, is bit for bit the reverse complement of the forward k-mer at q, in Layout `L`. Both sides
// come from the oracle: the former from the codes of `out` by its documented contract, the latter
// from the reverse complement of the characters.
template <Encoding E, Layout L, typename Out>
static void check_complement_kmers(std::string_view range, Out const& out)
{
    std::size_t const n = range.size();
    for (std::size_t k = 1; k <= std::min<std::size_t>(32, n); ++k) {
        for (std::size_t q = 0; q + k <= n; ++q) {
            std::uint64_t value = 0;
            for (std::size_t i = 0; i < k; ++i) {
                std::size_t const slot = Out::layout == Layout::kMSB ? k - 1 - i : i;
                value |= static_cast<std::uint64_t>(decode_nucleotide(out, q + i)) << (2 * slot);
            }
            std::string const window = oracle_reverse_complement_string(
                std::string(range.substr(q, k))
            );
            std::uint64_t const expected = oracle_encode<E, L>(window).value();
            ASSERT_EQ(value, expected);
        }
    }
}

// Builds the complement buffer of the ranges of complement_ranges() of random sequences of every
// length of complement_lengths(), with the arch `Simd`, into one reused buffer, and checks them
// with check_complement_codes(). Sequences of `ACGT` only are packed as a PackedSequence, and
// their ranges up to a length of 140 and some longer ones also checked with
// check_complement_kmers(). Sequences with invalid characters are packed as a
// PackedSequenceWithValidity.
template <SimdArch Simd, Encoding E, Layout L>
static void check_build_complement_buffer()
{
    PackedSequence<E, detail::complement_buffer_layout<L>> out;
    Splitmix64 rng(2412 + static_cast<std::uint64_t>(E) * 2 + static_cast<std::uint64_t>(L));
    for (std::size_t const n : complement_lengths()) {
        std::string const plain = random_sequence(rng, n, "ACGT");
        auto const packed = pack_sequence_unchecked<E, L>(plain);
        bool const kmers = n <= 140 || n == 256 || n == 257 || n == 300 || n == 513;
        for (auto const& [start, len] : complement_ranges(n)) {
            detail::build_complement_buffer<Simd>(packed, start, len, out);
            check_complement_codes(plain, packed, start, len, out);
            // The ranges that end at the end of the sequence, or one nucleotide before it.
            bool const to_end = start + len + 1 >= n;
            if (kmers && to_end && (start == 0 || start == 4 || start == 64)) {
                check_complement_kmers<E, L>(std::string_view(plain).substr(start, len), out);
            }
        }

        std::string invalid = random_sequence(rng, n);
        inject_invalid(invalid, rng, 0.1, all_invalid_bytes());
        auto const checked = pack_sequence_checked<E, L>(invalid);
        for (auto const& [start, len] : complement_ranges(n)) {
            detail::build_complement_buffer<Simd>(checked, start, len, out);
            check_complement_codes(invalid, checked, start, len, out);
        }
    }

    // Reuse must not leak stale bits from a previous, longer buffer.
    auto const packed = pack_sequence_unchecked<E, L>(std::string(300, 'A'));
    detail::build_complement_buffer<Simd>(packed, 0, 300, out);
    detail::build_complement_buffer<Simd>(packed, 4, 5, out);
    check_complement_codes(std::string(300, 'A'), packed, 4, 5, out);
}

// Runs check_build_complement_buffer() for all four combinations of Encoding and Layout.
template <SimdArch Simd>
static void check_build_complement_buffer_all()
{
    check_build_complement_buffer<Simd, Encoding::kACGT, Layout::kLSB>();
    check_build_complement_buffer<Simd, Encoding::kACGT, Layout::kMSB>();
    check_build_complement_buffer<Simd, Encoding::kACTG, Layout::kLSB>();
    check_build_complement_buffer<Simd, Encoding::kACTG, Layout::kMSB>();
}

// Builds the complement buffer with the arch `Simd` into a new buffer for each range, so that its
// storage has the size of that range, and the reads and writes past it show under a sanitizer:
// for sequences of the lengths around the ends of a word and of the vectors of each arch, packed
// for each case, the ranges of complement_ranges() that end at the end of the sequence or one
// nucleotide before it, checked with check_complement_codes().
template <SimdArch Simd, Encoding E, Layout L>
static void check_build_complement_buffer_exact_size()
{
    Splitmix64 rng(2416 + static_cast<std::uint64_t>(E) * 2 + static_cast<std::uint64_t>(L));
    for (std::size_t const base : std::initializer_list<std::size_t>{4, 32, 64, 128, 256}) {
        for (std::size_t const n : {base - 1, base, base + 1}) {
            for (auto const& [start, len] : complement_ranges(n)) {
                if (start + len + 1 < n) {
                    continue;
                }
                std::string seq = random_sequence(rng, n);
                inject_invalid(seq, rng, 0.05, all_invalid_bytes());
                auto const checked = pack_sequence_checked<E, L>(seq);
                PackedSequence<E, detail::complement_buffer_layout<L>> out;
                detail::build_complement_buffer<Simd>(checked, start, len, out);
                check_complement_codes(seq, checked, start, len, out);
            }
        }
    }
}

// Runs check_build_complement_buffer_exact_size() for all four combinations of Encoding and Layout.
template <SimdArch Simd>
static void check_build_complement_buffer_exact_size_all()
{
    check_build_complement_buffer_exact_size<Simd, Encoding::kACGT, Layout::kLSB>();
    check_build_complement_buffer_exact_size<Simd, Encoding::kACGT, Layout::kMSB>();
    check_build_complement_buffer_exact_size<Simd, Encoding::kACTG, Layout::kLSB>();
    check_build_complement_buffer_exact_size<Simd, Encoding::kACTG, Layout::kMSB>();
}

// =================================================================================================
//     Build the Complement Buffer
// =================================================================================================

TEST(SequencePackComplement, BuildScalar)
{
    check_build_complement_buffer_all<SimdScalar>();
}

#if defined(FISK_HAS_SSE2)

// With the byte shuffle of SSSE3, if the build has it, else with shifts and masks.
TEST(SequencePackComplement, BuildSse2)
{
    check_build_complement_buffer_all<SimdSSE2>();
}

#endif

#if defined(FISK_HAS_AVX2)

TEST(SequencePackComplement, BuildAvx2)
{
    check_build_complement_buffer_all<SimdAVX2>();
}

#endif

#if defined(FISK_HAS_AVX512)

TEST(SequencePackComplement, BuildAvx512)
{
    check_build_complement_buffer_all<SimdAVX512>();
}

#endif

#if defined(FISK_HAS_NEON)

TEST(SequencePackComplement, BuildNeon)
{
    check_build_complement_buffer_all<SimdNEON>();
}

#endif

// =================================================================================================
//     Build into a Buffer of the Exact Size
// =================================================================================================

TEST(SequencePackComplement, BuildExactSizeScalar)
{
    check_build_complement_buffer_exact_size_all<SimdScalar>();
}

#if defined(FISK_HAS_SSE2)
TEST(SequencePackComplement, BuildExactSizeSse2)
{
    check_build_complement_buffer_exact_size_all<SimdSSE2>();
}
#endif

#if defined(FISK_HAS_AVX2)
TEST(SequencePackComplement, BuildExactSizeAvx2)
{
    check_build_complement_buffer_exact_size_all<SimdAVX2>();
}
#endif

#if defined(FISK_HAS_AVX512)
TEST(SequencePackComplement, BuildExactSizeAvx512)
{
    check_build_complement_buffer_exact_size_all<SimdAVX512>();
}
#endif

#if defined(FISK_HAS_NEON)
TEST(SequencePackComplement, BuildExactSizeNeon)
{
    check_build_complement_buffer_exact_size_all<SimdNEON>();
}
#endif

// =================================================================================================
//     Thread-Local Complement Buffer
// =================================================================================================

// One buffer per thread and Encoding and Layout of the forward sequence, which is not the buffer of
// ascii_chunked_buffer() of the same type.
TEST(SequencePackComplement, ThreadLocalBuffer)
{
    using Buffer = PackedSequence<Encoding::kACGT, Layout::kLSB>;
    Buffer& buffer = detail::complement_chunk_buffer<Encoding::kACGT, Layout::kMSB>();
    static_assert(std::is_same_v<
        decltype(detail::complement_chunk_buffer<Encoding::kACGT, Layout::kMSB>()), Buffer&
    >);
    EXPECT_EQ(&buffer, (&detail::complement_chunk_buffer<Encoding::kACGT, Layout::kMSB>()));
    EXPECT_NE(&buffer, &detail::ascii_chunked_buffer<Buffer>());
    EXPECT_NE(
        static_cast<void const*>(&buffer),
        static_cast<void const*>(&detail::complement_chunk_buffer<Encoding::kACGT, Layout::kLSB>())
    );

    Buffer const* other_thread = nullptr;
    std::thread([&other_thread] {
        other_thread = &detail::complement_chunk_buffer<Encoding::kACGT, Layout::kMSB>();
    }).join();
    EXPECT_NE(other_thread, &buffer);
}

// =================================================================================================
//     Ranges of a Packed Sequence
// =================================================================================================

// A range is a packed sequence with the codes of the sequence from its start on, in place, and a
// range with validity also one with the validity bits of the sequence from its start on, in place,
// with the range as its sequence. Neither is made from a temporary.
TEST(SequencePackComplement, RangeMembers)
{
    constexpr Encoding E = Encoding::kACGT;
    constexpr Layout L = Layout::kLSB;
    using Range = detail::PackedSequenceRange<E, L>;
    using RangeWithValidity = detail::PackedSequenceRangeWithValidity<E, L>;
    static_assert(PackedSequenceType<Range>);
    static_assert(!PackedSequenceWithValidityType<Range>);
    static_assert(PackedSequenceWithValidityType<RangeWithValidity>);
    static_assert(Range::encoding == E && Range::layout == L);
    static_assert(RangeWithValidity::encoding == E && RangeWithValidity::layout == L);
    static_assert(std::is_constructible_v<Range, PackedSequence<E, L> const&, int, int>);
    static_assert(!std::is_constructible_v<Range, PackedSequence<E, L>, int, int>);
    static_assert(
        !std::is_constructible_v<Range, PackedSequence<E, Layout::kMSB> const&, int, int>
    );
    using Checked = PackedSequenceWithValidity<E, L>;
    static_assert(std::is_constructible_v<RangeWithValidity, Checked const&, int, int>);
    static_assert(!std::is_constructible_v<RangeWithValidity, Checked, int, int>);
    static_assert(
        !std::is_constructible_v<RangeWithValidity, PackedSequence<E, L> const&, int, int>
    );

    Splitmix64 rng(14021);
    auto const checked = pack_sequence_checked<E, L>(random_sequence(rng, 300));
    for (auto const& [start, len] : complement_ranges(checked.length())) {
        Range const range(checked, start, len);
        EXPECT_EQ(range.length(), len);
        EXPECT_EQ(range.codes().data(), checked.codes().data() + start / 4);
        EXPECT_EQ(range.codes().size(), (len + 3) / 4);

        if (start % 8 != 0) {
            continue;
        }
        RangeWithValidity const with(checked, start, len);
        EXPECT_EQ(with.length(), len);
        EXPECT_EQ(with.codes().data(), range.codes().data());
        EXPECT_EQ(with.codes().size(), range.codes().size());
        EXPECT_EQ(with.validity().data(), checked.validity().data() + start / 8);
        EXPECT_EQ(with.validity().size(), (len + 7) / 8);
        EXPECT_EQ(with.sequence().codes().data(), range.codes().data());
        EXPECT_EQ(with.sequence().length(), len);
    }
}

// =================================================================================================
//     Packed Sequence with Complement Buffer
// =================================================================================================

// The view is a packed sequence with validity exactly when its forward sequence is one, and a
// packed sequence with complement in either case, which the sequences themselves are not.
template <Encoding E, Layout L>
static void check_packed_sequence_with_complement_types()
{
    using Plain = PackedSequence<E, L>;
    using Checked = PackedSequenceWithValidity<E, L>;
    using PlainView = detail::PackedSequenceWithComplement<Plain>;
    using CheckedView = detail::PackedSequenceWithComplement<Checked>;

    static_assert(PackedSequenceType<PlainView>);
    static_assert(!PackedSequenceWithValidityType<PlainView>);
    static_assert(PackedSequenceWithValidityType<CheckedView>);
    static_assert(detail::PackedSequenceWithComplementType<PlainView>);
    static_assert(detail::PackedSequenceWithComplementType<CheckedView>);
    static_assert(!detail::PackedSequenceWithComplementType<Plain>);
    static_assert(!detail::PackedSequenceWithComplementType<Checked>);
    static_assert(PlainView::encoding == E && PlainView::layout == L);
    static_assert(CheckedView::encoding == E && CheckedView::layout == L);
}

TEST(SequencePackComplement, ViewTypes)
{
    check_packed_sequence_with_complement_types<Encoding::kACGT, Layout::kMSB>();
    check_packed_sequence_with_complement_types<Encoding::kACGT, Layout::kLSB>();
    check_packed_sequence_with_complement_types<Encoding::kACTG, Layout::kMSB>();
    check_packed_sequence_with_complement_types<Encoding::kACTG, Layout::kLSB>();
}

// The view hands out the codes, length and validity of the forward sequence, and the codes of the
// complement buffer, without copying them.
TEST(SequencePackComplement, ViewMembers)
{
    constexpr Encoding E = Encoding::kACGT;
    constexpr Layout L = Layout::kMSB;
    auto const checked = pack_sequence_checked<E, L>("ACGTNACGTTGCAnnACGTACGTA");
    auto& buffer = detail::complement_chunk_buffer<E, L>();
    detail::build_complement_buffer<SimdScalar>(checked, 0, checked.length(), buffer);

    detail::PackedSequenceWithComplement const view(checked, buffer);
    EXPECT_EQ(view.length(), checked.length());
    EXPECT_EQ(view.codes().data(), checked.codes().data());
    EXPECT_EQ(view.codes().size(), checked.codes().size());
    EXPECT_EQ(view.validity().data(), checked.validity().data());
    EXPECT_EQ(view.validity().size(), checked.validity().size());
    EXPECT_EQ(view.complement_codes().data(), std::as_const(buffer).codes().data());
    EXPECT_EQ(view.complement_codes().size(), buffer.codes().size());

    // Its sequence without the validity bits is the view of the sequence of `checked` with the
    // same complement buffer, also as the extraction of all k-mers takes it.
    auto const sequence = view.sequence();
    static_assert(std::is_same_v<
        decltype(sequence), detail::PackedSequenceWithComplement<PackedSequence<E, L>> const
    >);
    EXPECT_EQ(sequence.length(), checked.length());
    EXPECT_EQ(sequence.codes().data(), checked.codes().data());
    EXPECT_EQ(sequence.complement_codes().data(), view.complement_codes().data());
    EXPECT_EQ(sequence.complement_codes().size(), view.complement_codes().size());
    static_assert(std::is_same_v<
        decltype(detail::without_validity(view)),
        detail::PackedSequenceWithComplement<PackedSequence<E, L>>
    >);
    EXPECT_EQ(
        detail::without_validity(view).complement_codes().data(), view.complement_codes().data()
    );
    static_assert(std::is_same_v<
        decltype(detail::without_validity(checked)), PackedSequence<E, L> const&
    >);
    static_assert(std::is_same_v<
        decltype(detail::without_validity(checked.sequence())), PackedSequence<E, L> const&
    >);

    detail::PackedSequenceWithComplement const plain_view(checked.sequence(), buffer);
    EXPECT_EQ(plain_view.codes().data(), checked.codes().data());
    EXPECT_EQ(plain_view.complement_codes().data(), std::as_const(buffer).codes().data());
}

// The view is made from lvalues only, as it would dangle with a temporary.
TEST(SequencePackComplement, ViewOfLvaluesOnly)
{
    constexpr Encoding E = Encoding::kACGT;
    constexpr Layout L = Layout::kMSB;
    using Seq = PackedSequenceWithValidity<E, L>;
    using View = detail::PackedSequenceWithComplement<Seq>;
    using Buffer = PackedSequence<E, Layout::kLSB>;
    static_assert(std::is_constructible_v<View, Seq const&, Buffer const&>);
    static_assert(std::is_constructible_v<View, Seq&, Buffer&>);
    static_assert(!std::is_constructible_v<View, Seq, Buffer const&>);
    static_assert(!std::is_constructible_v<View, Seq const&, Buffer>);
    static_assert(!std::is_constructible_v<View, Seq, Buffer>);
    static_assert(!std::is_constructible_v<View, Seq const&&, Buffer const&&>);
    static_assert(!std::is_constructible_v<View, Seq const&, std::span<std::uint8_t const>>);
}

// A packed sequence with validity bits whose sequence() returns the sequence by value, which a view
// of its sequence() would point to after it is gone.
struct SequenceByValue
{
    static constexpr Encoding encoding = Encoding::kACGT;
    static constexpr Layout layout = Layout::kMSB;

    PackedSequence<encoding, layout> seq;

    std::span<std::uint8_t const> codes() const noexcept
    {
        return seq.codes();
    }

    std::size_t length() const noexcept
    {
        return seq.length();
    }

    std::span<std::uint8_t const> validity() const noexcept
    {
        return {};
    }

    PackedSequence<encoding, layout> sequence() const
    {
        return seq;
    }
};

template <typename Seq>
inline constexpr bool complement_view_exists = requires {
    typename detail::PackedSequenceWithComplement<Seq>;
};

// The view is made only of packed sequences whose sequence() without the validity bits, if they
// have them, returns an lvalue reference, which the view of its sequence() can point to.
TEST(SequencePackComplement, ViewOfSequenceReferencesOnly)
{
    constexpr Encoding E = Encoding::kACGT;
    constexpr Layout L = Layout::kMSB;
    static_assert(PackedSequenceWithValidityType<SequenceByValue>);
    static_assert(!detail::PackedSequenceWithComplementViewable<SequenceByValue>);
    static_assert(!complement_view_exists<SequenceByValue>);
    static_assert(complement_view_exists<PackedSequence<E, L>>);
    static_assert(complement_view_exists<PackedSequenceWithValidity<E, L>>);
    static_assert(complement_view_exists<detail::PackedSequenceRange<E, L>>);
    static_assert(complement_view_exists<detail::PackedSequenceRangeWithValidity<E, L>>);
}
